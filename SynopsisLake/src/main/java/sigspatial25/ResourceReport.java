package sigspatial25;

import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.lang.management.MemoryPoolMXBean;
import java.lang.management.MemoryType;
import java.lang.management.ThreadMXBean;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

import predictor.ScanAccountingRawCounter;

/**
 * Process-level resource counters for one benchmark JVM, written as a metric,value CSV next to the stage timings.
 *
 * CPU comes from the JVM (process CPU over all threads, including GC and JIT, and the main thread alone). I/O comes
 * from /proc/self/io on Linux: rchar counts bytes returned by read() calls, page cache included; read_bytes counts
 * bytes fetched from the block device and is often near zero on a warm cache or a network/FUSE volume. Peak memory
 * is VmHWM from /proc/self/status and the summed peak usage of the heap pools. Values that the platform does not
 * expose are written as -1.
 */
final class ResourceReport {

	private final List<String> rows = new ArrayList<String>();
	private final long startCpuNs = processCpuNanos();
	private long setupCpuNs = -1;

	/** Marks the end of setup (all loads), so CPU can be split into setup and query loop. */
	void endSetup() {
		setupCpuNs = processCpuNanos();
	}

	void put(String metric, long value) {
		rows.add(metric + "," + value);
	}

	void put(String metric, String value) {
		rows.add(metric + "," + value);
	}

	void raw(ScanAccountingRawCounter raw, String loadMode) {
		put("raw_load_mode", loadMode);
		if (raw == null) {
			put("raw_files_configured", 0);
			put("raw_files_loaded", 0);
			put("raw_bytes_loaded", 0);
			put("raw_points_loaded", 0);
			put("raw_load_ns", 0);
			put("raw_scans", 0);
			put("raw_points_scanned", 0);
			put("raw_pruned_file_opens", 0);
			put("raw_pruned_distinct_files", 0);
			put("raw_pruned_bytes", 0);
			put("raw_pruned_points", 0);
			return;
		}
		put("raw_files_configured", raw.filesConfigured());
		put("raw_files_loaded", raw.filesLoaded());
		put("raw_bytes_loaded", raw.bytesLoaded());
		put("raw_points_loaded", raw.pointsLoaded());
		put("raw_load_ns", raw.loadNanos());
		put("raw_scans", raw.scans());
		put("raw_points_scanned", raw.pointsScanned());
		put("raw_pruned_file_opens", raw.prunedFileCount());
		put("raw_pruned_distinct_files", raw.prunedDistinctFiles());
		put("raw_pruned_bytes", raw.prunedBytes());
		put("raw_pruned_points", raw.prunedPoints());
	}

	void write(String path) throws IOException {
		if (path == null) {
			return;
		}
		long cpu = processCpuNanos();
		put("process_cpu_ns", cpu);
		put("setup_cpu_ns", setupCpuNs < 0 || cpu < 0 ? -1 : setupCpuNs - startCpuNs);
		put("query_loop_cpu_ns", setupCpuNs < 0 || cpu < 0 ? -1 : cpu - setupCpuNs);
		put("main_thread_cpu_ns", mainThreadCpuNanos());
		long gcMs = 0, gcCount = 0;
		for (GarbageCollectorMXBean gc : ManagementFactory.getGarbageCollectorMXBeans()) {
			gcMs += Math.max(0, gc.getCollectionTime());
			gcCount += Math.max(0, gc.getCollectionCount());
		}
		put("gc_ms", gcMs);
		put("gc_count", gcCount);
		long heapPeak = 0;
		for (MemoryPoolMXBean pool : ManagementFactory.getMemoryPoolMXBeans()) {
			if (pool.getType() == MemoryType.HEAP && pool.getPeakUsage() != null) {
				heapPeak += pool.getPeakUsage().getUsed();
			}
		}
		put("heap_peak_bytes", heapPeak);
		put("jvm_uptime_ms", ManagementFactory.getRuntimeMXBean().getUptime());
		put("available_processors", Runtime.getRuntime().availableProcessors());
		put("proc_rchar", procField("/proc/self/io", "rchar:", 1));
		put("proc_read_bytes", procField("/proc/self/io", "read_bytes:", 1));
		put("proc_wchar", procField("/proc/self/io", "wchar:", 1));
		long hwmKb = procField("/proc/self/status", "VmHWM:", 1);
		put("peak_rss_bytes", hwmKb < 0 ? -1 : hwmKb * 1024);
		File parent = new File(path).getAbsoluteFile().getParentFile();
		if (parent != null) {
			parent.mkdirs();
		}
		try (FileWriter w = new FileWriter(path)) {
			w.write("metric,value\n");
			for (String row : rows) {
				w.write(row + "\n");
			}
		}
	}

	static long processCpuNanos() {
		java.lang.management.OperatingSystemMXBean os = ManagementFactory.getOperatingSystemMXBean();
		if (os instanceof com.sun.management.OperatingSystemMXBean) {
			return ((com.sun.management.OperatingSystemMXBean) os).getProcessCpuTime();
		}
		return -1;
	}

	private static long mainThreadCpuNanos() {
		ThreadMXBean threads = ManagementFactory.getThreadMXBean();
		return threads.isCurrentThreadCpuTimeSupported() ? threads.getCurrentThreadCpuTime() : -1;
	}

	/** The numeric token after a "key:" line of a /proc file, or -1 when unreadable (non-Linux, restricted). */
	private static long procField(String file, String key, int token) {
		Path p = Paths.get(file);
		try {
			for (String line : Files.readAllLines(p)) {
				if (line.startsWith(key)) {
					String[] t = line.trim().split("\\s+");
					return Long.parseLong(t[token]);
				}
			}
		} catch (IOException | RuntimeException e) {
			return -1;
		}
		return -1;
	}

	static String rawLoadMode(String value) {
		String v = value == null ? "eager" : value.toLowerCase(Locale.ROOT);
		if (!v.equals("eager") && !v.equals("lazy")) {
			throw new IllegalArgumentException("-rawLoad must be eager or lazy");
		}
		return v;
	}
}
