package predictor;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.Arrays;
import java.util.List;

/**
 * A {@link RawRangeCounter} that wraps the in-memory {@link PointScanCounter} and accounts for the raw work it does:
 * how many points were loaded, how many exact scans ran, how many points those scans touched, and how many raw
 * files and bytes a per-file (partition-pruned) reader would have had to read for the same scans.
 *
 * The points are parsed exactly as {@link PointScanCounter#fromFiles} parses them and are added to one
 * {@link PointScanCounter}, so every count, and the timed scan loop itself, is unchanged.
 *
 * Eager loading reads every raw file before the first query, as the published runs do. Lazy loading defers the
 * read to the first {@link #count} call, so a run whose gate accepts every query never reads the raw data. The
 * deferred load time is then inside that first call (and that query's rawNs); {@link #loadNanos()} reports it so
 * analyses can separate it from the scan.
 *
 * The timed path only appends the query rectangle to an array. File-level intersection is reconciled afterwards,
 * by {@link #prunedFileCount()} and the other pruned totals, outside any query timer.
 */
public class ScanAccountingRawCounter implements RawRangeCounter {

	private final List<String> paths;
	private final boolean lazy;
	private PointScanCounter points;
	private long loadNanos;
	private long bytesLoaded;

	// Per-file inclusive bounding boxes of the loaded points, row counts and on-disk sizes.
	private double[] fileMinLon, fileMaxLon, fileMinLat, fileMaxLat;
	private long[] fileRows, fileBytes;

	// Rectangles of the scans that ran, reconciled against the file boxes after the timed loop.
	private double[] scanned = new double[4 * 64];
	private int scans;

	private ScanAccountingRawCounter(List<String> paths, boolean lazy) {
		this.paths = paths;
		this.lazy = lazy;
	}

	/** Reads every file now (the published behaviour). */
	public static ScanAccountingRawCounter eager(List<String> paths) throws IOException {
		ScanAccountingRawCounter c = new ScanAccountingRawCounter(paths, false);
		c.load();
		return c;
	}

	/** Reads every file at the first {@link #count} call; never, if no query falls back to the raw data. */
	public static ScanAccountingRawCounter lazy(List<String> paths) {
		return new ScanAccountingRawCounter(paths, true);
	}

	private void load() throws IOException {
		long t0 = System.nanoTime();
		int f = paths.size();
		PointScanCounter c = new PointScanCounter();
		fileMinLon = new double[f];
		fileMaxLon = new double[f];
		fileMinLat = new double[f];
		fileMaxLat = new double[f];
		fileRows = new long[f];
		fileBytes = new long[f];
		long bytes = 0;
		for (int i = 0; i < f; i++) {
			String path = paths.get(i);
			double minLon = Double.POSITIVE_INFINITY, maxLon = Double.NEGATIVE_INFINITY;
			double minLat = Double.POSITIVE_INFINITY, maxLat = Double.NEGATIVE_INFINITY;
			long rows = 0;
			try (BufferedReader reader = new BufferedReader(new FileReader(path))) {
				String line;
				while ((line = reader.readLine()) != null) {
					String[] t = line.split("\t");
					double lon = Double.parseDouble(t[0]), lat = Double.parseDouble(t[1]);
					c.add(lon, lat);
					if (lon < minLon) minLon = lon;
					if (lon > maxLon) maxLon = lon;
					if (lat < minLat) minLat = lat;
					if (lat > maxLat) maxLat = lat;
					rows++;
				}
			}
			fileMinLon[i] = minLon;
			fileMaxLon[i] = maxLon;
			fileMinLat[i] = minLat;
			fileMaxLat[i] = maxLat;
			fileRows[i] = rows;
			fileBytes[i] = new File(path).length();
			bytes += fileBytes[i];
		}
		points = c;
		bytesLoaded = bytes;
		loadNanos = System.nanoTime() - t0;
	}

	@Override
	public double count(double minLon, double maxLon, double minLat, double maxLat) {
		if (points == null) {
			try {
				load();
			} catch (IOException e) {
				throw new UncheckedIOException(e);
			}
		}
		if (4 * scans == scanned.length) {
			scanned = Arrays.copyOf(scanned, scanned.length * 2);
		}
		int k = 4 * scans++;
		scanned[k] = minLon;
		scanned[k + 1] = maxLon;
		scanned[k + 2] = minLat;
		scanned[k + 3] = maxLat;
		return points.count(minLon, maxLon, minLat, maxLat);
	}

	public boolean isLazy() {
		return lazy;
	}

	public boolean loaded() {
		return points != null;
	}

	/** Time spent reading and parsing the raw files; 0 if they were never read. */
	public long loadNanos() {
		return loadNanos;
	}

	public int filesConfigured() {
		return paths.size();
	}

	/** Files actually read: all of them once loaded, none otherwise. */
	public int filesLoaded() {
		return points == null ? 0 : paths.size();
	}

	/** On-disk bytes of the files read; 0 if they were never read. */
	public long bytesLoaded() {
		return bytesLoaded;
	}

	public long pointsLoaded() {
		return points == null ? 0 : points.size();
	}

	public long scans() {
		return scans;
	}

	/** Points touched by the in-memory scans: every loaded point, once per scan. */
	public long pointsScanned() {
		return (long) scans * pointsLoaded();
	}

	private boolean intersects(int file, int scan) {
		int k = 4 * scan;
		return fileRows[file] > 0 && fileMinLon[file] <= scanned[k + 1] && fileMaxLon[file] >= scanned[k]
				&& fileMinLat[file] <= scanned[k + 3] && fileMaxLat[file] >= scanned[k + 2];
	}

	private long pruned(int what) {
		if (points == null) {
			return 0;
		}
		long total = 0;
		for (int s = 0; s < scans; s++) {
			for (int f = 0; f < paths.size(); f++) {
				if (intersects(f, s)) {
					total += what == 0 ? 1 : what == 1 ? fileBytes[f] : fileRows[f];
				}
			}
		}
		return total;
	}

	/** Over all scans: raw files whose point bounding box meets the query (what a per-file reader would open). */
	public long prunedFileCount() {
		return pruned(0);
	}

	/** Over all scans: on-disk bytes of the files a per-file reader would read. */
	public long prunedBytes() {
		return pruned(1);
	}

	/** Over all scans: points in the files a per-file reader would scan. */
	public long prunedPoints() {
		return pruned(2);
	}

	/** Distinct files that at least one scan would open under per-file pruning. */
	public int prunedDistinctFiles() {
		if (points == null) {
			return 0;
		}
		int n = 0;
		for (int f = 0; f < paths.size(); f++) {
			for (int s = 0; s < scans; s++) {
				if (intersects(f, s)) {
					n++;
					break;
				}
			}
		}
		return n;
	}
}
