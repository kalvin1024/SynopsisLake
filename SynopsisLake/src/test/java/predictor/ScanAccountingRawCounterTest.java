package predictor;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.util.Arrays;
import java.util.List;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

public class ScanAccountingRawCounterTest {

	@Rule
	public TemporaryFolder tmp = new TemporaryFolder();

	private List<String> files() throws IOException {
		// File 0 holds points in [0,1]x[0,1]; file 1 holds points in [10,11]x[10,11].
		File a = tmp.newFile("0.csv"), b = tmp.newFile("1.csv");
		try (FileWriter w = new FileWriter(a)) {
			w.write("0\t0\n0.5\t0.5\n1\t1\n");
		}
		try (FileWriter w = new FileWriter(b)) {
			w.write("10\t10\n11\t11\n");
		}
		return Arrays.asList(a.getPath(), b.getPath());
	}

	@Test
	public void countsMatchThePublishedScanner() throws IOException {
		List<String> files = files();
		PointScanCounter plain = PointScanCounter.fromFiles(files);
		ScanAccountingRawCounter eager = ScanAccountingRawCounter.eager(files);
		ScanAccountingRawCounter lazy = ScanAccountingRawCounter.lazy(files);
		double[][] queries = { { 0, 1, 0, 1 }, { 0.5, 10, 0.5, 10 }, { -5, 20, -5, 20 }, { 2, 3, 2, 3 } };
		for (double[] q : queries) {
			double expected = plain.count(q[0], q[1], q[2], q[3]);
			assertEquals(expected, eager.count(q[0], q[1], q[2], q[3]), 0);
			assertEquals(expected, lazy.count(q[0], q[1], q[2], q[3]), 0);
		}
		assertEquals(5, eager.pointsLoaded());
		assertEquals(4, eager.scans());
		assertEquals(20, eager.pointsScanned());
	}

	@Test
	public void lazyLoadingReadsNothingUntilAScanIsNeeded() throws IOException {
		ScanAccountingRawCounter lazy = ScanAccountingRawCounter.lazy(files());
		assertFalse(lazy.loaded());
		assertEquals(0, lazy.filesLoaded());
		assertEquals(0, lazy.bytesLoaded());
		assertEquals(0, lazy.loadNanos());
		assertEquals(0, lazy.prunedBytes());
		lazy.count(0, 1, 0, 1);
		assertTrue(lazy.loaded());
		assertEquals(2, lazy.filesLoaded());
		assertTrue(lazy.loadNanos() > 0);
		assertEquals(new File(files0()).length() + new File(files1()).length(), lazy.bytesLoaded());
	}

	private String files0() {
		return new File(tmp.getRoot(), "0.csv").getPath();
	}

	private String files1() {
		return new File(tmp.getRoot(), "1.csv").getPath();
	}

	@Test
	public void perFilePruningCountsOnlyIntersectingFiles() throws IOException {
		ScanAccountingRawCounter c = ScanAccountingRawCounter.eager(files());
		long b0 = new File(files0()).length(), b1 = new File(files1()).length();
		c.count(0, 1, 0, 1); // file 0 only
		c.count(1, 10, 1, 10); // both: touches the corner of each box (bounds are inclusive)
		c.count(2, 3, 2, 3); // neither
		assertEquals(3, c.prunedFileCount());
		assertEquals(2, c.prunedDistinctFiles());
		assertEquals(2 * b0 + b1, c.prunedBytes());
		assertEquals(2 * 3 + 2, c.prunedPoints());
	}
}
