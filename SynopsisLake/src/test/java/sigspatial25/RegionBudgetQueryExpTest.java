package sigspatial25;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.zip.GZIPOutputStream;

import org.junit.Test;

import predictor.SourceShapePredictor;

public class RegionBudgetQueryExpTest {
    private static Path fine(Path folder) throws Exception {
        ByteBuffer b = ByteBuffer.allocate(80).order(ByteOrder.LITTLE_ENDIAN);
        b.put("SLCNT001".getBytes(StandardCharsets.US_ASCII)).putInt(2).putInt(1);
        b.putDouble(0).putDouble(2).putDouble(0).putDouble(2).position(64);
        for (int v : new int[] {1, 2, 3, 4}) b.putInt(v);
        Path p = folder.resolve("fine.counts"); Files.write(p, b.array()); return p;
    }
    private static Path original(Path folder) throws Exception {
        ByteBuffer b = ByteBuffer.allocate(64).order(ByteOrder.LITTLE_ENDIAN);
        b.put("SLHIST01".getBytes(StandardCharsets.US_ASCII)).putInt(1).putInt(1).putDouble(.5);
        for (double v : new double[] {0, 2, 0, 2, 10}) b.putDouble(v);
        Path p = folder.resolve("H.hist"); Files.write(p, b.array()); return p;
    }
    private static void raw(Path folder, String points) throws Exception {
        Files.write(folder.resolve("0.csv"), points.getBytes(StandardCharsets.UTF_8));
    }
    private static Path query(Path folder, String name, String rows) throws Exception {
        Path p = folder.resolve(name); Files.write(p, rows.getBytes(StandardCharsets.UTF_8)); return p;
    }
    private static String[] run(Path folder, String tag, String method, String... args) throws Exception {
        Path out = folder.resolve(tag + ".csv");
        List<String> command = new ArrayList<String>(Arrays.asList("-method", method, "-outFile", out.toString(),
                "-setupOut", folder.resolve(tag + "-setup.csv").toString()));
        command.addAll(Arrays.asList(args));
        RegionBudgetQueryExp.main(command.toArray(new String[0]));
        return Files.readAllLines(out).get(1).split(",", -1);
    }
    private static double value(String[] row, int index) { return Double.parseDouble(row[index]); }

    @Test
    public void directHistogramReturnsFineAnswerReferenceControlReturnsOriginalH() throws Exception {
        Path root = Files.createTempDirectory("region-budget-");
        Path fine = fine(root), h = original(root), q = query(root, "queries.csv", "0,1,0,1,999\n");
        String[] direct = run(root, "direct", "fine_direct", "-finePath", fine.toString(), "-queryFile", q.toString(),
                "-cutoff", "Infinity", "-scoreOnly", "true");
        String[] reference = run(root, "reference", "fine_reference", "-finePath", fine.toString(),
                "-answerHist", h.toString(), "-queryFile", q.toString(), "-cutoff", "Infinity", "-scoreOnly", "true");
        assertEquals(1, value(direct, 2), 0);
        assertEquals(1, value(direct, 3), 0);
        assertEquals(2.5, value(reference, 2), 0);
        assertEquals(2.5, value(reference, 3), 0);
        assertEquals(.9, value(direct, 6), 1e-12);
        assertEquals(1.5, value(reference, 6), 1e-12);
        assertEquals("true", direct[4]); assertEquals("true", reference[4]);
        assertEquals(0, value(direct, 10), 0);
    }

    @Test
    public void infiniteFineUncertaintyTriggersRealFallbackEvenWithInfiniteCutoff() throws Exception {
        Path root = Files.createTempDirectory("region-budget-fallback-");
        Path f = fine(root), q = query(root, "queries.csv", ".25,.75,.25,.75,999\n");
        raw(root, ".3\t.3\n1.5\t1.5\n");
        String[] row = run(root, "fallback", "fine_direct", "-finePath", f.toString(), "-queryFile", q.toString(),
                "-cutoff", "inf", "-dataDir", root.toString(), "-numFile", "1");
        assertEquals(.25, value(row, 2), 1e-12);
        assertEquals(1, value(row, 3), 0); // Not the deliberately false stored label 999.
        assertEquals("false", row[4]); assertTrue(value(row, 10) > 0);
        raw(root, ".3\t.3\n.4\t.4\n1.5\t1.5\n");
        String[] changed = run(root, "fallback_changed", "fine_direct", "-finePath", f.toString(), "-queryFile", q.toString(),
                "-cutoff", "inf", "-dataDir", root.toString(), "-numFile", "1");
        assertEquals(2, value(changed, 3), 0);
    }

    private static java.util.Map<String, String> metrics(Path file) throws Exception {
        java.util.Map<String, String> m = new java.util.HashMap<String, String>();
        for (String line : Files.readAllLines(file).subList(1, Files.readAllLines(file).size())) {
            String[] kv = line.split(",", 2); m.put(kv[0], kv[1]);
        }
        return m;
    }

    @Test
    public void lazyRawLoadReadsNothingWhenEveryAnswerIsAcceptedAndMatchesEagerOtherwise() throws Exception {
        Path root = Files.createTempDirectory("region-budget-lazy-");
        Path f = fine(root);
        raw(root, ".3\t.3\n.4\t.4\n1.5\t1.5\n");
        Path accepted = query(root, "accepted.csv", "0,1,0,1\n");
        String[] none = run(root, "lazy_none", "fine_direct", "-finePath", f.toString(), "-queryFile", accepted.toString(),
                "-cutoff", "Infinity", "-dataDir", root.toString(), "-numFile", "1", "-rawLoad", "lazy",
                "-resourceFile", root.resolve("lazy_none-res.csv").toString());
        assertEquals("true", none[4]); assertEquals(0, value(none, 10), 0);
        java.util.Map<String, String> m = metrics(root.resolve("lazy_none-res.csv"));
        assertEquals("lazy", m.get("raw_load_mode"));
        assertEquals("0", m.get("raw_files_loaded")); assertEquals("0", m.get("raw_bytes_loaded"));
        assertEquals("0", m.get("raw_scans")); assertEquals("0", m.get("raw_load_ns"));
        String stages = new String(Files.readAllBytes(root.resolve("lazy_none-setup.csv")), StandardCharsets.UTF_8);
        assertTrue(stages.contains("raw_points_load,0\n"));

        Path mixed = query(root, "mixed.csv", "0,1,0,1\n.25,.75,.25,.75\n");
        run(root, "lazy_mixed", "fine_direct", "-finePath", f.toString(), "-queryFile", mixed.toString(),
                "-cutoff", "Infinity", "-dataDir", root.toString(), "-numFile", "1", "-rawLoad", "lazy",
                "-resourceFile", root.resolve("lazy_mixed-res.csv").toString());
        run(root, "eager_mixed", "fine_direct", "-finePath", f.toString(), "-queryFile", mixed.toString(),
                "-cutoff", "Infinity", "-dataDir", root.toString(), "-numFile", "1",
                "-resourceFile", root.resolve("eager_mixed-res.csv").toString());
        List<String> lazyRows = Files.readAllLines(root.resolve("lazy_mixed.csv"));
        List<String> eagerRows = Files.readAllLines(root.resolve("eager_mixed.csv"));
        for (int i = 1; i < 3; i++) {
            String[] a = lazyRows.get(i).split(",", -1), b = eagerRows.get(i).split(",", -1);
            assertEquals(b[3], a[3]); assertEquals(b[4], a[4]); // same answers and decisions
        }
        assertEquals(2, Double.parseDouble(lazyRows.get(2).split(",", -1)[3]), 0);
        java.util.Map<String, String> lazy = metrics(root.resolve("lazy_mixed-res.csv"));
        java.util.Map<String, String> eager = metrics(root.resolve("eager_mixed-res.csv"));
        long size = Files.size(root.resolve("0.csv"));
        for (java.util.Map<String, String> r : Arrays.asList(lazy, eager)) {
            assertEquals("1", r.get("raw_files_loaded")); assertEquals(String.valueOf(size), r.get("raw_bytes_loaded"));
            assertEquals("3", r.get("raw_points_loaded")); assertEquals("1", r.get("raw_scans"));
            assertEquals("3", r.get("raw_points_scanned")); assertTrue(Long.parseLong(r.get("raw_load_ns")) > 0);
        }
        assertEquals("eager", eager.get("raw_load_mode"));
    }

    @Test
    public void binaryGateIsReadAndGzipSourcesUseTheSameExactPointScanner() throws Exception {
        Path root = Files.createTempDirectory("region-budget-gzip-");
        Path f = fine(root), q = query(root, "queries.csv", "0,1,0,1\n");
        ByteBuffer gate = ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN);
        gate.putDouble(Double.NEGATIVE_INFINITY).putDouble(.25).putDouble(.05);
        Path g = root.resolve("gate.bin"); Files.write(g, gate.array());
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        try (GZIPOutputStream out = new GZIPOutputStream(bytes)) {
            out.write(".3 .3 ignored\n1 1 boundary\n1.5 1.5 outside\n".getBytes(StandardCharsets.UTF_8));
        }
        Files.write(root.resolve("0.csv.gz"), bytes.toByteArray());
        String[] row = run(root, "gate", "fine_direct", "-finePath", f.toString(), "-queryFile", q.toString(),
                "-gatePath", g.toString(), "-dataDir", root.toString(), "-numFile", "1");
        assertEquals("false", row[4]); assertEquals(2, value(row, 3), 0);
        String stages = new String(Files.readAllBytes(root.resolve("gate-setup.csv")), StandardCharsets.UTF_8);
        assertTrue(stages.contains("gate_artifact_load,")); assertTrue(stages.contains("raw_points_load,"));
        String[] exact = run(root, "exact", "exact", "-queryFile", q.toString(), "-dataDir", root.toString(), "-numFile", "1");
        assertEquals(2, value(exact, 3), 0);
        assertEquals("false", exact[4]); assertTrue(value(exact, 10) > 0);
    }

    @Test
    public void sourceShapeCanScoreWithoutATextStoreOrRawData() throws Exception {
        Path root = Files.createTempDirectory("region-budget-ss-");
        Path h = original(root), q = query(root, "queries.csv", "0,1,0,1\n");
        Path shape = Paths.get(RegionBudgetQueryExpTest.class.getResource("/source_shape").toURI());
        String[] row = run(root, "ss", "source_shape", "-answerHist", h.toString(), "-queryFile", q.toString(),
                "-shapeDir", shape.toString(), "-shapePacket", shape.resolve("children.bin").toString(),
                "-cutoff", "Infinity", "-scoreOnly", "true");
        assertEquals(2.5, value(row, 2), 0);
        assertEquals(2.5, value(row, 3), 0);
        assertTrue(Double.isFinite(value(row, 6)));
    }

    @Test
    public void sourceShapeDirectReturnsExistingReferenceWithoutHOrExactScan() throws Exception {
        Path root = Files.createTempDirectory("region-budget-ss-direct-");
        Path q = query(root, "queries.csv", "0,.5,0,1,999\n");
        Path shape = Paths.get(RegionBudgetQueryExpTest.class.getResource("/source_shape").toURI());
        Path packet = shape.resolve("children.bin");
        double reference = SourceShapePredictor.load(shape.toString(), packet.toString()).referenceCount(0, .5, 0, 1);
        assertEquals(5, reference, 1e-9); // Independent Python fixture in source_shape/golden.csv.

        String[] scoreOnly = run(root, "score_only", "source_shape_direct", "-queryFile", q.toString(),
                "-shapeDir", shape.toString(), "-shapePacket", packet.toString(), "-scoreOnly", "true");
        assertEquals(reference, value(scoreOnly, 2), 0);
        raw(root, ".3 .3\n1.5 1.5\n");
        String[] direct = run(root, "direct", "source_shape_direct", "-queryFile", q.toString(),
                "-shapeDir", shape.toString(), "-shapePacket", packet.toString(),
                "-dataDir", root.toString(), "-numFile", "1", "-cutoff", "-inf");
        assertEquals(reference, value(direct, 2), 0);
        assertEquals(reference, value(direct, 3), 0);
        assertEquals("true", direct[4]);
        assertTrue(Double.isNaN(value(direct, 6)));
        assertEquals(0, value(direct, 8), 0);
        assertEquals(0, value(direct, 10), 0);
        String stages = new String(Files.readAllBytes(root.resolve("direct-setup.csv")), StandardCharsets.UTF_8);
        assertTrue(stages.contains("raw_points_load,"));
        assertTrue(stages.contains("source_shape_load,"));
        assertFalse(stages.contains("answer_histogram_load,"));
        assertFalse(stages.contains("gate_artifact_load,"));
    }

    @Test
    public void sourceShapeDisagreementScoresBothAnswersButEachGateReturnsItsOwnCandidate() throws Exception {
        Path root = Files.createTempDirectory("region-budget-ss-direct-gate-");
        Path h = original(root), q = query(root, "queries.csv", "0,.5,0,1,999\n");
        Path shape = Paths.get(RegionBudgetQueryExpTest.class.getResource("/source_shape").toURI());
        Path packet = shape.resolve("children.bin");
        raw(root, ".3 .3\n.4 .4\n1.5 1.5\n");
        Path gate = root.resolve("direct-gate.bin");
        ByteBuffer values = ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN);
        Files.write(gate, values.putDouble(.75).putDouble(.25).putDouble(.05).array());
        String[] direct = run(root, "direct", "source_shape_direct_gate", "-answerHist", h.toString(),
                "-queryFile", q.toString(), "-shapeDir", shape.toString(), "-shapePacket", packet.toString(),
                "-gatePath", gate.toString(), "-dataDir", root.toString(), "-numFile", "1");
        assertEquals(5, value(direct, 2), 0);
        assertEquals(5, value(direct, 3), 0);
        assertEquals(.75, value(direct, 6), 0);
        assertEquals("true", direct[4]);
        assertEquals(0, value(direct, 10), 0);

        Path changedLabel = query(root, "changed-label.csv", "0,.5,0,1,1\n");
        String[] original = run(root, "original", "source_shape", "-answerHist", h.toString(),
                "-queryFile", q.toString(), "-shapeDir", shape.toString(), "-shapePacket", packet.toString(),
                "-cutoff", ".75", "-scoreOnly", "true");
        assertEquals(1.25, value(original, 3), 0);
        assertEquals(value(direct, 6), value(original, 6), 0);
        assertEquals("true", original[4]);

        String[] rejected = run(root, "rejected", "source_shape_direct_gate", "-answerHist", h.toString(),
                "-queryFile", changedLabel.toString(), "-shapeDir", shape.toString(), "-shapePacket", packet.toString(),
                "-cutoff", ".74", "-dataDir", root.toString(), "-numFile", "1");
        assertEquals(value(direct, 2), value(rejected, 2), 0);
        assertEquals(value(direct, 6), value(rejected, 6), 0);
        assertEquals(2, value(rejected, 3), 0); // Actual raw scan, not the supplied output label.
        assertEquals("false", rejected[4]);
        assertTrue(value(rejected, 10) > 0);
    }

    @Test
    public void armAndFineUngatedReturnCandidatesEvenForHighlyUncertainQueries() throws Exception {
        Path root = Files.createTempDirectory("region-budget-ungated-");
        Path f = fine(root), h = original(root), q = query(root, "queries.csv", ".25,.75,.25,.75\n");
        String[] arm = run(root, "arm-direct", "arm_direct", "-answerHist", h.toString(),
                "-queryFile", q.toString(), "-scoreOnly", "true", "-cutoff", "-inf");
        String[] fine = run(root, "fine-direct", "fine_direct_no_gate", "-finePath", f.toString(),
                "-queryFile", q.toString(), "-scoreOnly", "true", "-cutoff", "-inf");
        assertEquals(.625, value(arm, 3), 0);
        assertEquals(.25, value(fine, 3), 0);
        for (String[] row : Arrays.asList(arm, fine)) {
            assertEquals(value(row, 2), value(row, 3), 0);
            assertEquals("true", row[4]);
            assertTrue(Double.isNaN(value(row, 6)));
            assertEquals(0, value(row, 8), 0);
            assertEquals(0, value(row, 10), 0);
        }
    }

    @Test
    public void featureDumpDoesNotConsultTruthAndIncludesTheRegisteredFullV1Inputs() throws Exception {
        Path root = Files.createTempDirectory("region-budget-features-");
        Path h = original(root);
        Files.write(root.resolve("src_0.txt"), "1\n0,2\n0,2\n10\n".getBytes(StandardCharsets.UTF_8));
        Path first = query(root, "one.csv", ".2,.7,.3,.8,1\n");
        Path second = query(root, "two.csv", ".2,.7,.3,.8,999\n");
        Path fa = root.resolve("first-features.csv"), fb = root.resolve("second-features.csv");
        run(root, "features1", "v1_features", "-answerHist", h.toString(), "-sourceDir", root.toString(),
                "-queryFile", first.toString(), "-featureOut", fa.toString());
        run(root, "features2", "v1_features", "-answerHist", h.toString(), "-sourceDir", root.toString(),
                "-queryFile", second.toString(), "-featureOut", fb.toString());
        assertEquals(Files.readAllLines(fa), Files.readAllLines(fb));
        String header = Files.readAllLines(fa).get(0);
        assertTrue(header.contains(",src_est,")); assertTrue(header.contains(",src_log_est,"));
        assertTrue(header.contains(",skew_pred,")); assertTrue(header.contains(",abs_merge_shift"));
    }

    @Test
    public void savedV1UsesOnlySelectedHAndSourcesWithRealFallback() throws Exception {
        Path root = Files.createTempDirectory("region-budget-v1-");
        Path h = original(root), q = query(root, "queries.csv", "0,1,0,1,999\n");
        Files.write(root.resolve("src_0.txt"), "1\n0,2\n0,2\n10\n".getBytes(StandardCharsets.UTF_8));
        Files.write(root.resolve("arm_99.txt"), "unrelated corrupt ARM file must not be read".getBytes(StandardCharsets.UTF_8));
        String stump = "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\nmax_feature_idx=0\n"
                + "objective=regression\nfeature_names=src_log_est\n\nTree=0\nnum_leaves=2\nnum_cat=0\n"
                + "split_feature=0\nthreshold=1\ndecision_type=2\nleft_child=-1\nright_child=-2\n"
                + "leaf_value=0.1 0.25\nis_linear=0\n\nend of trees\n";
        Path model = root.resolve("model.txt"); Files.write(model, stump.getBytes(StandardCharsets.UTF_8));
        Files.write(root.resolve("model.properties"), "label.transform=identity\n".getBytes(StandardCharsets.UTF_8));
        raw(root, ".3\t.3\n1\t1\n1.5\t1.5\n");
        String[] accepted = run(root, "ml_accept", "v1", "-answerHist", h.toString(), "-sourceDir", root.toString(),
                "-modelPath", model.toString(), "-queryFile", q.toString(), "-cutoff", ".3", "-scoreOnly", "true");
        assertEquals(.25, value(accepted, 6), 0); assertEquals(2.5, value(accepted, 3), 0);
        assertEquals(.5, value(accepted, 1), 0); assertEquals("true", accepted[4]);
        String[] rejected = run(root, "ml_reject", "v1", "-answerHist", h.toString(), "-sourceDir", root.toString(),
                "-modelPath", model.toString(), "-queryFile", q.toString(), "-cutoff", ".2",
                "-dataDir", root.toString(), "-numFile", "1");
        assertEquals(2, value(rejected, 3), 0); assertEquals("false", rejected[4]);
        assertTrue(value(rejected, 10) > 0);
    }
}
