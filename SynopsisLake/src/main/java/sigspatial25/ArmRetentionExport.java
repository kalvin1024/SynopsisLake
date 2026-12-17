package sigspatial25;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.LinkedHashSet;
import java.util.Set;

import histogram.SimpleSpatialHistogramOpt;
import predictor.CountHistogramPayload;

/**
 * Rebuild ARM at specific resolutions from the four frozen source histograms.
 * Uses the logger's single-load convention (-reproduceAuthors false). No raw
 * points, query coordinates, or error labels enter the construction.
 */
public final class ArmRetentionExport {
    private ArmRetentionExport() {}

    public static void main(String[] args) throws IOException {
        if (args.length != 3)
            throw new IllegalArgumentException("Usage: ArmRetentionExport sourceDir outputDir n1,n2,...");
        Path input = Paths.get(args[0]), output = Paths.get(args[1]);
        SimpleSpatialHistogramOpt[] sources = new SimpleSpatialHistogramOpt[4];
        for (int i = 0; i < sources.length; i++) {
            Path file = input.resolve("src_" + i + ".hist");
            CountHistogramPayload source = CountHistogramPayload.load(file.toString());
            if (source.mergeRate() != 1.0)
                throw new IllegalArgumentException(file + ": expected a native source histogram");
            sources[i] = source.histogram();
        }

        double[] x = ErrorPredictionLogExp.distinctBoundaries(sources, true);
        double[] y = ErrorPredictionLogExp.distinctBoundaries(sources, false);
        int nx = x.length - 1, ny = y.length - 1;
        Set<Integer> targets = new LinkedHashSet<>();
        for (String value : args[2].split(",", -1)) {
            int n = Integer.parseInt(value);
            if (n < 1 || n > nx || (n != nx && n > ny) || !targets.add(n))
                throw new IllegalArgumentException("Invalid or duplicate ARM target " + n);
            if (Files.exists(output.resolve("arm_" + n + ".txt")))
                throw new IOException("ARM output already exists for target " + n);
        }

        // Source boundaries already include the logger's epsilon padding.
        CountHistExp exp = new CountHistExp();
        exp.setAlignParameters(2, 0.5);
        exp.MinMinLon = x[0];
        exp.MaxMaxLon = x[nx];
        exp.MinMinLat = y[0];
        exp.MaxMaxLat = y[ny];
        Files.createDirectories(output);
        for (int n : targets) {
            exp.lonTargetResolution = n;
            // The canonical grid can be rectangular. The logger uses square targets below it.
            exp.latTargetResolution = n == nx ? ny : n;
            double rate = n == nx ? 1.0 : n * n / (double) nx / (double) ny;
            SimpleSpatialHistogramOpt arm = ErrorPredictionLogExp.buildArm(exp, sources);
            if (arm.numLonBucket != n || arm.numLatBucket != exp.latTargetResolution)
                throw new IOException("Unexpected ARM dimensions at target " + n);
            ErrorPredictionLogExp.writeHist(output.resolve("arm_" + n + ".txt").toString(), arm, rate);
        }
    }
}
