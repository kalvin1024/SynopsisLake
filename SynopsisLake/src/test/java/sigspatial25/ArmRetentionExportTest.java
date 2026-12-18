package sigspatial25;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.fail;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

public class ArmRetentionExportTest {
    @Rule public TemporaryFolder temp = new TemporaryFolder();

    @Test
    public void serializedSourcesReproduceLoggerForRectangularCanonicalAndSquareTargets() throws Exception {
        Path root = temp.getRoot().toPath();
        Path logged = root.resolve("logged"), rebuilt = root.resolve("rebuilt");
        Path query = root.resolve("query.csv");
        Files.write(query, "0,4,0,7,12\n".getBytes(StandardCharsets.UTF_8));
        for (int i = 0; i < 4; i++) {
            // Identical longitude boundaries and offset latitude boundaries.
            String raw = "0\t" + i + "\n2\t" + (i + 2) + "\n4\t" + (i + 4) + "\n";
            Files.write(root.resolve(i + ".csv"), raw.getBytes(StandardCharsets.UTF_8));
        }
        new ErrorPredictionLogExp(root.toString(), 4, new int[]{4, 4, 4, 4},
                query.toString(), logged.toString(), 3, 1, true, false, null);
        for (int i = 0; i < 4; i++) {
            List<String> lines = Files.readAllLines(logged.resolve("src_" + i + ".txt"));
            ByteBuffer bytes = ByteBuffer.allocate(24 + 8 * (5 + 5 + 16)).order(ByteOrder.LITTLE_ENDIAN);
            bytes.put("SLHIST01".getBytes(StandardCharsets.US_ASCII)).putInt(4).putInt(4);
            for (String line : lines)
                for (String value : line.split(",")) bytes.putDouble(Double.parseDouble(value));
            Files.write(root.resolve("src_" + i + ".hist"), bytes.array());
        }
        ArmRetentionExport.main(new String[]{root.toString(), rebuilt.toString(), "3,4"});
        for (String name : new String[]{"arm_3.txt", "arm_4.txt"})
            assertArrayEquals(Files.readAllBytes(logged.resolve(name)), Files.readAllBytes(rebuilt.resolve(name)));

        Path bad = root.resolve("bad");
        try {
            ArmRetentionExport.main(new String[]{root.toString(), bad.toString(), "3,5"});
            fail("Target exceeds the canonical resolution");
        } catch (IllegalArgumentException expected) {
            assertFalse(Files.exists(bad.resolve("arm_3.txt")));
        }
    }
}
