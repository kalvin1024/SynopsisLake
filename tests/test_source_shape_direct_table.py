"""Check table units, method ordering and evidence labels."""

import csv
import tempfile
import unittest
from pathlib import Path

from ml.source_shape_direct_table import FIELDS, render_table


class SourceShapeDirectTableTest(unittest.TestCase):
    def test_render_table_preserves_missing_measurements_and_metric_units(self):
        with tempfile.TemporaryDirectory() as directory:
            aggregate = Path(directory) / "aggregate.csv"
            with aggregate.open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(("dataset", "method", *FIELDS))
                writer.writerow(
                    ("authors_range", "source_shape_direct_gate", 403472, 150.5, 2.5,
                     75.25, 1.66, 0.085, "", "")
                )
                writer.writerow(("authors_range", "exact", 0, 0, 0, 0, "", "", 12.6, 0))
            table = render_table(aggregate, "Fixture A_1 & B (100%)")

        self.assertIn(r"Fixture A\_1 \& B (100\%)", table)
        self.assertLess(table.index("Always Exact"), table.index("Source Shape Direct + Gate"))
        self.assertIn("403,472 & 150.50 & 2.50 & 75.25 & 1.66 & 8.50 & N/A & N/A", table)
        self.assertIn("Always Exact & 0 & 0 & 0 & 0.00 & N/A & N/A & 12.60 & 0.00", table)
        self.assertIn("before exact fallback", table)

    def test_duplicate_method_is_not_silently_averaged(self):
        with tempfile.TemporaryDirectory() as directory:
            aggregate = Path(directory) / "per_seed.csv"
            with aggregate.open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(("dataset", "method", *FIELDS))
                row = ("authors_range", "source_shape", 1, 1, 1, 1, 1, 1, 1, 1)
                writer.writerows([row, row])
            with self.assertRaisesRegex(ValueError, "one aggregate row"):
                render_table(aggregate, "Fixture")
