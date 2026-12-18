"""Regression checks for the fixed Notebook 26 storage and comparison protocol."""

from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ml import less_merged_budget as experiment
from ml import less_merged_report as report
from ml.less_merged_archive import read_archive


class RetentionPlanTest(unittest.TestCase):
    def test_rectangular_ceiling_and_unused_budget(self):
        targets, choices = experiment.plan("authors_range", 67488,
                                           {"source_shape": 403472, "source_shape_direct": 348304})
        self.assertEqual(len(targets), 18)
        self.assertEqual(list(targets), list(range(42, 179, 8)))
        self.assertEqual(targets[178], 179)
        self.assertEqual({(r["nx"], r["ny"]) for r in choices}, {(178, 179)})
        self.assertEqual([r["used_bytes"] for r in choices], [257792, 325280] * 2)
        self.assertEqual([r["slack_bytes"] for r in choices], [145680, 78192, 90512, 23024])

    def test_europe_adds_non_stride_maxima(self):
        targets, choices = experiment.plan("europe_range", 589216,
                                           {"source_shape": 2609480, "source_shape_direct": 2171376})
        self.assertEqual(set(targets), set(range(49, 530, 8)) | {501, 519, 443})
        self.assertEqual([r["nx"] for r in choices], [529, 501, 519, 443])
        for row in choices:
            n = row["nx"]
            extra = 589216 if row["accounting"] == "S+H" else 0
            self.assertEqual(row["used_bytes"], experiment.hist_bytes(n, n) + extra)
            self.assertGreaterEqual(row["slack_bytes"], 0)
            if n < 529:
                self.assertGreater(experiment.hist_bytes(n + 1, n + 1) + extra, row["cap_bytes"])

    def test_boundary_one_byte_less_and_no_larger_grid(self):
        size = experiment.hist_bytes(407, 407)
        _, rows = experiment.plan("europe_range", 589216,
                                  {"source_shape": size, "source_shape_direct": size - 1})
        self.assertEqual(rows[0]["nx"], 407)
        self.assertEqual(rows[0]["slack_bytes"], 0)
        self.assertEqual(rows[2]["nx"], 406)
        with self.assertRaisesRegex(ValueError, "No less-merged grid"):
            experiment.plan("europe_range", 589216,
                            {"source_shape": 438081, "source_shape_direct": 438081})

    def test_codec_charge_includes_both_boundary_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            for x, y in ((1, 1), (82, 82), (178, 179), (529, 529)):
                hist = (1., np.arange(x+1), np.arange(y+1), np.ones((x, y)))
                path = Path(tmp) / "grid.hist"
                actual = experiment.codec.save_histogram(path, hist)
                self.assertEqual(actual, experiment.hist_bytes(x, y))

    def test_foreign_zip_rejected_even_in_wrapper(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.zip"
            with ZipFile(path, "w") as z:
                z.writestr("region_budget_results.zip", b"wrong inner measurements")
            with self.assertRaisesRegex(ValueError, "original Notebook 25"):
                read_archive(path, "authors_range")


class ComparisonTest(unittest.TestCase):
    @staticmethod
    def _frame(candidate, answer, accepted):
        return pd.DataFrame(dict(candidate=candidate, answer=answer, fromSynopsis=accepted))

    def test_strict_boundary_zero_and_fallback(self):
        frame = self._frame([0, 1, 5, 13], [0, 1, 5, 4], [True, True, True, False])
        row = report.metrics(frame, np.array([0, 0, 4, 4]))
        self.assertEqual(row["coverage"], .75)
        self.assertEqual(row["risk"], 1/3)
        self.assertEqual(row["violations"], 1)
        self.assertEqual(row["final_violation_fraction"], .25)
        self.assertEqual(row["median_error"], 1.25)
        self.assertTrue(np.isposinf(row["p95_error"]))

    def test_exact_has_undefined_approximate_risk(self):
        frame = self._frame([np.nan], [2], [False])
        row = report.metrics(frame, np.array([2]))
        self.assertEqual(row["accepted"], 0)
        self.assertTrue(np.isnan(row["risk"]))
        self.assertTrue(np.isnan(row["median_error"]))

    def test_paired_disagreements_and_timing_separation(self):
        first = self._frame([2, 4, 5, 7], [2, 4, 5, 7], [True]*4)
        second = self._frame([4, 1, 5, 8], [4, 1, 5, 8], [True]*4)
        row = report.paired(first, second, np.full(4, 4.))
        self.assertEqual([row[k] for k in ("arm_only_bad", "reference_only_bad", "both_bad", "neither_bad")],
                         [1, 1, 1, 1])
        timing = pd.DataFrame(dict(method=["arm_direct"]*6, nx=[82]*3 + [178]*3,
                                  repeat=[0, 1, 2]*2, total_s=[9, 10, 8, 4, 3, 5]))
        self.assertEqual(report._batch(timing, "arm_direct", 178), 4)
        with self.assertRaisesRegex(ValueError, "Incomplete timing"):
            report._batch(timing.iloc[:-1], "arm_direct", 178)

    def test_reject_answer_or_acceptance_drift(self):
        base = self._frame([10], [10], [True])
        for other in (self._frame([10], [10], [False]), self._frame([10.01], [10.01], [True])):
            with self.assertRaisesRegex(ValueError, "parity"):
                experiment._compare(base, other, "test")
