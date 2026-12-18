"""Checks for the finer per-file histogram experiment (notebook 27): byte accounting, scales, gate score, cohort."""
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ml import finer_source_arm as fsa
from ml import region_budget_histogram as fine
from ml.sidecar_workflow import save_histogram

AUTHORS_QUERIES = (Path(__file__).resolve().parents[1]
                   / "range_query/dataDrivenQuery/srcQuery-40-56-32-48-Ans.csv")


class FinerSourceArmTests(unittest.TestCase):
    def test_byte_formula_equals_the_slhist01_file_size(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as td:
            for nx, ny in ((1, 1), (82, 82), (178, 179), (7, 3)):
                hist = (0.2, np.sort(rng.uniform(0, 10, nx + 1)), np.sort(rng.uniform(0, 10, ny + 1)),
                        rng.uniform(0, 100, (nx, ny)))
                size = save_histogram(Path(td) / "h.hist", hist)
                self.assertEqual(fsa.slhist_bytes(nx, ny), size)

    def test_scales_round_down_and_the_ss_scale_is_the_largest_that_fits(self):
        base = [40, 56, 32, 48]
        self.assertEqual(fsa.scaled(base, 2.0), [80, 112, 64, 96])
        self.assertEqual(fsa.scaled(base, 2.31), [92, 129, 73, 110])
        per_file_cap = 403_472 - fsa.slhist_bytes(82, 82) - fsa.GATE_BYTES      # Authors' Range: 348,304 bytes
        self.assertEqual(per_file_cap, 348_304)
        self.assertLessEqual(fsa.sources_bytes(fsa.scaled(base, 2.31)), per_file_cap)
        self.assertGreater(fsa.sources_bytes(fsa.scaled(base, 2.32)), per_file_cap)

    def test_interval_score_matches_the_fine_direct_score_on_integer_grids(self):
        rng = np.random.default_rng(1)
        bx, by = np.linspace(0, 10, 9), np.linspace(-5, 5, 7)
        counts = rng.integers(0, 50, (8, 6)).astype(float)
        hist = (1.0, bx, by, counts)
        compared = 0
        for _ in range(300):
            x0, x1 = np.sort(rng.uniform(-1, 11, 2))
            y0, y1 = np.sort(rng.uniform(-6, 6, 2))
            answer, lower, _, expected = fine.query_interval(hist, (x0, x1, y0, y1))
            if lower == 0 and answer == 0:
                continue    # zero answers: fine-direct scores 1 when touched cells hold mass, this gate scores 0
            got = fsa.interval_score(hist, (x0, x1, y0, y1), answer)
            if math.isinf(expected):
                self.assertTrue(math.isinf(got))
            else:
                self.assertAlmostEqual(got, expected, places=12)
            compared += 1
        self.assertGreater(compared, 200)

    def test_interval_score_accepts_fractional_cells_and_outside_queries(self):
        hist = (0.5, np.array([0., 1., 2.]), np.array([0., 1.]), np.array([[2.5], [0.75]]))
        self.assertEqual(fsa.interval_score(hist, (5, 6, 5, 6), 0.0), 0.0)
        self.assertTrue(math.isinf(fsa.interval_score(hist, (0.2, 0.4, 0.2, 0.4), 0.1)))
        # A query covering cell 0 fully and half of cell 1: L = 2.5, U = 3.25, answer clamped into [L, U].
        score = fsa.interval_score(hist, (0, 1.5, 0, 1), 2.875)
        self.assertAlmostEqual(score, max((2.875 - 2.5) / 2.5, (3.25 - 2.875) / 3.25))

    @unittest.skipUnless(AUTHORS_QUERIES.is_file(), "authors' query file not in this checkout")
    def test_rebuilt_cohort_is_eastern_disjoint_and_uses_western_calibration(self):
        from ml import region_budget_comparison as rb
        cohort, members = fsa.rebuild_cohort(str(AUTHORS_QUERIES))
        self.assertAlmostEqual(cohort["cut"], -95.790767, places=5)
        test = np.asarray(cohort["test"])
        self.assertEqual(len(test), 2000)
        self.assertEqual(len(np.unique(test)), 2000)
        region = members.set_index("qId").region
        self.assertTrue(region.loc[test].eq("east").all())
        east = members.loc[members.region.eq("east"), "qId"]
        self.assertEqual(len(np.intersect1d(test, rb._select(east, 2000, 90127))), 0)   # disjoint from notebook 23
        for seed, cal in cohort["cal"].items():
            self.assertEqual(len(cal), 4910, seed)
            self.assertTrue(region.loc[np.asarray(cal)].eq("west").all())


if __name__ == "__main__":
    unittest.main()
