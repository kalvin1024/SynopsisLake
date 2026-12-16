"""Holdout and method-scope checks for the SS-sized follow-up."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ml import region_budget_comparison as comparison
from ml.region_budget_matched_inputs import _fresh_test_ids, verify_matched_archive


class FreshEasternHoldoutTests(unittest.TestCase):
    def setUp(self):
        # Use enough eligible IDs to exercise actual sampling, not just take
        # every remaining row after exclusion.
        self.members = pd.DataFrame({
            "qId": np.arange(6_012),
            "region": ["west"] * 10 + ["east"] * 6_000 + ["crossing"] * 2,
        })
        self.previous_ids = np.arange(1_210, 3_210)

    def test_fresh_sample_is_deterministic_east_and_disjoint_from_prior_run(self):
        chosen = _fresh_test_ids(self.members, self.previous_ids, 2_000)
        shuffled = self.members.sample(frac=1., random_state=31)
        rerun = _fresh_test_ids(shuffled, self.previous_ids[::-1], 2_000)

        self.assertEqual(len(set(chosen)), 2_000)
        self.assertTrue(set(chosen) <= set(range(10, 6_010)))
        self.assertTrue(set(chosen).isdisjoint(self.previous_ids))
        np.testing.assert_array_equal(chosen, rerun)

    def test_incomplete_clean_holdout_fails_instead_of_shrinking_dataset(self):
        smaller = self.members[self.members.qId < 4_009]
        with self.assertRaises(ValueError):
            _fresh_test_ids(smaller, self.previous_ids, 2_000)

    def test_wrong_split_or_duplicate_old_ids_cannot_create_a_fresh_run(self):
        for invalid in (np.r_[self.previous_ids[1:], 1],
                        np.r_[self.previous_ids[1:], self.previous_ids[-1]]):
            with self.subTest(last_id=invalid[-1]), self.assertRaises(ValueError):
                _fresh_test_ids(self.members, invalid, 2_000)


class SelectedMethodsPreparationTests(unittest.TestCase):
    def test_western_calibration_preparation_needs_no_v1_features_or_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            histograms = root / "exports"
            histograms.mkdir()
            merged = histograms / "arm_0.txt"
            merged.write_text("0.2\n-3,3\n0,1\n42\n", encoding="utf-8")
            source = histograms / "src_0.txt"
            source.write_text("1.0\n-3,3\n0,1\n42\n", encoding="utf-8")
            queries = root / "queries-Ans.txt"
            # Malformed labels on east establish that even label parsing is
            # isolated from this phase.
            queries.write_text(
                "-2,-1,0,1,42\n" * 20 + "1,2,0,1,DO_NOT_READ_EAST_LABEL\n" * 6,
                encoding="utf-8",
            )
            c = comparison._config({
                "datasets": [{"dataset": "fixture"}],
                "seeds": [0, 1, 2],
                "n_test_queries": 2,
                "prior_results_zip": str(root / "prior.zip"),
                "dataset_budget_bytes": {"fixture": 1_000},
                "methods": ["source_shape", "fine_reference", "fine_direct"],
            })
            frozen_histogram = root / "previous_H.hist"
            comparison.prior.save_histogram(frozen_histogram,
                                            comparison.features.load_hist(merged))
            previous_ids = np.array([20, 22])
            members, _ = comparison.region_memberships(comparison._read_geometry(queries), 0.)
            fresh_ids = _fresh_test_ids(members, previous_ids, c["n_test_queries"])
            item = {
                "dataset": "fixture", "run_dir": str(histograms), "data_dir": str(root),
                "queries_file": str(queries), "sources": [source], "raw_paths": [],
                "H_path": merged, "actual_rate": 0.2, "region_cut": 0.0,
                "matched_prior": {
                    "region_cut": 0.0,
                    "previous_ids": previous_ids, "test_ids": fresh_ids,
                    "h_sha256": comparison._sha(frozen_histogram),
                },
            }

            def exact_audit(config, classpath, folder, method, query_file, **kwargs):
                self.assertEqual(method, "exact")
                n_queries = len(Path(query_file).read_text(encoding="utf-8").splitlines())
                return pd.DataFrame({"answer": [42.] * n_queries}), {}

            with (patch.object(comparison, "_java", side_effect=exact_audit) as java,
                  patch.object(comparison, "_fit_and_publish_team_model",
                               side_effect=AssertionError("unexpected model fit"))):
                info = comparison._prepare_dataset(c, item, root, "")

            self.assertEqual(java.call_count, 1)
            self.assertEqual(info["models"], {})
            np.testing.assert_array_equal(info["test_ids"], fresh_ids)
            self.assertEqual(set(info["calibration_ids"]), {0, 1, 2})
            for ids in info["calibration_ids"].values():
                self.assertGreater(len(ids), 0)
                self.assertTrue(set(ids) <= set(range(20)))
            splits = pd.read_csv(info["folder"] / "region_splits.csv")
            for seed in c["seeds"]:
                roles = splits[splits.seed.eq(seed)].set_index("qId").split
                self.assertEqual(set(roles[roles.eq("test")].index), set(fresh_ids))
                self.assertEqual(set(roles[roles.eq("previous_test")].index), set(previous_ids))
                self.assertFalse(roles.eq("train").any())
            self.assertLess(info["budget_floor"], 1_000)


class SourceShapeDirectOrchestrationTests(unittest.TestCase):
    def test_opt_in_canonicalizes_methods_without_changing_legacy_selection(self):
        config = {"datasets": [{"dataset": "fixture"}], "prior_results_zip": "prior.zip",
                  "dataset_budget_bytes": {"fixture": 1000}}
        original = comparison._config(config)
        expanded = comparison._config(dict(config, methods=list(reversed(comparison.DIRECT_MATCHED_METHODS))))
        self.assertEqual(tuple(original["methods"]), comparison.MATCHED_METHODS)
        self.assertEqual(tuple(expanded["methods"]), comparison.DIRECT_MATCHED_METHODS)
        with self.assertRaises(ValueError):
            comparison._config(dict(config, methods=["source_shape_direct"]))
        with self.assertRaises(ValueError):
            comparison._config(dict(config, matched_results_zip="matched.zip"))

    def test_direct_methods_charge_only_the_files_they_read_and_reuse_the_fine_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = Path(tmp)
            native = payload / "source_shape" / "native"
            native.mkdir(parents=True)
            (payload / "H.hist").write_bytes(b"H" * 29)
            (native / "src_0.hist").write_bytes(b"S" * 17)
            (native / "src_0-moments.bin").write_bytes(b"M" * 19)
            (native.parent / "shape.bin").write_bytes(b"C" * 31)
            (payload / "fine_direct.counts").write_bytes(b"F" * 97)
            gate = payload / "gate.bin"
            gate.write_bytes(b"G" * comparison.GATE_BYTES)
            info = dict(payload=payload, dataset="fixture", actual_rate=.211)
            budget = 200

            direct, files = comparison._payload_cost(info, "source_shape_direct", None, None, budget)
            gated, _ = comparison._payload_cost(info, "source_shape_direct_gate", 0, gate, budget)
            fine, _ = comparison._payload_cost(info, "fine_direct_no_gate", None, None, budget)
            self.assertEqual(direct["used_bytes"], 17 + 19 + 31)
            self.assertEqual(gated["used_bytes"] - direct["used_bytes"], 29 + comparison.GATE_BYTES)
            self.assertEqual(fine["used_bytes"], 97)
            self.assertEqual({r["component"] for r in files}, {"source_summary_bytes", "ss_packet_bytes"})
            self.assertNotIn("answerHist", comparison._paths(info, "source_shape_direct", None))
            self.assertEqual(comparison._paths(info, "source_shape_direct", None)["mergeRate"], .211)
            self.assertEqual(comparison._paths(info, "fine_direct_no_gate", None),
                             comparison._paths(info, "fine_direct", 0))

    def test_common_cap_archive_is_not_accepted_as_notebook_24_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            contaminated = Path(tmp) / "common-cap.zip"
            with ZipFile(contaminated, "w") as archive:
                archive.writestr("manifest.json", '{"status":"complete","no_target_label_tuning":true,"config":{}}')
            with self.assertRaisesRegex(ValueError, "completed notebook-24"):
                verify_matched_archive(dict(matched_results_zip=str(contaminated)), [], {})


if __name__ == "__main__":
    unittest.main()
