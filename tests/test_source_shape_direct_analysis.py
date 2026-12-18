"""Validate the Source Shape Direct replay with deliberately different H and R labels."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ml.region_budget_comparison import choose_cutoff, relative_error
from ml.source_shape_direct_analysis import COMPONENTS, analyze_results


DATASET = "authors_range"
WEST = {0: [1, 2, 3, 4], 1: [2, 3, 4, 5]}
EAST = [30, 31, 32]


def _save(path, **values):
    path.write_text(json.dumps(values), encoding="utf-8")


def _csv(path, **values):
    pd.DataFrame(values).to_csv(path, index=False)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(root):
    folder = root / DATASET
    folder.mkdir(parents=True)
    geometry = folder / "test_queries_geometry_only.csv"
    geometry.write_text("1,2,0,1\n" * len(EAST), encoding="utf-8")
    ids = folder / "test_queries_geometry_only.csv.ids.csv"
    _csv(ids, qId=range(len(EAST)), source_qId=EAST)
    old = folder / "previous_east_query_ids.csv"
    _csv(old, source_qId=[20, 21, 22])
    _save(folder / "preparation.json", strict_whole_rectangle=True, region_cut=0., actual_merge_rate=.2)
    protocol = folder / "protocol.json"
    _save(protocol, total_budget_bytes=112, calibration_labels="west only", ss_payload_matches_prior=True,
          target_region_labels_used_for_training=False, target_region_labels_used_for_budget=False,
          target_region_labels_used_for_calibration=False,
          test_geometry_sha256=_sha(geometry), test_id_mapping_sha256=_sha(ids), previous_east_ids_sha256=_sha(old),
          shape_metadata=dict(selected_cells=2, source_cells=8))
    _save(folder / "result_manifest.json", status="complete", exact_truth_parity=True, no_test_label_tuning=True,
          protocol_sha256=_sha(protocol), actual_east_query_count=len(EAST))
    _save(root / "manifest.json", status="complete", no_target_label_tuning=True, measured_datasets=[DATASET],
          dataset_budget_bytes={DATASET: 112},
          config=dict(prior_results_zip="/archive/prior.zip", seeds=list(WEST), epsilon=.25, delta=.05,
                      n_test_queries=len(EAST), n_calibration_queries=0))

    splits, cal, overlay, queries, costs, timing = [], [], [], [], [], []
    west_truth, h, r = np.array([100., 100., 100., 0.]), np.array([100., 60., 80., 5.]), np.array([96., 100., 60., 0.])
    score_h = np.abs(h - r) / np.maximum(r, 1.)
    east_truth = np.array([100., 100., 0.])
    east_h, east_r = np.array([100., 60., 10.]), np.array([81., 100., 0.])
    east_fine = np.array([100., 80., 2.])
    east_h_score = np.abs(east_h - east_r) / np.maximum(east_r, 1.)
    for seed, west in WEST.items():
        _csv(folder / f"calibration_seed_{seed}.csv.ids.csv", qId=range(len(west)), source_qId=west)
        (folder / f"calibration_seed_{seed}.csv").write_text("-2,-1,0,1\n" * len(west), encoding="utf-8")
        splits.extend(dict(seed=seed, qId=qid, region=region, split=role)
                      for region, role, qids in [("west", "calibration", west), ("east", "test", EAST),
                                                 ("east", "previous_test", [20, 21, 22])] for qid in qids)
        overlay.extend(dict(dataset=DATASET, split="west", seed=seed, source_qId=qid, reference=ri)
                       for qid, ri in zip(west, r))
        for method, approximate, score, east_candidate, east_score, bytes_used in [
            ("source_shape", h, score_h, east_h, east_h_score,
             dict(histogram_bytes=20, source_summary_bytes=44, ss_packet_bytes=24, gate_bytes=24)),
            ("fine_direct", [100., 90., 60., 2.], np.array([.1, .2, .3, np.inf]),
             east_fine, np.array([.1, .2, np.inf]), dict(fine_histogram_bytes=72, gate_bytes=24)),
        ]:
            errors = relative_error(approximate, west_truth)
            cutoff = choose_cutoff(score, errors, .25, .05)
            cal.append(pd.DataFrame(dict(method=method, seed=seed, source_qId=west, candidate=approximate,
                                         truth=west_truth, score=score, actual_error=errors, cutoff=cutoff)))
            accepted = np.isfinite(east_score) & (east_score <= cutoff)
            queries.append(pd.DataFrame(dict(method=method, seed=seed, source_qId=EAST, candidate=east_candidate,
                                             errorScore=east_score, cutoff=cutoff, truth=east_truth,
                                             answer=np.where(accepted, east_candidate, east_truth),
                                             rawNs=np.where(accepted, 0, 5), fromSynopsis=accepted)))
            costs.append(dict(method=method, seed=seed, total_budget_bytes=112, used_bytes=sum(bytes_used.values()),
                              **{key: bytes_used.get(key, 0) for key in COMPONENTS}))
            timing.extend(dict(method=method, seed=seed, total_s=seconds) for seconds in (2., 4., 3.))
    overlay.extend(dict(dataset=DATASET, split="east", seed=None, source_qId=qid, reference=ri)
                   for qid, ri in zip(EAST, east_r))
    queries.append(pd.DataFrame(dict(method="exact", seed=None, source_qId=EAST, candidate=np.nan,
                                     errorScore=np.nan, cutoff=np.nan, truth=east_truth, answer=east_truth,
                                     fromSynopsis=False, rawNs=5)))
    timing.extend(dict(method="exact", seed=None, total_s=seconds) for seconds in (8., 6., 7.))
    for records, name in [(splits, "region_splits"), (costs, "payload_costs"), (timing, "timing")]:
        pd.DataFrame(records).to_csv(folder / f"{name}.csv", index=False)
    pd.concat(cal).to_csv(folder / "calibration_scores.csv", index=False)
    pd.concat(queries).to_csv(folder / "per_query.csv", index=False)
    return pd.DataFrame(overlay)


class SourceShapeDirectReplayTests(unittest.TestCase):
    def test_recalibration_replays_all_methods_and_preserves_accuracy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "matched"
            overlay = _fixture(data)
            archive = root / "results.zip"
            with ZipFile(archive, "w") as out:
                for path in data.rglob("*"):
                    if path.is_file():
                        out.write(path, path.relative_to(data))
            overlay.to_csv(root / "overlay.csv", index=False)
            output = analyze_results(archive, root / "output", reference_estimates=root / "overlay.csv")
            summary = pd.read_csv(output / "aggregate.csv").set_index("method")
            per_seed = pd.read_csv(output / "per_seed.csv")
            r = summary.loc["source_shape_direct"]
            gated = summary.loc["source_shape_direct_gate"]
            self.assertEqual(r.seed_runs, 1)
            self.assertEqual(r.storage_bytes, 68)
            self.assertEqual(r.coverage_pct, 100)
            self.assertAlmostEqual(r.raw_mean_relative_error, .19 / 3)
            self.assertEqual(gated.seed_runs, 2)
            self.assertEqual(gated.storage_bytes, 112)
            self.assertEqual(gated.fallback_count, 3)
            self.assertTrue(np.isnan(gated.violation_pct))
            self.assertTrue(np.isnan(gated.batch_time_s))
            self.assertAlmostEqual(gated.raw_mean_relative_error, r.raw_mean_relative_error)
            self.assertEqual(gated.final_mean_relative_error, 0)
            self.assertEqual(summary.loc["exact", "fallback_count"], 0)
            self.assertEqual(summary.loc["exact", "exact_scan_count"], 3)
            self.assertEqual(summary.loc["fine_direct", "time_saved_s"], 4.)
            self.assertEqual(summary.loc["fine_direct_no_gate", "raw_p99_relative_error"], np.inf)
            original = per_seed.loc[per_seed.method.eq("source_shape")]
            recalibrated = per_seed.loc[per_seed.method.eq("source_shape_direct_gate")]
            self.assertTrue((original.cutoff.to_numpy() > recalibrated.cutoff.to_numpy()).all())
            self.assertTrue(recalibrated.eastern_roc_auc.isna().all())

    def test_legacy_archive_has_partial_results_only_with_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "matched"
            _fixture(data)
            with self.assertRaisesRegex(ValueError, "cannot be inverted uniquely"):
                analyze_results(data, root / "failed")
            output = analyze_results(data, root / "partial", allow_partial=True)
            report = json.loads((output / "analysis_manifest.json").read_text())
            self.assertEqual(report["status"], "partial")
            self.assertEqual(report["missing_methods"][DATASET], ["source_shape_direct", "source_shape_direct_gate"])
            self.assertFalse((root / "failed").exists())

    def test_rejects_overlay_with_wrong_east_ids_and_changed_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "matched"
            overlay = _fixture(data)
            overlay.loc[overlay.source_qId.eq(EAST[0]), "source_qId"] = 999
            overlay.to_csv(root / "bad.csv", index=False)
            with self.assertRaisesRegex(ValueError, "does not have exactly the frozen query IDs"):
                analyze_results(data, root / "failed", reference_estimates=root / "bad.csv")
            (data / DATASET / "previous_east_query_ids.csv").write_text("source_qId\n99\n")
            with self.assertRaisesRegex(ValueError, "changed frozen geometry or query ID mapping"):
                analyze_results(data, root / "failed", allow_partial=True)

    def test_local_reconstruction_requires_explicit_selection_and_keeps_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "local"
            _fixture(data)
            manifest_path = data / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["evidence_scope"] = "authors_local_reconstruction"
            manifest["config"]["prior_results_zip"] = ""
            _save(manifest_path, **manifest)
            with self.assertRaisesRegex(ValueError, "requires explicit --allow-local-reconstruction"):
                analyze_results(data, root / "failed", allow_partial=True)
            output = analyze_results(data, root / "partial", allow_partial=True, allow_local_reconstruction=True)
            report = json.loads((output / "analysis_manifest.json").read_text())
            self.assertEqual(report["evidence_scope"], "authors_local_reconstruction")
