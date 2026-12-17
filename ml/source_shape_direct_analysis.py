"""Replay the held-out Source Shape Direct experiment from a matched run or ZIP."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .region_budget_comparison import _select, choose_cutoff, relative_error


METHODS = (
    "exact", "arm_direct", "source_shape", "source_shape_direct",
    "source_shape_direct_gate", "fine_direct_no_gate", "fine_direct", "fine_reference",
)
UNGATED = {"exact", "arm_direct", "source_shape_direct", "fine_direct_no_gate"}
SS = "source_shape"
R_DIRECT = "source_shape_direct"
R_GATE = "source_shape_direct_gate"
FINE = "fine_direct"
COMPONENTS = (
    "histogram_bytes", "source_histogram_bytes", "source_summary_bytes",
    "ss_packet_bytes", "model_bytes", "model_properties_bytes", "fine_histogram_bytes", "gate_bytes",
)
ATOL = 1e-10


def _csv(raw):
    return pd.read_csv(io.BytesIO(raw), float_precision="round_trip")


def _group(table, method, seed):
    selected = table.seed.isna() if seed is None else table.seed.eq(seed)
    return table.loc[table.method.eq(method) & selected]


def _aligned(frame, ids, description):
    if frame.source_qId.duplicated().any() or set(frame.source_qId) != set(ids):
        raise ValueError(f"{description} does not have exactly the frozen query IDs")
    return frame.set_index("source_qId").loc[ids]


def _counts(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid finite nonnegative candidate or exact count")
    return values


def _scores(values):
    values = np.asarray(values, dtype=float)
    if np.isnan(values).any() or (values < 0).any():
        raise ValueError("Invalid quality scores; expected nonnegative values or +Inf")
    return values


def _equal(left, right, description):
    if not np.allclose(left, right, rtol=0, atol=ATOL, equal_nan=True):
        raise ValueError(f"{description} failed parity at absolute tolerance {ATOL:g}")


def _ids(table):
    ids = table.source_qId.to_numpy()
    if ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids):
        raise ValueError("Expected distinct integer source query IDs")
    if "qId" in table and not np.array_equal(table.qId, np.arange(len(ids))):
        raise ValueError("Batch IDs do not match the saved query order")
    return ids


def _geometry(raw, count):
    frame = pd.read_csv(io.BytesIO(raw), header=None, float_precision="round_trip")
    if (frame.shape != (count, 4) or not np.isfinite(frame.to_numpy(float)).all()
            or frame[0].ge(frame[1]).any() or frame[2].ge(frame[3]).any()):
        raise ValueError("Expected one finite, positive-area query rectangle per frozen query ID")
    return frame


def _verify_geometry(read, dataset, config, seeds, local_reconstruction):
    """Read only the frozen protocol and geometries; do not touch east labels."""
    raw_protocol = read(f"{dataset}/protocol.json")
    lock = json.loads(raw_protocol)
    prep = json.loads(read(f"{dataset}/preparation.json"))
    result = json.loads(read(f"{dataset}/result_manifest.json"))
    if (result["status"] != "complete" or result["exact_truth_parity"] is not True
            or result["no_test_label_tuning"] is not True
            or result["protocol_sha256"] != hashlib.sha256(raw_protocol).hexdigest()):
        raise ValueError(f"{dataset}: invalid completed result protocol")
    no_east_tuning = (
        "target_region_labels_used_for_training", "target_region_labels_used_for_budget",
        "target_region_labels_used_for_calibration",
    )
    if (prep["strict_whole_rectangle"] is not True or lock["calibration_labels"] != "west only"
            or (not local_reconstruction and lock.get("ss_payload_matches_prior") is not True)
            or any(lock[key] is not False for key in no_east_tuning)):
        raise ValueError(f"{dataset}: expected the matched storage, west-only protocol")

    east_path = f"{dataset}/test_queries_geometry_only.csv"
    old_path = f"{dataset}/previous_east_query_ids.csv"
    for path, key in (
        (east_path, "test_geometry_sha256"),
        (f"{east_path}.ids.csv", "test_id_mapping_sha256"),
        (old_path, "previous_east_ids_sha256"),
    ):
        if hashlib.sha256(read(path)).hexdigest() != lock[key]:
            raise ValueError(f"{dataset}: changed frozen geometry or query ID mapping")
    east = _ids(_csv(read(f"{east_path}.ids.csv")))
    previous = _ids(_csv(read(old_path)))
    n_test = config["n_test_queries"]
    if (len(east) != n_test or len(previous) != n_test
            or result["actual_east_query_count"] != n_test
            or set(east) & set(previous)):
        raise ValueError(f"{dataset}: matched and previous eastern cohorts must be complete and disjoint")
    east_geometry = _geometry(read(east_path), len(east))
    if east_geometry[0].lt(prep["region_cut"]).any():
        raise ValueError(f"{dataset}: test geometries must lie wholly east of the frozen cut")

    splits = _csv(read(f"{dataset}/region_splits.csv"))
    west = {}
    for seed in seeds:
        roles = splits.loc[splits.seed.eq(seed)].set_index("qId", verify_integrity=True)
        expected = _select(roles.index[roles.split.eq("calibration") & roles.region.eq("west")],
                           config["n_calibration_queries"], seed + 913)
        ids = _ids(_csv(read(f"{dataset}/calibration_seed_{seed}.csv.ids.csv")))
        west_geometry = _geometry(read(f"{dataset}/calibration_seed_{seed}.csv"), len(ids))
        if (not len(ids) or not np.array_equal(ids, expected)
                or set(ids) & set(east) or set(ids) & set(previous)
                or not roles.loc[east, "region"].eq("east").all()
                or not roles.loc[east, "split"].eq("test").all()
                or not roles.loc[previous, "split"].eq("previous_test").all()
                or west_geometry[1].ge(prep["region_cut"]).any()):
            raise ValueError(f"{dataset}: seed {seed} disagrees with the frozen west/east cohorts")
        west[seed] = ids
    shape = lock["shape_metadata"]
    return (east, west, lock["total_budget_bytes"], prep["actual_merge_rate"],
            shape["selected_cells"] / shape["source_cells"])


def _overlay(overlay, dataset, split, seed, ids):
    if overlay is None:
        return None
    selected = overlay.seed.isna() if seed is None else overlay.seed.eq(seed)
    rows = overlay.loc[overlay.dataset.eq(dataset) & overlay.split.eq(split) & selected]
    if rows.empty:
        return None
    return _counts(_aligned(rows, ids, f"{dataset} explicit {split} reference").reference)


def _auc(score, errors, epsilon):
    if score is None:
        return np.nan
    bad = errors > epsilon
    if not bad.any() or bad.all():
        return np.nan
    # Ranking preserves ties and makes +Inf a valid high-risk score for AUC.
    return float(roc_auc_score(bad, np.unique(score, return_inverse=True)[1]))


def _calibrate(rows, method, seed, ids, epsilon, delta, *, reference=None, gate_scores=None):
    existing = _group(rows, method, seed)
    if not existing.empty:
        existing = _aligned(existing, ids, f"western {method} seed {seed}")
    if reference is None and existing.empty:
        return None
    candidate = _counts(existing.candidate) if reference is None else reference
    if gate_scores is None:
        truth = _counts(existing.truth)
        scores = _scores(existing.score)
    else:
        truth, scores = gate_scores
    error = relative_error(candidate, truth)
    cutoff = choose_cutoff(scores, error, epsilon, delta)
    if not existing.empty:
        _equal(existing.candidate, candidate, f"western estimate for {method}")
        _equal(existing.truth, truth, f"western truth for {method}")
        _equal(existing.score, scores, f"western score for {method}")
        _equal(existing.actual_error, error, f"western labels for {method}")
        _equal(existing.cutoff, cutoff, f"western cutoff for {method}")
    return dict(candidate=candidate, truth=truth, score=scores, error=error, cutoff=cutoff,
                auc=_auc(scores, error, epsilon))


def _quantile(errors, percentile):
    lower, fraction = divmod((len(errors) - 1) * percentile, 100)
    if fraction == 0:
        return float(errors[lower])
    upper = errors[lower + 1]
    return float(upper if np.isinf(upper) else errors[lower] + (upper - errors[lower]) * fraction / 100)


def _accuracy(errors, prefix):
    fields = ("mean_relative_error", "median_relative_error", "p90_relative_error",
              "p95_relative_error", "p99_relative_error", "within_10_pct", "within_25_pct")
    if errors is None:
        return {prefix + name: np.nan for name in fields}
    ordered = np.sort(errors)
    values = (float(np.mean(errors)), *(_quantile(ordered, p) for p in (50, 90, 95, 99)),
              float(100 * (errors <= .10).mean()), float(100 * (errors <= .25).mean()))
    return {prefix + name: value for name, value in zip(fields, values)}


def _cost(costs, method, seed, cap):
    if method == "exact":
        return dict.fromkeys(COMPONENTS, 0)
    source_method = {"arm_direct": SS, R_DIRECT: SS, R_GATE: SS, "fine_direct_no_gate": FINE}.get(method, method)
    source = costs.loc[costs.method.eq(source_method)]
    if seed is not None:
        source = source.loc[source.seed.eq(seed)]
    expected = source[list(COMPONENTS)].drop_duplicates()
    if len(expected) != 1:
        raise ValueError(f"Missing or inconsistent storage components for {method}")
    expected = expected.iloc[0].to_dict()
    if method == "arm_direct":
        expected = {part: count if part == "histogram_bytes" else 0 for part, count in expected.items()}
    if method == R_DIRECT:
        expected["histogram_bytes"] = 0
    if method in UNGATED:
        expected["gate_bytes"] = 0
    actual = _group(costs, method, seed)
    if not actual.empty and (len(actual) != 1 or any(actual.iloc[0][key] != value for key, value in expected.items())):
        raise ValueError(f"Actual serialized components differ from frozen payload for {method}")
    used = sum(expected.values())
    if (any(value < 0 or int(value) != value for value in expected.values())
            or used > cap or (method in {SS, R_GATE} and used != cap)
            or source.total_budget_bytes.ne(cap).any()
            or (source.used_bytes != source[list(COMPONENTS)].sum(axis=1)).any()
            or (not actual.empty and actual.used_bytes.iloc[0] != used)):
        raise ValueError(f"Invalid serialized storage for {method}")
    return {k: int(v) for k, v in expected.items()}


def _timing(timing, method, seed):
    records = _group(timing, method, seed)
    if records.empty:
        return np.nan
    if not np.isfinite(records.total_s).all() or (records.total_s <= 0).any():
        raise ValueError(f"Invalid measured batch time for {method}")
    return float(records.total_s.median())


def _summarize(dataset, method, seed, ids, candidate, truth, gate, recorded, timing, costs, cap,
               retained_cell_ratio, ss_child_selection_ratio, epsilon, delta):
    score = None if gate is None else gate["east_score"]
    cutoff = np.nan if gate is None else gate["cutoff"]
    if method == "exact":
        accepted = np.zeros(len(ids), dtype=bool)
        errors = None
        candidate = np.full(len(ids), np.nan)
    elif gate is None:
        accepted = np.ones(len(ids), dtype=bool)
        errors = relative_error(candidate, truth)
    else:
        accepted = np.isfinite(score) & (score <= cutoff)
        errors = relative_error(candidate, truth)
    returned = np.where(accepted, candidate, truth)
    violations = np.zeros(len(ids), dtype=bool) if errors is None else accepted & (errors > epsilon)
    if not recorded.empty:
        official = _aligned(recorded, ids, f"eastern {method} seed {seed}")
        flags = official.fromSynopsis.astype(str).str.lower()
        if not flags.isin(["true", "false"]).all() or not np.array_equal(flags.eq("true"), accepted):
            raise ValueError(f"{method}: Java acceptance disagrees with west-calibrated replay")
        _equal(official.candidate, candidate, f"eastern candidate for {method}")
        _equal(official.answer, returned, f"eastern returned answer for {method}")
        _equal(official.truth, truth, f"eastern truth for {method}")
        if gate is not None:
            _equal(official.errorScore, score, f"eastern quality score for {method}")
            _equal(official.cutoff, cutoff, f"eastern cutoff for {method}")
        if official.rawNs.loc[accepted].ne(0).any() or official.rawNs.loc[~accepted].le(0).any():
            raise ValueError(f"{method}: Java raw scans disagree with replay")
    batch = _timing(timing, method, seed)
    exact = _timing(timing, "exact", None)
    used = _cost(costs, method, seed, cap)
    num_accepted, num_bad = int(accepted.sum()), int(violations.sum())
    risk = num_bad / num_accepted if num_accepted else np.nan
    fallback = len(ids) - num_accepted if method != "exact" else 0
    final = relative_error(returned, truth)
    summary = dict(
        dataset=dataset, method=method, seed=seed, test_queries=len(ids), accepted_count=num_accepted,
        violation_count=num_bad, coverage_pct=100 * num_accepted / len(ids), violation_pct=100 * risk,
        risk_target_status=("not_applicable" if method == "exact" else "undefined" if not num_accepted
                            else "met" if risk <= delta else "missed"),
        western_roc_auc=np.nan if gate is None else gate["auc"],
        eastern_roc_auc=_auc(score, errors, epsilon), cutoff=cutoff,
        budget_bytes=cap, storage_bytes=sum(used.values()), auxiliary_bytes=used["gate_bytes"],
        representation_bytes=sum(used.values()) - used["gate_bytes"],
        ss_metadata_bytes=used["source_summary_bytes"] + used["ss_packet_bytes"],
        unused_bytes=cap - sum(used.values()), retained_cell_ratio=retained_cell_ratio,
        ss_child_selection_ratio=ss_child_selection_ratio,
        fallback_count=fallback, exact_scan_count=len(ids) - num_accepted,
        batch_time_s=batch, time_saved_s=exact - batch, speedup=exact / batch, **used,
        **_accuracy(errors, "raw_"), **_accuracy(final, "final_"),
    )
    per_query = pd.DataFrame(dict(
        dataset=dataset, method=method, seed=seed, source_qId=ids, truth=truth,
        candidate=candidate, answer=returned, score=np.nan if score is None else score, cutoff=cutoff,
        accepted=accepted, violation=violations, exact_scan=~accepted,
        candidate_error=np.nan if errors is None else errors, returned_error=final,
    ))
    return summary, per_query


def _reference_parity(arm, reference, recorded_score):
    score = np.abs(arm - reference) / np.maximum(reference, 1.)
    _equal(recorded_score, score, "Source Shape disagreement reconstructed from H and R")


def _fit_gates(read, dataset, west, epsilon, delta, overlay):
    cal = _csv(read(f"{dataset}/calibration_scores.csv"))
    baseline_methods = [SS, FINE]
    if cal.method.eq("fine_reference").any():
        baseline_methods.append("fine_reference")
    gates, calibration = {}, []
    for seed, ids in west.items():
        for method in baseline_methods:
            gate = _calibrate(cal, method, seed, ids, epsilon, delta)
            if gate is None:
                raise ValueError(f"Western {method} calibration is missing for {dataset} seed {seed}")
            gates[method, seed] = gate
        original = gates[SS, seed]
        for method in baseline_methods:
            _equal(gates[method, seed]["truth"], original["truth"], f"western truth for {method}")

        reference = _overlay(overlay, dataset, "west", seed, ids)
        gate = _calibrate(cal, R_GATE, seed, ids, epsilon, delta, reference=reference,
                          gate_scores=(original["truth"], original["score"]))
        if gate is not None:
            _reference_parity(original["candidate"], gate["candidate"], original["score"])
            gates[R_GATE, seed] = gate

        for method in (*baseline_methods, R_GATE):
            gate = gates.get((method, seed))
            if gate is None:
                continue
            accepted = np.isfinite(gate["score"]) & (gate["score"] <= gate["cutoff"])
            calibration.append(pd.DataFrame(dict(
                dataset=dataset, method=method, seed=seed, source_qId=ids, truth=gate["truth"],
                candidate=gate["candidate"], score=gate["score"], candidate_error=gate["error"],
                cutoff=gate["cutoff"], accepted=accepted, violation=accepted & (gate["error"] > epsilon),
            )))
    return baseline_methods, gates, calibration


def _dataset(read, dataset, manifest, overlay, allow_partial, local_reconstruction):
    config = manifest["config"]
    seeds = config["seeds"]
    epsilon, delta = config["epsilon"], config["delta"]
    ids, west, cap, retained, child_selection = _verify_geometry(read, dataset, config, seeds, local_reconstruction)
    if manifest["dataset_budget_bytes"][dataset] != cap:
        raise ValueError(f"{dataset}: budget disagrees with the frozen matched run")
    baseline_methods, gates, calibration = _fit_gates(read, dataset, west, epsilon, delta, overlay)

    # East results are opened only after every western operating point is fixed.
    per_query = _csv(read(f"{dataset}/per_query.csv"))
    costs = _csv(read(f"{dataset}/payload_costs.csv"))
    timing = _csv(read(f"{dataset}/timing.csv"))
    exact = _aligned(_group(per_query, "exact", None), ids, "eastern exact baseline")
    truth = _counts(exact.answer)
    first_seed = seeds[0]
    arm = _counts(_aligned(_group(per_query, SS, first_seed), ids, "eastern ARM candidate").candidate)
    fine = _counts(_aligned(_group(per_query, FINE, first_seed), ids, "eastern fine-grid candidate").candidate)
    candidates = {"exact": None, "arm_direct": arm, "fine_direct_no_gate": fine,
                  SS: arm, FINE: fine, "fine_reference": arm}

    reference = _overlay(overlay, dataset, "east", None, ids)
    direct_rows = _group(per_query, R_DIRECT, None)
    gate_rows = _group(per_query, R_GATE, first_seed)
    for rows in (direct_rows, gate_rows):
        if not rows.empty:
            exported = _counts(_aligned(rows, ids, "eastern R candidate").candidate)
            if reference is not None:
                _equal(reference, exported, "eastern Source Shape reference across methods")
            reference = exported
    if reference is not None:
        candidates.update({R_DIRECT: reference, R_GATE: reference})
        for seed in seeds:
            ss = _aligned(_group(per_query, SS, seed), ids, f"eastern original SS seed {seed}")
            _reference_parity(arm, reference, ss.errorScore.to_numpy(float))

    missing = []
    if reference is None:
        missing.extend([R_DIRECT, R_GATE])
    elif not all((R_GATE, seed) in gates for seed in seeds):
        missing.append(R_GATE)
    if missing and not allow_partial:
        raise ValueError(
            f"{dataset}: missing explicit Source Shape R estimates for {', '.join(missing)}; "
            "the legacy absolute disagreement cannot be inverted uniquely. "
            "Supply a new run or --reference-estimates; use --allow-partial for baseline replay."
        )

    summaries, queries = [], []
    for method in METHODS:
        if method in missing or (method in {"fine_reference"} and method not in baseline_methods):
            continue
        for seed in [None] if method in UNGATED else seeds:
            recorded = _group(per_query, method, seed)
            if method in baseline_methods and recorded.empty:
                raise ValueError(f"{dataset}: no measured eastern {method} seed {seed}")
            gate = gates.get((method, seed))
            if gate is not None:
                score_rows = _group(per_query, SS, seed) if method == R_GATE else recorded
                gate["east_score"] = _scores(_aligned(score_rows, ids, f"eastern {method} scores").errorScore)
            summary, frame = _summarize(dataset, method, seed, ids, candidates[method], truth, gate,
                                        recorded, timing, costs, cap, retained, child_selection, epsilon, delta)
            summaries.append(summary)
            queries.append(frame)
    return summaries, queries, calibration, missing


def _aggregate(summary):
    result = []
    for (dataset, method), rows in summary.groupby(["dataset", "method"], sort=False):
        metrics = rows.select_dtypes(include="number").drop(columns=["seed", "cutoff"])
        run = metrics.mean().to_dict()
        risk = rows.violation_pct.dropna()
        measured = rows.batch_time_s.notna()
        met = rows.risk_target_status.eq("met").sum()
        statuses = rows.risk_target_status.unique()
        run.update(dataset=dataset, method=method, seed_runs=len(rows), risk_defined_runs=len(risk),
                   risk_met_runs=met, measured_time_runs=int(measured.sum()),
                   risk_target_status=statuses[0] if len(statuses) == 1 else "mixed")
        result.append(run)
    return pd.DataFrame(result)


def analyze_results(results, output, *, allow_partial=False, reference_estimates=None,
                    allow_local_reconstruction=False):
    """Write query-level, per-seed, and aggregate metrics without relabeling the east holdout."""
    results, output = Path(results), Path(output)
    overlay = None
    if reference_estimates is not None:
        overlay = _csv(Path(reference_estimates).read_bytes())
        keys = ["dataset", "split", "seed", "source_qId"]
        if (overlay.duplicated(keys).any() or not overlay.split.isin(["west", "east"]).all()
                or not overlay.seed.isna().eq(overlay.split.eq("east")).all()):
            raise ValueError("Explicit references require unique west/seed and seedless east query IDs")
    source = nullcontext() if results.is_dir() else ZipFile(results)
    summaries, query_frames, calibration_frames, missing = [], [], [], {}
    with source as archive:
        def read(member):
            return (results / member).read_bytes() if archive is None else archive.read(member)

        manifest = json.loads(read("manifest.json"))
        local = manifest.get("evidence_scope") == "authors_local_reconstruction"
        if local and not allow_local_reconstruction:
            raise ValueError("A local reconstruction requires explicit --allow-local-reconstruction")
        if (manifest.get("status") != "complete" or manifest.get("no_target_label_tuning") is not True
                or (not local and not manifest["config"].get("prior_results_zip"))
                or not manifest.get("dataset_budget_bytes")
                or not manifest["config"].get("seeds") or not manifest.get("measured_datasets")):
            raise ValueError("A completed matched-Source-Shape-budget result is required")
        if overlay is not None and (not overlay.dataset.isin(manifest["measured_datasets"]).all()
                or not overlay.loc[overlay.split.eq("west"), "seed"].isin(manifest["config"]["seeds"]).all()):
            raise ValueError("Explicit references contain a dataset or seed outside the matched run")
        for dataset in manifest["measured_datasets"]:
            summary, queries, calibration, methods_missing = _dataset(read, dataset, manifest, overlay, allow_partial, local)
            summaries.extend(summary)
            query_frames.extend(queries)
            calibration_frames.extend(calibration)
            if methods_missing:
                missing[dataset] = methods_missing

    output.mkdir(parents=True, exist_ok=False)
    per_seed = pd.DataFrame(summaries)
    per_seed["seed"] = per_seed.seed.astype("Int64")
    per_seed.to_csv(output / "per_seed.csv", index=False)
    _aggregate(per_seed).to_csv(output / "aggregate.csv", index=False)
    pd.concat(query_frames, ignore_index=True).to_csv(output / "per_query.csv", index=False)
    pd.concat(calibration_frames, ignore_index=True).to_csv(output / "calibration.csv", index=False)
    (output / "analysis_manifest.json").write_text(json.dumps(dict(
        status="partial" if missing else "complete",
        evidence_scope=manifest.get("evidence_scope") or "archived_matched_region_run",
        input_results=str(results.resolve()),
        reference_estimates=None if reference_estimates is None else str(Path(reference_estimates).resolve()),
        missing_methods=missing, datasets=manifest["measured_datasets"], epsilon=manifest["config"]["epsilon"],
        delta=manifest["config"]["delta"], calibration_seeds=manifest["config"]["seeds"],
        prior_archive_sha256=manifest.get("prior_archive_sha256"),
        matched_archive_sha256=manifest.get("matched_archive_sha256"),
        local_reference_sha256=manifest.get("local_reference_sha256"),
        zero_exact_count_policy="0 for estimate 0, +Inf otherwise",
        storage="Serialized estimator representation plus auxiliary gate; Source Shape native summaries and packet are itemized.",
        latency="Measured Java batch medians only; replay-only latency is missing.",
        seed_aggregation="Repeat medians; arithmetic mean over defined seed metrics on the same east IDs; deterministic methods once.",
        target_label_use="East labels are used only for evaluation after west-only calibration.",
        parity_absolute_tolerance=ATOL,
    ), indent=2) + "\n", encoding="utf-8")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, help="Completed matched run directory or region_budget_results.zip")
    parser.add_argument("--output", required=True, help="New destination directory")
    parser.add_argument("--allow-partial", action="store_true", help="Replay legacy baselines if explicit R is unavailable")
    parser.add_argument("--reference-estimates", help="Optional dataset,split,seed,source_qId,reference CSV")
    parser.add_argument("--allow-local-reconstruction", action="store_true",
                        help="Accept a separately identified Authors' Range local reconstruction")
    args = parser.parse_args(argv)
    print(analyze_results(args.results, args.output, allow_partial=args.allow_partial,
                          reference_estimates=args.reference_estimates,
                          allow_local_reconstruction=args.allow_local_reconstruction))


if __name__ == "__main__":
    main()
