"""Export R for a completed matched run with its original payload still present."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import region_budget_comparison as runner


GEOMETRY_COLUMNS = ["minLon", "maxLon", "minLat", "maxLat"]


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _verify_payload(folder, protocol):
    shape = folder / "payload" / "source_shape"
    packet = shape / "shape.bin"
    native = shape / "native"
    artifacts = {packet.relative_to(shape).as_posix(): packet}
    artifacts.update({file.relative_to(shape).as_posix(): file for file in native.iterdir() if file.is_file()})
    expected = {
        name: digest for name, digest in protocol["shape_metadata"]["artifact_sha256"].items()
        if name == "shape.bin" or name.startswith("native/")
    }
    if len(expected) <= 1 or artifacts.keys() != expected.keys() or any(
        runner._sha(path) != expected[name] for name, path in artifacts.items()
    ):
        raise ValueError(f"{folder.name}: Source Shape files differ from the frozen payload")
    return {"shapeDir": native, "shapePacket": packet}


def _cohort(folder, query_file, memberships, records, region):
    mapping = pd.read_csv(f"{query_file}.ids.csv")
    ids = mapping.source_qId.to_numpy()
    if (mapping.source_qId.duplicated().any()
            or not np.array_equal(mapping.qId, np.arange(len(ids)))
            or not set(ids).issubset(memberships.index)
            or not memberships.loc[ids, "region"].eq(region).all()):
        raise ValueError(f"{folder.name}: invalid {region} geometry-to-ID mapping")
    actual = pd.read_csv(query_file, header=None, float_precision="round_trip").to_numpy()
    expected = memberships.loc[ids, GEOMETRY_COLUMNS].to_numpy()
    if not np.array_equal(actual, expected):
        raise ValueError(f"{folder.name}: {region} geometry differs from the saved memberships")
    for _, part in records.groupby("seed", dropna=False):
        if part.source_qId.duplicated().any() or set(part.source_qId) != set(ids):
            raise ValueError(f"{folder.name}: {region} score IDs differ from the mapped cohort")
    return ids


def _score(c, classpath, scratch, task, query_file, paths, ids, records, score_column):
    frame, _ = runner._java(c, classpath, scratch / task, "source_shape_direct", query_file,
                            paths=paths, score_only=True)
    reference = frame.candidate.to_numpy(float)
    if (not np.array_equal(frame.qId, np.arange(len(ids))) or not np.isfinite(reference).all()
            or (reference < 0).any() or (frame.rawNs != 0).any()):
        raise ValueError(f"{task}: invalid or misaligned Java reference results")
    for _, part in records.groupby("seed", dropna=False):
        rows = part.set_index("source_qId").loc[ids]
        reconstructed_score = np.abs(rows.candidate.to_numpy(float) - reference) / np.maximum(reference, 1)
        if not np.allclose(reconstructed_score, rows[score_column], atol=1e-10, rtol=1e-12):
            raise ValueError(f"{task}: replayed reference disagrees with the archived SS scores")
    return reference


def _replay_dataset(c, classpath, scratch, folder):
    dataset = folder.name
    protocol_path = folder / "protocol.json"
    protocol = _json(protocol_path)
    result = _json(folder / "result_manifest.json")
    if (result["status"] != "complete" or not result["exact_truth_parity"]
            or result["protocol_sha256"] != runner._sha(protocol_path)
            or protocol.get("ss_payload_matches_prior") is not True
            or protocol.get("calibration_labels") != "west only"):
        raise ValueError(f"{dataset}: a completed, provenance-locked matched run is required")
    paths = _verify_payload(folder, protocol)
    memberships = pd.read_csv(folder / "region_memberships.csv", float_precision="round_trip").set_index(
        "qId", verify_integrity=True)
    west = pd.read_csv(folder / "calibration_scores.csv").query("method == 'source_shape'")
    east = pd.read_csv(folder / "per_query.csv").query("method == 'source_shape'")
    splits = pd.read_csv(folder / "region_splits.csv")
    if any(set(rows.seed) != set(c["seeds"]) for rows in (west, east)):
        raise ValueError(f"{dataset}: incomplete Source Shape scores by seed")

    for seed, rows in west.groupby("seed"):
        file = folder / f"calibration_seed_{seed}.csv"
        ids = _cohort(folder, file, memberships, rows, "west")
        calibrated_ids = runner._select(splits.loc[(splits.seed == seed) & (splits.split == "calibration"), "qId"],
                                        c["n_calibration_queries"], int(seed) + 913)
        if not np.array_equal(ids, calibrated_ids):
            raise ValueError(f"{dataset}: western replay differs from the calibrated seed {seed}")
        reference = _score(c, classpath, scratch, f"{dataset}_west_{seed}", file, paths, ids, rows, "score")
        yield pd.DataFrame(dict(dataset=dataset, split="west", seed=str(seed), source_qId=ids, reference=reference))

    file = folder / "test_queries_geometry_only.csv"
    if (runner._sha(file) != protocol["test_geometry_sha256"]
            or runner._sha(f"{file}.ids.csv") != protocol["test_id_mapping_sha256"]):
        raise ValueError(f"{dataset}: eastern geometry or IDs changed after freeze")
    ids = _cohort(folder, file, memberships, east, "east")
    if len(ids) != result["actual_east_query_count"]:
        raise ValueError(f"{dataset}: incomplete eastern test batch")
    reference = _score(c, classpath, scratch, f"{dataset}_east", file, paths, ids, east, "errorScore")
    yield pd.DataFrame(dict(dataset=dataset, split="east", seed="", source_qId=ids, reference=reference))


def export_reference_estimates(run_dir, output, **java_options):
    """Replay geometry against a verified payload, without raw data or measured-latency claims."""
    run_dir, output = Path(run_dir).resolve(), Path(output).resolve()
    manifest = _json(run_dir / "manifest.json")
    datasets = manifest.get("measured_datasets", [])
    if (manifest.get("status") != "complete" or manifest.get("prior_test_ids_excluded") is not True
            or manifest.get("protocol_version") != runner.MATCHED_REGION_PROTOCOL or not datasets):
        raise ValueError("Expected a completed notebook 24 matched-budget run directory")
    run_config = manifest["config"]
    c = {
        **runner.DEFAULTS, **java_options,
        "repo_root": str(Path(__file__).resolve().parents[1]),
        **{key: run_config[key] for key in ("seeds", "epsilon", "delta", "n_calibration_queries")},
    }
    with tempfile.TemporaryDirectory(prefix="source-shape-reference-") as scratch:
        scratch = Path(scratch)
        classpath, _ = runner._build_java(c, scratch)
        rows = pd.concat([row for name in datasets
                          for row in _replay_dataset(c, classpath, scratch, run_dir / name)], ignore_index=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        rows.to_csv(stream, index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Completed notebook 24 directory, including payload files")
    parser.add_argument("--output", required=True, type=Path, help="New R-overlay CSV")
    parser.add_argument("--math3-path", default="")
    parser.add_argument("--classpath", default="")
    parser.add_argument("--java", default="java")
    parser.add_argument("--javac", default="javac")
    args = vars(parser.parse_args(argv))
    export_reference_estimates(**args)


if __name__ == "__main__":
    main()
