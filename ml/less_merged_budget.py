"""Experiment 3. Spend the Source Shape storage budget on retaining more ARM cells."""

from __future__ import annotations

import argparse
import json
from math import isqrt
import os
from pathlib import Path
import struct
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from . import features
from . import region_budget_comparison as runner
from . import region_budget_histogram as fine
from . import shape_e2e_inputs
from . import sidecar_workflow as codec
from .less_merged_archive import MEASURED, read_archive


# Full canonical shape, smallest exported square, original H side. As in the
# logger, the first grid is rectangular and subsequent targets are square.
GRIDS = {"authors_range": ((178, 179), 42, 82), "europe_range": ((529, 529), 49, 233)}
GATE = "source_shape"
DIRECT = "source_shape_direct"
FINE = "fine_direct_no_gate"
ARM = "arm_direct"


def hist_bytes(nx, ny):
    """SLHIST01 header, both boundary arrays and x-major float64 counts."""
    return 24 + 8 * (nx + 1 + ny + 1 + nx * ny)


def plan(dataset, source_bytes, caps):
    """Maximize retained cells under each cap without access to predictions or labels."""
    (nx, ny), end, original = GRIDS[dataset]
    targets = {n: (n if n < nx else ny) for n in range(nx, end - 1, -8)}
    selections = []
    for reference in (GATE, DIRECT):
        for policy, extra in (("H", 0), ("S+H", source_bytes)):
            available = caps[reference] - extra
            if available >= hist_bytes(nx, ny):
                x, y = nx, ny
            else:
                # For a square, SLHIST01 takes 32 + 8(n+1)^2 bytes.
                if available <= hist_bytes(original, original):
                    raise ValueError("No less-merged grid fits the cap")
                x = y = min(nx - 1, ny, isqrt((available - 32) // 8) - 1)
                if x <= original:
                    raise ValueError("No less-merged grid fits the cap")
            targets[x] = y
            used = hist_bytes(x, y) + extra
            selections.append(dict(dataset=dataset, reference=reference, accounting=policy,
                                   cap_bytes=caps[reference], nx=x, ny=y, used_bytes=used,
                                   slack_bytes=caps[reference] - used))
    return dict(sorted(targets.items())), selections


def byte_plan(dataset, archive, output_dir):
    """Project sizes without ARM inputs. Never emit accuracy or measured ARM results."""
    a = read_archive(archive, dataset)
    files = a.protocol["payload_files"]
    source = {Path(r["path"]).stem + "_bytes": r["bytes"] for r in files
              if r["method"] == GATE and r["seed"] == 0 and r["component"] == "source_summary_bytes"
              and r["path"].endswith(".hist")}
    if len(source) != 4:
        raise ValueError("Expected four archived source sizes")
    total = sum(source.values())
    caps = {name: int(a.summary.loc[a.summary.method == name, "used_bytes"].iloc[0])
            for name in (GATE, DIRECT)}
    targets, choices = plan(dataset, total, caps)
    (nx, ny), _, original = GRIDS[dataset]
    measured = a.summary[a.summary.method == ARM].iloc[0]
    if (hist_bytes(original, original) != measured.used_bytes or
            round(original**2 / measured.merge_rate) != nx * ny):
        raise ValueError("Grid plan disagrees with Notebook 25")
    rows = [dict(dataset=dataset, nx=x, ny=y, merge_rate=x*y/(nx*ny), **source,
                 source_bytes=total, merged_bytes=hist_bytes(x, y), total_bytes=total + hist_bytes(x, y),
                 original_H=x == original, extra_budget_point=(nx-x) % 8 != 0,
                 evidence="archived source sizes and calculated SLHIST01 sizes")
            for x, y in targets.items()]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows).to_csv(output / "projected_storage.csv", index=False)
    pd.DataFrame(choices).to_csv(output / "projected_selection.csv", index=False)
    runner._json(output / "plan.json", dict(dataset=dataset, notebook25_sha256=a.sha256,
                 status="cost projection only", canonical_grid=[nx, ny], caps=caps,
                 merged_bytes="24 + 8 * (nx + ny + 2 + nx * ny)", new_measurements=False))
    return output


def _check_file(path, digest):
    if runner._sha(path) != digest:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def _sources(a, hist_dir, payload):
    records, histograms = [], []
    meta = a.protocol["shape_metadata"]
    for entry in meta["source_inputs"]:
        i = entry["source_id"]
        source = hist_dir / f"src_{i}.txt"
        _check_file(source, a.preparation["source_histogram_sha256"][source.name])
        hist = codec._validate_hist(features.load_hist(source), exact=True)
        if hist[3].sum() != entry["raw_rows"]:
            raise ValueError(f"Source mass changed for {source.name}")
        target = payload / f"src_{i}.hist"
        size = codec.save_histogram(target, hist)
        _check_file(target, meta["artifact_sha256"]["native/" + target.name])
        histograms.append(hist)
        records.append(dict(source_id=i, nx=hist[3].shape[0], ny=hist[3].shape[1],
                            rows=entry["raw_rows"], source_bytes=size, sha256=runner._sha(target),
                            text_bytes=source.stat().st_size, text_sha256=runner._sha(source)))
    axes = [np.unique(np.concatenate([h[i] for h in histograms])) for i in (1, 2)]
    shape = tuple(len(axis) - 1 for axis in axes)
    if shape != GRIDS[a.preparation["dataset"]][0]:
        raise ValueError(f"Unexpected canonical grid {shape}")
    return records, tuple(v for axis in axes for v in (axis[0], axis[-1]))


def _export(c, work, payload, targets):
    source = Path(c["repo_root"]) / "SynopsisLake/src/main/java"
    classes = work / "classes"
    classes.mkdir()
    compile_cmd = [c["javac"], "-cp", c["math3_path"], "-sourcepath", str(source),
                   "-d", str(classes), str(source / "sigspatial25/ArmRetentionExport.java"),
                   str(source / "sigspatial25/RegionBudgetQueryExp.java")]
    subprocess.run(compile_cmd, check=True)
    classpath = os.pathsep.join((str(classes), c["math3_path"]))
    subprocess.run([c["java"], "-cp", classpath, "sigspatial25.ArmRetentionExport",
                    str(payload), str(work), ",".join(map(str, targets))], check=True)
    return classpath


def _inventory(a, hist_dir, work, payload, targets, source_bytes):
    dataset = a.preparation["dataset"]
    (nx, ny), _, original = GRIDS[dataset]
    rows = []
    for x, y in targets.items():
        text = work / f"arm_{x}.txt"
        exported = hist_dir / text.name
        if exported.is_file():
            _check_file(text, runner._sha(exported))
        hist = features.load_hist(text)
        rate, _, _, counts = hist
        if (counts.shape != (x, y) or not np.isclose(rate, x * y / (nx * ny), rtol=0, atol=1e-14)
                or abs(counts.sum() - a.protocol["shape_metadata"]["raw_rows"]) > .001):
            raise ValueError(f"Unexpected ARM dimensions, rate or mass at {x}")
        target = payload / f"arm_{x}.hist"
        size = codec.save_histogram(target, hist)
        if size != hist_bytes(x, y):
            raise ValueError("Serialized size differs from the byte plan")
        if x == original:
            _check_file(text, a.preparation["original_H_sha256"])
            _check_file(target, a.protocol["original_H_sha256"])
        rows.append(dict(dataset=dataset, nx=x, ny=y, cells=x*y, merge_rate=rate,
                         source_bytes=source_bytes, merged_bytes=size, total_bytes=source_bytes + size,
                         original_H=x == original, extra_budget_point=(nx-x) % 8 != 0,
                         matched_existing_export=exported.is_file(), sha256=runner._sha(target),
                         text_bytes=text.stat().st_size, text_sha256=runner._sha(text)))
    return rows


def _prepare_timing(a, hist_dir, raw, payload, root):
    meta = a.protocol["shape_metadata"]
    shape = shape_e2e_inputs.prepare_shape_metadata(
        hist_dir, raw, payload / "source_shape", packet_budget_bytes=meta["packet_budget_bytes"],
        chunk_size=meta["chunk_size"])
    rebuilt = json.loads((shape / "manifest.json").read_text())
    expected = {s["source_id"]: s["raw_sha256"] for s in meta["source_inputs"]}
    if {s["source_id"]: s["raw_sha256"] for s in rebuilt["source_inputs"]} != expected:
        raise ValueError("Raw files differ from Notebook 25")
    for name, digest in meta["artifact_sha256"].items():
        if name.startswith("native/") or name == "shape.bin":
            _check_file(shape / name, digest)
    grid = payload / "fine_direct.counts"
    fine.build_fine_histogram([Path(s["raw_path"]) for s in rebuilt["source_inputs"]], root,
                              a.protocol["total_budget_bytes"] - runner.GATE_BYTES, grid)
    _check_file(grid, next(r["sha256"] for r in a.protocol["payload_files"] if r["method"] == FINE))
    gates = {}
    for r in a.gates[a.gates.method == GATE].itertuples():
        path = payload / f"gate_{r.seed}.bin"
        path.write_bytes(struct.pack("<ddd", r.cutoff, .25, .05))
        _check_file(path, r.gate_sha256)
        gates[r.seed] = path
    return gates


def _compare(actual, expected, label):
    for col in ("candidate", "answer", "fromSynopsis"):
        if not np.allclose(actual[col], expected[col], rtol=0, atol=1e-10, equal_nan=True):
            raise ValueError(f"Notebook 25 / repeat parity failed for {label} {col}")


def _evaluate(a, c, classpath, work, payload, inventory, choices, gates, raw, repeats, output):
    dataset = a.preparation["dataset"]
    original = GRIDS[dataset][2]
    query = work / "geometry.csv"
    query.write_bytes(a.geometry)
    info = dict(payload=payload, actual_rate=a.preparation["actual_merge_rate"])
    # First evaluate the entire sweep without raw input. The selected grids
    # alone then enter the randomized, eager-loading timed comparison.
    frames = {}
    arm_paths = {}
    for row in inventory:
        x = row["nx"]
        paths = dict(answerHist=payload / f"arm_{x}.hist", mergeRate=row["merge_rate"])
        _check_file(paths["answerHist"], row["sha256"])
        arm_paths[x] = paths
        frame, _ = runner._java(c, classpath, work / f"score_{x}", ARM, query,
                                paths=paths, score_only=True)
        if not (np.array_equal(frame.qId, np.arange(len(a.ids))) and runner._accepted(frame).all()
                and np.isfinite(frame.candidate).all() and (frame.candidate >= 0).all()
                and np.array_equal(frame.candidate, frame.answer) and frame.rawNs.eq(0).all()):
            raise ValueError(f"Invalid ungated ARM answers at {x}")
        frames[x] = frame
    _compare(frames[original], a.baseline(ARM), "original H")
    print(f"{dataset}: {len(frames)} grids scored, original H reproduced", flush=True)
    if not repeats:
        return frames, pd.DataFrame()

    selected = sorted({original} | {s["nx"] for s in choices})
    jobs = [(ARM, n, None) for n in selected] + [(m, None, None) for m in ("exact", DIRECT, FINE)]
    jobs += [(GATE, None, s) for s in sorted(gates)]
    batches = [(m, n, s, r) for r in range(repeats) for m, n, s in jobs]
    order = [batches[i] for i in np.random.default_rng(82713).permutation(len(batches))]
    runner._json(output / "execution_order.json", order)
    records = []
    for method, n, seed, repeat in order:
        name = f"{method}_{n}_{seed}_{repeat}"
        paths = arm_paths[n] if method == ARM else runner._paths(info, method, seed)
        if method == GATE:
            paths.update(arm_paths[original])
        _check_file(query, a.protocol["test_geometry_sha256"])
        frame, timing = runner._java(c, classpath, work / name, method, query, paths=paths,
                                     seed=seed, repeat=repeat, gate=gates.get(seed),
                                     data_dir=raw, n_files=4, timed=True)
        if not np.array_equal(frame.qId, np.arange(len(a.ids))):
            raise ValueError("Timed Java batch changed the query order")
        _compare(frame, frames[n] if method == ARM else a.baseline(method, seed), name)
        for key in ("answers", "setup"):
            timing.pop(key)
        records.append(dict(dataset=dataset, nx=n, **timing))
        print(f"{dataset} {name} {timing['total_s']:.3f}s", flush=True)
    table = pd.DataFrame(records)
    table.to_csv(output / "timing.csv", index=False)
    return frames, table


def run_experiment(*, dataset, archive, histogram_dir, raw_dir, math3_path, output_dir,
                   repo_root, repeats=3):
    """Write a new, dataset-specific review ZIP. Use repeats=0 for accuracy only."""
    if dataset not in GRIDS or repeats not in (0, 3) or (repeats and not raw_dir):
        raise ValueError("Specify a known dataset and either 0 repeats or 3 with raw inputs")
    a = read_archive(archive, dataset)
    c = dict(runner.DEFAULTS, repo_root=str(Path(repo_root).resolve()),
             math3_path=str(Path(math3_path).resolve()), methods=runner.DIRECT_MATCHED_METHODS)
    hist_dir = Path(histogram_dir).resolve()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    raw = Path(raw_dir).resolve() if repeats else None
    with tempfile.TemporaryDirectory(prefix="less-merged-") as tmp:
        work = Path(tmp)
        payload = work / "payload"
        payload.mkdir()
        sources, root = _sources(a, hist_dir, payload)
        source_bytes = sum(r["source_bytes"] for r in sources)
        caps = {GATE: a.protocol["total_budget_bytes"], DIRECT: a.protocol["shape_metadata"]["auxiliary_bytes"]}
        targets, choices = plan(dataset, source_bytes, caps)
        print(f"{dataset}: rebuilding {len(targets)} ARM grids from frozen sources", flush=True)
        cp = _export(c, work, payload, targets)
        inventory = _inventory(a, hist_dir, work, payload, targets, source_bytes)
        pd.DataFrame(sources).to_csv(output / "sources.csv", index=False)
        pd.DataFrame(inventory).to_csv(output / "storage.csv", index=False)
        pd.DataFrame(choices).to_csv(output / "selection.csv", index=False)
        gates = _prepare_timing(a, hist_dir, raw, payload, root) if repeats else {}
        lock = dict(dataset=dataset, notebook25_sha256=a.sha256, selection=choices,
                    rule="maximum retained cells within the byte cap, full canonical or square",
                    epsilon=.25, delta=.05, repeats=repeats, raw_rows=a.protocol["shape_metadata"]["raw_rows"],
                    test_geometry_sha256=a.protocol["test_geometry_sha256"],
                    test_id_mapping_sha256=a.protocol["test_id_mapping_sha256"],
                    storage_sha256=runner._sha(output / "storage.csv"), math3_sha256=runner._sha(c["math3_path"]),
                    java=subprocess.run([c["java"], "-version"], capture_output=True, text=True, check=True).stderr,
                    frozen_utc=runner._now())
        runner._json(output / "protocol.json", lock)
        frames, timing = _evaluate(a, c, cp, work, payload, inventory, choices, gates, raw, repeats, output)

    from .less_merged_report import report
    report(a, frames, timing, inventory, choices, output)
    runner._json(output / "manifest.json", dict(
        status="complete", dataset=dataset, completed_utc=runner._now(), grids=len(frames),
        queries=len(a.ids), original_H_parity=True, exact_scan_verified=bool(repeats),
        timing="three shuffled eager-load JVM batches per treatment" if repeats else "not measured",
        files={p.name: runner._sha(p) for p in sorted(output.iterdir()) if p.is_file()}))
    result = output / f"{dataset}_less_merged_budget.zip"
    with ZipFile(result, "x", compression=ZIP_DEFLATED) as z:
        for p in sorted(output.iterdir()):
            if p != result and p.is_file():
                z.write(p, p.name)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=list(MEASURED), required=True)
    for name in ("archive", "histogram-dir", "math3-path", "output-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--raw-dir")
    parser.add_argument("--repo-root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--repeats", type=int, choices=[0, 3], default=3)
    print(run_experiment(**vars(parser.parse_args())))
