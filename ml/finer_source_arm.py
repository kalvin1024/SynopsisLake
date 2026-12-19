"""Experiment: finer per-file histograms at Source Shape's storage, read file by file and merged through ARM.

Question (reviewer): Source Shape gives most source cells three 2x2 child counts, which looks like a per-file
histogram twice as fine per side. If the lake spent the same bytes on finer per-file histograms, would their
answers be as good? Two readings of the same finer histograms:
  * file-by-file sum, no ARM: each source histogram estimates its part of the query (uniform within cells) and the
    estimates are added, as Source Shape's direct answer R is. Storage is the four source histograms only, compared
    with R's bytes (cap - H - gate). The logger already writes this sum for every query (rows.csv, srcSumEst);
    it is checked here against an independent Python sum of the logger's src_*.txt histograms.
  * merged through ARM, as below. At full retention (no cells merged) ARM's answer equals the file-by-file sum:
    splitting a cell uniformly and adding the pieces gives the cell's uniform estimate. The run records the
    largest gap for every unmerged target.

For each scale f, every source histogram gets floor(f * native resolution) cells per side. The unchanged Java
logger (sigspatial25.ErrorPredictionLogExp, default mode like the team's ml_xy job) builds them from the raw points
and ARM-merges them to a square target resolution T. Storage is charged like Source Shape's: the source histograms
and the merged histogram in the SLHIST01 codec (24 + 8*(nx+ny+2+nx*ny) bytes each), plus 24 gate bytes when gated.

Targets per scale, fixed before any eastern label is read:
  * T = H's resolution: the merged histogram keeps H's size, so finer sources spend SS's per-file bytes.
  * T = largest square merge whose total fits the cap (the unmerged canonical grid if that fits).
  * unmerged canonical grid, ignoring the cap ("ceiling": merging and merged storage are free).
Scales: native (1x), 1.5x, 2x, and the largest scale whose sources fit SS's per-file bytes (cap - H - gate).

Every row is evaluated on notebook 24's 2,000 fresh eastern queries. "No gate" accepts every answer. The optional
count-interval gate is notebook 23's fine-direct score applied to the fractional ARM cells (a heuristic, not a
bound; unlike region_budget_histogram.query_interval, a zero answer scores 0 even when touched cells hold mass);
its cutoff uses only western calibration queries, per seed, with the team's choose_cutoff rule.
Entry point: ml/notebooks/27_finer_source_arm.py. Results and reading: docs/finer_source_arm.md.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import features
from . import region_budget_comparison as rb

GATE_BYTES = rb.GATE_BYTES
EPS, DELTA = 0.25, 0.05
EXPECTED_H_NO_GATE_VIOLATIONS = {"authors_range": 1027, "europe_range": 683}   # paper's region-budget table


def slhist_bytes(nx, ny):
    return 24 + 8 * (nx + ny + 2 + nx * ny)


def scaled(base, f):
    return [int(math.floor(f * r + 1e-9)) for r in base]


def sources_bytes(res):
    return sum(slhist_bytes(r, r) for r in res)


# ------------------------------------------------------------------------------------------ Java
def compile_logger(repo_root, math3_path, javac="javac", build_root="/tmp/finer-source-arm-build"):
    source = Path(repo_root) / "SynopsisLake/src/main/java"
    digest = hashlib.sha256("".join(rb._sha(p) for p in sorted(source.rglob("*.java"))).encode()).hexdigest()[:16]
    classes = Path(build_root) / digest / "classes"
    if not (classes / "sigspatial25/ErrorPredictionLogExp.class").is_file():
        classes.mkdir(parents=True, exist_ok=True)
        cmd = [javac, "-nowarn", "-source", "8", "-target", "8", "-cp", str(math3_path), "-sourcepath", str(source),
               "-d", str(classes), str(source / "sigspatial25/ErrorPredictionLogExp.java")]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("javac failed:\n" + r.stdout[-3000:] + r.stderr[-3000:])
    return f"{classes}:{math3_path}"


def plain_raw_dir(raw_paths, work):
    """The logger reads <dir>/<i>.csv; decompress any .csv.gz inputs to local disk once."""
    raw_paths = [Path(p) for p in raw_paths]
    if all(p.suffix == ".csv" for p in raw_paths) and len({p.parent for p in raw_paths}) == 1:
        return str(raw_paths[0].parent)
    target = Path(work) / "raw"
    target.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(raw_paths):
        out = target / f"{i}.csv"
        if out.is_file():
            continue
        if p.suffix == ".gz":
            with gzip.open(p, "rb") as src, out.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 24)
        else:
            out.symlink_to(p)
    return str(target)


def run_logger(classpath, raw_dir, n_files, res, query_file, out, end, step, java="java", xmx="16g"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [java, f"-Xmx{xmx}", "-cp", classpath, "sigspatial25.ErrorPredictionLogExp", "-dataDir", str(raw_dir) + "/",
           "-numFile", str(n_files), "-srcRes", ",".join(map(str, res)), "-queryFile", str(query_file),
           "-outDir", str(out) + "/", "-end", str(end), "-step", str(step),
           "-reproduceAuthors", "false", "-fixStride", "false"]
    started = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    (out / "logger.log").write_text(" ".join(cmd) + "\n" + r.stdout + r.stderr)
    if r.returncode:
        raise RuntimeError(f"logger failed ({out}):\n" + r.stderr[-3000:])
    line = next(l for l in r.stdout.splitlines() if l.startswith("canonical resolution"))
    lon, lat = (int(v) for v in line.split("=")[1].split("x"))
    return lon, lat, time.perf_counter() - started


# ------------------------------------------------------------------------------------------ scoring
def interval_score(hist, q, answer):
    """notebook 23's fine-direct count-interval score, allowing fractional ARM cell counts."""
    _, bx, by, counts = hist
    if q[1] < bx[0] or q[0] > bx[-1] or q[3] < by[0] or q[2] > by[-1]:
        return 0.
    i0 = max(0, int(np.searchsorted(bx, q[0], "left")) - 1)
    i1 = min(len(bx) - 1, int(np.searchsorted(bx, q[1], "right")))
    j0 = max(0, int(np.searchsorted(by, q[2], "left")) - 1)
    j1 = min(len(by) - 1, int(np.searchsorted(by, q[3], "right")))
    sub = counts[i0:i1, j0:j1]
    left, right, bottom, top = bx[i0:i1], bx[i0 + 1:i1 + 1], by[j0:j1], by[j0 + 1:j1 + 1]
    full = np.ix_((q[0] <= left) & (right <= q[1]), (q[2] <= bottom) & (top <= q[3]))
    lower, upper = float(sub[full].sum()), float(sub.sum())
    a = max(lower, min(upper, answer))
    if lower > 0:
        return max((a - lower) / lower, (upper - a) / upper)
    return math.inf if a > 0 else 0.


def source_sum(hists, q):
    """Read each source histogram on its own (points uniform within a cell) and add the estimates: no ARM."""
    total = 0.
    for _, bx, by, counts in hists:
        i0, i1, fx = features._overlap(bx, q[0], q[1])
        j0, j1, fy = features._overlap(by, q[2], q[3])
        total += float(fx @ counts[i0:i1 + 1, j0:j1 + 1] @ fy)
    return total


def evaluate_file_sum(out, cohort, gt, geometry, local_ids, rtol=1e-9):
    """No-ARM row: the logger's srcSumEst (identical at every merged size), checked against source_sum()."""
    rows = pd.read_csv(Path(out) / "rows.csv", usecols=["lonRes", "qId", "srcSumEst"])
    spread = float(rows.groupby("qId").srcSumEst.agg(lambda v: v.max() - v.min()).max())
    est = rows[rows.lonRes.eq(rows.lonRes.iloc[0])].set_index("qId").srcSumEst
    test = np.asarray(cohort["test"])
    answers = est.loc[[local_ids[i] for i in test]].to_numpy(float)
    hists = [features.load_hist(p) for p in sorted(Path(out).glob("src_*.txt"))]
    python = np.array([source_sum(hists, geometry[i]) for i in test])
    gap = float(np.max(np.abs(python - answers) / np.maximum(1., np.abs(answers))))
    if spread > 0 or gap > rtol:
        raise RuntimeError(f"file-by-file sum check failed in {out}: spread {spread}, Python-Java gap {gap}")
    err = rb.relative_error(answers, gt[test])
    return dict(merged="none (file-by-file sum)", merge_rate=float("nan"), merged_bytes=0,
                mean_rel_err=float(np.mean(err)), median_rel_err=float(np.median(err)),
                no_gate_violations=int((err > EPS).sum()), no_gate_risk=float((err > EPS).mean() * 100),
                arm_file="", python_java_gap=gap), pd.Series(answers, index=test)


def evaluate(out, lonres, cohort, gt, geometry, local_ids, gated=True):
    """Rows for one logger output at merged resolution lonres. local_ids maps source qId -> logger qId."""
    rows = pd.read_csv(Path(out) / "rows.csv", usecols=["lonRes", "qId", "est"])
    est = rows[rows.lonRes.eq(lonres)].set_index("qId").est
    arm = next(p for p in Path(out).glob("arm_*.txt") if int(p.stem.split("_")[1]) == lonres)
    hist = features.load_hist(arm)
    test = np.asarray(cohort["test"])
    answers = lambda ids: est.loc[[local_ids[i] for i in ids]].to_numpy(float)  # noqa: E731
    err = rb.relative_error(answers(test), gt[test])
    result = dict(merged=f"{hist[3].shape[0]}x{hist[3].shape[1]}", merge_rate=float(hist[0]),
                  merged_bytes=slhist_bytes(*hist[3].shape), mean_rel_err=float(np.mean(err)),
                  median_rel_err=float(np.median(err)),
                  no_gate_violations=int((err > EPS).sum()), no_gate_risk=float((err > EPS).mean() * 100),
                  arm_file=str(arm))
    if gated:
        score = lambda ids: np.array([interval_score(hist, geometry[i], a) for i, a in zip(ids, answers(ids))])  # noqa: E731
        s_test = score(test)
        acc, bad = [], []
        for cal in cohort["cal"].values():
            cut = rb.choose_cutoff(score(cal), rb.relative_error(answers(cal), gt[cal]), EPS, DELTA)
            a = s_test <= cut
            acc.append(int(a.sum()))
            bad.append(int((a & (err > EPS)).sum()))
        risks = [b / x * 100 for b, x in zip(bad, acc) if x]
        result.update(gate_accepted=f"{min(acc)}-{max(acc)}", gate_violations=f"{min(bad)}-{max(bad)}",
                      gate_coverage=float(np.mean(acc) / len(test) * 100),
                      gate_risk=float(np.mean(risks)) if risks else float("nan"))
    return result


# ------------------------------------------------------------------------------------------ cohort
def cohort_from_lineage(entry, members, seeds=(0, 1, 2), calibration_fraction=2 / 7, n_cal=0):
    cal = {}
    for seed in seeds:
        roles = rb.source_roles(members, seed, calibration_fraction)
        cal[seed] = rb._select(roles.loc[roles.split.eq("calibration"), "qId"], n_cal, seed + 913)
    return dict(test=np.asarray(entry["test_ids"], int), cal=cal, cut=entry["region_cut"])


def rebuild_cohort(query_file, n_test=2000, seeds=(0, 1, 2), calibration_fraction=2 / 7, n_cal=0, cut=None):
    """Same rules without the archive (local checks). The H no-gate count then confirms the IDs."""
    from .region_budget_matched_inputs import _fresh_test_ids
    members, cut = rb.region_memberships(rb._read_geometry(query_file), cut)
    east = members.loc[members.region.eq("east"), "qId"]
    fresh = _fresh_test_ids(members, rb._select(east, n_test, 90127), n_test)
    entry = dict(test_ids=fresh, region_cut=cut)
    return cohort_from_lineage(entry, members, seeds, calibration_fraction, n_cal), members


# ------------------------------------------------------------------------------------------ one dataset
def run_dataset(item, cohort, cap, classpath, work, *, java="java", xmx="16g", configs=None, gated=True, log=print):
    """item: notebook 24's _dataset_inputs() dict (run_dir sources, H_path, raw_paths, queries_file)."""
    work = Path(work) / item["dataset"]
    work.mkdir(parents=True, exist_ok=True)
    query_file = Path(item["queries_file"])
    lines = query_file.read_text().splitlines()
    geometry = pd.read_csv(query_file, header=None, usecols=[0, 1, 2, 3]).to_numpy(float)
    gt = pd.read_csv(query_file, header=None, usecols=[4]).iloc[:, 0].to_numpy(float)
    needed = sorted(set(np.asarray(cohort["test"]).tolist()).union(*[set(v.tolist()) for v in cohort["cal"].values()]))
    subset = work / "queries_subset-Ans.csv"
    subset.write_text("\n".join(lines[i] for i in needed) + "\n")
    local_ids = {q: i for i, q in enumerate(needed)}

    base = [features.load_hist(p)[3].shape[0] for p in item["sources"]]
    for p in item["sources"]:
        nx, ny = features.load_hist(p)[3].shape
        if nx != ny:
            raise ValueError(f"expected square source histograms, got {nx}x{ny} in {p}")
    H = features.load_hist(item["H_path"])
    t_h = H[3].shape[0]
    h_bytes = slhist_bytes(*H[3].shape)
    per_file_cap = cap - h_bytes - GATE_BYTES
    f_ss = max(f / 100 for f in range(100, 500) if sources_bytes(scaled(base, f / 100)) <= per_file_cap)
    raw_dir = plain_raw_dir(item["raw_paths"], work)
    n_files = len(item["sources"])
    log(f"{item['dataset']}: native sources {base}, H {t_h}x{H[3].shape[1]} ({h_bytes:,} B), cap {cap:,} B, "
        f"SS per-file bytes {per_file_cap:,} -> scale x{f_ss:.2f}; {len(needed):,} queries logged")

    plan = {"native": 1.0, "x1.5": 1.5, "x2": 2.0, f"x{f_ss:.2f}": f_ss}
    if configs:                                   # e.g. ["native", "x2", "ss"]; "ss" = the SS per-file-bytes scale
        keep = {c.strip().lower() for c in configs if c.strip()}
        plan = {k: v for k, v in plan.items() if k in keep or ("ss" in keep and k == f"x{f_ss:.2f}")}
    results = []
    test = np.asarray(cohort["test"])
    answers = pd.DataFrame({"qId": test, "exact": gt[test]})
    for name, f in plan.items():
        res = scaled(base, f)
        sb = sources_bytes(res)
        lon, lat, secs = run_logger(classpath, raw_dir, n_files, res, subset, work / f"{name}_probe", 10 ** 6, 1,
                                    java, xmx)
        fits_unmerged = sb + slhist_bytes(lon, lat) + GATE_BYTES <= cap
        t_fit = lon if fits_unmerged else max(t for t in range(2, lon + 1) if sb + slhist_bytes(t, t) + GATE_BYTES <= cap)
        targets = [("merged to H's size", t_h)] if t_h < lon else []
        targets.append(("largest merge within cap", t_fit))
        if name != "native" and f in (2.0, f_ss) and not fits_unmerged:
            targets.append(("unmerged, ignoring cap (ceiling)", lon))
        for k, (label, t) in enumerate(targets):
            out = work / f"{name}_T{t}"
            if not (out / "rows.csv").is_file():
                run_logger(classpath, raw_dir, n_files, res, subset, out, t, max(1, lon - t), java, xmx)
            if k == 0:                            # the file-by-file sum does not depend on the merged size
                r, per_query = evaluate_file_sum(out, cohort, gt, geometry, local_ids)
                answers[f"file_sum_{name}"] = per_query.to_numpy()
                results.append(dict(dataset=item["dataset"], scale=name, source_res="/".join(map(str, res)),
                                    target="file-by-file sum, no ARM", source_bytes=sb, **r, total_bytes_no_gate=sb,
                                    within_cap=sb <= cap, r_bytes=per_file_cap, within_r_bytes=sb <= per_file_cap,
                                    cap=cap))
                log(f"  {name:>7} sources {sb:>10,} B | {'file-by-file sum, no ARM':<33} {'none':>9} | "
                    f"no gate: {r['no_gate_violations']:>4} of {len(test)} above 25% ({r['no_gate_risk']:.2f}%), "
                    f"median error {r['median_rel_err'] * 100:.2f}% | within R's {per_file_cap:,} B: "
                    f"{sb <= per_file_cap} | Python check gap {r['python_java_gap']:.1e}")
            r = evaluate(out, t, cohort, gt, geometry, local_ids, gated=gated and "ceiling" not in label)
            if t == lon:                          # full retention: ARM's answer should equal the file-by-file sum
                logged = pd.read_csv(out / "rows.csv", usecols=["lonRes", "est", "srcSumEst"])
                logged = logged[logged.lonRes.eq(t)]
                r["full_retention_vs_file_sum_gap"] = float(
                    ((logged.est - logged.srcSumEst).abs() / logged.srcSumEst.abs().clip(lower=1)).max())
                log(f"  check: ARM at full retention vs file-by-file sum, largest relative gap over "
                    f"{len(logged):,} logged queries: {r['full_retention_vs_file_sum_gap']:.1e}")
            total = sb + r["merged_bytes"]
            row = dict(dataset=item["dataset"], scale=name, source_res="/".join(map(str, res)), target=label,
                       source_bytes=sb, **r, total_bytes_no_gate=total, within_cap=total + GATE_BYTES <= cap,
                       r_bytes=per_file_cap, cap=cap)
            results.append(row)
            log(f"  {name:>7} sources {sb:>10,} B | {label:<33} {r['merged']:>9} | "
                f"no gate: {r['no_gate_violations']:>4} of {len(cohort['test'])} above 25% "
                f"({r['no_gate_risk']:.2f}%)" + (f" | gate cov {r['gate_coverage']:.2f}% risk {r['gate_risk']:.2f}%"
                                               if 'gate_coverage' in r else ""))
            if name == "native" and t == t_h:
                expected = EXPECTED_H_NO_GATE_VIOLATIONS.get(item["dataset"])
                same = np.array_equal(features.load_hist(r["arm_file"])[3], H[3])
                log(f"  check: rebuilt H equals run_dir H: {same}; no-gate violations {r['no_gate_violations']} "
                    f"(paper: {expected})")
                if not same or (expected is not None and r["no_gate_violations"] != expected):
                    raise RuntimeError("Rebuilt H or the test cohort does not match the paper's run; stop here.")
    answers.to_csv(work / "file_sum_answers.csv", index=False)
    return pd.DataFrame(results)


def paper_rows(table):
    """Compact rows in the paper's table style (no-gate rows; gated rows only where coverage > 0)."""
    out = []
    for r in table.itertuples():
        scale = "native" if r.scale == "native" else f"{r.scale} finer"
        how = r.target if r.target.startswith("file-by-file") else f"ARM {r.target}"
        out.append(dict(Dataset=r.dataset, Method=f"Per-file histograms {scale} ({r.source_res}), {how}",
                        Bytes=f"{r.total_bytes_no_gate:,}", Merged=r.merged, Accepted=2000,
                        Violations=r.no_gate_violations, **{"Cov. (%)": 100.0, "Risk (%)": round(r.no_gate_risk, 2),
                                                            "Median error (%)": round(r.median_rel_err * 100, 2)},
                        Within_cap=r.within_cap))
    return pd.DataFrame(out)


def save(table, folder, work=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for dataset in table.dataset.unique() if work else ():
        per_query = Path(work) / dataset / "file_sum_answers.csv"
        if per_query.is_file():
            shutil.copy(per_query, folder / f"{dataset}_file_sum_answers.csv")
    table.to_csv(folder / "finer_source_arm_results.csv", index=False)
    paper_rows(table).to_csv(folder / "finer_source_arm_paper_rows.csv", index=False)
    (folder / "README.json").write_text(json.dumps(dict(
        question="finer per-file histograms at Source Shape storage, read file by file (no ARM) and merged "
                 "through ARM, held-out east",
        epsilon=EPS, delta=DELTA, storage="SLHIST01 source histograms (+ merged histogram for ARM rows, +24 gate bytes when gated); "
                "file-by-file rows are compared with R's bytes (cap - H - gate)",
        labels="eastern labels only for evaluation; gate cutoffs from western calibration IDs"), indent=1))
    return folder
