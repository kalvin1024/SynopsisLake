"""Notebook 26 reporting. Candidate errors precede any exact fallback."""

import numpy as np
import pandas as pd

from .region_budget_comparison import relative_error


def _errors(errors):
    if np.isnan(errors).all():
        return dict(mean_error=np.nan, median_error=np.nan, p95_error=np.nan, p99_error=np.nan)
    if np.isnan(errors).any():
        raise ValueError("Missing estimator output")
    # Avoid inf - inf when interpolating a quantile in a zero-count tail.
    ordered = np.sort(errors)

    def quantile(q):
        index = (len(ordered) - 1) * q
        if np.isinf(ordered[int(np.ceil(index))]):
            return np.inf
        return np.quantile(ordered, q)

    return dict(mean_error=errors.mean(), median_error=quantile(.5),
                p95_error=quantile(.95), p99_error=quantile(.99))


def metrics(frame, truth):
    accepted = frame.fromSynopsis.to_numpy(bool)
    candidate = relative_error(frame.candidate, truth)
    final = relative_error(frame.answer, truth)
    bad = accepted & (candidate > .25)
    if not np.array_equal(final > .25, bad):
        raise ValueError("Violation counts disagree after fallback")
    return dict(queries=len(truth), accepted=int(accepted.sum()), violations=int(bad.sum()),
                coverage=accepted.mean(), risk=bad.sum()/accepted.sum() if accepted.any() else np.nan,
                final_violation_fraction=bad.mean(), **_errors(candidate))


def _batch(timing, method, n=None, seed=None):
    if timing.empty:
        return np.nan
    rows = timing[timing.method == method]
    if n is not None:
        rows = rows[rows.nx == n]
    if seed is not None:
        rows = rows[rows.seed == seed]
    if sorted(rows.repeat) != [0, 1, 2] or not (rows.total_s > 0).all():
        raise ValueError(f"Incomplete timing for {method} {n} {seed}")
    return rows.total_s.median()


def paired(arm, other, truth):
    """Compare final answers on the same queries, including any exact replacements."""
    left = relative_error(arm.answer, truth)
    right = relative_error(other.answer, truth)
    a, b = left > .25, right > .25
    return dict(arm_lower=(left < right).sum(), tied=(left == right).sum(), arm_higher=(left > right).sum(),
                both_bad=(a & b).sum(), arm_only_bad=(a & ~b).sum(), reference_only_bad=(~a & b).sum(),
                neither_bad=(~a & ~b).sum())


def _tex(comparison, output):
    def number(value, factor=1):
        return "--" if pd.isna(value) else f"{value * factor:.2f}"

    lines = [r"% Candidate errors precede fallback. Risk is conditional on acceptance.",
             r"% Gate rows average three seeds. Batch times use within-run repeat medians.",
             r"\begin{tabular}{lrrrrr}", r"\hline",
             r"Method & Bytes & Cov. (\%) & Risk (\%) & Med. err. (\%) & Batch (s) \\", r"\hline"]
    for row in comparison.itertuples():
        lines.append(" & ".join([row.label.replace("×", r"$\times$"), f"{row.used_bytes:,.0f}",
                                 number(row.coverage, 100), number(row.risk, 100),
                                 number(row.median_error, 100), number(row.batch_median_s)]) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}"])
    (output / "comparison.tex").write_text("\n".join(lines) + "\n")


def report(a, frames, timing, inventory, choices, output):
    dataset = a.preparation["dataset"]
    reference = next(r for r in inventory if r["original_H"])
    original = reference["nx"]
    selected = {s["nx"] for s in choices}
    rows, queries, sweep, pairs = [], [], [], []

    def collect(frame, method, label, size, seed=None, grid=None, timed=True):
        n = None if grid is None else grid["nx"]
        seconds = _batch(timing, method, n, seed) if timed else np.nan
        if method == "source_shape":
            grid = reference
        identity = dict(dataset=dataset, method=method, label=label,
                        seed=np.nan if seed is None else seed,
                        nx=np.nan if grid is None else grid["nx"],
                        ny=np.nan if grid is None else grid["ny"],
                        merge_rate=np.nan if grid is None else grid["merge_rate"])
        queries.append(pd.DataFrame(dict(**identity, source_qId=a.ids, truth=a.truth,
                                         candidate=frame.candidate.to_numpy(), answer=frame.answer.to_numpy(),
                                         accepted=frame.fromSynopsis.to_numpy(),
                                         candidate_error=relative_error(frame.candidate, a.truth),
                                         returned_error=relative_error(frame.answer, a.truth))))
        return dict(**identity, used_bytes=size, **metrics(frame, a.truth), batch_median_s=seconds)

    for grid in inventory:
        n = grid["nx"]
        row = collect(frames[n], "arm_direct", f"ARM {n}×{grid['ny']}", grid["merged_bytes"],
                      grid=grid, timed=n in selected or n == original)
        sweep.append(dict(**row, source_bytes=grid["source_bytes"], total_bytes=grid["total_bytes"],
                          selected=n in selected))
        if n == original:
            rows.append(row)
        for choice in choices:
            if choice["nx"] == n:
                label = f"{row['label']} ({choice['accounting']})"
                # One estimator can qualify under multiple budgets. Only show
                # each distinct storage policy and resolution once in the table.
                if not any(r["label"] == label for r in rows):
                    rows.append(dict(row, label=label, used_bytes=choice["used_bytes"]))
        if n in selected:
            for method, seed in [("arm_direct", None), ("source_shape_direct", None),
                                 ("fine_direct_no_gate", None)] + [("source_shape", s) for s in range(3)]:
                pairs.append(dict(dataset=dataset, nx=n, ny=grid["ny"], reference=method, seed=seed,
                                  **paired(frames[n], a.baseline(method, seed), a.truth)))

    names = {"source_shape": "H with SS gate", "source_shape_direct": "SS direct",
             "fine_direct_no_gate": "Fine grid direct", "exact": "Always exact"}
    for method, label in names.items():
        size = int(a.summary.loc[a.summary.method == method, "used_bytes"].iloc[0])
        for seed in ([0, 1, 2] if method == "source_shape" else [None]):
            row = collect(a.baseline(method, seed), method, label, size, seed=seed)
            rows.append(row)

    detail = pd.DataFrame(rows)
    comparison = detail.drop(columns="seed").groupby(
        ["dataset", "method", "label"], sort=False, as_index=False).mean()
    for column in ("used_bytes", "queries", "nx", "ny"):
        comparison[column] = comparison[column].astype("Int64")
    for column in ("accepted", "violations"):
        bounds = detail.groupby("label")[column]
        comparison[column + "_min"] = comparison.label.map(bounds.min())
        comparison[column + "_max"] = comparison.label.map(bounds.max())
    exact = comparison.loc[comparison.method == "exact", "batch_median_s"].item()
    comparison["seconds_saved_vs_exact"] = exact - comparison.batch_median_s
    for name, frame in (("comparison", comparison), ("per_seed", detail), ("sweep", pd.DataFrame(sweep)),
                        ("per_query", pd.concat(queries, ignore_index=True)), ("paired", pd.DataFrame(pairs))):
        frame.to_csv(output / f"{name}.csv", index=False)
    _tex(comparison, output)
    _figure(pd.DataFrame(sweep), comparison, output)


def _figure(sweep, comparison, output):
    """Both panels use the same ARM points. The extra source charge changes only storage."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(9.4, 3.65), facecolor="white")
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=.078, bottom=.19, right=.976, top=.72, wspace=.26)
    name = "Authors’ Range" if sweep.dataset.iloc[0] == "authors_range" else "Europe"
    ink, navy, blue, gold, green = "#183045", "#253f7e", "#4498ba", "#c45b21", "#007661"
    fig.text(.033, .928, f"{name}   /   ARM cell retention", fontsize=13, weight="bold", color=ink)
    axis_scale = 1000 if name != "Europe" else 1000000
    unit = "kB" if axis_scale == 1000 else "MB"
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="y", linewidth=.6, color="#dce3e9")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#bac9d6")
        ax.tick_params(length=0, labelsize=8, colors=ink, pad=4)
    for key, label, color, marker in (("used_bytes", "ARM alone", navy, "o"),
                                       ("total_bytes", "ARM + four sources", blue, "s")):
        cost = sweep[key] / axis_scale
        style = dict(label=label, color=color, lw=1.35, marker=marker, ms=3)
        left.plot(sweep.merge_rate, cost, **style)
        right.plot(cost, sweep.risk, **style)
    gated = comparison[comparison.method == "source_shape"].iloc[0]
    left.axhline(gated.used_bytes / axis_scale, color="#566371", lw=1.3, ls="--", label="SS gate budget")
    for method, label, color, marker in [("source_shape_direct", "SS direct", green, "D"),
                                         ("fine_direct_no_gate", "Fine grid direct", gold, "^")]:
        r = comparison[comparison.method == method].iloc[0]
        right.plot(r.used_bytes / axis_scale, r.risk, color=color, marker=marker, ls="none", ms=6, label=label)
    right.axhline(.05, color="#566371", lw=1.3, ls=":", label="5% target")
    left.set(xlim=(0, 1.025), ylim=(0, None), xticks=np.arange(0, 1.01, .2))
    left.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.set_xlabel("Canonical cells retained", fontsize=9, color=ink, labelpad=6)
    right.set_xlim(left=0)
    right.set_ylim(bottom=-.025)
    right.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    right.set_xlabel(f"Serialized storage ({unit})", fontsize=9, color=ink, labelpad=6)
    for ax, label in ((left, f"Serialized storage ({unit})"), (right, "Error above 25% at full coverage")):
        ax.set_title(label, fontsize=10, loc="left", weight="bold", color=ink, pad=8)
    handles = left.get_legend_handles_labels()[0] + right.get_legend_handles_labels()[0][2:]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .916), ncol=6,
               columnspacing=1.55, frameon=False, fontsize=8, labelcolor=ink)
    fig.savefig(output / "retention.png", dpi=180)
    fig.savefig(output / "retention.pdf")
