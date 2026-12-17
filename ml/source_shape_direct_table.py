"""Render the matched-storage comparison aggregate as a LaTeX table."""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation
from pathlib import Path


DATASETS = {
    "authors_range": "Authors' Range",
    "europe_range": "Europe",
}

METHODS = {
    "exact": "Always Exact",
    "arm_direct": "ARM Direct",
    "source_shape": "Source Shape Gate",
    "source_shape_direct": "Source Shape Direct",
    "source_shape_direct_gate": "Source Shape Direct + Gate",
    "fine_direct_no_gate": "Fine Grid Direct",
    "fine_direct": "Fine Grid Direct + Gate",
    "fine_reference": "Fine Grid Reference",
}

FIELDS = (
    "storage_bytes",
    "accepted_count",
    "violation_count",
    "coverage_pct",
    "violation_pct",
    "raw_median_relative_error",
    "batch_time_s",
    "time_saved_s",
)

COUNT_FIELDS = {"storage_bytes", "accepted_count", "violation_count"}

LATEX_ESCAPE = str.maketrans({
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "\\": r"\textbackslash{}",
})


def numeric_cell(text: str, *, count: bool = False, fraction: bool = False) -> str:
    value = text.strip()
    if value.lower() in {"", "n/a", "na", "none"}:
        return "N/A"
    amount = Decimal(value)
    if fraction and amount.is_infinite() and amount > 0:
        return r"$\infty$"
    if not amount.is_finite():
        return "N/A"
    if fraction:
        amount *= 100
    places = 0 if count and amount == amount.to_integral_value() else 2
    return format(amount, f",.{places}f")


def render_table(aggregate_csv: Path, evidence: str) -> str:
    """Format one aggregate row for each observed dataset and method."""
    evidence = " ".join(evidence.split())
    if not evidence:
        raise ValueError("A data provenance label is required.")
    with aggregate_csv.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = {"dataset", "method", *FIELDS} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Aggregate CSV is missing columns: {', '.join(sorted(missing))}")
        rows = {}
        for row in reader:
            dataset, method = row["dataset"], row["method"]
            if not dataset or not method or (dataset, method) in rows:
                raise ValueError(
                    f"Expected one aggregate row per dataset and method at line {reader.line_num}."
                )
            if any(row[field] is None for field in FIELDS):
                raise ValueError(f"Incomplete aggregate CSV row at line {reader.line_num}.")
            try:
                rows[dataset, method] = [
                    numeric_cell(
                        row[field],
                        count=field in COUNT_FIELDS,
                        fraction=field == "raw_median_relative_error",
                    )
                    for field in FIELDS
                ]
            except InvalidOperation as error:
                raise ValueError(f"Invalid numeric value at CSV line {reader.line_num}.") from error
    if not rows:
        raise ValueError("Aggregate CSV has no result rows.")

    datasets = [*DATASETS, *sorted({dataset for dataset, _ in rows} - DATASETS.keys())]
    methods = [*METHODS, *sorted({method for _, method in rows} - METHODS.keys())]
    lines = [
        "% Requires \\usepackage{booktabs,graphicx}.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Matched-storage range-count comparison (\emph{"
        + evidence.translate(LATEX_ESCAPE)
        + r"}). Storage is measured in serialized synopsis bytes."
        + r" Values for calibrated methods are averaged across seeds where defined."
        + r" Risk is measured over accepted approximate answers."
        + r" Median relative error uses raw candidate estimates before exact fallback."
        + r" N/A denotes an undefined or unmeasured value.}",
        r"\label{tab:source-shape-direct}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}llrrrrrrrr@{}}",
        r"\toprule",
        r"Dataset & Method & Bytes & Accepted & Violations &",
        r"\shortstack[r]{Coverage\\(\%)} & \shortstack[r]{Risk\\(\%)} &",
        r"\shortstack[r]{Median rel.\\error (\%)} & \shortstack[r]{Batch\\time (s)} &",
        r"\shortstack[r]{Time\\saved (s)} \\",
        r"\midrule",
    ]
    seen_dataset = False
    for dataset in datasets:
        dataset_methods = [method for method in methods if (dataset, method) in rows]
        if not dataset_methods:
            continue
        if seen_dataset:
            lines.append(r"\addlinespace")
        dataset_name = DATASETS.get(dataset, dataset).translate(LATEX_ESCAPE)
        for index, method in enumerate(dataset_methods):
            method_name = METHODS.get(method, method).translate(LATEX_ESCAPE)
            cells = [dataset_name if index == 0 else "", method_name, *rows[dataset, method]]
            lines.append(" & ".join(cells) + r" \\")
        seen_dataset = True
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aggregate_csv", type=Path, help="Aggregate CSV from the offline analysis.")
    parser.add_argument("--output", type=Path, required=True, help="Path for the new TeX table.")
    parser.add_argument("--evidence", required=True, help="Data provenance shown in the caption.")
    args = parser.parse_args()
    try:
        table = render_table(args.aggregate_csv, args.evidence)
        with args.output.open("x", encoding="utf-8") as destination:
            destination.write(table)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
