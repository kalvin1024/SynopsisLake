# Returning the Source Shape count directly

## Notebook 25 results

We tested whether the per-file Source Shape estimate could answer range counts directly on two matched-budget eastern holdouts. At full coverage, Source Shape exceeded 25% relative error on 18 of 2,000 Authors’ Range queries (0.90%) and 0 of 2,000 Europe queries. The direct fine grid had 86 and 9 violations. Source Shape used 13.4% and 16.6% fewer bytes than the direct fine grid, with batch times 8.8% and 6.7% longer. Calibrating the ARM–Source Shape disagreement against Source Shape’s own errors prevented no violations. These results support returning the per-file estimate directly when accuracy and storage take priority. Both direct estimators met the observed 5% target. A new region could behave differently.

[Notebook 25](../../ml/notebooks/25_ss_direct_region_budget.py) extends the [Notebook 23 and 24 protocol](../region_budget_comparison.md). The [LaTeX table](comparison.tex) covers all eight methods. The [aggregate](aggregate.csv), [per-seed](per_seed.csv) and [per-repeat](repeats.csv) data retain unrounded measurements.

![Share of queries exceeding each relative error tolerance for the three ungated estimators. Source Shape has the lowest violation rate at 25% in both regions.](error_curves.png)

Each point is the fraction of the 2,000 test queries whose absolute relative error exceeds the horizontal-axis value. The dots mark 25%, the prespecified threshold.

## Experimental design

The comparison concerns the frozen Source Shape storage ceilings. Each dataset has a fixed cohort of 2,000 whole-east queries, disjoint from the earlier Notebook 23 sample. Each method sees the same ordered queries and exact counts. Three western calibration seeds (0, 1 and 2) reuse that one eastern cohort. Each seed selects 4,910 western queries on Authors’ Range and 7,307 on Europe. The longitude cuts are −95.79076686644137 and 17.34087855. Crossing rectangles are excluded. The actual retained ARM cell ratios are 0.211035 and 0.193999. The common 8 MB comparison and the preliminary local reconstruction are excluded.

Let C denote the raw scan count, H the ARM merged estimate, R the Source Shape estimate and F the direct uniform fine-grid count. A violation means |estimate − C| / C > 0.25. For C = 0, error is zero for a zero estimate and positive infinity otherwise. Coverage counts approximate answers. Risk counts violations among accepted approximate answers only. It is undefined when no query is accepted. Always Exact returns C for every query and has zero approximate coverage. Exact fallback returns C for rejected queries. Raw error metrics include every candidate before fallback. Final error metrics include exact replacements.

The original Source Shape gate returns H on acceptance. The direct gate returns R. Both score |H − R| / max(R, 1). Each gate independently selects the largest complete prefix of finite western scores with at most 5% empirical violations, keeping score ties together and using errors of the estimate it returns. The fine-grid direct gate uses a count-interval bound and F errors. Fine Grid Reference uses a separately budgeted grid to assess H and returns H on acceptance. The remaining direct methods always accept. The runner freezes fits and summary representations before eastern evaluation. No target-based gate selection is part of these comparisons.

## Accuracy, storage and timing

Every row below has 100% approximate coverage. Errors are percentages. Batch times are medians of three measured 2,000-query JVM batches.

| Dataset | Answer | Mean | Median | P95 | P99 | Violations | Bytes | Batch (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Authors’ Range | H | 44.30 | 26.10 | 130.50 | 248.01 | 1,027 | 55,144 | 7.03 |
| Authors’ Range | F | 7.06 | 4.04 | 22.59 | 44.79 | 86 | 402,020 | 6.94 |
| Authors’ Range | R | 4.21 | 2.72 | 13.04 | 24.09 | 18 | 348,304 | 7.55 |
| Europe | H | 26.82 | 16.80 | 72.65 | 192.84 | 683 | 438,080 | 22.75 |
| Europe | F | 1.92 | 0.72 | 7.38 | 17.71 | 9 | 2,605,060 | 22.42 |
| Europe | R | 0.81 | 0.36 | 3.10 | 6.89 | 0 | 2,171,376 | 23.93 |

Compared with F, R reduced median relative error by 32.8% on Authors’ Range and 49.8% on Europe. The comparison uses unrounded values. R had lower absolute error on 1,339 and 1,459 queries. F had lower error on 659 and 541. Two Authors’ Range queries tied. On Authors’ Range, 14 queries violated for both methods, 4 only for R and 72 only for F. On Europe, 9 violated only for F.

R uses per-file source summaries plus the existing refinement packet. Those components take 108,064 + 240,240 bytes on Authors’ Range and 952,352 + 1,219,024 bytes on Europe. No shared global grid or merged H is needed to return R. Adding H and a 24-byte gate raises storage by 55,168 and 438,104 bytes to the respective ceilings of 403,472 and 2,609,480. The ungated method leaves this space unused. No summary receives extra capacity. Raw points are common input and excluded from synopsis bytes. Update and distributed construction costs remain unmeasured.

Always Exact took 46.27 s and 125.83 s. R saved 38.71 s and 101.90 s, with speedups of 6.13× and 5.26×. F was the faster ungated estimator. Each timed batch includes startup, summary loading, eager loading of raw data even for ungated methods, evaluation, actual fallback scans, output and Parquet conversion. Construction and calibration are separate. Three repeats and uncontrolled OS caches limit hardware and latency generalizations.

## What did the gate accomplish?

On Authors’ Range the disagreement score had eastern ROC AUC 0.984 for H violations and 0.533 for R violations. Only 18 R errors crossed the tolerance, so the latter ranking estimate has limited support. The R gate sent 4, 0 and 0 queries to scans across the seeds. It accepted all 18 violations each time. On Europe the gate sent 2, 3 and 2 queries to scans. R had no violations, so an ROC AUC for R errors is undefined. The original H-returning gate achieved 3.90% observed risk on Authors’ Range and 8.97% on Europe. A strong error ranking for H alone does not establish the transfer of a western threshold or its ability to detect R errors.

Each dataset has one held-out region. The exact baseline scans raw points without an index. R improves measured accuracy and uses fewer serialized bytes than F, with extra batch time. Both R and F meet 5% observed risk without gating. Zero observed violations cannot establish zero population risk. The findings concern this disagreement score. Other uncertainty scores remain separate research questions.

## Verification and provenance

Notebook 25 used Authors’ Range run `region-budget-20261217T140445-a02484c0` and Europe run `region-budget-20261217T115843-17699c94`. Authors’ Range recorded the matching Notebook 24 SHA-256 during execution. Europe had a blank matched archive field and was checked retrospectively. Within each dataset, Notebooks 24 and 25 have identical ordered test IDs, geometries, exact labels, calibration inputs, region splits and recorded source and grid hashes within each dataset. The Notebook 23 archive digest agrees across all four runs. The comparisons rely on recorded hashes for external payloads and raw files. This audit did not independently scan the original raw points.

Four Authors’ Range and three Europe gate hashes changed with differences below 1e-15 in thresholds. No acceptance differed in 44,190 and 65,763 common western cases, or in 18,000 common eastern method–seed cases per dataset. No eastern violation decision differed. The largest absolute final-answer differences were 1.46e-11 and 5.82e-11 counts. All four Notebook 25 analysis CSVs per dataset were reproduced byte for byte from the inner measurement archives using the experiment checkout. All times reported here come from Notebook 25 on Databricks with Java 17. See [verification.json](verification.json) for the archive and input digests.

## Reproduce the comparison

1. Use the outputs of [Notebook 23](../../ml/notebooks/23_region_budget_comparison.py) and [Notebook 24](../../ml/notebooks/24_ss_matched_region_budget.py). Keep the original query files, source exports, raw data and Commons Math JAR accessible to the Databricks notebook.
2. Run Notebook 25 separately with `dataset=authors_range` and `dataset=europe_range`. Set `prior_results_zip` to the Notebook 23 ZIP. For each dataset set `matched_results_zip` to the corresponding Notebook 24 ZIP before the configuration cell runs. Check the printed verification line. The historical Notebook 24 runs were `region-budget-20261126T171330-8eabc3bd` and `region-budget-20261126T162531-bc7a49fc`, respectively.
3. Save `region_budget_results.zip` and the sibling `direct_analysis/` from each new output directory. The ZIP holds the original measurements and protocol. The analysis directory includes the aggregate and seed tables, calibration records and per-query estimates, exact answers and decisions. Keep the raw review bundles in the experiment workspace because they contain workspace paths and individual records.

### Replay from measurements

From the repository root, point each variable at a completed Notebook 25 **inner** `region_budget_results.zip`. The output directories must be new. Replay reads recorded timings and recomputes metrics without launching new Java batches.

```bash
python -m ml.source_shape_direct_analysis --results "$AUTHORS_ZIP" --output replay/authors
python -m ml.source_shape_direct_analysis --results "$EUROPE_ZIP" --output replay/europe
python - <<'PYTHON'
from pathlib import Path
import pandas as pd

for name in ("aggregate", "per_seed"):
    frames = [pd.read_csv(Path("replay") / dataset / f"{name}.csv", float_precision="round_trip")
              for dataset in ("authors", "europe")]
    result = pd.concat(frames, ignore_index=True)
    if "seed" in result:
        result["seed"] = result.seed.astype("Int64")
    expected = pd.read_csv(f"docs/source_shape_direct/{name}.csv", float_precision="round_trip")
    if "seed" in expected:
        expected["seed"] = expected.seed.astype("Int64")
    pd.testing.assert_frame_equal(result, expected, check_dtype=False, atol=1e-10, rtol=0)
    result.to_csv(f"replay/{name}.csv", index=False)
PYTHON
python -m ml.source_shape_direct_table replay/aggregate.csv \
  --output replay/comparison.tex --evidence '2,000 eastern queries per dataset, 25% tolerance'
```

The equality checks refer to the archived measurements. Fresh runs will have different timings. The table uses `booktabs` and `graphicx`. Gated counts and metrics in the CSV and LaTeX table are means over defined seeds, so counts can be fractional. The PR gives the seed ranges. The `raw_` and `final_` relative error columns use fractions. Fields ending in `_pct` use percentages. Empty AUC and risk values are undefined. Seedless rows correspond to deterministic ungated methods and Always Exact.
