# Finer per-file histograms through ARM at Source Shape storage

Entry points:

- Databricks: `ml/notebooks/27_finer_source_arm.py` (`dataset` = `authors_range`, `europe_range` or `both`).
- Module: `ml/finer_source_arm.py`. Tests: `tests/test_finer_source_arm.py`.

## Question

Source Shape (SS) stores three 2×2 child counts for most source cells: 7,473 of the 8,064 cells on Authors' Range.
That resembles a per-file histogram twice as fine per side. If the lake spent the same bytes on finer per-file
histograms and kept ARM, would the merged answers be as good? Notebooks 25 and 26 (#23) answer the related questions
of returning the SS reference count directly and of retaining more ARM cells from the original per-file histograms.

## Method

- **Finer per-file histograms.** The unchanged logger `sigspatial25.ErrorPredictionLogExp` (default mode, as in the
  `ml_xy` job) builds each file's histogram from the raw points with `-srcRes` set to `floor(f × native resolution)`
  cells per side. No input files or Java code change.
- **Scales.** Native, 1.5×, 2×, and the largest scale whose four histograms fit SS's per-file bytes
  (cap − H − 24 gate bytes): 2.31× on Authors' Range, 1.93× on Europe.
- **ARM.** The same logger aligns the files onto their canonical grid and merges to a square target T
  (`-end T -step canonical−T`). A probe run per scale reads the canonical size first.
- **Storage.** Source histograms plus the merged histogram in the SLHIST01 codec,
  `24 + 8 × (nx + ny + 2 + nx × ny)` bytes each, as SS's H is charged in notebook 24. Gated rows add 24 bytes.
- **Targets**, fixed by bytes before any eastern label is read:
  - *H's size:* the merged grid keeps H's size, so finer files spend SS's per-file bytes.
  - *Largest within cap:* the largest square merge whose total fits the cap, or the unmerged grid if that fits.
  - *Unmerged, over cap:* a ceiling where merging and the merged grid cost nothing.
- **Queries.** Notebook 24's 2,000 fresh eastern queries and region cut, loaded from the notebook 23 archive with
  `region_budget_comparison._matched_prior`. The rebuilt native H must equal notebook 24's H cell for cell and
  reproduce its no-gate count (1,027 and 683), or the run stops.
- **Gate (secondary).** Notebook 23's fine-direct count-interval score applied to the fractional ARM cells, with
  cutoffs from western calibration queries per seed (`choose_cutoff`, ε = 25%, δ = 5%). It is a heuristic, not a bound.

## Results

A violation is an answer whose relative error exceeds 25%. "No gate" answers all 2,000 queries. The gate column gives
mean coverage / mean risk over seeds 0–2. The reference rows come from #19 (H with SS gate) and #23 (direct
estimates) on the same 2,000 queries.

### Authors' Range · 403,472-byte cap

Native per-file resolutions 40/56/32/48; H is 82×82 (21.10% of canonical cells).

| Per-file histograms | Merged grid | Bytes | Within cap | Violations | Risk | Gate cov / risk |
|---|---|---:|:---:|---:|---:|---:|
| Native (= H) | 82×82 | 122,632 | ✓ | 1,027 | 51.35% | 0.00% / – |
| Native | 178×179 (unmerged) | 325,280 | ✓ | 773 | 38.65% | 0.23% / 9.52% |
| 1.5× (60/84/48/72) | 82×82 | 204,680 | ✓ | 1,166 | 58.30% | 0.27% / 0.00% |
| 1.5× | 177×177 | 403,040 | ✓ | 724 | 36.20% | 0.60% / 16.54% |
| 2× (80/112/64/96) | 82×82 | 318,984 | ✓ | 1,079 | 53.95% | 0.18% / 0.00% |
| 2× | 131×131 | 403,264 | ✓ | 904 | 45.20% | 0.30% / 16.67% |
| 2.31× (92/129/73/110) | 82×82 | 402,040 | ✓ | 1,175 | 58.75% | 0.47% / 52.53% |
| 2.31× | 83×83 | 403,376 | ✓ | 1,150 | 57.50% | 0.47% / 52.53% |
| 2× | 354×355 (unmerged) | 1,274,912 | ✗ | 402 | 20.10% | – |
| 2.31× | 406×407 (unmerged) | 1,675,376 | ✗ | 353 | 17.65% | – |
| *SS direct (R), #23* | – | 348,304 | ✓ | 18 | 0.90% | – |
| *Fine grid direct (F), #23* | – | 402,020 | ✓ | 86 | 4.30% | – |
| *H with SS gate, #19* | 82×82 | 403,472 | ✓ | – | – | 45.57% / 3.90% |

### Europe · 2,609,480-byte cap

Native per-file resolutions 120/168/96/144; H is 233×233 (19.40% of canonical cells).

| Per-file histograms | Merged grid | Bytes | Within cap | Violations | Risk | Gate cov / risk |
|---|---|---:|:---:|---:|---:|---:|
| Native (= H) | 233×233 | 1,027,296 | ✓ | 683 | 34.15% | 29.42% / 12.61% |
| Native | 501×501 | 2,605,280 | ✓ | 196 | 9.80% | 95.98% / 8.89% |
| 1.5× (180/252/144/216) | 233×233 | 1,757,280 | ✓ | 583 | 29.15% | 40.03% / 13.18% |
| 1.5× | 400×400 | 2,605,640 | ✓ | 327 | 16.35% | 81.68% / 12.43% |
| 2× (240/336/192/288) | 182×182 | 2,607,432 | ✓ | 503 | 25.15% | 45.23% / 11.05% |
| 1.93× (231/324/185/277) | 233×233 | 2,608,840 | ✓ | 402 | 20.10% | 68.93% / 15.50% |
| 2× | 233×233 | 2,777,568 | ✗ | 364 | 18.20% | 63.85% / 10.96% |
| 2× | 1057×1057 (unmerged) | 11,294,432 | ✗ | 48 | 2.40% | – |
| 1.93× | 1018×1018 (unmerged) | 10,477,680 | ✗ | 58 | 2.90% | – |
| *SS direct (R), #23* | – | 2,171,376 | ✓ | 0 | 0.00% | – |
| *Fine grid direct (F), #23* | – | 2,605,060 | ✓ | 9 | 0.45% | – |
| *H with SS gate, #19* | 233×233 | 2,609,480 | ✓ | – | – | 72.28% / 8.97% |

On Europe, the largest merge within the cap at 1.93× is H's size, so that row is listed once. At 2×, H's size
exceeds the cap.

## Reading

- **Finer per-file histograms do not replace Source Shape at its storage.** The best configuration within the cap
  left 36.20% (Authors' Range) and 16.35% (Europe) of answers above tolerance. SS direct left 0.90% and 0.00%, and
  the fine grid 4.30% and 0.45%. No ungated configuration met the 5% target; the gate met it only where it
  accepted under 0.3% of queries (Authors' Range).
- **Merging to H's size with finer files** was worse than native on Authors' Range (54–59% against 51.35%) and better
  on Europe (20.10% at SS's per-file bytes against 34.15%).
- **Retaining more cells of the native files** helped more than finer files on Europe (9.80%). These native rows
  reproduce notebook 26's "S+H" rows: 325,280 bytes at 38.65%, and 2,605,280 bytes at 9.80%.
- **Over the cap.** Unmerged finer files still left 17.65–20.10% (Authors' Range) and 2.40–2.90% (Europe).
- **A possible reason, not tested separately.** Most of Authors' Range's error is already in the per-file histograms
  before merging (each query is about one source cell, and overlapping files each add partly covered cells), while
  most of Europe's comes from merging.
- **The gate** accepted under 1% of queries on Authors' Range. On Europe it accepted 29–96% at 8.9–15.5% observed risk,
  above the 5% target.

## Limits

One eastern holdout per dataset and 2,000 test queries. Storage counts 8 bytes per count, as the team's codec does;
whole-number per-file counts would fit in 4 bytes. The scales tested are 1.5×, 2× and the SS-bytes scale, not a full
sweep. Only accuracy is measured: no batch timing.

## Outputs

Each run writes `<volume>/output/ml/finer_source_arm/finer-source-arm-<UTC time>/`:

- `finer_source_arm_results.csv`: one row per scale and target, with resolutions, bytes, merged size, merge rate,
  mean error, no-gate violations and risk, gate columns and `within_cap`.
- `finer_source_arm_paper_rows.csv`
- `README.json`

The results above come from runs `finer-source-arm-20261217T213106` (Authors' Range, 103 s) and
`finer-source-arm-20261217T214516` (Europe, 486 s) on Databricks Serverless with Java 17.
