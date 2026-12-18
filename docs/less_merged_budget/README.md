# Can retaining more ARM cells replace Source Shape?

**None of the 82 ungated ARM grids met the 5% risk target.** We kept the original four per-file histograms and varied how many cells ARM retained after alignment. Notebook 26 reused [Notebook 25](../source_shape_direct/README.md)’s 2,000 eastern queries and exact counts per dataset. The first table shows violation counts and rates at 100% coverage. A violation means absolute relative error above 25%.

| Estimate | Authors’ Range | Europe |
|---|---:|---:|
| Original ARM | 1,027 (51.35%) | 683 (34.15%) |
| ARM at full retention | 773 (38.65%) | 169 (8.45%) |
| Fine grid direct | 86 (4.30%) | 9 (0.45%) |
| **Source Shape direct** | **18 (0.90%)** | **0 (0.00%)** |

We selected the largest grid that fit each storage ceiling using bytes alone. On Authors’ Range, the full 178 × 179 grid plus all four sources used 325,280 bytes, below the 348,304 bytes used by Source Shape direct. On Europe, the 2,171,376 bytes used by Source Shape direct allowed a 519 × 519 grid alone or a 443 × 443 grid with the sources retained. Their violation rates were 8.45% and 11.15%.

**Source Shape direct had the lowest observed risk at full coverage.** It used 13.4% fewer bytes on Authors’ Range and 16.6% fewer on Europe than the direct fine grid. The fine grid also met the target and was faster by 0.51 s and 1.34 s per batch, respectively. Zero observed violations on one Europe holdout do not establish zero risk elsewhere.

The earlier 3.40% result at full retention on Europe used a query-ID split. The 8.45% result here uses a geographic holdout. The two rates describe different test samples.

![Fraction of ungated ARM answers above 25% relative error across retained grid sizes. Neither region reaches 5% risk.](arm_retention.png)

## Storage and timing by dataset

[Notebook 26](../../ml/notebooks/26_less_merged_budget.py) rebuilds ARM from the same four source histograms. The merge rate is the fraction of canonical cells retained. At 1.00 ARM keeps every aligned cell. The original per-file resolutions stay fixed throughout.

The tables use **Notebook 26 timings only**. Each Java 17 batch includes JVM startup, eager raw loading, query execution, fallback scans and output conversion. We report medians of three shuffled repeats per treatment. For the H gate, counts span three western seeds and we average the per-seed coverage, conditional risk and batch medians. Median error uses candidates before fallback. Exact scans have no approximate answers, so their conditional risk is undefined.

### Authors’ Range

| Method | Bytes | Accepted | Violations | Coverage | Risk | Median error | Batch (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ARM 82×82 | 55,144 | 2,000 | 1,027 | 100.00% | 51.35% | 26.10% | 6.59 |
| ARM 178×179 | 257,792 | 2,000 | 773 | 100.00% | 38.65% | 18.56% | 6.41 |
| ARM 178×179 + sources | 325,280 | 2,000 | 773 | 100.00% | 38.65% | 18.56% | 6.41 |
| H with SS gate | 403,472 | 892–936 | 30–43 | 45.57% | 3.90% | 26.10% | 28.81 |
| **SS direct (R)** | 348,304 | 2,000 | 18 | 100.00% | 0.90% | 2.72% | 7.14 |
| Fine grid direct (F) | 402,020 | 2,000 | 86 | 100.00% | 4.30% | 4.04% | 6.63 |
| Always exact | 0 | 0 | 0 | 0.00% | — | — | 46.22 |

### Europe

| Method | Bytes | Accepted | Violations | Coverage | Risk | Median error | Batch (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ARM 233×233 | 438,080 | 2,000 | 683 | 100.00% | 34.15% | 16.80% | 22.39 |
| ARM 443×443 + sources | 2,166,336 | 2,000 | 223 | 100.00% | 11.15% | 5.75% | 22.47 |
| ARM 501×501 + sources | 2,605,280 | 2,000 | 196 | 100.00% | 9.80% | 5.15% | 22.90 |
| ARM 519×519 | 2,163,232 | 2,000 | 169 | 100.00% | 8.45% | 4.85% | 22.46 |
| ARM 529×529 | 2,247,232 | 2,000 | 169 | 100.00% | 8.45% | 4.83% | 21.88 |
| H with SS gate | 2,609,480 | 1,439–1,451 | 123–135 | 72.28% | 8.97% | 16.80% | 50.68 |
| **SS direct (R)** | 2,171,376 | 2,000 | 0 | 100.00% | 0.00% | 0.36% | 23.56 |
| Fine grid direct (F) | 2,605,060 | 2,000 | 9 | 100.00% | 0.45% | 0.72% | 22.23 |
| Always exact | 0 | 0 | 0 | 0.00% | — | — | 127.21 |

**Why the denominator matters.** On Europe the original H gate accepted 1,439–1,451 queries and returned 123–135 violations. Full ARM accepted all 2,000 and returned 169 violations. The gate therefore returned fewer bad answers even though its risk among accepted answers was higher (8.97% versus 8.45%). Both missed the 5% target. On Authors’ Range the H gate met the target at 45.57% coverage.

**Paired errors.** Direct R had lower absolute error than full ARM on 1,770 of 2,000 Authors’ Range queries and 1,887 of 2,000 Europe queries. On Authors’ Range 761 queries violated only for full ARM, 6 only for R and 12 for both. On Europe, R was within tolerance on all 169 queries where full ARM violated.

## Which grid fits each budget?

We tested two ceilings per dataset. The original SS gate requires the merged histogram, source summaries, refinement packet and gate. Returning R directly needs only the source summaries and packet. We charged ARM either for the merged histogram alone (H) or for the four source count histograms and the merged histogram together (S + H). The SS summaries already contain the source histograms. Each file is charged once.

The largest feasible grid is the full canonical grid or a square below it. Each SLHIST01 histogram uses `24 + 8 × (nx + ny + 2 + nx × ny)` bytes for its header, boundaries and counts. We checked serialized file lengths and left unused bytes unallocated. The two full ARM rows for Authors’ Range use the same execution because retaining unused sources changes storage only.

| Dataset | Budget set by | Files | Cap (B) | ARM grid | Used (B) | Slack (B) | Risk |
|---|---|---|---:|---:|---:|---:|---:|
| Authors’ Range | H with SS gate | H | 403,472 | 178 × 179 | 257,792 | 145,680 | 38.65% |
| Authors’ Range | H with SS gate | S+H | 403,472 | 178 × 179 | 325,280 | 78,192 | 38.65% |
| Authors’ Range | SS direct | H | 348,304 | 178 × 179 | 257,792 | 90,512 | 38.65% |
| Authors’ Range | SS direct | S+H | 348,304 | 178 × 179 | 325,280 | 23,024 | 38.65% |
| Europe | H with SS gate | H | 2,609,480 | 529 × 529 | 2,247,232 | 362,248 | 8.45% |
| Europe | H with SS gate | S+H | 2,609,480 | 501 × 501 | 2,605,280 | 4,200 | 9.80% |
| Europe | SS direct | H | 2,171,376 | 519 × 519 | 2,163,232 | 8,144 | 8.45% |
| Europe | SS direct | S+H | 2,171,376 | 443 × 443 | 2,166,336 | 5,040 | 11.15% |

## Results and checks

- [All 82 merge rates](all_rates.csv) and [source count files](sources.csv) show the serialized storage at each resolution. The four source histograms total 67,488 bytes on Authors’ Range and 589,216 bytes on Europe. The sweep includes 18 and 61 original logger outputs, respectively, plus three additional European grids at the budget limits.
- [Budget choices](budget_choices.csv), [method comparison](comparison.csv), [per-seed data](per_seed.csv), [paired errors](paired.csv) and [all 57 timed batches](timings.csv) report the Notebook 26 measurements. In the CSVs, risk, coverage, error and retention are fractions. Blank timings denote untimed grids.
- [Notebook 25’s gate on R](notebook25_direct_gate.csv) rejected 4, 0 and 0 queries on Authors’ Range and 2, 3 and 2 on Europe. These rejections prevented zero violations. This earlier R gate differs from the H gate measured in Notebook 26.
- [Archive checks](verification.json) record the two input digests and the checks on ordered test IDs and geometry. The offline audit recomputed errors and timing summaries from 188,000 method–query records and 57 batch records on 4,000 test queries. Each dataset contributes one geographic holdout. The notebooks verified the raw scans during execution.

## Reproduction

Run Notebook 26 on the Java 17 compute used for Notebook 25. Choose `dataset=both` and `mode=timed`. Each dataset needs its original Notebook 25 measurement ZIP, four source histograms, four raw files and Commons Math 3.6.1. The loader checks the original measurement digests. The output is one review ZIP per dataset in a fresh directory. To skip raw reconstruction and timing, use `mode=accuracy_only`.

This experiment varies the merged grid while keeping the four source resolutions fixed. Finer per-file histograms would require a separate comparison.
