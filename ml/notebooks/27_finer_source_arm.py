# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "pyarrow",
#   "scipy",
#   "pandas",
#   "numpy",
#   "scikit-learn",
#   "lightgbm",
# ]
# ///
# MAGIC %md
# MAGIC # 27 · Finer per-file histograms at Source Shape's storage: read file by file, and merged through ARM
# MAGIC
# MAGIC Reviewer question: Source Shape gives most source cells three 2×2 child
# MAGIC counts, which looks like a per-file histogram twice as fine per side. If the lake spent the same bytes on finer
# MAGIC per-file histograms, would their answers be as good as Source Shape's direct answer R?
# MAGIC
# MAGIC For each scale (native, 1.5×, 2×, and the largest scale whose sources fit Source Shape's per-file bytes, i.e. R's
# MAGIC bytes), the unchanged logger `ErrorPredictionLogExp` (default mode, as in the team's `ml_xy` job) builds every
# MAGIC source histogram at that resolution from the raw points. Each scale is read two ways:
# MAGIC
# MAGIC * **File-by-file sum, no ARM** (the fair control for R): each source histogram estimates its part of the query and
# MAGIC   the estimates are added, as R does. Storage is the four source histograms only, compared with R's bytes
# MAGIC   (348,304 on Authors' Range, 2,171,376 on Europe). The logger writes this sum for every query (`srcSumEst`);
# MAGIC   the module checks it against an independent Python sum of the logger's source histograms.
# MAGIC * **Merged through ARM**, charged like Source Shape's gate in notebook 24: source histograms plus the merged
# MAGIC   histogram (SLHIST01 codec), plus 24 gate bytes when gated.
# MAGIC
# MAGIC | ARM target | Meaning |
# MAGIC |---|---|
# MAGIC | merged to H's size | the merged histogram keeps H's size, so the finer sources spend Source Shape's per-file bytes |
# MAGIC | largest merge within cap | the best square merge whose total fits the cap (unmerged if that fits) |
# MAGIC | unmerged, ignoring cap (ceiling) | best case for finer histograms: merging and the merged histogram cost nothing |
# MAGIC
# MAGIC Every row uses notebook 24's 2,000 fresh eastern queries, its region cut and H, read from the notebook 23 archive
# MAGIC exactly as notebook 24 does. Targets are fixed by bytes before any eastern label is read; the optional
# MAGIC count-interval gate (ARM rows only) is calibrated on western queries only. The first row rebuilds H and must reproduce the paper's
# MAGIC "H, no gate" count (1,027 on Authors' Range, 683 on Europe), or the notebook stops.
# MAGIC
# MAGIC **Compute:** Serverless works (it includes Java 17 and `javac`), as does any classic cluster with a JDK. Each
# MAGIC dataset makes about 14 logger runs: Authors' Range (10.5M points) took under 2 minutes on Serverless, Europe
# MAGIC (38.7M points) takes longer. `dataset` runs both by default; set it to one name to run only that dataset.

# COMMAND ----------

# MAGIC %pip install pyarrow scipy pandas numpy scikit-learn lightgbm

# COMMAND ----------

import importlib
import os
from pathlib import Path
import sys
import tempfile
import time

VOLUME = "/Volumes/cs598_ccc_research_7474657373242960/synopsis_lake"
PRIOR_RUN = "region-budget-20261126T131336-6096c254"


def _repo_root():
    try:
        path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()  # noqa: F821
        marker = "/ml/notebooks/"
        if marker in path:
            root = path.split(marker, 1)[0]
            return root if root.startswith("/Workspace/") else "/Workspace" + root
    except Exception:
        pass
    try:
        return str(Path(__file__).resolve().parents[2])
    except NameError:
        cwd = Path.cwd()
        return str(cwd.parents[1] if cwd.name == "notebooks" and cwd.parent.name == "ml" else cwd)


DEFAULTS = {
    "volume": VOLUME,
    "repo_root": "",
    "prior_results_zip": "",
    "output_root": "",
    "dataset": "both",
    "configs": "native,x1.5,x2,ss",
    "gated": "true",
    "java": "java",
    "javac": "javac",
    "xmx": "12g",
    "math3_path": "",
    "work_dir": "",
    "allow_rebuilt_cohort": "false",
    **{f"{dataset}_{key}": "" for dataset in ("authors", "europe")
       for key in ("run_dir", "dataset_dir", "data_dir", "queries_file")},
}
try:
    for name, default in DEFAULTS.items():
        try:
            dbutils.widgets.get(name)  # noqa: F821
        except Exception:
            dbutils.widgets.text(name, default)  # noqa: F821

    def get(name):
        return dbutils.widgets.get(name).strip()  # noqa: F821
except NameError:
    def get(name):
        return os.environ.get(name.upper(), DEFAULTS[name]).strip()


def show(table):
    display(table) if "display" in globals() else print(table.to_string(index=False))  # noqa: F821


volume = get("volume").rstrip("/")
repo_root = Path(get("repo_root") or _repo_root()).expanduser().resolve()
selection = get("dataset").lower()
storage_caps = {"authors_range": 403472, "europe_range": 2609480}   # Source Shape's measured totals (notebook 24)
if selection not in (*storage_caps, "both"):
    raise ValueError("dataset must be both, authors_range or europe_range")
datasets = []
for name, prefix, raw_folder in (("authors_range", "authors", "range_query"), ("europe_range", "europe", "europe_range")):
    if selection not in ("both", name):
        continue
    item = {
        "dataset": name,
        "run_dir": get(f"{prefix}_run_dir") or f"{volume}/output/ml/{name}",
        "dataset_dir": get(f"{prefix}_dataset_dir") or f"{volume}/data/ml/{name}",
        "data_dir": get(f"{prefix}_data_dir") or f"{volume}/data/{raw_folder}",
    }
    if get(f"{prefix}_queries_file"):
        item["queries_file"] = get(f"{prefix}_queries_file")
    datasets.append(item)

# Same settings as notebook 24, so its lineage check accepts them.
config = dict(
    repo_root=str(repo_root), datasets=datasets,
    prior_results_zip=get("prior_results_zip") or (
        f"{volume}/output/ml/region_budget_comparison/{PRIOR_RUN}/region_budget_results.zip"),
    output_root=get("output_root") or f"{volume}/output/ml/finer_source_arm",
    dataset_budget_bytes={item["dataset"]: storage_caps[item["dataset"]] for item in datasets},
    methods=["source_shape", "fine_reference", "fine_direct"],
    seeds=[0, 1, 2], epsilon=0.25, delta=0.05, merge_rate=0.2,
    n_test_queries=2000, n_calibration_queries=0, calibration_fraction=2 / 7,
    repeats=3, chunk_size=250000, shape_packet_budget_bytes=0,
    java=get("java"), javac=get("javac"), classpath="",
    math3_path=get("math3_path") or f"{volume}/jars/commons-math3-3.6.1.jar",
)
work_root = Path(get("work_dir") or ("/local_disk0/tmp/finer_source_arm" if Path("/local_disk0").is_dir()
                                     else f"{tempfile.gettempdir()}/finer_source_arm"))
print("repo:", repo_root, "| work:", work_root, "| datasets:", [d["dataset"] for d in datasets])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load notebook 24's inputs and its fresh eastern cohort

# COMMAND ----------

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(repo_root))
importlib.invalidate_caches()
from ml import finer_source_arm as fsa  # noqa: E402
from ml import region_budget_comparison as runner  # noqa: E402

fsa = importlib.reload(fsa)
resolved = runner._config(config)
inputs = [runner._dataset_inputs(item, resolved) for item in datasets]
prior_zip = Path(config["prior_results_zip"])
cohorts = {}
if prior_zip.is_file():
    lineage = runner._matched_prior(resolved, inputs)       # notebook 24's own check and ID selection
    for item in inputs:
        entry = lineage[item["dataset"]]
        members, _ = runner.region_memberships(runner._read_geometry(item["queries_file"]), entry["region_cut"])
        cohorts[item["dataset"]] = fsa.cohort_from_lineage(entry, members)
    source = f"notebook 23 archive {prior_zip}"
elif get("allow_rebuilt_cohort").lower() == "true":
    for item in inputs:
        cohorts[item["dataset"]], _ = fsa.rebuild_cohort(item["queries_file"])
    source = "rebuilt from query geometry (no archive); the H check below confirms it"
else:
    raise FileNotFoundError(f"Notebook 23 archive not found: {prior_zip}. Set prior_results_zip, "
                            "or set allow_rebuilt_cohort=true to rebuild the same IDs from query geometry.")
show(pd.DataFrame([dict(dataset=k, test_queries=len(v["test"]), region_cut=v["cut"],
                        calibration_queries={s: len(c) for s, c in v["cal"].items()}) for k, v in cohorts.items()]))
print("Cohort:", source)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run the logger at each scale and evaluate

# COMMAND ----------

classpath = fsa.compile_logger(repo_root, config["math3_path"], config["javac"])
run_folder = Path(config["output_root"]) / time.strftime("finer-source-arm-%Y%m%dT%H%M%S")
tables = []
for item in inputs:
    started = time.time()
    table = fsa.run_dataset(item, cohorts[item["dataset"]], storage_caps[item["dataset"]], classpath, work_root,
                            java=config["java"], xmx=get("xmx"), configs=get("configs").split(","),
                            gated=get("gated").lower() == "true")
    print(f"{item['dataset']}: {time.time() - started:.0f}s")
    tables.append(table)
results = pd.concat(tables, ignore_index=True)
fsa.save(results, run_folder, work=work_root)
print("Saved:", run_folder)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Results
# MAGIC
# MAGIC Compare with the lower panel of the paper's region-budget table (the same 2,000 eastern queries per dataset):
# MAGIC R with no gate leaves 18 and 0 answers above 25% (348,304 and 2,171,376 bytes; median error 2.72% and 0.36%),
# MAGIC F with no gate 86 and 9, and H with no gate 1,027 and 683. The first table below is the file-by-file sum (no ARM).
# MAGIC Download the run folder above (results CSVs and the per-query file-by-file answers).

# COMMAND ----------

rows = fsa.paper_rows(results)
show(rows[rows.Method.str.contains("file-by-file")])
show(rows[~rows.Method.str.contains("file-by-file")])
show(results)
