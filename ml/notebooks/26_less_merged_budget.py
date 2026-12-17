# Databricks notebook source
# MAGIC %md
# MAGIC # 26 · Can a less merged ARM histogram replace Source Shape?
# MAGIC
# MAGIC Use the compute and Volume from notebook 25. Run All starts Europe by default. Choose
# MAGIC `dataset=both` for Europe and Authors' Range in sequence. Each dataset uses its own
# MAGIC archived 2,000 eastern queries and exact counts. The byte cap and storage policy select
# MAGIC the ARM resolution. The ungated histogram answers every query.
# MAGIC
# MAGIC The storage sweep reports serialized source and merged histograms separately.
# MAGIC The two deployment policies charge either the merged histogram alone or the merged
# MAGIC histogram together with all four source histograms. Unused bytes remain visible.
# MAGIC
# MAGIC This is the held-out-region comparison at the lower-panel Table 7 caps. The five
# MAGIC Table 6 rates appear in the sweep, but the query-ID test and its packet allocation
# MAGIC differ. Never substitute the published 3.40% for the new Europe result.

# COMMAND ----------

# MAGIC %pip install lightgbm pyarrow scipy pandas numpy scikit-learn matplotlib

# COMMAND ----------

# MAGIC %md
# MAGIC ## Inputs and mode
# MAGIC
# MAGIC Open this notebook in the experiment checkout or set `repo_root` to its absolute
# MAGIC `/Workspace/...` path. Both Java and javac must be available.
# MAGIC
# MAGIC Keep the directory widgets blank for the original Volume paths. If files moved, use
# MAGIC `*_results_zip` for the original notebook 25 `region_budget_results.zip` or its review
# MAGIC ZIP, `*_run_dir` for the directory containing `src_0.txt` through `src_3.txt`, and
# MAGIC `*_data_dir` for raw points. No notebook 23 or 24 ZIP is needed.
# MAGIC
# MAGIC Use `mode=timed` for the three-repeat benchmark. Choose `accuracy_only` to skip raw
# MAGIC input and timing while retaining the storage and accuracy comparison.

# COMMAND ----------

from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
from uuid import uuid4
from zipfile import ZipFile

import pandas as pd


VOLUME = "/Volumes/cs598_ccc_research_7474657373242960/synopsis_lake"
RUNS = {
    "europe_range": ("region-budget-20261217T115843-17699c94", "europe_range"),
    "authors_range": ("region-budget-20261217T140445-a02484c0", "range_query"),
}
OPTIONS = {"dataset": [*RUNS, "both"], "mode": ["timed", "accuracy_only"]}
DEFAULTS = {
    "dataset": "europe_range", "mode": "timed", "volume": VOLUME,
    "repo_root": "", "math3_path": "", "output_root": "",
    **{f"{prefix}_{key}": "" for prefix in ("europe", "authors")
       for key in ("results_zip", "run_dir", "data_dir")},
}

try:
    widgets = dbutils.widgets
except NameError:
    widgets = None

if widgets is not None:
    for key, default in DEFAULTS.items():
        try:
            widgets.get(key)
        except Exception:
            if key in OPTIONS:
                widgets.dropdown(key, default, OPTIONS[key])
            else:
                widgets.text(key, default)


def get(name):
    value = widgets.get(name) if widgets is not None else os.environ.get(name.upper(), DEFAULTS[name])
    return value.strip()


def default_repo_root():
    try:
        path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
        if "/ml/notebooks/" in path:
            root = path.split("/ml/notebooks/", 1)[0]
            return root if root.startswith("/Workspace/") else "/Workspace" + root
    except Exception:
        pass
    try:
        return Path(__file__).resolve().parents[2]
    except NameError:
        cwd = Path.cwd()
        return cwd.parents[1] if cwd.name == "notebooks" and cwd.parent.name == "ml" else cwd


# COMMAND ----------

# MAGIC %md
# MAGIC ## Run and save
# MAGIC
# MAGIC Each completed dataset produces one ZIP in a fresh Volume directory under
# MAGIC `output/ml/less_merged_budget`. Download the ZIP at the printed path through Catalog.
# MAGIC Preview the byte selections, method comparison, and full sweep below.

# COMMAND ----------

selection, mode = get("dataset"), get("mode")
if selection not in OPTIONS["dataset"] or mode not in OPTIONS["mode"]:
    raise ValueError(f"Expected one of {OPTIONS}")
volume = Path(get("volume"))
repo_root = Path(get("repo_root") or default_repo_root()).expanduser().resolve()
math3 = Path(get("math3_path") or volume / "jars/commons-math3-3.6.1.jar")
output_root = Path(get("output_root") or volume / "output/ml/less_merged_budget")
for required in (repo_root / "ml/less_merged_budget.py", math3):
    if not required.is_file():
        raise FileNotFoundError(required)
for command in ("java", "javac"):
    if not shutil.which(command):
        raise RuntimeError(f"{command} is missing. Use the JDK-enabled compute from notebook 25.")

os.environ.setdefault("MPLCONFIGDIR", "/tmp/synopsislake-region-budget-matplotlib")
sys.path.insert(0, str(repo_root))
from ml.less_merged_budget import run_experiment

if Path(sys.modules[run_experiment.__module__].__file__).resolve().parent != repo_root / "ml":
    raise RuntimeError("Python imported a different checkout. Restart Python and run all cells.")


def run_dataset(dataset):
    run_id, raw_folder = RUNS[dataset]
    prefix = dataset.split("_")[0]
    archive = Path(get(f"{prefix}_results_zip") or
                   volume / "output/ml/ss_direct_region_budget" / run_id / "region_budget_results.zip")
    histograms = Path(get(f"{prefix}_run_dir") or volume / "output/ml" / dataset)
    raw = Path(get(f"{prefix}_data_dir") or volume / "data" / raw_folder) if mode == "timed" else None
    print(f"Running {dataset} ({mode}) with {archive}", flush=True)
    with tempfile.TemporaryDirectory(prefix="less-merged-") as scratch:
        result = run_experiment(
            dataset=dataset, archive=archive, histogram_dir=histograms, raw_dir=raw,
            math3_path=math3, output_dir=Path(scratch) / dataset, repo_root=repo_root,
            repeats=3 if mode == "timed" else 0,
        )
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        destination = output_root / f"{dataset}-{mode}-{stamp}-{uuid4().hex[:8]}"
        destination.mkdir(parents=True, exist_ok=False)
        saved = destination / f"{dataset}_less_merged_budget.zip"
        # Write sequentially because Unity Catalog Volumes do not support random ZIP writes.
        shutil.copyfile(result, saved)
        if hashlib.sha256(saved.read_bytes()).digest() != hashlib.sha256(result.read_bytes()).digest():
            raise IOError(f"Volume copy failed verification at {saved}")
    print(f"Review archive for {dataset} → {saved}", flush=True)
    return saved


archives = [run_dataset(name) for name in RUNS if selection in (name, "both")]

# COMMAND ----------

for archive_path in archives:
    with ZipFile(archive_path) as results:
        for table in ("selection.csv", "comparison.csv", "sweep.csv"):
            print(archive_path.name, table)
            with results.open(table) as stream:
                frame = pd.read_csv(stream)
            if widgets is None:
                print(frame.to_string(index=False))
            else:
                display(frame)

        if widgets is not None:
            from IPython.display import Image, display as display_image
            display_image(Image(data=results.read("retention.png")))
