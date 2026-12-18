# Databricks notebook source
# MAGIC %md
# MAGIC # 25 · Source Shape as the returned answer at the Source Shape storage caps
# MAGIC
# MAGIC This reruns notebook 24's storage-matched comparison with the same western calibration seeds,
# MAGIC archived inputs and 2,000 whole-east test IDs per dataset. It adds ungated ARM, ungated Fine
# MAGIC Grid Direct, Source Shape Direct, and Source Shape Direct with a western cutoff fit against
# MAGIC the relative error of R. The existing Source Shape gate still calibrates against the error
# MAGIC of H. The approximate storage files and the three-repeat eager-loading timing protocol
# MAGIC are reused, with no redistribution of unused bytes.

# COMMAND ----------

# MAGIC %pip install lightgbm pyarrow scipy pandas numpy scikit-learn matplotlib

# COMMAND ----------

# MAGIC %md
# MAGIC ## Workspace, inputs, and output
# MAGIC
# MAGIC Use the same Java-capable Databricks compute and Volume as notebooks 23 and 24. Make the
# MAGIC experiment checkout available as a Databricks workspace folder, including its `ml` and
# MAGIC `SynopsisLake/src/main/java` directories. If the notebook was imported outside that folder,
# MAGIC set `repo_root` to its absolute `/Workspace/...` path.
# MAGIC
# MAGIC `prior_results_zip` defaults to notebook 23's archived run. If it moved, set its exact
# MAGIC `/Volumes/.../region_budget_results.zip` path. The runner verifies the prior byte caps,
# MAGIC inputs, region cut, calibration IDs and the deterministic disjoint notebook-24 test cohort.
# MAGIC If available, set `matched_results_zip` to the completed notebook-24 archive to check the
# MAGIC exact ordered eastern IDs, geometry, western calibration IDs and fine-grid hashes independently
# MAGIC before evaluation. Both archives are read-only.
# MAGIC
# MAGIC Leave `dataset=both` for the full run. The fixed caps are 403,472 bytes for Authors' Range
# MAGIC and 2,609,480 bytes for Europe. Directory widgets default to notebook 24's paths. Use overrides
# MAGIC only for byte-identical source exports, raw input files and query geometry.

# COMMAND ----------

import os
from pathlib import Path
import sys


VOLUME = "/Volumes/cs598_ccc_research_7474657373242960/synopsis_lake"
PRIOR_RUN = "region-budget-20261126T131336-6096c254"
CAPS = {"authors_range": 403472, "europe_range": 2609480}


def default_repo_root():
    try:
        notebook = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
        if "/ml/notebooks/" in notebook:
            root = notebook.split("/ml/notebooks/", 1)[0]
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
    "matched_results_zip": "",
    "output_root": "",
    "dataset": "both",
    "java": "java",
    "javac": "javac",
    "math3_path": "",
    "classpath": "",
    **{f"{prefix}_{key}": "" for prefix in ("authors", "europe")
       for key in ("run_dir", "dataset_dir", "data_dir", "queries_file")},
}

try:
    widgets = dbutils.widgets
except NameError:
    widgets = None

if widgets is not None:
    for name, default in DEFAULTS.items():
        try:
            widgets.get(name)
        except Exception:
            widgets.text(name, default)


def get(name):
    if widgets is None:
        return os.environ.get(name.upper(), DEFAULTS[name]).strip()
    return widgets.get(name).strip()


volume = get("volume").rstrip("/")
repo_root = Path(get("repo_root") or default_repo_root()).expanduser().resolve()
selection = get("dataset").lower()
if selection not in (*CAPS, "both"):
    raise ValueError("dataset must be both, authors_range or europe_range")
datasets = []
for name, prefix, raw_folder in (
    ("authors_range", "authors", "range_query"),
    ("europe_range", "europe", "europe_range"),
):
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

os.environ.setdefault("MPLCONFIGDIR", "/tmp/synopsislake-region-budget-matplotlib")
helper_path = repo_root / "ml" / "region_budget_comparison.py"
if not helper_path.is_file():
    raise FileNotFoundError(f"Runner is missing at {helper_path}. Check repo_root.")
sys.path.insert(0, str(repo_root))
from ml import region_budget_comparison as runner
from ml import source_shape_direct_analysis as analysis
from ml.source_shape_direct_table import render_table

if Path(runner.__file__).resolve() != helper_path or Path(analysis.__file__).resolve().parent != helper_path.parent:
    raise RuntimeError(f"Python imported a different checkout. Restart Python with repo_root={repo_root}.")

config = dict(
    repo_root=str(repo_root), datasets=datasets,
    prior_results_zip=get("prior_results_zip") or (
        f"{volume}/output/ml/region_budget_comparison/{PRIOR_RUN}/region_budget_results.zip"),
    matched_results_zip=get("matched_results_zip"),
    output_root=get("output_root") or f"{volume}/output/ml/ss_direct_region_budget",
    dataset_budget_bytes={item["dataset"]: CAPS[item["dataset"]] for item in datasets},
    methods=list(runner.DIRECT_MATCHED_METHODS),
    seeds=[0, 1, 2], epsilon=0.25, delta=0.05, merge_rate=0.2,
    n_test_queries=2000, n_calibration_queries=0, calibration_fraction=2 / 7,
    repeats=3, chunk_size=250000, shape_packet_budget_bytes=0,
    java=get("java"), javac=get("javac"), classpath=get("classpath"),
    math3_path=get("math3_path") or f"{volume}/jars/commons-math3-3.6.1.jar",
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run and export
# MAGIC
# MAGIC Gate fitting and artifact hashing happen before any eastern truth scans. The runner measures
# MAGIC each method on the same ordered query batch. The outer time includes JVM startup, synopsis and
# MAGIC eager raw-data loading, scoring, actual raw fallback when used, and conversion to Parquet.
# MAGIC The raw candidate and final answer appear separately in `<dataset>/per_query.csv`.
# MAGIC Share the new `region_budget_results.zip` and the files in `direct_analysis/` under the
# MAGIC printed run directory. The ZIP retains the measurements and can be analyzed again with the
# MAGIC same experiment checkout using `python -m ml.source_shape_direct_analysis --results ZIP --output NEW_DIR`.

# COMMAND ----------

result_dir = Path(runner.run_suite(config)).resolve()
print("Notebook-23 archive:", config["prior_results_zip"])
if config["matched_results_zip"]:
    print("Verified notebook-24 archive:", config["matched_results_zip"])
print("Measured run:", result_dir)
print("Review archive:", result_dir / "region_budget_results.zip")
analysis_dir = analysis.analyze_results(result_dir, result_dir / "direct_analysis")
(analysis_dir / "source_shape_direct_table.tex").write_text(
    render_table(analysis_dir / "aggregate.csv", "Matched-storage held-out-region run"), encoding="utf-8")
print("Extended accuracy and reliability outputs:", analysis_dir)
