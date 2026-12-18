"""Read the two audited Notebook 25 measurement ZIPs, never extract or execute members."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


# Inner ZIPs from docs/source_shape_direct/verification.json. Pinning the entire
# ZIP also fixes the west gates, source inputs, prior exclusions and exact labels.
MEASURED = {
    "authors_range": "59524f31bfa38e7fd0d74e30f8fb77ddfdeeb95ca81409f4f516a69ecffdd1ed",
    "europe_range": "3f9668bc9e19a433e92c335f1bae4fc1f184c5e249ceec9cd078e9e4537be9cd",
}
LIMIT = 128 * 1024**2


@dataclass(frozen=True)
class Archive:
    protocol: dict
    preparation: dict
    sha256: str
    geometry: bytes
    ids: np.ndarray
    truth: np.ndarray
    gates: pd.DataFrame
    summary: pd.DataFrame
    per_query: pd.DataFrame

    def baseline(self, method, seed=None):
        rows = self.per_query
        mask = rows.seed.isna() if seed is None else rows.seed.eq(seed)
        group = rows[mask & rows.method.eq(method)]
        if not (np.array_equal(group.qId, np.arange(len(self.ids))) and
                np.array_equal(group.source_qId, self.ids) and np.array_equal(group.truth, self.truth)):
            raise ValueError(f"Misaligned Notebook 25 rows for {method}, seed {seed}")
        return group.reset_index(drop=True)


def read_archive(path, dataset):
    """Accept an original measurement or a review ZIP containing it at the root."""
    path = Path(path)
    if path.stat().st_size > LIMIT:
        raise ValueError("Oversized Notebook 25 archive")
    data = path.read_bytes()
    with ZipFile(BytesIO(data)) as outer:
        name = "region_budget_results.zip"
        if name in outer.namelist():
            if outer.namelist().count(name) != 1 or outer.getinfo(name).file_size > LIMIT:
                raise ValueError("Ambiguous or oversized inner measurement")
            data = outer.read(name)
    digest = sha256(data).hexdigest()
    if digest != MEASURED.get(dataset):
        raise ValueError(f"Expected the original Notebook 25 {dataset} measurements, got SHA-256 {digest}")

    with ZipFile(BytesIO(data)) as z:
        def read(name):
            return z.read(f"{dataset}/{name}")

        def csv(name):
            return pd.read_csv(BytesIO(read(name)), float_precision="round_trip")

        protocol = json.loads(read("protocol.json"))
        geometry = read("test_queries_geometry_only.csv")
        mapping = csv("test_queries_geometry_only.csv.ids.csv")
        labels = csv("test_labels_after_freeze.csv")
        ids = mapping.source_qId.to_numpy()
        if not (len(np.unique(ids)) == len(ids) == 2000 and
                np.array_equal(mapping.qId, np.arange(len(ids))) and
                np.array_equal(labels.source_qId, ids) and
                sha256(geometry).hexdigest() == protocol["test_geometry_sha256"]):
            raise ValueError("Misaligned eastern test cohort")
        return Archive(protocol, json.loads(read("preparation.json")), digest, geometry, ids,
                       labels.truth.to_numpy(float), csv("frozen_gates.csv"), csv("summary.csv"),
                       csv("per_query.csv"))
