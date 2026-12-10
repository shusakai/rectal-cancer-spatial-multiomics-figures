"""Shared helpers for the Visium HD analyses of the first revision.

Data
----
Visium HD 16 um bins, 52 samples (24 patients x Pre/JustAfter/Resection),
SPATNIC v0.1.1 tumour/normal annotation.
`obs['strict_group']` in {Epi-Tumor, Epi-Normal, Epi-Ambiguous, Non-epithelial}.

Distances are computed from the Visium HD bin grid (`array_row`, `array_col`),
where one grid step == 16 um, so distances are exact in micrometres and
independent of image scale factors.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

# path registry at the repository root (config.py / paths.example.yml)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

VISIUM_H5AD = config.path("visiumhd_integrated_h5ad", must_exist=False)
HALLMARK_GMT = config.path("hallmark_gmt", must_exist=False)

# everything the revision scripts write goes below <out_dir>/revision/
RESULTS_DIR = config.out_dir("revision", "results")
FIGURES_DIR = config.out_dir("revision", "figures")

BIN_SIZE_UM = 16.0

# Response groups (as used throughout the manuscript)
NR_PATIENTS = [f"Pt-{i}" for i in range(1, 9)]
MPR_PATIENTS = [f"Pt-{i}" for i in range(9, 17)]
PCR_PATIENTS = [f"Pt-{i}" for i in range(17, 25)]

# Genes up in NR CAFs (Fig. 5e-h of the submitted manuscript)
NR_CAF_GENES = [
    "POSTN", "MMP11", "WNT5A", "COL10A1", "COL5A1",
    "SULF1", "COL4A1", "MMP14", "TNFSF4",
]
# Genes up in pCR CAFs / normal fibroblasts (negative controls)
PCR_CAF_GENES = ["PI16", "SFRP1", "CXCL12", "ADAMDEC1", "SFRP4"]
PAN_CAF_GENES = ["FAP", "PDPN", "ACTA2", "COL1A1", "DCN", "LUM"]

# Distance strata for 16 um bins.  The Xenium distance analysis (R1-6)
# uses 0-10/10-20/20-30/>30 um; at 16 um bin resolution the nearest achievable
# equivalent is one/two/... bin rings around the tumour.
DIST_BINS_UM = [0, 16, 32, 64, 128, np.inf]
DIST_LABELS = ["0-16", "16-32", "32-64", "64-128", ">128"]


def read_gmt(path: str) -> dict[str, list[str]]:
    sets: dict[str, list[str]] = {}
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            sets[parts[0]] = [g for g in parts[2:] if g]
    return sets


def response_of(patient: str) -> str:
    if patient in NR_PATIENTS:
        return "NR"
    if patient in MPR_PATIENTS:
        return "MPR"
    return "pCR"


def grid_coords_um(obs: pd.DataFrame) -> np.ndarray:
    """Bin-grid coordinates converted to micrometres."""
    return np.c_[
        obs["array_row"].to_numpy(dtype=np.float64),
        obs["array_col"].to_numpy(dtype=np.float64),
    ] * BIN_SIZE_UM


def nearest_distance_um(query_xy: np.ndarray, target_xy: np.ndarray) -> np.ndarray:
    """Euclidean distance (um) from every query bin to the nearest target bin."""
    if len(target_xy) == 0:
        return np.full(len(query_xy), np.nan)
    nn = NearestNeighbors(n_neighbors=1, algorithm="kd_tree").fit(target_xy)
    d, _ = nn.kneighbors(query_xy)
    return d.ravel()


def stratify_distance(d_um: np.ndarray) -> pd.Categorical:
    return pd.cut(
        d_um, bins=DIST_BINS_UM, labels=DIST_LABELS,
        right=False, include_lowest=True,
    )


def gene_stats(X: sp.spmatrix, var_pos: dict[str, int], rows: np.ndarray) -> pd.DataFrame:
    """Mean log-normalised expression and detection rate for a subset of bins."""
    sub = X[rows]
    out = {}
    for g, j in var_pos.items():
        col = sub[:, j]
        out[g] = (float(col.mean()), float(col.getnnz() / max(len(rows), 1)))
    return pd.DataFrame(out, index=["mean_expr", "frac_expr"]).T.rename_axis("gene")
