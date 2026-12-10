"""Shared helpers for the Xenium-based revision analyses."""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

# path registry at the repository root (config.py / paths.example.yml)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

XENIUM_ANNOT_H5AD = config.path("xenium_annotated_h5ad", must_exist=False)
XENIUM_FULL_H5AD = config.path("xenium_full_h5ad", must_exist=False)
CELL_AREA_TXT = config.path("cell_area_txt", must_exist=False)
CELL_COUNT_TXT = config.path("cell_count_txt", must_exist=False)
HALLMARK_GMT = config.path("hallmark_gmt", must_exist=False)

# everything the revision scripts write goes below <out_dir>/revision/
RESULTS_DIR = config.out_dir("revision", "results")
FIGURES_DIR = config.out_dir("revision", "figures")
CLINICAL_CSV = os.path.join(RESULTS_DIR, "clinical_full.csv")

# obs['Response'] in the Xenium object uses the original coding
RESPONSE_MAP = {"SD": "NR", "MPR": "MPR", "CR": "pCR"}
RESPONSE_ORDER = ["NR", "MPR", "pCR"]

# Composite populations defined in the submitted manuscript (Fig. 4)
NR_CAF_SUBCLUSTERS = ["c3_POSTN+_CAF", "c4_MMP11+_CAF", "c0_Epi_CAF_boundary"]
NR_MYELOID_SUBCLUSTERS = [
    "c7_OLR1+_Mye", "c3_Epi_Mye_boundary", "c5_CAF_Mye_boundary"]
PCR_CAF_SUBCLUSTERS = ["c1_PI16+_CAF"]
# NR CAF definition after removing the boundary population (sensitivity analysis R3-3)
NR_CAF_NO_BOUNDARY = ["c3_POSTN+_CAF", "c4_MMP11+_CAF"]

BOUNDARY_KEYWORD = "boundary"


def load_sample_meta() -> pd.DataFrame:
    area = pd.read_table(CELL_AREA_TXT, index_col="Sample")
    count = pd.read_table(CELL_COUNT_TXT, index_col="Sample")
    meta = pd.DataFrame({
        "cell_area": area["cell_area"],
        "cell_count": count.iloc[:, 0],
    })
    meta.index.name = "Sample"
    meta["Patient"] = [s.split("_")[0] for s in meta.index]
    meta["Timepoint"] = [s.split("_")[-1] for s in meta.index]
    return meta


def load_clinical() -> pd.DataFrame:
    """Patient-level clinical table (built by `r0_build_clinical.py`)."""
    return pd.read_csv(CLINICAL_CSV).set_index("Patient")


def read_gmt(path: str = HALLMARK_GMT) -> dict[str, list[str]]:
    sets: dict[str, list[str]] = {}
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                sets[parts[0]] = [g for g in parts[2:] if g]
    return sets


def harmonise_response(obs: pd.DataFrame) -> pd.DataFrame:
    obs = obs.copy()
    obs["Response"] = pd.Categorical(
        obs["Response"].astype(str).map(RESPONSE_MAP),
        categories=RESPONSE_ORDER)
    return obs


def spatial_xy(obs: pd.DataFrame) -> np.ndarray:
    """Xenium spatial coordinates in micrometres."""
    return np.c_[obs["imagecol"].to_numpy(float), obs["imagerow"].to_numpy(float)]
