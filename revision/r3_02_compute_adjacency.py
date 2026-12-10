"""R3-2 / R3-3: tumour adjacency of each CAF subtype, per patient.

R3-2 examines each component of the combined "NR CAF" definition separately
(POSTN+ CAF, MMP11+ CAF, epithelial-CAF boundary); R3-3 is the sensitivity
analysis that excludes the epithelial-CAF boundary population.

This script provides the *tumour adjacency* component: for every population and
every resection specimen it computes the fraction of its cells lying within
10 and 30 um of a residual tumour cell, and the enrichment of that fraction over
all CAFs of the same section.

Output: xenium_adjacency_by_population.csv
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import (  # noqa: E402
    NR_CAF_NO_BOUNDARY, NR_CAF_SUBCLUSTERS, NR_MYELOID_SUBCLUSTERS,
    RESULTS_DIR, XENIUM_ANNOT_H5AD, harmonise_response, load_clinical,
    load_sample_meta, spatial_xy,
)

RADII_UM = (10.0, 30.0)
MIN_CELLS = 20


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    log("reading obs from the annotated Xenium object")
    adata = sc.read_h5ad(XENIUM_ANNOT_H5AD, backed="r")
    obs = harmonise_response(adata.obs)
    adata.file.close()

    sc_ = obs["subcluster"].astype(str)
    ct = obs["Cell_type_integrate"].astype(str)
    is_caf = (ct == "CAF").to_numpy()

    populations = {
        "POSTN_CAF": (sc_ == "c3_POSTN+_CAF").to_numpy(),
        "MMP11_CAF": (sc_ == "c4_MMP11+_CAF").to_numpy(),
        "EpiCAF_boundary": (sc_ == "c0_Epi_CAF_boundary").to_numpy(),
        "NR_CAF": sc_.isin(NR_CAF_SUBCLUSTERS).to_numpy(),
        "NR_CAF_noBoundary": sc_.isin(NR_CAF_NO_BOUNDARY).to_numpy(),
        "pCR_CAF": (sc_ == "c1_PI16+_CAF").to_numpy(),
        "other_CAF": is_caf & ~sc_.isin(NR_CAF_SUBCLUSTERS).to_numpy(),
        "all_CAF": is_caf,
        "NR_Myeloid": sc_.isin(NR_MYELOID_SUBCLUSTERS).to_numpy(),
        "Treg": (sc_ == "c1_Treg").to_numpy(),
        "OLR1_Mye": (sc_ == "c7_OLR1+_Mye").to_numpy(),
    }
    is_tumor = (ct == "Tumor").to_numpy()

    meta = load_sample_meta()
    clinical = load_clinical()

    rows = []
    samples = sorted(obs.loc[obs["Timepoint"].astype(str) == "Resection",
                             "Sample"].unique())
    for sample in samples:
        m = (obs["Sample"] == sample).to_numpy()
        idx = np.where(m)[0]
        sub = obs.iloc[idx]
        xy = spatial_xy(sub)
        tmask = is_tumor[idx]
        if tmask.sum() < 100:
            log(f"{sample}: only {int(tmask.sum())} tumour cells - skipped")
            continue
        nn = NearestNeighbors(n_neighbors=1).fit(xy[tmask])
        area_mm2 = float(meta.loc[sample, "cell_area"]) / 1e6

        # reference: all CAFs of the section
        ref_frac = {}
        d_all, _ = nn.kneighbors(xy[is_caf[idx]])
        for r in RADII_UM:
            ref_frac[r] = float((d_all.ravel() <= r).mean())

        for name, gmask in populations.items():
            sel = gmask[idx]
            if sel.sum() < MIN_CELLS:
                continue
            d, _ = nn.kneighbors(xy[sel])
            d = d.ravel()
            rec = dict(Sample=sample, Patient=str(sub["Patient"].iloc[0]),
                       Response=str(sub["Response"].iloc[0]),
                       population=name, n_cells=int(sel.sum()),
                       density_per_mm2=float(sel.sum() / area_mm2),
                       median_dist_um=float(np.median(d)))
            for r in RADII_UM:
                rec[f"frac_within_{int(r)}um"] = float((d <= r).mean())
                rec[f"n_within_{int(r)}um"] = int((d <= r).sum())
                rec[f"density_within_{int(r)}um"] = float((d <= r).sum() / area_mm2)
                rec[f"enrichment_vs_allCAF_{int(r)}um"] = (
                    float((d <= r).mean() / ref_frac[r]) if ref_frac[r] > 0 else np.nan)
            rows.append(rec)
        log(f"{sample}: done ({int(tmask.sum()):,} tumour cells)")

    df = pd.DataFrame(rows)
    for col in ["DFS_month", "DFS_event", "Relapse_event"]:
        df[col] = clinical[col].reindex(df["Patient"]).to_numpy()
    out = os.path.join(RESULTS_DIR, "xenium_adjacency_by_population.csv")
    df.to_csv(out, index=False)
    log(f"wrote {out}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
