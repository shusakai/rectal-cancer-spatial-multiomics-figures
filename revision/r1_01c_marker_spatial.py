"""R1-1c: where POSTN, MMP11 and WNT5A actually sit in the tissue.

Section A of R1-1 shows that stromal POSTN / MMP11 / WNT5A decline with distance
from residual tumour, but only as a quantified trend.  This script exports what
that looks like on the tissue, so the spatial claim can be seen.

One problem has to be handled first.  A 16 um bin is smaller than a cell and the
data are sparse -- POSTN is detected in 3% of bins, MMP11 and WNT5A in fewer --
so a scatter of raw per-bin expression is salt-and-pepper noise regardless of
whether the underlying pattern is real.  Each marker is therefore also reported
**smoothed over the stromal neighbourhood**: the mean log-normalised expression
of the k nearest *stromal* bins.  Smoothing is restricted to stroma so that
signal is never averaged across the tumour-stroma border, which would create a
gradient artefact exactly where the claim is being made.  Raw and smoothed
values are both written out, so the figures can show that the smoothing reveals
structure rather than inventing it.

Sections exported, chosen to make three contrasts visible:

  Pt-4_Pre         NR, before treatment      the same patient, before and after
  Pt-4_Resection   NR, after treatment
  Pt-24_Resection  pCR, after treatment      the response contrast
  Pt-7_Resection   NR, after treatment       second NR example
  Pt-1_Resection   NR, after treatment       third NR example

Output: results/R1-1c_markers_<Sample>.csv
        results/R1-1c_marker_summary.csv    per-section stromal means
"""

from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _visium_common import (  # noqa: E402
    RESULTS_DIR, VISIUM_H5AD, grid_coords_um, nearest_distance_um, response_of)

warnings.filterwarnings("ignore")

SAMPLES = ["Pt-4_Pre", "Pt-4_Resection", "Pt-24_Resection",
           "Pt-7_Resection", "Pt-1_Resection"]

NR_MARKERS = ["POSTN", "MMP11", "WNT5A", "SULF1", "COL10A1"]
PCR_MARKERS = ["PI16", "SFRP1", "CXCL12"]
PAN_MARKERS = ["COL1A1", "DCN"]
MARKERS = NR_MARKERS + PCR_MARKERS + PAN_MARKERS

# neighbourhood for smoothing: 40 stromal bins is roughly a 60-80 um disc at
# this bin density, comparable to the 0-16 / 16-32 um strata used in section A
K_SMOOTH = 40


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def smooth_within_stroma(xy: np.ndarray, values: np.ndarray,
                         k: int = K_SMOOTH) -> np.ndarray:
    """Mean of each stromal bin's k nearest stromal neighbours.

    Restricted to stroma on purpose: averaging across the tumour-stroma border
    would smear tumour expression into the stromal signal and manufacture the
    very gradient this figure is meant to show.
    """
    k = min(k, len(xy))
    nn = NearestNeighbors(n_neighbors=k).fit(xy)
    _, idx = nn.kneighbors(xy)
    return values[idx].mean(axis=1)


def main() -> None:
    log(f"loading {VISIUM_H5AD}")
    adata = sc.read_h5ad(VISIUM_H5AD)
    adata.var_names_make_unique()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    log(f"loaded and normalised {adata.shape}")

    present = [g for g in MARKERS if g in adata.var_names]
    missing = [g for g in MARKERS if g not in adata.var_names]
    if missing:
        log(f"absent from the panel: {missing}")

    summary = []
    for sample in SAMPLES:
        m = (adata.obs["Sample"] == sample).to_numpy()
        if m.sum() == 0:
            log(f"{sample}: not present -- skipped")
            continue
        sub = adata[m]
        o = sub.obs
        xy = grid_coords_um(o)
        sg = o["strict_group"].astype(str).to_numpy()
        is_tumor, is_stroma = sg == "Epi-Tumor", sg == "Non-epithelial"

        d = pd.DataFrame({"x_um": xy[:, 0], "y_um": xy[:, 1],
                          "strict_group": sg}, index=o.index)
        X = np.asarray(sub[:, present].X.todense())
        for j, g in enumerate(present):
            d[g] = X[:, j]

        # distance to residual tumour, for the stromal bins
        if is_tumor.sum() >= 50:
            d.loc[is_stroma, "dist_to_tumour"] = nearest_distance_um(
                xy[is_stroma], xy[is_tumor])

        # neighbourhood-smoothed marker expression, stroma only
        s_xy = xy[is_stroma]
        for j, g in enumerate(present):
            sm = smooth_within_stroma(s_xy, X[is_stroma, j])
            d.loc[is_stroma, f"{g}_smooth"] = sm

        d["Sample"] = sample
        d["Response"] = response_of(str(o["Patient"].iloc[0]))
        d["Timepoint"] = str(o["Timepoint"].iloc[0])
        d.to_csv(os.path.join(RESULTS_DIR, f"R1-1c_markers_{sample}.csv"))

        rec = dict(Sample=sample, Response=d["Response"].iloc[0],
                   Timepoint=d["Timepoint"].iloc[0],
                   n_bins=len(d), n_tumour=int(is_tumor.sum()),
                   n_stroma=int(is_stroma.sum()))
        Xs = X[is_stroma]
        for j, g in enumerate(present):
            rec[f"{g}_stroma_mean"] = float(Xs[:, j].mean())
            rec[f"{g}_stroma_detected"] = float((Xs[:, j] > 0).mean())
        summary.append(rec)
        log(f"{sample} ({rec['Response']}/{rec['Timepoint']}): "
            f"{rec['n_bins']:,} bins, tumour {rec['n_tumour']:,}, "
            f"stroma {rec['n_stroma']:,} | "
            + "  ".join(f"{g} {100 * rec[f'{g}_stroma_detected']:.1f}%"
                        for g in NR_MARKERS[:3] if g in present))

    pd.DataFrame(summary).to_csv(
        os.path.join(RESULTS_DIR, "R1-1c_marker_summary.csv"), index=False)
    log("done")


if __name__ == "__main__":
    main()
