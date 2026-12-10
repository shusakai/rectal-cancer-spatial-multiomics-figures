"""R1-1e: sensitivity of the distance-matched boundary test to the minimum arm size.

Section D pairs, within a section, residual-tumour bins at the tumour-stroma
interface whose nearest stromal bin is POSTN+ against those whose nearest
stromal bin is POSTN-.

A minimum number of boundary tumour bins per arm (`MIN_BOUNDARY_ARM_BINS` in
`r1_01_compute_visiumhd.py`) decides which sections enter the paired test: a
section whose POSTN+ arm is smaller than the minimum drops out because one of
the two arms is missing.

This script recomputes analysis D for all eight NR resections with **no**
minimum, records the arm sizes for each, and re-runs the paired test at a range
of thresholds so it can be seen whether the conclusion depends on where the
line is drawn.

Output: results/R1-1e_boundary_counts.csv       per-sample arm sizes and means
        results/R1-1e_boundary_thresholds.csv   paired test vs minimum bin count
"""

from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import stats
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _visium_common import (  # noqa: E402
    BIN_SIZE_UM, HALLMARK_GMT, RESULTS_DIR, VISIUM_H5AD, grid_coords_um,
    nearest_distance_um, read_gmt, response_of)

warnings.filterwarnings("ignore")

POSTN_POS_COUNTS = 2
HALLMARKS = [
    "Epithelial Mesenchymal Transition",
    "TNF-alpha Signaling via NF-kB",
    "Hypoxia",
    "Wnt-beta Catenin Signaling",
    "TGF-beta Signaling",
    "IL-6/JAK/STAT3 Signaling",
    "Notch Signaling",
    "mTORC1 Signaling",
    "IL-2/STAT5 Signaling",
    "Angiogenesis",
]
THRESHOLDS = [1, 10, 20, 30, 50, 100]
EMT = "Epithelial Mesenchymal Transition"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    log(f"loading {VISIUM_H5AD}")
    adata = sc.read_h5ad(VISIUM_H5AD)
    adata.var_names_make_unique()
    adata.obs["POSTN_counts"] = np.asarray(
        adata[:, "POSTN"].X.todense()).ravel().astype(np.int32)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    hallmark = read_gmt(HALLMARK_GMT)
    log(f"loaded and normalised {adata.shape}")

    obs = adata.obs
    resp = pd.Series([response_of(str(p)) for p in obs["Patient"]],
                     index=obs.index)
    samples = sorted(obs.loc[(resp == "NR")
                             & (obs["Timepoint"] == "Resection"),
                             "Sample"].unique())
    log(f"{len(samples)} NR resections: {samples}")

    rows = []
    for sample in samples:
        m = (obs["Sample"] == sample).to_numpy()
        idx = np.flatnonzero(m)
        sub_obs = obs.iloc[idx]
        xy = grid_coords_um(sub_obs)
        sg = sub_obs["strict_group"].astype(str).to_numpy()
        is_tumor, is_stroma = sg == "Epi-Tumor", sg == "Non-epithelial"
        postn_s = sub_obs["POSTN_counts"].to_numpy()[is_stroma]
        pos = postn_s >= POSTN_POS_COUNTS

        stroma_xy, tum_xy = xy[is_stroma], xy[is_tumor]
        d_any = nearest_distance_um(tum_xy, stroma_xy)
        touch = d_any <= BIN_SIZE_UM * 1.5
        nn = NearestNeighbors(n_neighbors=1).fit(stroma_xy)
        _, nn_idx = nn.kneighbors(tum_xy)
        nearest_is_pos = pos[nn_idx.ravel()]

        tsub = adata[idx[is_tumor]].copy()
        for name in HALLMARKS:
            sc.tl.score_genes(tsub, hallmark[name], score_name=name,
                              random_state=0)
        scores = tsub.obs[HALLMARKS].to_numpy()
        del tsub

        for grp, mask in (("nearest_POSTNpos", touch & nearest_is_pos),
                          ("nearest_POSTNneg", touch & ~nearest_is_pos)):
            rec = dict(Sample=sample, group=grp, n_bins=int(mask.sum()),
                       n_tumour=int(is_tumor.sum()),
                       n_boundary=int(touch.sum()),
                       n_postn_pos_stroma=int(pos.sum()),
                       frac_postn_pos_stroma=float(pos.mean()))
            for k, name in enumerate(HALLMARKS):
                rec[name] = (float(scores[mask, k].mean()) if mask.sum()
                             else np.nan)
            rows.append(rec)
        a = int((touch & nearest_is_pos).sum())
        b = int((touch & ~nearest_is_pos).sum())
        log(f"  {sample}: boundary {int(touch.sum()):,} "
            f"(POSTN+ nearest {a}, POSTN- nearest {b}) | "
            f"POSTN+ stroma {int(pos.sum()):,} ({pos.mean():.2%})")

    counts = pd.DataFrame(rows)
    counts.to_csv(os.path.join(RESULTS_DIR, "R1-1e_boundary_counts.csv"),
                  index=False)

    # paired test as a function of the minimum arm size
    out = []
    for thr in THRESHOLDS:
        ok = counts[counts["n_bins"] >= thr]
        for name in HALLMARKS:
            w = ok.pivot_table(index="Sample", columns="group",
                               values=name).dropna()
            if len(w) < 3:
                continue
            t, p = stats.ttest_rel(w["nearest_POSTNpos"],
                                   w["nearest_POSTNneg"])
            delta = (w["nearest_POSTNpos"] - w["nearest_POSTNneg"])
            out.append(dict(min_bins=thr, pathway=name, n=len(w),
                            delta=float(delta.mean()), p_paired=float(p),
                            n_higher=int((delta > 0).sum())))
    thr_tab = pd.DataFrame(out)
    thr_tab.to_csv(os.path.join(RESULTS_DIR, "R1-1e_boundary_thresholds.csv"),
                   index=False)

    log("EMT, paired POSTN+ vs POSTN- nearest stroma, by minimum arm size:")
    for _, r in thr_tab[thr_tab.pathway == EMT].iterrows():
        log(f"  min {r['min_bins']:>3.0f} bins -> n = {int(r['n'])} patients, "
            f"delta = {r['delta']:+.4f}, P = {r['p_paired']:.4f}, "
            f"higher in {int(r['n_higher'])}/{int(r['n'])}")
    log("done")


if __name__ == "__main__":
    main()
