"""R1-6 / R1-7 / R3-2 / R3-3 / R3-8: distance-resolved tumour-cell states (Xenium).

For every NR resection specimen (n = 8) we compute, per tumour cell, the distance
to the nearest cell of each stromal reference population, then summarise Hallmark
programme scores per patient x distance stratum.

Reference populations
---------------------
POSTN_CAF        c3_POSTN+_CAF                       (R1-6)
MMP11_CAF        c4_MMP11+_CAF                       (R3-2)
EpiCAF_boundary  c0_Epi_CAF_boundary                 (R3-2 / R3-3)
NR_CAF           the three combined                  (manuscript definition)
NR_CAF_noBoundary POSTN+ and MMP11+ only             (R3-3 sensitivity)
other_CAF        every other CAF subcluster          (R3-8 control)
any_CAF          all CAFs                            (tumour-stroma boundary control)

Outputs
-------
xenium_distance_strata.csv     patient x reference x stratum, Hallmark means
xenium_nearest_caf.csv         distance-matched: boundary tumour cells split by
                               the identity of their nearest CAF (R3-8)
xenium_postn_high_low.csv      tumour cells adjacent to POSTN-high vs POSTN-low
                               CAFs (R1-7)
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
    NR_CAF_NO_BOUNDARY, NR_CAF_SUBCLUSTERS, RESULTS_DIR, XENIUM_ANNOT_H5AD,
    harmonise_response, read_gmt, spatial_xy,
)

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
    "Inflammatory Response",
]

# distance strata of the R1-6 analysis (um)
DIST_BINS = [0, 10, 20, 30, np.inf]
DIST_LABELS = ["0-10", "10-20", "20-30", ">30"]

MIN_CELLS = 30


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def nearest(query: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(target) == 0:
        return np.full(len(query), np.inf), np.full(len(query), -1)
    nn = NearestNeighbors(n_neighbors=1).fit(target)
    d, i = nn.kneighbors(query)
    return d.ravel(), i.ravel()


def main() -> None:
    log("loading annotated Xenium object")
    adata = sc.read_h5ad(XENIUM_ANNOT_H5AD)
    adata.obs = harmonise_response(adata.obs)
    obs = adata.obs
    log(f"{adata.shape}")

    hallmark = read_gmt()
    panel = set(adata.var_names)
    hm_sets = {h: [g for g in hallmark[h] if g in panel] for h in HALLMARKS}

    # Control for transcript bleed-through / segmentation spillover: the Hallmark
    # EMT set is rich in ECM genes that CAFs themselves express, so a tumour cell
    # sitting next to a CAF can score high purely from mis-assigned transcripts.
    # `EMT_tumor_intrinsic` keeps only EMT genes that are NOT enriched in NR CAFs
    # relative to every other cell (AUROC < 0.6 in xenium_marker_metrics.csv).
    met = pd.read_csv(os.path.join(RESULTS_DIR, "xenium_marker_metrics.csv"),
                      index_col="gene")
    caf_auroc = met["AUROC_NRCAF_vs_rest"]
    emt_all = hm_sets["Epithelial Mesenchymal Transition"]
    hm_sets["EMT_tumor_intrinsic"] = [
        g for g in emt_all if caf_auroc.get(g, 0.0) < 0.6]
    HALLMARKS.append("EMT_tumor_intrinsic")
    for h, gs in hm_sets.items():
        log(f"  {h}: {len(gs)} genes on the Xenium panel")

    sc_ = obs["subcluster"].astype(str)
    ct = obs["Cell_type_integrate"].astype(str)
    is_tumor = (ct == "Tumor").to_numpy()
    is_caf = (ct == "CAF").to_numpy()

    postn_expr = np.asarray(adata[:, "POSTN"].X.todense()).ravel()
    obs["POSTN_expr"] = postn_expr

    refs = {
        "POSTN_CAF": (sc_ == "c3_POSTN+_CAF").to_numpy(),
        "MMP11_CAF": (sc_ == "c4_MMP11+_CAF").to_numpy(),
        "EpiCAF_boundary": (sc_ == "c0_Epi_CAF_boundary").to_numpy(),
        "NR_CAF": sc_.isin(NR_CAF_SUBCLUSTERS).to_numpy(),
        "NR_CAF_noBoundary": sc_.isin(NR_CAF_NO_BOUNDARY).to_numpy(),
        "pCR_CAF": (sc_ == "c1_PI16+_CAF").to_numpy(),
        "other_CAF": is_caf & ~sc_.isin(NR_CAF_SUBCLUSTERS).to_numpy(),
        "any_CAF": is_caf,
    }

    samples = sorted(obs.loc[
        (obs["Timepoint"].astype(str) == "Resection") &
        (obs["Response"].astype(str) == "NR"), "Sample"].unique())
    log(f"NR resection samples: {samples}")

    rows_strata, rows_nearest, rows_hl = [], [], []

    for sample in samples:
        m = (obs["Sample"] == sample).to_numpy()
        idx = np.where(m)[0]
        sub_obs = obs.iloc[idx]
        xy = spatial_xy(sub_obs)
        tmask = is_tumor[idx]
        n_t = int(tmask.sum())
        log(f"{sample}: {len(idx):,} cells, {n_t:,} tumour cells")
        if n_t < 200:
            continue

        tsub = adata[idx[tmask]].copy()
        for h, gs in hm_sets.items():
            sc.tl.score_genes(tsub, gs, score_name=h, random_state=0)
        scores = tsub.obs[HALLMARKS].to_numpy()
        score_sd = scores.std(axis=0)  # for standardised effect sizes
        del tsub
        tum_xy = xy[tmask]

        dists = {}
        for name, gmask in refs.items():
            sel = gmask[idx]
            if sel.sum() < MIN_CELLS:
                continue
            d, _ = nearest(tum_xy, xy[sel])
            dists[name] = d
            strata = pd.cut(d, DIST_BINS, labels=DIST_LABELS, right=False,
                            include_lowest=True)
            for lab in DIST_LABELS:
                s = np.asarray(strata == lab)
                if s.sum() < MIN_CELLS:
                    continue
                rec = dict(Sample=sample, reference=name, dist_um=lab,
                           n_tumor_cells=int(s.sum()),
                           n_reference_cells=int(sel.sum()))
                for k, h in enumerate(HALLMARKS):
                    rec[h] = float(scores[s, k].mean())
                    rec[h + "__sd"] = float(score_sd[k])
                rows_strata.append(rec)

        # ---- R3-8: distance-matched, split by identity of nearest CAF
        caf_sel = is_caf[idx]
        if caf_sel.sum() >= MIN_CELLS:
            d_any, i_any = nearest(tum_xy, xy[caf_sel])
            caf_sub = sc_.to_numpy()[idx][caf_sel]
            nearest_sub = caf_sub[i_any]
            boundary = d_any <= 10.0
            groups = {
                "nearest_POSTN_CAF": nearest_sub == "c3_POSTN+_CAF",
                "nearest_MMP11_CAF": nearest_sub == "c4_MMP11+_CAF",
                "nearest_EpiCAF_boundary": nearest_sub == "c0_Epi_CAF_boundary",
                "nearest_other_CAF": ~np.isin(nearest_sub, NR_CAF_SUBCLUSTERS),
            }
            for gname, gsel in groups.items():
                s = boundary & gsel
                if s.sum() < MIN_CELLS:
                    continue
                rec = dict(Sample=sample, group=gname, n_tumor_cells=int(s.sum()),
                           mean_dist_um=float(d_any[s].mean()))
                for k, h in enumerate(HALLMARKS):
                    rec[h] = float(scores[s, k].mean())
                    rec[h + "__sd"] = float(score_sd[k])
                rows_nearest.append(rec)

            # ---- R1-7: POSTN-high vs POSTN-low CAF neighbours
            # CAFs are split at the sample-specific POSTN tertiles; tumour cells
            # touching both classes are excluded so the groups are disjoint.
            pe = postn_expr[idx][caf_sel]
            if (pe > 0).sum() >= MIN_CELLS:
                # POSTN-high = upper quartile of CAFs and strictly positive;
                # POSTN-negative = no POSTN transcript detected.
                hi_thr = max(np.quantile(pe, 0.75), 1e-6)
                lo_thr = 0.0
                hi_caf, lo_caf = pe >= hi_thr, pe <= lo_thr
                if hi_caf.sum() >= MIN_CELLS and lo_caf.sum() >= MIN_CELLS:
                    d_hi, _ = nearest(tum_xy, xy[caf_sel][hi_caf])
                    d_lo, _ = nearest(tum_xy, xy[caf_sel][lo_caf])
                    touch_hi, touch_lo = d_hi <= 10.0, d_lo <= 10.0
                    for gname, s in (("POSTNhigh_only", touch_hi & ~touch_lo),
                                     ("POSTNlow_only", touch_lo & ~touch_hi),
                                     ("both", touch_hi & touch_lo),
                                     ("neither", ~touch_hi & ~touch_lo)):
                        if s.sum() < MIN_CELLS:
                            continue
                        rec = dict(Sample=sample, group=gname,
                                   n_tumor_cells=int(s.sum()),
                                   postn_hi_thr=float(hi_thr),
                                   n_hi_caf=int(hi_caf.sum()),
                                   n_lo_caf=int(lo_caf.sum()))
                        for k, h in enumerate(HALLMARKS):
                            rec[h] = float(scores[s, k].mean())
                            rec[h + "__sd"] = float(score_sd[k])
                        rows_hl.append(rec)

    pd.DataFrame(rows_strata).to_csv(
        os.path.join(RESULTS_DIR, "xenium_distance_strata.csv"), index=False)
    pd.DataFrame(rows_nearest).to_csv(
        os.path.join(RESULTS_DIR, "xenium_nearest_caf.csv"), index=False)
    pd.DataFrame(rows_hl).to_csv(
        os.path.join(RESULTS_DIR, "xenium_postn_high_low.csv"), index=False)
    log("wrote result tables")


if __name__ == "__main__":
    main()
