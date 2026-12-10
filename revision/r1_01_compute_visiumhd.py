"""R1-1 / R3-7: Visium HD validation of NR-CAF markers and EMT programmes.

Computes and caches three result tables (transcriptome-wide, 18,085 genes,
independent of the targeted 5,001-gene Xenium panel):

  A) visiumhd_A_dist_stroma.csv
     NR-CAF marker expression in non-epithelial (stromal) bins stratified by
     distance to the nearest residual-tumour bin, per sample.

  B) visiumhd_B_pseudobulk_stroma.csv
     Per-sample stromal pseudobulk expression of NR-CAF / pCR-CAF / pan-CAF
     markers, for NR-vs-pCR and Pre-vs-Resection comparisons.

  C) visiumhd_C_emt_gradient.csv
     Hallmark pathway scores in residual-tumour bins stratified by distance to
     the nearest POSTN+ stromal bin, together with a distance-matched
     POSTN-negative stromal control (R3-8).

Run:  python r1_01_compute_visiumhd.py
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
from _visium_common import (  # noqa: E402
    BIN_SIZE_UM, DIST_LABELS, FIGURES_DIR, HALLMARK_GMT, NR_CAF_GENES,
    PAN_CAF_GENES, PCR_CAF_GENES, RESULTS_DIR, VISIUM_H5AD, grid_coords_um,
    nearest_distance_um, read_gmt, response_of, stratify_distance,
)

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

MARKER_GENES = NR_CAF_GENES + PCR_CAF_GENES + PAN_CAF_GENES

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

# minimum bins for a sample to enter a given analysis
MIN_TUMOR_BINS = 500
MIN_STROMA_BINS = 1000
# a stromal bin is called POSTN+ when it carries at least this many POSTN UMIs
POSTN_POS_COUNTS = 2
# minimum bins per arm in the distance-matched boundary test (analysis D).
# Set to 1 so that all eight NR resections contribute -- see
# r1_01e_boundary_sensitivity.py for the full threshold sweep.
MIN_BOUNDARY_ARM_BINS = 1
# minimum bins per distance stratum in analysis C.  Set to 1 for the same reason
# as MIN_BOUNDARY_ARM_BINS.  Analysis A keeps its own 50-bin rule.
MIN_STRATUM_BINS = 1


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    log(f"loading {VISIUM_H5AD}")
    adata = sc.read_h5ad(VISIUM_H5AD)
    log(f"loaded {adata.shape}")

    adata.var_names_make_unique()
    # keep raw counts for the POSTN+ bin definition, then CP10k + log1p
    postn_counts = np.asarray(
        adata[:, "POSTN"].X.todense()).ravel().astype(np.int32)
    adata.obs["POSTN_counts"] = postn_counts

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    log("normalised (CP10k + log1p)")

    hallmark_sets = read_gmt(HALLMARK_GMT)
    for name in HALLMARKS:
        assert name in hallmark_sets, name

    obs = adata.obs
    obs["Response"] = pd.Categorical(
        [response_of(p) for p in obs["Patient"].astype(str)],
        categories=["NR", "MPR", "pCR"])

    var_pos = {g: adata.var_names.get_loc(g) for g in MARKER_GENES}
    X = adata.X.tocsc()  # column slicing for marker genes
    log("converted to CSC for gene slicing")

    samples = list(obs["Sample"].cat.categories)

    rows_A, rows_B, rows_C, rows_D = [], [], [], []

    for si, sample in enumerate(samples):
        m = (obs["Sample"] == sample).to_numpy()
        idx = np.where(m)[0]
        sub_obs = obs.iloc[idx]
        patient = str(sub_obs["Patient"].iloc[0])
        timepoint = str(sub_obs["Timepoint"].iloc[0])
        resp = response_of(patient)

        xy = grid_coords_um(sub_obs)
        sg = sub_obs["strict_group"].astype(str).to_numpy()
        is_tumor = sg == "Epi-Tumor"
        is_stroma = sg == "Non-epithelial"
        n_t, n_s = int(is_tumor.sum()), int(is_stroma.sum())
        log(f"[{si + 1}/{len(samples)}] {sample} ({resp}/{timepoint}) "
            f"tumour={n_t} stroma={n_s}")

        # ------------------------------------------------ B: stromal pseudobulk
        if n_s >= MIN_STROMA_BINS:
            srows = idx[is_stroma]
            depth = float(sub_obs["total_counts"].to_numpy()[is_stroma].mean())
            for g, j in var_pos.items():
                col = X[srows, j]
                rows_B.append(dict(
                    Sample=sample, Patient=patient, Timepoint=timepoint,
                    Response=resp, gene=g, n_bins=n_s,
                    mean_stroma_counts=depth,
                    mean_expr=float(col.mean()),
                    frac_expr=float(col.getnnz() / n_s)))

        # ------------------------- A: marker expression vs distance to tumour
        if n_t >= MIN_TUMOR_BINS and n_s >= MIN_STROMA_BINS:
            d = nearest_distance_um(xy[is_stroma], xy[is_tumor])
            strata = stratify_distance(d)
            srows = idx[is_stroma]
            for lab in DIST_LABELS:
                sel = np.asarray(strata == lab)
                if sel.sum() < 50:
                    continue
                rr = srows[sel]
                for g, j in var_pos.items():
                    col = X[rr, j]
                    rows_A.append(dict(
                        Sample=sample, Patient=patient, Timepoint=timepoint,
                        Response=resp, dist_um=lab, n_bins=int(sel.sum()),
                        gene=g, mean_expr=float(col.mean()),
                        frac_expr=float(col.getnnz() / sel.sum())))

        # ------------------------------------ C: EMT vs distance to POSTN+ stroma
        if n_t >= MIN_TUMOR_BINS and n_s >= MIN_STROMA_BINS:
            postn_s = sub_obs["POSTN_counts"].to_numpy()[is_stroma]
            pos = postn_s >= POSTN_POS_COUNTS
            if pos.sum() >= 100:
                stroma_xy = xy[is_stroma]
                tum_xy = xy[is_tumor]
                d_postn = nearest_distance_um(tum_xy, stroma_xy[pos])
                d_neg = nearest_distance_um(tum_xy, stroma_xy[~pos])
                d_any = nearest_distance_um(tum_xy, stroma_xy)

                tsub = adata[idx[is_tumor]].copy()
                for name in HALLMARKS:
                    sc.tl.score_genes(
                        tsub, hallmark_sets[name], score_name=name,
                        random_state=0)
                scores = tsub.obs[HALLMARKS].to_numpy()

                for ref, dd in (("POSTNpos", d_postn), ("POSTNneg", d_neg),
                                ("AnyStroma", d_any)):
                    strata = stratify_distance(dd)
                    for lab in DIST_LABELS:
                        sel = np.asarray(strata == lab)
                        if sel.sum() < MIN_STRATUM_BINS:
                            continue
                        rec = dict(
                            Sample=sample, Patient=patient,
                            Timepoint=timepoint, Response=resp,
                            reference=ref, dist_um=lab,
                            n_bins=int(sel.sum()),
                            n_postn_pos_stroma=int(pos.sum()),
                            frac_postn_pos_stroma=float(pos.mean()))
                        for k, name in enumerate(HALLMARKS):
                            rec[name] = float(scores[sel, k].mean())
                        rows_C.append(rec)

                # boundary-restricted variant: only tumour bins that already
                # touch stroma (<=1 bin ring), so the general tumour-stroma
                # boundary effect is held constant
                touch = d_any <= BIN_SIZE_UM * 1.5
                if touch.sum() >= 100:
                    strata = stratify_distance(d_postn[touch])
                    stouch = scores[touch]
                    for lab in DIST_LABELS:
                        sel = np.asarray(strata == lab)
                        if sel.sum() < MIN_STRATUM_BINS:
                            continue
                        rec = dict(
                            Sample=sample, Patient=patient,
                            Timepoint=timepoint, Response=resp,
                            reference="POSTNpos_boundaryOnly", dist_um=lab,
                            n_bins=int(sel.sum()),
                            n_postn_pos_stroma=int(pos.sum()),
                            frac_postn_pos_stroma=float(pos.mean()))
                        for k, name in enumerate(HALLMARKS):
                            rec[name] = float(stouch[sel, k].mean())
                        rows_C.append(rec)

                # D) distance-matched specificity test (R3-8):
                # among tumour bins that touch stroma, split by whether the
                # *nearest* stromal bin is POSTN+ or POSTN-.  Both groups sit at
                # the same tumour-stroma boundary, so the only difference is the
                # identity of the adjacent stromal bin.
                nn_all = NearestNeighbors(n_neighbors=1).fit(stroma_xy)
                _, nn_idx = nn_all.kneighbors(tum_xy)
                nearest_is_pos = pos[nn_idx.ravel()]
                for grp, mask in (("nearest_POSTNpos", touch & nearest_is_pos),
                                  ("nearest_POSTNneg", touch & ~nearest_is_pos)):
                    if mask.sum() < MIN_BOUNDARY_ARM_BINS:
                        continue
                    rec = dict(
                        Sample=sample, Patient=patient, Timepoint=timepoint,
                        Response=resp, group=grp, n_bins=int(mask.sum()),
                        frac_postn_pos_stroma=float(pos.mean()),
                        mean_counts=float(
                            sub_obs["total_counts"].to_numpy()[is_tumor][mask].mean()))
                    for k, name in enumerate(HALLMARKS):
                        rec[name] = float(scores[mask, k].mean())
                    rows_D.append(rec)
                del tsub

    pd.DataFrame(rows_D).to_csv(
        os.path.join(RESULTS_DIR, "visiumhd_D_matched_boundary.csv"), index=False)
    pd.DataFrame(rows_A).to_csv(
        os.path.join(RESULTS_DIR, "visiumhd_A_dist_stroma.csv"), index=False)
    pd.DataFrame(rows_B).to_csv(
        os.path.join(RESULTS_DIR, "visiumhd_B_pseudobulk_stroma.csv"), index=False)
    pd.DataFrame(rows_C).to_csv(
        os.path.join(RESULTS_DIR, "visiumhd_C_emt_gradient.csv"), index=False)
    log("wrote result tables to " + RESULTS_DIR)


if __name__ == "__main__":
    main()
