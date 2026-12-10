"""R1-1b: the evidence behind the Visium HD bin annotation, and what the four
distance references in analysis C actually are.

Two things are computed here, both raised on reading `R1-1_visiumhd_validation`.

**1. Is the bin annotation defensible?**  Every result in R1-1 rests on
`obs['strict_group']`, which splits the 2,505,841 bins into `Epi-Tumor`,
`Epi-Normal`, `Epi-Ambiguous` and `Non-epithelial` (the "stromal" bins).  The
notebook used that label without showing where it comes from, so this script
produces the three standard pieces of evidence:

  UMAP          a stratified subsample of bins embedded from the transcriptome
                alone, coloured by the annotation.  If the labels are real the
                groups separate without ever having been told to.
  dot plot      canonical lineage markers against each label -- epithelial
                keratins, fibroblast collagens, immune, endothelial, smooth
                muscle -- so the identity of each group is readable rather than
                asserted.
  spatial       the same labels on the tissue, where epithelium should form
                glands and stroma should fill between them.

The embedding is batch-corrected across the 52 sections with Harmony, because
without it a UMAP of Visium HD bins separates by section and says nothing about
cell identity.

**2. What are POSTNpos, POSTNneg, AnyStroma and POSTNpos_boundaryOnly?**

They are *not* four cell populations.  In analysis C the cells being measured
are always the same -- residual-tumour bins (`Epi-Tumor`) -- and these four
names are the **reference set that the distance axis is measured from**:

  POSTNpos              distance to the nearest POSTN+ stromal bin, where a
                        stromal bin is called POSTN+ if it carries >= 2 raw
                        POSTN UMIs
  POSTNneg              distance to the nearest POSTN-negative stromal bin
                        (< 2 POSTN UMIs).  The specificity control: same
                        stroma, same tissue, POSTN absent
  AnyStroma             distance to the nearest stromal bin of any kind.  The
                        generic tumour-stroma boundary control -- if EMT simply
                        rises at any stromal interface, this reference shows it
  POSTNpos_boundaryOnly distance to the nearest POSTN+ stromal bin, but only
                        for tumour bins that already touch stroma (within 1.5
                        bin widths, 24 um).  This holds the boundary effect
                        constant and asks whether POSTN+ stroma adds anything
                        on top of it

This script exports, for representative sections, the per-bin coordinates and
memberships needed to draw all four on the tissue, so the definitions can be
seen rather than read.

Output: results/R1-1b_umap.csv           subsampled bins with UMAP coordinates
        results/R1-1b_dotplot.csv        marker x annotation, mean and detection
        results/R1-1b_cluster_dotplot.csv  marker x graph-based cluster
        results/R1-1b_spatial_<Sample>.csv  per-bin map for the spatial figures
        results/R1-1b_composition.csv    bins per annotation per section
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
    BIN_SIZE_UM, HALLMARK_GMT, RESULTS_DIR, VISIUM_H5AD, grid_coords_um,
    nearest_distance_um, read_gmt, response_of)

warnings.filterwarnings("ignore")

# subsample for the embedding: enough bins to show structure, few enough that
# Harmony and UMAP finish in minutes
BINS_PER_SAMPLE = 3000
N_HVG = 2000
N_PCS = 50
SEED = 0

POSTN_POS_COUNTS = 2          # same threshold as r1_01_compute_visiumhd.py

# sections exported for the spatial figures: two NR resections and an MPR
# resection for contrast
SPATIAL_SAMPLES = ["Pt-4_Resection", "Pt-3_Resection", "Pt-16_Resection"]

MARKER_PANEL = [
    # epithelium
    ("Epithelium", ["EPCAM", "KRT8", "KRT19", "CDH1", "TFF3"]),
    # fibroblast / CAF
    ("Fibroblast", ["COL1A1", "COL1A2", "DCN", "LUM", "PDPN", "FAP"]),
    ("NR CAF", ["POSTN", "MMP11", "WNT5A", "SULF1", "COL10A1"]),
    ("pCR CAF", ["PI16", "SFRP1", "CXCL12"]),
    # other stromal lineages that live inside "Non-epithelial"
    ("Immune", ["PTPRC", "CD3E", "CD68", "MS4A1"]),
    ("Endothelium", ["PECAM1", "VWF"]),
    ("Smooth muscle", ["ACTA2", "DES", "MYH11"]),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def marker_table(adata: sc.AnnData, groupby: str, genes: list[str],
                 lineage: dict[str, str]) -> pd.DataFrame:
    """Mean log-normalised expression and detection rate per group."""
    X = adata[:, genes].X.tocsc()
    grp = adata.obs[groupby].astype(str).to_numpy()
    rows = []
    for g in pd.unique(grp):
        sel = np.flatnonzero(grp == g)
        sub = X[sel]
        for j, gene in enumerate(genes):
            col = sub[:, j]
            rows.append(dict(group=g, gene=gene, lineage=lineage[gene],
                             n_bins=len(sel),
                             mean_expr=float(col.mean()),
                             frac_expr=float(col.getnnz() / len(sel))))
    return pd.DataFrame(rows)


def export_spatial(adata: sc.AnnData, sample: str,
                   hallmark: dict[str, list[str]]) -> pd.DataFrame | None:
    """Per-bin map of one section, with all four distance references."""
    m = (adata.obs["Sample"] == sample).to_numpy()
    if m.sum() == 0:
        log(f"  {sample}: not present -- skipped")
        return None
    sub = adata[m]
    o = sub.obs
    xy = grid_coords_um(o)
    sg = o["strict_group"].astype(str).to_numpy()
    is_tumor, is_stroma = sg == "Epi-Tumor", sg == "Non-epithelial"
    postn = o["POSTN_counts"].to_numpy()

    d = pd.DataFrame({
        "x_um": xy[:, 0], "y_um": xy[:, 1], "strict_group": sg,
        "POSTN_counts": postn,
        "is_postn_pos_stroma": is_stroma & (postn >= POSTN_POS_COUNTS),
    }, index=o.index)

    stroma_xy = xy[is_stroma]
    pos = postn[is_stroma] >= POSTN_POS_COUNTS
    if is_tumor.sum() < 50 or pos.sum() < 50:
        log(f"  {sample}: too few tumour or POSTN+ stromal bins -- skipped")
        return None

    tum_xy = xy[is_tumor]
    d.loc[is_tumor, "dist_POSTNpos"] = nearest_distance_um(
        tum_xy, stroma_xy[pos])
    d.loc[is_tumor, "dist_POSTNneg"] = nearest_distance_um(
        tum_xy, stroma_xy[~pos])
    d_any = nearest_distance_um(tum_xy, stroma_xy)
    d.loc[is_tumor, "dist_AnyStroma"] = d_any
    # the boundary-only subset, and which stromal bin each tumour bin faces
    d.loc[is_tumor, "touches_stroma"] = d_any <= BIN_SIZE_UM * 1.5
    nn = NearestNeighbors(n_neighbors=1).fit(stroma_xy)
    _, nn_idx = nn.kneighbors(tum_xy)
    d.loc[is_tumor, "nearest_stroma_is_POSTNpos"] = pos[nn_idx.ravel()]

    # EMT on the tumour bins, so the spatial figure can show the readout itself
    tsub = sub[is_tumor].copy()
    sc.tl.score_genes(tsub, hallmark["Epithelial Mesenchymal Transition"],
                      score_name="EMT", random_state=0)
    d.loc[is_tumor, "EMT"] = tsub.obs["EMT"].to_numpy()

    d["Sample"] = sample
    d["Response"] = response_of(str(o["Patient"].iloc[0]))
    log(f"  {sample}: {len(d):,} bins | tumour {int(is_tumor.sum()):,} | "
        f"stroma {int(is_stroma.sum()):,} | POSTN+ stroma {int(pos.sum()):,} "
        f"| boundary tumour {int(d['touches_stroma'].sum()):,}")
    return d


def main() -> None:
    rng = np.random.default_rng(SEED)
    log(f"loading {VISIUM_H5AD}")
    adata = sc.read_h5ad(VISIUM_H5AD)
    adata.var_names_make_unique()
    log(f"loaded {adata.shape}")

    adata.obs["POSTN_counts"] = np.asarray(
        adata[:, "POSTN"].X.todense()).ravel().astype(np.int32)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    log("normalised (CP10k + log1p)")

    adata.obs["Response"] = [response_of(str(p))
                             for p in adata.obs["Patient"]]

    # ------------------------------------------------ composition per section
    comp = (adata.obs.groupby("Sample", observed=True)["strict_group"]
            .value_counts().unstack(fill_value=0))
    meta = adata.obs.groupby("Sample", observed=True)[
        ["Response", "Timepoint", "Patient"]].first()
    comp = meta.join(comp).reset_index()
    comp.to_csv(os.path.join(RESULTS_DIR, "R1-1b_composition.csv"),
                index=False)
    log(f"composition of {comp.shape[0]} sections written")

    # ------------------------------------------------------------- dot plots
    panel = [g for _, gs in MARKER_PANEL for g in gs if g in adata.var_names]
    lineage = {g: lin for lin, gs in MARKER_PANEL for g in gs}
    missing = [g for _, gs in MARKER_PANEL for g in gs
               if g not in adata.var_names]
    if missing:
        log(f"markers absent from the panel and dropped: {missing}")

    marker_table(adata, "strict_group", panel, lineage).to_csv(
        os.path.join(RESULTS_DIR, "R1-1b_dotplot.csv"), index=False)
    marker_table(adata, "graphclust", panel, lineage).to_csv(
        os.path.join(RESULTS_DIR, "R1-1b_cluster_dotplot.csv"), index=False)
    log(f"dot-plot tables written ({len(panel)} markers)")

    # ------------------------------------------------------- spatial exports
    hallmark = read_gmt(HALLMARK_GMT)
    for s in SPATIAL_SAMPLES:
        d = export_spatial(adata, s, hallmark)
        if d is not None:
            d.to_csv(os.path.join(RESULTS_DIR, f"R1-1b_spatial_{s}.csv"))

    # -------------------------------------------------------------- embedding
    idx = []
    for s, g in adata.obs.groupby("Sample", observed=True).groups.items():
        a = np.asarray(g)
        take = min(BINS_PER_SAMPLE, len(a))
        idx.append(rng.choice(a, take, replace=False))
    idx = np.concatenate(idx)
    sub = adata[idx].copy()
    del adata
    log(f"subsampled {sub.shape[0]:,} bins from {sub.obs.Sample.nunique()} "
        f"sections for the embedding")

    # marker values are taken before the HVG subset and scaling, so the
    # embedding can be coloured by raw normalised expression
    umap_markers = [g for g in ("EPCAM", "KRT8", "COL1A1", "DCN", "PTPRC",
                                "CD68", "PECAM1", "ACTA2", "POSTN", "PI16")
                    if g in sub.var_names]
    marker_vals = pd.DataFrame(
        np.asarray(sub[:, umap_markers].X.todense()),
        columns=umap_markers, index=sub.obs_names)

    sc.pp.highly_variable_genes(sub, n_top_genes=N_HVG, batch_key="Sample")
    sub = sub[:, sub.var.highly_variable].copy()
    sc.pp.scale(sub, max_value=10)
    sc.tl.pca(sub, n_comps=N_PCS, svd_solver="arpack", random_state=SEED)
    log("PCA done; running Harmony across sections")
    # called directly rather than through sc.external.pp.harmony_integrate,
    # whose return-shape handling does not match harmonypy 0.2.0
    import harmonypy
    ho = harmonypy.run_harmony(sub.obsm["X_pca"], sub.obs, ["Sample"],
                               max_iter_harmony=20)
    z = np.asarray(ho.Z_corr)
    if z.shape[0] == N_PCS:                      # harmonypy returns PCs x cells
        z = z.T
    assert z.shape == (sub.n_obs, N_PCS), z.shape
    sub.obsm["X_pca_harmony"] = z
    sc.pp.neighbors(sub, use_rep="X_pca_harmony", n_neighbors=15,
                    random_state=SEED)
    log("neighbours done; running UMAP")
    sc.tl.umap(sub, random_state=SEED)

    out = pd.DataFrame(sub.obsm["X_umap"], columns=["UMAP1", "UMAP2"],
                       index=sub.obs_names)
    for c in ("Sample", "Patient", "Response", "Timepoint", "strict_group",
              "graphclust", "is_epithelial", "spatnic_pred", "total_counts",
              "POSTN_counts"):
        if c in sub.obs:
            out[c] = sub.obs[c].to_numpy()
    out = out.join(marker_vals)
    out.to_csv(os.path.join(RESULTS_DIR, "R1-1b_umap.csv"))
    log(f"UMAP written ({out.shape[0]:,} bins)")
    log("done")


if __name__ == "__main__":
    main()
