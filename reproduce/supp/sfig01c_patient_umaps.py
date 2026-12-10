#!/usr/bin/env python3
"""Supplementary Fig. 1c - UMAPs of the T-cell, myeloid, stromal (CAF), B-cell, normal
epithelial and tumor compartments coloured by patient.

Source notebook : 20250214_BICRC_integrate.ipynb (0-based cell index)
                  cell 77 (figure); cells 65, 67 and 70 (normal epithelium: object, subset,
                  neighbours, UMAP); cells 74 and 75 (B cells: subset, neighbours, UMAP);
                  cell 66 (tumor object); cells 15-16 (label "Normal" in the integrated object)
Environment     : envs/deep  (scanpy 1.10.4, rapids-singlecell 0.11.1, cuML 24.12; GPU)
Inputs (config) : xenium_tcell_h5ad, xenium_myeloid_h5ad, xenium_caf_h5ad, xenium_tumor_h5ad
                  (obs and obsm['X_umap']); xenium_full_h5ad and xenium_tumor_normal_h5ad
                  (obs and obsm['X_pca'])
Outputs         : <out_dir>/supp/sfig01/sfig01c_patient_umaps.png
                  <out_dir>/supp/sfig01/sfig01c_patient_colors.tsv   (colour of each patient per panel)
                  <out_dir>/summary/sfig01c.json
Run time        : 30 s, peak memory 3.5 GB; GPU for a few seconds, < 1 GB GPU memory (measured)

T-cell, myeloid, stromal and tumor panels: the embeddings stored in the objects written by the
subclustering steps (the same coordinates are stored in the annotated object).

B-cell and normal-epithelium panels: these two embeddings were computed inside the notebook
session (cells 70 and 75: rapids_singlecell.pp.neighbors(adata, random_state=0) and
rapids_singlecell.tl.umap(adata) on the stored principal components) and were not saved.
The script repeats the two calls on the GPU.
  B cells: subset of the integrated object (cell 74).
  Normal epithelium: the notebook holds two states.  Cell 67 as saved takes the normal cells
  of the integrated object (principal components of all cells); the output stored for cell
  77 was drawn in that state.  The published panel shows another layout, which is obtained
  when the same two calls are applied to the normal cells of the tumor + normal object
  (principal components of tumor and normal epithelial cells; the object of the commented
  line in cell 65, used by cells 72-73).  The default of the script is the state of the
  published panel; --normal-from-integrated follows cell 67 as saved.
GPU UMAP is reproducible to a limited numerical precision only, so the two recomputed layouts
agree with the published ones in shape, not point by point.
--cpu replaces the two GPU calls by scanpy's sc.pp.neighbors(random_state=0) and sc.tl.umap
(same method, another implementation, another layout).

Legend: cell 77 passes legend_loc=None to every panel and then collects the legend handles of
the first axes, which are empty, so the cell draws no legend; the patient legend of the
published panel was added to the figure outside this cell.  The colour that the palette
assigns to each patient in each panel is written to sfig01c_patient_colors.tsv (not part of
the cell).  The tumor object holds 22 patient categories (two patients have no tumor cells)
and the other five objects 24, so the palette positions of Pt-19 ... Pt-24 in the Tumor panel
are two earlier than in the other panels.

Only obs and the embeddings / principal components are read (the cells call ad.read_h5ad).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _supp_common as S  # noqa: E402
from _supp_common import C, config  # noqa: E402

C.use_agg()
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402


def embed(adata, cpu):
    """Cells 70 / 75."""
    if cpu:
        sc.pp.neighbors(adata, random_state=0)
        sc.tl.umap(adata)
    else:
        import rapids_singlecell
        rapids_singlecell.pp.neighbors(adata, random_state=0)
        rapids_singlecell.tl.umap(adata)
    return adata


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cpu", action="store_true", help="scanpy (CPU) instead of rapids-singlecell (GPU) for the two embeddings")
    ap.add_argument("--normal-from-integrated", action="store_true",
                    help="normal epithelium: principal components of the integrated object (cell 67 as saved)")
    args = ap.parse_args()

    t0 = time.time()
    outdir = config.out_dir("supp", "sfig01")

    # objects of the subclustering steps (cells 30, 41, 50, 66)
    adata_high_filtered_tcell = S.umap_adata(config.path("xenium_tcell_h5ad"), ["Patient"])
    adata_high_filtered_mye = S.umap_adata(config.path("xenium_myeloid_h5ad"), ["Patient"])
    adata_high_filtered_caf = S.umap_adata(config.path("xenium_caf_h5ad"), ["Patient"])
    adata_high_filtered_tumor = S.umap_adata(config.path("xenium_tumor_h5ad"), ["Patient"])

    # cell 5: integrated object without the doublet cluster
    full = config.path("xenium_full_h5ad")
    obs_all = C.read_obs(full, ["Cell_type_integrate"], with_index=False)
    keep = (obs_all["Cell_type_integrate"] != "Tumor-infiltrating immune cell").to_numpy()
    obs = obs_all[keep].copy()

    # cells 15-16
    obs["Major_cluster_pathol"] = obs["Cell_type_integrate"].astype(str).replace({
        "Endothelial": "Stromal", "CAF": "Stromal", "Fibroblast": "Stromal",
        "Epithelial": "Normal"
    })
    obs["Major_cluster_pathol"] = pd.Categorical(
        obs["Major_cluster_pathol"],
        categories=["Tumor", 'Normal', 'Stromal', 'Myeloid', 'T cell', 'B cell']
    )

    def rows_of(selected):                      # boolean mask over the cells of the file
        mask = np.zeros(len(keep), dtype=bool)
        mask[np.flatnonzero(keep)[np.asarray(selected)]] = True
        return mask

    # cells 65 / 67, 70
    if args.normal_from_integrated:
        adata_high_filtered_normal = S.pca_adata(full, ["Patient"], mask=rows_of(obs["Major_cluster_pathol"] == "Normal"))
    else:
        tumor_normal = config.path("xenium_tumor_normal_h5ad")
        obs_tn = C.read_obs(tumor_normal, ["Cell_type_integrate"], with_index=False)
        adata_high_filtered_normal = S.pca_adata(tumor_normal, ["Patient"],
                                                 mask=(obs_tn["Cell_type_integrate"] == "Normal").to_numpy())
    embed(adata_high_filtered_normal, args.cpu)

    # cells 74, 75
    adata_high_filtered_bcell = S.pca_adata(full, ["Patient"], mask=rows_of(obs["Cell_type_integrate"] == "B cell"))
    embed(adata_high_filtered_bcell, args.cpu)

    # cell 77
    sc.set_figure_params(scanpy=True, fontsize=12)
    fig, ax = plt.subplots(2, 3, figsize=(6, 4.5), constrained_layout=True)

    # T cell
    sc.pl.umap(
        adata_high_filtered_tcell,
        color=["Patient"],
        palette=sc.pl.palettes.zeileis_28,
        ax=ax[0][0], show=False,
        size=1, alpha=1,
        legend_loc=None
    )
    ax[0][0].set_title("T cell")

    # Myeloid
    sc.pl.umap(
        adata_high_filtered_mye,
        color=["Patient"],
        palette=sc.pl.palettes.zeileis_28,
        ax=ax[0][1], show=False,
        size=1, alpha=1,
        legend_loc=None
    )
    ax[0][1].set_title("Myeloid")

    # CAF
    sc.pl.umap(
        adata_high_filtered_caf,
        color=["Patient"],
        palette=sc.pl.palettes.zeileis_28,
        ax=ax[0][2], show=False,
        size=1, alpha=1,
        legend_loc=None
    )
    ax[0][2].set_title("CAF")

    # B cell
    sc.pl.umap(
        adata_high_filtered_bcell,
        color=["Patient"],
        palette=sc.pl.palettes.zeileis_28,
        ax=ax[1][0], show=False,
        size=1, alpha=1,
        legend_loc=None
    )
    ax[1][0].set_title("B cell")

    # Normal
    sc.pl.umap(
        adata_high_filtered_normal,
        color=["Patient"],
        palette=sc.pl.palettes.zeileis_28,
        ax=ax[1][1], show=False,
        size=1, alpha=1,
        legend_loc=None
    )
    ax[1][1].set_title("Normal")

    # Tumor
    sc.pl.umap(
        adata_high_filtered_tumor,
        color=["Patient"],
        palette=sc.pl.palettes.zeileis_28,
        ax=ax[1][2], show=False,
        size=1, alpha=1,
        legend_loc=None
    )
    ax[1][2].set_title("Tumor")

    # common legend of the figure
    handles, labels = ax[0][0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc='lower center',
        bbox_to_anchor=(0.5, -0.02),
        ncol=6, frameon=False, fontsize=8
    )

    C.savefig(outdir, "sfig01c_patient_umaps", fig, dpi=600, formats=("png",))

    # colour key (not part of the cell)
    panels = {"T cell": adata_high_filtered_tcell, "Myeloid": adata_high_filtered_mye, "CAF": adata_high_filtered_caf,
              "B cell": adata_high_filtered_bcell, "Normal": adata_high_filtered_normal, "Tumor": adata_high_filtered_tumor}
    key = pd.concat([pd.DataFrame({"panel": name, "Patient": list(a.obs["Patient"].cat.categories),
                                   "color": list(a.uns["Patient_colors"])}) for name, a in panels.items()])
    key.to_csv(os.path.join(outdir, "sfig01c_patient_colors.tsv"), sep="\t", index=False)

    S.write_summary("sfig01c", {
        "n_cells": {name: int(a.n_obs) for name, a in panels.items()},
        "n_patient_categories": {name: int(len(a.obs["Patient"].cat.categories)) for name, a in panels.items()},
        "embedding_of_B_cell_and_Normal_panels": "scanpy (CPU)" if args.cpu else "rapids-singlecell (GPU)",
        "principal_components_of_Normal_panel": "integrated object" if args.normal_from_integrated else "tumor + normal object",
        "n_legend_handles_drawn_by_the_cell": len(handles),
    }, t0)


if __name__ == "__main__":
    main()
