#!/usr/bin/env python3
"""Fig. 3a - UMAPs of the T-cell, myeloid and stromal subclusters.

Source notebook : 20250214_BICRC_integrate.ipynb, cells 59-61 (0-based cell index)
Environment     : envs/deep  (scanpy 1.10.4)
Inputs (config) : xenium_annotated_h5ad
Outputs         : <out_dir>/fig3/fig3a_subcluster_umap.png
                  <out_dir>/summary/fig3a.json   (cells and subclusters per cell type)

The per-cell-type embeddings (Leiden clustering and UMAP, rapids-singlecell on the GPU) are
stored in the input object and are not recomputed.  Only obs and obsm['X_umap'] are read.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402
import config  # noqa: E402

C.use_agg()
import matplotlib.pyplot as plt  # noqa: E402
import scanpy as sc  # noqa: E402


def main():
    t0 = time.time()
    out = config.out_dir("fig3")
    src = config.path("xenium_annotated_h5ad")

    # cells 59-60
    adata_high_filtered_concat = C.obs_only_adata(src, ["Cell_type_integrate", "leiden"], obsm=("X_umap",))
    adata_high_filtered_mye = adata_high_filtered_concat[adata_high_filtered_concat.obs["Cell_type_integrate"] == "Myeloid"]
    adata_high_filtered_tcell = adata_high_filtered_concat[adata_high_filtered_concat.obs["Cell_type_integrate"] == "T cell"]
    adata_high_filtered_caf = adata_high_filtered_concat[adata_high_filtered_concat.obs["Cell_type_integrate"] == "CAF"]

    # cell 61
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3), constrained_layout=True)

    # T cell
    sc.pl.umap(
        adata_high_filtered_tcell,
        color=["leiden"],
        palette=sc.pl.palettes.default_20,
        ax=ax[0], show=False,
        size=1, alpha=1,
    )
    handles, labels = ax[0].get_legend_handles_labels()
    ax[0].legend(
        handles, labels,
        loc='upper left', bbox_to_anchor=(1.05, 1),
        ncol=1, frameon=False, fontsize=8
    )

    # Myeloid
    sc.pl.umap(
        adata_high_filtered_mye,
        color=["leiden"],
        palette=sc.pl.palettes.default_20,
        ax=ax[1], show=False,
        size=1, alpha=1,
    )
    handles, labels = ax[1].get_legend_handles_labels()
    ax[1].legend(
        handles, labels,
        loc='upper left', bbox_to_anchor=(1.05, 1),
        ncol=1, frameon=False, fontsize=8
    )

    # CAF
    sc.pl.umap(
        adata_high_filtered_caf,
        color=["leiden"],
        palette=sc.pl.palettes.default_20,
        ax=ax[2], show=False,
        size=1, alpha=1,
    )
    handles, labels = ax[2].get_legend_handles_labels()
    ax[2].legend(
        handles, labels,
        loc='upper left', bbox_to_anchor=(1.05, 1),
        ncol=1, frameon=False, fontsize=8
    )

    C.savefig(out, "fig3a_subcluster_umap", fig, formats=("png",))

    C.write_summary("fig3a", {
        "T cell": {"n_cells": adata_high_filtered_tcell.n_obs, "n_subclusters": adata_high_filtered_tcell.obs["leiden"].nunique()},
        "Myeloid": {"n_cells": adata_high_filtered_mye.n_obs, "n_subclusters": adata_high_filtered_mye.obs["leiden"].nunique()},
        "Stromal": {"n_cells": adata_high_filtered_caf.n_obs, "n_subclusters": adata_high_filtered_caf.obs["leiden"].nunique()},
    }, t0)


if __name__ == "__main__":
    main()
