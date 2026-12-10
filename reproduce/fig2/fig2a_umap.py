#!/usr/bin/env python3
"""Fig. 2a - UMAP of all cells of the integrated Xenium data set, coloured by major cluster.

Source notebook : 20250214_BICRC_integrate.ipynb, cells 5, 8-11 (0-based cell index)
Environment     : envs/deep  (scanpy 1.10.4)
Inputs (config) : xenium_full_h5ad
Outputs         : <out_dir>/fig2/fig2a_umap_major_cluster.png
                  <out_dir>/summary/fig2a.json   (number of cells, fraction per major cluster)

The embedding itself (neighbours + UMAP, computed with rapids-singlecell on the GPU) is stored
in obsm['X_umap'] of the input object and is not recomputed here.  Only obs and X_umap are
read from the file; the plotting call is the one of the notebook.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402
import config  # noqa: E402

C.use_agg()
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402


def main():
    t0 = time.time()
    out = config.out_dir("fig2")
    src = config.path("xenium_full_h5ad")

    # cell 5: load, exclude the doublet cluster
    obs = C.read_obs(src, ["Cell_type_integrate"])
    keep = (obs["Cell_type_integrate"] != "Tumor-infiltrating immune cell").values
    adata_high_filtered = C.obs_only_adata(src, ["Cell_type_integrate", "Sample"], mask=keep, obsm=("X_umap",))

    # cell 8
    sc.settings.set_figure_params(dpi=300, facecolor="white")

    # cells 9-10
    adata_high_filtered.obs["Major_cluster"] = adata_high_filtered.obs["Cell_type_integrate"].replace({
        "Endothelial": "Stromal", "CAF": "Stromal", "Fibroblast": "Stromal",
        "Tumor": "Epithelial"
    })
    adata_high_filtered.obs["Major_cluster"] = pd.Categorical(
        adata_high_filtered.obs["Major_cluster"],
        categories=['Epithelial', 'Stromal', 'Myeloid', 'T cell', 'B cell']
    )

    # cell 11
    fig, ax = plt.subplots(figsize=(3, 3))
    sc.pl.umap(
        adata_high_filtered,
        color=["Major_cluster"], palette=sc.pl.palettes.default_20, ax=ax, show=False,
        size=1, alpha=0.02, wspace=0.35,
    )
    C.savefig(out, "fig2a_umap_major_cluster", fig, formats=("png",))

    # cell 13
    frac = adata_high_filtered.obs["Major_cluster"].value_counts() / len(adata_high_filtered.obs["Major_cluster"])
    print(frac)
    C.write_summary("fig2a", {
        "n_cells": int(adata_high_filtered.n_obs),
        "n_samples": int(adata_high_filtered.obs["Sample"].nunique()),
        "fraction_per_major_cluster": {k: round(float(v), 6) for k, v in frac.items()},
    }, t0)


if __name__ == "__main__":
    main()
