#!/usr/bin/env python3
"""Supplementary Fig. 1a - UMAP of all cells coloured by the expression of marker genes
(EPCAM, CDH1, CD3E, CD68, COL5A1, COL4A1, MYLK, PECAM1).

Source notebook : 20250214_BICRC_integrate.ipynb, section "Major cluster", cells 5 and 12
                  (0-based cell index)
Environment     : envs/deep  (scanpy 1.10.4, matplotlib 3.10.0)
Inputs (config) : xenium_full_h5ad (obs['Cell_type_integrate'], obsm['X_umap'] and the eight
                  gene columns of X)
Outputs         : <out_dir>/supp/sfig01/sfig01a_marker_umaps.png
                  <out_dir>/summary/sfig01a.json   (number of cells, colour-scale maxima)
Run time        : 1.5 min, peak memory 2.8 GB (measured)

Cell 5 loads the integrated object and removes the cluster "Tumor-infiltrating immune cell"
(2,829,869 cells remain); cell 12 draws the eight genes with
sc.pl.umap(..., cmap="viridis", size=1, alpha=1, wspace=0.35) after
sc.set_figure_params(scanpy=True, fontsize=24).  The values are those stored in X of the
object (normalised, log-transformed); the embedding is the one stored in the object.

Instead of the whole expression matrix (10 GB) only the eight gene columns are read, in row
chunks; the plotting call is unchanged.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _supp_common as S  # noqa: E402
from _supp_common import C, config  # noqa: E402

C.use_agg()
import scanpy as sc  # noqa: E402

GENES = ["EPCAM", "CDH1", "CD3E", "CD68", "COL5A1", "COL4A1", "MYLK", "PECAM1"]


def main():
    t0 = time.time()
    outdir = config.out_dir("supp", "sfig01")
    src = config.path("xenium_full_h5ad")

    # cell 5: exclude doublet cell
    obs = C.read_obs(src, ["Cell_type_integrate"], with_index=False)
    keep = (obs["Cell_type_integrate"] != "Tumor-infiltrating immune cell").to_numpy()
    adata_high_filtered = S.expression_adata(src, GENES, ["Cell_type_integrate"], mask=keep)

    # cell 12
    sc.set_figure_params(scanpy=True, fontsize=24)

    fig = sc.pl.umap(
        adata_high_filtered,
        color=["EPCAM", "CDH1", "CD3E", "CD68", "COL5A1", "COL4A1", "MYLK", "PECAM1"],
        cmap="viridis",
        size=1, alpha=1,
        wspace=0.35,
        return_fig=True
    )
    C.savefig(outdir, "sfig01a_marker_umaps", fig, dpi=300, formats=("png",))

    x = adata_high_filtered.X
    S.write_summary("sfig01a", {
        "n_cells": int(adata_high_filtered.n_obs),
        "genes": GENES,
        "max_value": {g: round(float(x[:, i].max()), 3) for i, g in enumerate(GENES)},
        "fraction_of_cells_with_expression": {g: round(float((x[:, i] > 0).mean()), 4) for i, g in enumerate(GENES)},
    }, t0)


if __name__ == "__main__":
    main()
