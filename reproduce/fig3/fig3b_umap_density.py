#!/usr/bin/env python3
"""Fig. 3b - density of cells in UMAP space per time point and response group, for T cells,
myeloid cells and stromal cells.

Status          : RECONSTRUCTION.  The executed notebook cell that produced the three density
                  panels of Fig. 3b was not kept.  The integrate notebook contains the same
                  analysis for tumor cells (20250214_BICRC_integrate.ipynb, cells 137-138:
                  sc.tl.embedding_density(basis='umap', groupby='Timepoint_Response') followed
                  by sc.pl.embedding_density(ncols=3)); this script applies those two calls to
                  the three cell types of Fig. 3b.  The dashed outlines of the published panel
                  were drawn by hand.  The output has not been compared numerically with the
                  published panel (image panel, no source data).
Environment     : envs/deep  (scanpy 1.10.4, scipy 1.15.1)
Inputs (config) : xenium_annotated_h5ad
Outputs         : <out_dir>/fig3/fig3b_umap_density_<cell type>.png
                  <out_dir>/summary/fig3b.json   (cells per time point x response group)

Run time: the Gaussian kernel density estimate is quadratic in the number of cells of a group
(single core); see README for the measured time.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402
import config  # noqa: E402

C.use_agg()
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402


def main():
    t0 = time.time()
    out = config.out_dir("fig3")
    src = config.path("xenium_annotated_h5ad")

    adata_high_filtered_concat = C.obs_only_adata(
        src, ["Cell_type_integrate", "Timepoint", "Response"], obsm=("X_umap",))

    summary = {}
    for cell_type, label in [("T cell", "Tcell"), ("Myeloid", "Myeloid"), ("CAF", "Stromal")]:
        adata = adata_high_filtered_concat[adata_high_filtered_concat.obs["Cell_type_integrate"] == cell_type].copy()

        # cell 137 (written there for the tumor cells)
        adata.obs["Timepoint_Response"] = adata.obs["Timepoint"].astype(str) + "_" + adata.obs["Response"].astype(str)

        sc.tl.embedding_density(
            adata,
            basis='umap', groupby='Timepoint_Response',
        )

        adata.obs["Timepoint_Response"] = pd.Categorical(
            adata.obs["Timepoint_Response"],
            categories=[
                "Pre_SD", "JustAfter_SD", "Resection_SD",
                "Pre_MPR", "JustAfter_MPR", "Resection_MPR",
                "Pre_CR", "JustAfter_CR", "Resection_CR",
            ]
        )

        # cell 138
        fig = sc.pl.embedding_density(
            adata, ncols=3,
            basis='umap', key="umap_density_Timepoint_Response", show=False, return_fig=True,
        )
        fig.savefig(os.path.join(out, f"fig3b_umap_density_{label}.png"), dpi=200, bbox_inches="tight")

        summary[label] = adata.obs["Timepoint_Response"].value_counts().sort_index().to_dict()
        print(f"[fig3b] {label}: done after {time.time() - t0:.0f} s", flush=True)

    C.write_summary("fig3b", {"cells_per_group": summary,
                              "status": "reconstruction; not compared with the published panel"}, t0)


if __name__ == "__main__":
    main()
