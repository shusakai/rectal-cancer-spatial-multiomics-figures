#!/usr/bin/env python3
"""Fig. 2c - spatial maps of the major cell types of all samples, by time point and response.

Source notebook : 20250214_BICRC_integrate.ipynb, cells 307-315, 318, 320 (0-based cell index);
                  colours as set by cell 319
Environment     : envs/deep  (squidpy 1.6.2)
Inputs (config) : xenium_full_h5ad, xenium_tumor_normal_h5ad   (obs only)
Outputs         : <out_dir>/fig2/fig2c_spatial_maps.png
                  <out_dir>/summary/fig2c.json

The cells build one object from the integrated object without its tumor cells and the
tumor + normal epithelium object, keep the cells labelled Tumor, Normal, Stromal (label "CAF"
of the integrated object), Myeloid, T cell or B cell, place the samples of each patient next
to each other (three rows of patients), and draw one map per time point and response group.
Only obs is read here (the maps use the cell positions and labels); the object handed to
squidpy has a one-column placeholder X.  Scale bars were added when the figure was assembled.
The figure is written as PNG only (2.3 million points).
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402
import config  # noqa: E402

C.use_agg()
import anndata as ad  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import squidpy as sq  # noqa: E402

COLS = ["Cell_type_integrate", "Sample", "sample", "Patient", "Timepoint", "Response", "imagecol", "imagerow"]


def main():
    t0 = time.time()
    out = config.out_dir("fig2")

    # cells 307-308: integrated object, exclude doublet cell
    obs = C.read_obs(config.path("xenium_full_h5ad"), COLS)
    obs = obs[obs["Cell_type_integrate"] != "Tumor-infiltrating immune cell"]

    # cell 309
    obs_tumor = C.read_obs(config.path("xenium_tumor_normal_h5ad"), COLS)

    # cell 310
    obs = obs[obs["Cell_type_integrate"] != "Tumor"]

    # cell 311
    obs_tumor["Sample"] = obs_tumor["Patient"].astype(str) + \
        "_" + obs_tumor["Timepoint"].astype(str)

    # cell 312
    obs = pd.concat([obs, obs_tumor])

    # cell 313
    obs["Cell_type_integrate"] = obs["Cell_type_integrate"].astype(str).replace("CAF", "Stromal")

    # cell 314
    obs["Cell_type_integrate"] = pd.Categorical(
        obs["Cell_type_integrate"],
        categories=['Tumor', 'Normal', 'Stromal', 'Myeloid', 'T cell', 'B cell']

    )

    # cell 315
    obs = obs[~obs["Cell_type_integrate"].isna()]
    assert obs.index.is_unique

    # cell 318
    df = obs.copy()

    first_row_ids = [1, 2, 3, 9, 10, 11, 17, 18, 19]
    second_row_ids = [4, 5, 6, 12, 13, 14, 20, 21, 22]
    third_row_ids = [7, 8, 15, 16, 23, 24]

    row1_offset = 0
    row2_offset = 8000
    row3_offset = 16000

    row_offsets = {
        1: {"x_offset": 0, "y_offset": row1_offset},
        2: {"x_offset": 0, "y_offset": row2_offset},
        3: {"x_offset": 0, "y_offset": row3_offset},
    }

    imagecol_shifted = pd.Series(index=df.index, dtype=float)
    imagerow_shifted = pd.Series(index=df.index, dtype=float)

    for pt_id in range(1, 25):
        pt_key = f"pt{pt_id}"

        group = df[df["sample"].str.startswith(pt_key)]

        group = group.sort_values("Timepoint")

        if pt_id in first_row_ids:
            row_num = 1
        elif pt_id in second_row_ids:
            row_num = 2
        else:
            row_num = 3

        x_offset = row_offsets[row_num]["x_offset"]
        y_offset = row_offsets[row_num]["y_offset"]

        col_min = group["imagecol"].min()
        row_min = group["imagerow"].min()

        new_col = group["imagecol"] - col_min + x_offset
        new_row = group["imagerow"] - row_min + y_offset

        imagecol_shifted.loc[group.index] = new_col
        imagerow_shifted.loc[group.index] = new_row

        width = group["imagecol"].max() - col_min
        padding = 500
        row_offsets[row_num]["x_offset"] += width + padding

    df["imagecol_shifted"] = imagecol_shifted
    df["imagerow_shifted"] = imagerow_shifted

    adata_high_filtered_concat = ad.AnnData(X=sp.csr_matrix((len(df), 1), dtype=np.float32), obs=df)
    adata_high_filtered_concat.obsm["spatial_shifted"] = adata_high_filtered_concat.obs[["imagecol_shifted", "imagerow_shifted"]].values

    # colours of cell 319
    adata_high_filtered_concat.uns["Cell_type_integrate_colors"] = [
        "#F4B183", "#9DC3E6",
        sc.pl.palettes.default_20[1],
        sc.pl.palettes.default_20[2],
        sc.pl.palettes.default_20[3],
        sc.pl.palettes.default_20[4],
    ]

    # cell 324
    response_order = ["SD", "MPR", "CR"]
    timepoint_order = ["Pre", "JustAfter", "Resection"]

    # cell 320
    nrows = len(timepoint_order)
    ncols = len(response_order)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(ncols * 5, nrows * 3))

    palette = dict(zip(
        adata_high_filtered_concat.obs["Cell_type_integrate"].cat.categories,
        adata_high_filtered_concat.uns["Cell_type_integrate_colors"]
    ))

    n_drawn = {}
    for i, tp in enumerate(timepoint_order):
        for j, resp in enumerate(response_order):
            ax = axes[i, j] if nrows > 1 and ncols > 1 else axes[max(i, j)]

            adata_sub = adata_high_filtered_concat[
                (adata_high_filtered_concat.obs["Timepoint"] == tp) &
                (adata_high_filtered_concat.obs["Response"] == resp)
            ]
            n_drawn[f"{tp} / {resp}"] = int(adata_sub.n_obs)

            if adata_sub.n_obs == 0:
                ax.set_visible(False)
                continue

            sq.pl.spatial_scatter(
                adata_sub,
                library_id="spatial",
                spatial_key="spatial_shifted",
                shape=None,
                na_color="gray",
                color="Cell_type_integrate",
                size=0.1,
                ax=ax,
                legend_loc=None
            )

            ax.set_title(f"{tp} / {resp}", fontsize=10)
            ax.axis("off")

    handles = [
        plt.Line2D([0], [0], marker='o', linestyle='None',
                   markersize=6, label=ct, markerfacecolor=col, markeredgecolor='none')
        for ct, col in palette.items()
    ]
    fig.legend(handles=handles, loc='center right', title="Cell types", fontsize=8, title_fontsize=9)

    plt.tight_layout(rect=[0, 0, 0.9, 1])
    C.savefig(out, "fig2c_spatial_maps", fig, formats=("png",))

    C.write_summary("fig2c", {
        "n_cells_drawn": int(len(df)),
        "n_samples": int(df["Sample"].nunique()),
        "cells_per_label": {k: int(v) for k, v in df["Cell_type_integrate"].value_counts().items()},
        "cells_per_map": n_drawn,
    }, t0)


if __name__ == "__main__":
    main()
