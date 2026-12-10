#!/usr/bin/env python3
"""Fig. 4c - clustered heatmap of the spatial proximity among subclusters within 30 um of
tumor cells (mean of the eight NR resection samples).

Source notebook : 20250214_BICRC_integrate.ipynb, cells 244-246 (adjacency of the 10-um grids),
                  266-271 and 272-280 (labels, log transform, clustering, published heatmap)
                  (0-based cell index)
Environment     : envs/deep  (squidpy 1.6.2, seaborn 0.13.2, scipy 1.15.1)
Inputs (config) : skny_tumor_grid_h5ad (one file per NR resection sample; written by
                  reproduce/fig4/skny_tumor_grids.py), xenium_annotated_h5ad,
                  neighbor_average_txt (optional: the matrix saved by the notebook, compared
                  with the recomputed one)
                  <out_dir>/fig4/fig4a_tumor_adjacent_counts.tsv (greyscale bar; computed by
                  fig4a_tumor_adjacency.py and recomputed here if absent)
Outputs         : <out_dir>/fig4/fig4c_mean_adjacency_proportion.tsv   (40 x 40)
                  <out_dir>/fig4/fig4c_neighborhood_heatmap.(png|pdf)                  (cell 271)
                  <out_dir>/fig4/fig4c_neighborhood_heatmap_annotation_bars.(png|pdf)  (cell 280)
                  <out_dir>/summary/fig4c.json

The notebook holds two renderings of the same matrix: cell 271 (heatmap with dendrogram and
row labels) and cell 280 (heatmap with the cell-type bar, the greyscale bar and the colour
bars, drawn at 6 x 3 inches).  Both are reproduced; the published panel was assembled from
these outputs in a layout program.

Per sample: 10-um grid squares labelled by subcluster, kept when 0 < distance from the tumor
contour <= 3 grid units (30 um) and not labelled 'Tumor'; grid graph
(squidpy.gr.spatial_neighbors(coord_type='grid', delaunay=True, n_neighs=3, n_rings=3)); pair
counts of squidpy.gr.nhood_enrichment divided by their total; mean over the eight samples.
Order of rows and columns: complete-linkage clustering (Euclidean distance) of the
log-transformed mean matrix.

Difference from the notebook cell that does not change a value: obs and obsm['spatial'] of the
grid files are read without the (dense) expression matrix.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import config  # noqa: E402

C.use_agg()
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import squidpy as sq  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.cluster.hierarchy import dendrogram, linkage  # noqa: E402

# cell 245
order_ls = ['c0_Epi_CAF_boundary', 'c0_F13A1+_MΦ', 'c0_KLRG1+_CD8_T',
            'c10_ADAMDEC1+_Mye', 'c10_Epi_Str_boundary', 'c10_HDC+_Mast',
            'c11_L1CAM+_Str', 'c11_Lym_Mye_boundary', 'c12_boundary',
            'c13_LDB3+_SM', 'c14_LIF+_CAF', 'c15_PLN+_SM', 'c16_DC_Str_boundary',
            'c1_Epi_Mye_boundary', 'c1_PI16+_CAF', 'c1_Treg', 'c2_CD1C+_DC',
            'c2_GZMA+_CD8_T', 'c2_SFRP4+_CAF', 'c3_Epi_Mye_boundary',
            'c3_POSTN+_CAF', 'c3_Str_T_boundary', 'c4_B_T_boundary',
            'c4_MMP11+_CAF', 'c4_THBS+_Mye', 'c5_CAF_Mye_boundary', 'c5_GREM1+_CAF',
            'c5_Str_T_boundary', 'c6_CCN1+_CAF', 'c6_Epi_T_boundary',
            'c6_T_Mye_boundary', 'c7_BAG3+_CD8_T', 'c7_OLR1+_Mye', 'c7_PTX3+_Str',
            'c8_ADAMDEC1+_Str', 'c8_CHIT1+_Mye', 'c8_DC_T_boundary',
            'c9_CXCL13+_CD4_T', 'c9_CXCL5+_DC', 'c9_CXCL5+_Str']


def mean_adjacency(sample_ls) -> pd.DataFrame:
    """Cell 246."""
    nei_list = []
    for sample in sample_ls:
        t1 = time.time()
        grid = C.obs_only_adata(config.path("skny_tumor_grid_h5ad", sample=sample), ["subcluster", "euclidean"])

        grid = grid[(grid.obs["euclidean"] <= 3) & (grid.obs["euclidean"] > 0)]

        grid = grid[~grid.obs["subcluster"].isin([
            'Tumor',
        ])].copy()

        grid.obs["subcluster"] = pd.Categorical(
            grid.obs["subcluster"],
            categories=order_ls
        )

        sq.gr.spatial_neighbors(
            grid, coord_type="grid", delaunay=True, n_neighs=3, n_rings=3,
        )

        sq.gr.nhood_enrichment(grid, cluster_key="subcluster", show_progress_bar=False)

        df_nei = pd.DataFrame(
            grid.uns["subcluster_nhood_enrichment"]["count"],
            columns=order_ls,
            index=order_ls
        )
        df_nei = df_nei / df_nei.sum().sum()
        df_nei = df_nei.fillna(0)

        nei_list.append(df_nei)
        print(f"[fig4c] {sample}: {grid.n_obs:,} grid squares, {time.time() - t1:.0f} s", flush=True)

    df_nei_avg = sum(nei_list) / len(nei_list)
    return df_nei_avg


def short_index(original_index):
    """Cells 267 / 273: drop the 'c<number>_' prefix unless that creates duplicated names."""
    stripped_index = original_index.to_series().str.replace(r'^c\d+_', '', regex=True)
    duplicates = stripped_index[stripped_index.duplicated(keep=False)]
    return [
        orig if stripped in duplicates.values else stripped
        for orig, stripped in zip(original_index, stripped_index)
    ]


def plot_heatmap(df_nei_avg, df_nei_avg_log):
    """Cell 271: dendrogram and lower-triangle heatmap with stair-case row labels."""
    white_red = LinearSegmentedColormap.from_list("white_red", ["white", "red"])

    row_linkage = linkage(df_nei_avg_log, method="complete", metric="euclidean")

    fig = plt.figure(figsize=(10, 8.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 8])

    ax_dendro = fig.add_subplot(gs[0, 0])
    dendro = dendrogram(row_linkage, orientation="left",
                        no_labels=True, ax=ax_dendro, color_threshold=10)
    ax_dendro.invert_yaxis()
    ax_dendro.axis("off")

    ordered_cols = sns.clustermap(df_nei_avg_log, col_cluster=True, row_cluster=True,
                                  method="complete", metric="euclidean").dendrogram_col.reordered_ind
    plt.close()

    data_dendro = df_nei_avg.iloc[dendro["leaves"], ordered_cols]
    mask_dendro = np.triu(np.ones_like(data_dendro, dtype=bool), k=1)

    ax_heatmap = fig.add_subplot(gs[0, 1])
    sns.heatmap(data_dendro, ax=ax_heatmap, cmap=white_red, vmax=0.015,
                mask=mask_dendro, linecolor='lightgray', linewidths=0.01,
                cbar=False, xticklabels=True, yticklabels=False)

    for i in range(data_dendro.shape[0]):
        for j in range(data_dendro.shape[1]):
            if i < j:
                ax_heatmap.add_patch(
                    plt.Rectangle((j, i), 1, 1, fill=False, edgecolor='white', lw=1)
                )

    ax_heatmap.set_xticks(np.arange(data_dendro.shape[1]) + 0.5)
    ax_heatmap.set_xticklabels(data_dendro.columns, rotation=90, fontsize=10)

    for i, label in enumerate(data_dendro.index):
        ax_heatmap.text(i + 1.5, i + 0.8, label, rotation=180,
                        ha='left', va='bottom', color='black', fontsize=10)

    ax_heatmap.set_yticks([])
    ax_heatmap.set_aspect('equal')

    plt.grid(False)
    plt.tight_layout()
    return fig


def plot(df_nei_avg, df_nei_avg_log, df, df_major):
    """Cell 280: the same matrix with the annotation bars and colour bars (figure size of the notebook)."""
    white_red = LinearSegmentedColormap.from_list("white_red", ["white", "red"])
    gray_cmap = matplotlib.colormaps["Greys"]

    row_linkage = linkage(df_nei_avg_log, method="complete", metric="euclidean")

    col_order = sns.clustermap(df_nei_avg_log, col_cluster=True, row_cluster=True,
                               method="complete", metric="euclidean").dendrogram_col.reordered_ind
    plt.close()

    row_order = dendrogram(row_linkage, orientation="left", no_plot=True)["leaves"]
    data_dendro = df_nei_avg.iloc[row_order, col_order]
    mask_dendro = np.triu(np.ones_like(data_dendro, dtype=bool), k=1)

    # greyscale annotation
    value_series = df.mean(axis=1)
    value_aligned = value_series.loc[df_nei_avg.index].reindex(data_dendro.index)
    norm = plt.Normalize(value_aligned.min(), value_aligned.max())
    value_rgb = gray_cmap(norm(value_aligned.values))[:, :3]

    # cell-type annotation
    cell_types = df_major["Cell_type_integrate"].reindex(data_dendro.index)
    color_map = {
        "Stromal": "#ff7f0e",
        "Myeloid": "#2ca02c",
        "T cell": "#d62728",
    }
    default_color = "#cccccc"
    type_colors = cell_types.map(color_map).fillna(default_color)

    fig = plt.figure(figsize=(6, 3))
    gs = fig.add_gridspec(1, 6, width_ratios=[1.5, 0.2, 0.2, 8, 3, 3], wspace=2.7)

    ax_dendro = fig.add_subplot(gs[0, 0])
    dendrogram(row_linkage, orientation="left", no_labels=True, ax=ax_dendro, color_threshold=0)
    ax_dendro.invert_yaxis()
    ax_dendro.axis("off")

    ax_anno_gray = fig.add_subplot(gs[0, 1])
    sns.heatmap(np.arange(len(value_rgb)).reshape(-1, 1),
                ax=ax_anno_gray,
                cmap=gray_cmap,
                cbar=False,
                yticklabels=False,
                xticklabels=False,
                vmin=0,
                vmax=len(value_rgb))
    for i, c in enumerate(value_rgb):
        ax_anno_gray.add_patch(plt.Rectangle((0, i), 1, 1, facecolor=c, edgecolor='none'))
        ax_anno_gray.add_patch(plt.Rectangle((0, i), 1, 1, fill=False, edgecolor='lightgray', lw=0.5))

    ax_anno_cat = fig.add_subplot(gs[0, 2])
    sns.heatmap(np.arange(len(type_colors)).reshape(-1, 1),
                ax=ax_anno_cat,
                cmap="Pastel1",
                cbar=False,
                yticklabels=False,
                xticklabels=False,
                vmin=0,
                vmax=len(type_colors))
    for i, color in enumerate(type_colors):
        ax_anno_cat.add_patch(plt.Rectangle((0, i), 1, 1, facecolor=color, edgecolor='none'))
        ax_anno_cat.add_patch(plt.Rectangle((0, i), 1, 1, fill=False, edgecolor='lightgray', lw=0.5))

    ax_heatmap = fig.add_subplot(gs[0, 3])
    cbar_ax = fig.add_subplot(gs[0, 4])
    sns.heatmap(data_dendro, ax=ax_heatmap, cmap=white_red, vmax=0.015,
                mask=mask_dendro, linecolor='lightgray', linewidths=0.01,
                cbar=True, cbar_ax=cbar_ax,
                xticklabels=True, yticklabels=False)
    cbar_ax.set_ylabel("Interaction intensity", fontsize=10)
    cbar_ax.tick_params(axis='y', which='both', length=0)
    cbar_ax.grid(False)

    ax_gray_cbar = fig.add_subplot(gs[0, 5])
    cbar_gray = matplotlib.colorbar.ColorbarBase(ax_gray_cbar, cmap=gray_cmap,
                                                 norm=norm, orientation='vertical')
    cbar_gray.set_label("Mean value", fontsize=20)

    for i in range(data_dendro.shape[0]):
        for j in range(data_dendro.shape[1]):
            if i < j:
                ax_heatmap.add_patch(plt.Rectangle((j, i), 1, 1, fill=False, edgecolor='white', lw=1))

    ax_heatmap.set_xticks(np.arange(data_dendro.shape[1]) + 0.5)
    ax_heatmap.set_xticklabels(data_dendro.columns, rotation=90, fontsize=10)
    ax_heatmap.set_yticks([])
    ax_heatmap.set_aspect('equal')

    plt.subplots_adjust(left=0.05, right=0.98, top=0.95, bottom=0.05)
    plt.grid(False)
    return fig, list(data_dendro.columns)


def main():
    t0 = time.time()
    out = config.out_dir("fig4")

    # cells 243-244: NR resection samples
    obs = C.read_obs(config.path("xenium_annotated_h5ad"), ["Sample", "Timepoint", "Response", "Cell_type_integrate", "subcluster"])
    sample_ls = obs[(obs["Response"] == "SD") & (obs["Timepoint"] == "Resection")]["Sample"].unique()

    # cell 246
    df_nei_avg = mean_adjacency(sample_ls)

    # cells 266-268
    df_nei_avg = df_nei_avg.fillna(0)
    new_index = short_index(df_nei_avg.index)
    df_nei_avg.index = new_index
    df_nei_avg.columns = new_index

    # cell 269 (the notebook saved this table as neghbor_ave.txt)
    df_nei_avg.to_csv(os.path.join(out, "fig4c_mean_adjacency_proportion.tsv"), sep="\t")
    diff_saved = None
    if config.exists("neighbor_average_txt"):
        saved = pd.read_table(config.path("neighbor_average_txt"), index_col=0)
        diff_saved = float(np.abs(df_nei_avg.loc[saved.index, saved.columns].values - saved.values).max())
        print(f"[fig4c] max abs difference from the matrix saved by the notebook: {diff_saved:.1e}")

    # cell 270
    df_nei_avg_log = np.log(df_nei_avg + df_nei_avg.min()[df_nei_avg.min() != 0].min())

    # cells 272-277: major cell type of each subcluster
    df_major = obs[["Cell_type_integrate", "subcluster"]].groupby("subcluster").first()
    df_major.index = short_index(df_major.index)
    df_major = df_major.loc[df_nei_avg_log.index]
    df_major["Cell_type_integrate"] = df_major["Cell_type_integrate"].replace("CAF", "Stromal")

    # cells 278-279: 'df' is the table of Fig. 4a
    f4a = os.path.join(out, "fig4a_tumor_adjacent_counts.tsv")
    if os.path.exists(f4a):
        df = pd.read_table(f4a, index_col=0)
    else:
        import fig4a_tumor_adjacency as F4A
        df = F4A.tumor_adjacent_table(F4A.neighbor_counts())
        df.to_csv(f4a, sep="\t", index_label="Subcluster")

    # cell 271
    fig = plot_heatmap(df_nei_avg, df_nei_avg_log)
    C.savefig(out, "fig4c_neighborhood_heatmap", fig)

    # cell 280
    fig, x_labels = plot(df_nei_avg, df_nei_avg_log, df, df_major)
    C.savefig(out, "fig4c_neighborhood_heatmap_annotation_bars", fig)

    C.write_summary("fig4c", {
        "n_samples": int(len(sample_ls)),
        "matrix_shape": list(df_nei_avg.shape),
        "max_value": float(df_nei_avg.values.max()),
        "max_abs_diff_from_notebook_table": diff_saved,
        "x_axis_order": x_labels,
        "linkage": "complete, Euclidean, on log(matrix + smallest non-zero column minimum)",
    }, t0)


if __name__ == "__main__":
    main()
