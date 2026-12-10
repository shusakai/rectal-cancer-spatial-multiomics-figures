#!/usr/bin/env python3
"""Supplementary Fig. 2 - T-cell, myeloid and stromal subclusters: a UMAPs, b-d dot plots of
the top differentially expressed genes of each subcluster and of canonical markers, e dot plot
of T-cell marker and immune-checkpoint genes in the T-cell subclusters.

Source notebook : 20250214_BICRC_integrate.ipynb (0-based cell index)
                  a    cell 61 (figure layout), cells 31 / 38 / 48 / 57 (label, palette)
                  b    cells 41, 44-46   ("T cell subcluster")
                  c    cells 50, 53-55   ("Myeloid")
                  d    cells 30-35       ("Stromal subcluster")
                  e    cell 144          (dot-plot call; see "State of the cells")
                  figure style of b-e: cell 37
Environment     : envs/deep  (scanpy 1.10.4, anndata 0.11.4, matplotlib 3.10.0)
Inputs (config) : xenium_tcell_h5ad, xenium_myeloid_h5ad, xenium_caf_h5ad
                  (panel a: obs and X_umap only; b-e: each object read completely, one at a time)
Outputs         : <out_dir>/supp/sfig02/sfig02a_subcluster_umaps.png
                  <out_dir>/supp/sfig02/sfig02b_tcell_dotplot.png
                  <out_dir>/supp/sfig02/sfig02c_myeloid_dotplot.png
                  <out_dir>/supp/sfig02/sfig02d_stromal_dotplot.png
                  <out_dir>/supp/sfig02/sfig02e_tcell_marker_dotplot.png
                  <out_dir>/supp/sfig02/sfig02_top_degs.tsv
                  <out_dir>/summary/sfig02.json   (gene lists of the dot plots)
Run time        : 6.5-10 min (two runs on a shared machine), peak memory 4.4 GB (measured)

b-d  sc.tl.rank_genes_groups(adata, groupby='leiden', method='wilcoxon') (each subcluster
     against all other cells of the object); per subcluster the genes with adjusted
     P < 10e-10 are sorted by log fold change and the first 6 (T cell), 5 (myeloid) or 4
     (stromal) are kept; dot plots with standard_scale="var" and dot_max=0.5 for these genes
     ("Reds") and for the marker dictionary ("Blues").

State of the cells
a    Cell 61 as saved draws the three UMAPs from the annotated object with the palette
     default_20 (= Fig. 3a).  The published panel has the same layout (one-column legends at
     the right) but shows the Leiden names of the subclustering objects (T cell c0 ...,
     Myeloid c0 ..., Stromal c0 ...) in the first colours of scanpy's godsnot_102 palette,
     the palette of cells 38, 48 and 57.  The script draws cell 61 with the three
     subclustering objects, the columns leiden / leiden / leiden_stromal (cell 31) and
     palette=sc.pl.palettes.godsnot_102.  The figure style and the output resolution of the
     published panel are not stored in the notebook; the positions of its frames, labels and
     legends are obtained with sc.set_figure_params(scanpy=True, fontsize=12) (the call of
     cell 77) and one rendering at 200 dpi with a tight bounding box, which the script uses
     (other font sizes or resolutions give other axes heights, because the legend of the
     stromal panel is taller than the figure and constrained_layout then depends on the
     rendering).
b-d  The published dot plots have the geometry given by the figure sizes of the cells
     ((22, 7), (22, 7), (23, 7)) under sc.settings.set_figure_params(dpi=100,
     facecolor="white") (cell 37).  The outputs stored in the notebook belong to other runs
     of the cells (cell 35: fontsize 24; cells 46 and 55: a later session).
c    Cell 54 as saved lists CD83 among the myeloid markers; the published panel has the same
     17 marker genes as panels b and d, i.e. the dictionary of cells 34 and 45, which is used
     here for the three panels.
e    The executed state of this dot plot is not stored in the notebook.  Cell 144 holds the
     call (sc.settings.set_figure_params(dpi=100, facecolor="white");
     sc.pl.dotplot(adata, gene_ls, groupby="leiden", dot_max=0.5, swap_axes=True)) in its
     last state for the tumor object, with the two gene groups of the published panel as
     commented lines ("T cell" and "Target").  The script applies the call to the T-cell
     object with the gene lists read from the published panel (the commented "T cell" line
     additionally holds ITGAE and IL2RA).  The UMAP at the left of panel e is the T-cell UMAP
     of panel a; the dashed outlines were drawn in the figure file.

Panel titles, arrowheads and subcluster names below the dot plots of the published figure
were added in the figure file.  The published panel e is set in Arial, the first font of
scanpy's figure style; matplotlib uses DejaVu Sans where Arial is not installed.
"""
import gc
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _supp_common as S  # noqa: E402
from _supp_common import C, config  # noqa: E402

C.use_agg()
import anndata as ad  # noqa: E402
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402

# cells 34 / 45
MARKER_DICT = {
    "Epithelial": ["EPCAM", "CDH1"],
    "T cell": [
        "CD3E", "CD8A", "CD4",
    ],
    "B cell": ["CD19", "MS4A1"],
    "Myeloid": ["CD68", "CD163", "ITGAX",
                ],
    "CAF": ["FAP", "PDPN", "MMP11",
            ],
    "Endothelial": ["PECAM1", "ENG",
                    "VCAM1",
                    ],
    "Smooth muscle": ["MYLK"]
}

# panel e (gene groups of the published panel; cell 144)
GENE_LS_E = {
    "T cell": ["CD8A", "CD4", "FOXP3", "GZMK", "GZMA", "CXCL13"],
    "Target": ["SIRPA", "TIGIT", "PDCD1", "CTLA4", "LAG3", "IDO1"],
}


def umap_panel(adata, column, ax):
    """One panel of cell 61."""
    sc.pl.umap(
        adata,
        color=[column],
        palette=sc.pl.palettes.godsnot_102,
        ax=ax, show=False,
        size=1, alpha=1,
    )
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles, labels,
        loc='upper left', bbox_to_anchor=(1.05, 1),
        ncol=1, frameon=False, fontsize=8
    )


def top_degs(adata, top_n):
    """Cells 33-34 / 44-45 / 53-54."""
    sc.tl.rank_genes_groups(
        adata,
        groupby='leiden',
        method='wilcoxon',
        compare_each_group_to_all_others=True
    )

    pval_threshold = 10e-10

    deg = adata.uns['rank_genes_groups']
    groups = deg['names'].dtype.names
    top_genes = []
    table = []

    for group in groups:
        df = pd.DataFrame({
            'gene': deg['names'][group],
            'logfc': deg['logfoldchanges'][group],
            'pval_adj': deg['pvals_adj'][group]
        })
        df = df.dropna()
        df = df[df['pval_adj'] < pval_threshold]
        df = df.sort_values(by='logfc', ascending=False)
        top_genes += df['gene'].head(top_n).tolist()
        table.append(df.head(top_n).assign(subcluster=group, rank=range(1, len(df.head(top_n)) + 1)))

    return top_genes, pd.concat(table, ignore_index=True)


def dotplots(adata, top_genes, groupby, figsize, path):
    """Cells 35 / 46 / 55."""
    marker_dict = MARKER_DICT

    num_degs = len(top_genes)
    num_markers = sum(len(genes) for genes in marker_dict.values())

    width_ratios = [num_degs, num_markers]

    fig, axes = plt.subplots(
        1, 2,
        figsize=figsize,
        gridspec_kw={"width_ratios": width_ratios}
    )

    # DEG plot
    sc.pl.dotplot(
        adata,
        var_names=top_genes,
        groupby=groupby,
        standard_scale="var",
        dot_max=0.5,
        color_map="Reds",
        ax=axes[0],
        show=False
    )

    # marker gene plot
    sc.pl.dotplot(
        adata,
        var_names=marker_dict,
        groupby=groupby,
        standard_scale="var",
        dot_max=0.5,
        color_map="Blues",
        ax=axes[1],
        show=False,
    )

    plt.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    t0 = time.time()
    outdir = config.out_dir("supp", "sfig02")
    summary, tables = {}, []

    # ------------------------------------------------------------------ panel a (cell 61)
    sc.set_figure_params(scanpy=True, fontsize=12)
    adata_high_filtered_tcell = S.umap_adata(config.path("xenium_tcell_h5ad"), ["leiden"])
    adata_high_filtered_mye = S.umap_adata(config.path("xenium_myeloid_h5ad"), ["leiden"])
    adata_high_filtered_caf = S.umap_adata(config.path("xenium_caf_h5ad"), ["leiden"])
    # cell 31
    adata_high_filtered_caf.obs["leiden_stromal"] = [i.replace("CAF", "Stromal") for i in adata_high_filtered_caf.obs["leiden"]]

    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3), constrained_layout=True)
    umap_panel(adata_high_filtered_tcell, "leiden", ax[0])
    umap_panel(adata_high_filtered_mye, "leiden", ax[1])
    umap_panel(adata_high_filtered_caf, "leiden_stromal", ax[2])
    fig.savefig(os.path.join(outdir, "sfig02a_subcluster_umaps.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    del adata_high_filtered_tcell, adata_high_filtered_mye, adata_high_filtered_caf
    gc.collect()

    # ------------------------------------------------------------------ figure style of b-e (cell 37)
    mpl.rcParams.update(mpl.rcParamsDefault)
    sc.settings.set_figure_params(dpi=100, facecolor="white")

    # ------------------------------------------------------------------ T cells (cells 41-46)
    adata_high_filtered_tcell = ad.read_h5ad(config.path("xenium_tcell_h5ad"))
    top_genes, tab = top_degs(adata_high_filtered_tcell, top_n=6)
    dotplots(adata_high_filtered_tcell, top_genes, "leiden", (22, 7), os.path.join(outdir, "sfig02b_tcell_dotplot.png"))
    summary["b_top_genes_T_cell"] = top_genes
    tables.append(tab.assign(cell_type="T cell"))

    # panel e (cell 144)
    dp = sc.pl.dotplot(adata_high_filtered_tcell, GENE_LS_E, groupby="leiden", dot_max=0.5, swap_axes=True,
                       show=False, return_fig=True)
    dp.savefig(os.path.join(outdir, "sfig02e_tcell_marker_dotplot.png"), dpi=300, bbox_inches="tight")
    plt.close("all")
    summary["e_genes"] = GENE_LS_E
    summary["e_max_mean_expression"] = round(float(dp.dot_color_df.max().max()), 3)
    summary["e_gene_and_subcluster_of_max"] = [str(dp.dot_color_df.max().idxmax()), str(dp.dot_color_df.max(axis=1).idxmax())]
    summary["n_cells_T_cell"] = int(adata_high_filtered_tcell.n_obs)
    del adata_high_filtered_tcell
    gc.collect()

    # ------------------------------------------------------------------ myeloid cells (cells 50-55)
    adata_high_filtered_mye = ad.read_h5ad(config.path("xenium_myeloid_h5ad"))
    top_genes, tab = top_degs(adata_high_filtered_mye, top_n=5)
    dotplots(adata_high_filtered_mye, top_genes, "leiden", (22, 7), os.path.join(outdir, "sfig02c_myeloid_dotplot.png"))
    summary["c_top_genes_Myeloid"] = top_genes
    tables.append(tab.assign(cell_type="Myeloid"))
    summary["n_cells_Myeloid"] = int(adata_high_filtered_mye.n_obs)
    del adata_high_filtered_mye
    gc.collect()

    # ------------------------------------------------------------------ stromal cells (cells 30-35)
    adata_high_filtered_caf = ad.read_h5ad(config.path("xenium_caf_h5ad"))
    # cell 31
    adata_high_filtered_caf.obs["leiden_stromal"] = [i.replace("CAF", "Stromal") for i in adata_high_filtered_caf.obs["leiden"]]
    top_genes, tab = top_degs(adata_high_filtered_caf, top_n=4)
    dotplots(adata_high_filtered_caf, top_genes, "leiden_stromal", (23, 7), os.path.join(outdir, "sfig02d_stromal_dotplot.png"))
    summary["d_top_genes_Stromal"] = top_genes
    tables.append(tab.assign(cell_type="Stromal"))
    summary["n_cells_Stromal"] = int(adata_high_filtered_caf.n_obs)
    del adata_high_filtered_caf
    gc.collect()

    pd.concat(tables, ignore_index=True)[["cell_type", "subcluster", "rank", "gene", "logfc", "pval_adj"]].to_csv(
        os.path.join(outdir, "sfig02_top_degs.tsv"), sep="\t", index=False)
    summary["marker_genes"] = [g for genes in MARKER_DICT.values() for g in genes]
    S.write_summary("sfig02", summary, t0)


if __name__ == "__main__":
    main()
