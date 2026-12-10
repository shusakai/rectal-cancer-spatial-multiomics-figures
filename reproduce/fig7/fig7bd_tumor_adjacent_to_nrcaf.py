#!/usr/bin/env python3
"""Fig. 7b (volcano: tumor cells adjacent vs not adjacent to NR CAFs) and Fig. 7d (MSigDB
Hallmark enrichment of the genes up-regulated in adjacent tumor cells, per NR patient).
The classification of the tumor cells is the one mapped in Fig. 7a.

Source notebook : 20250311_BICRC_SKNY_tumor_extraction.ipynb (0-based cell index)
                  cells 55-57, 59, 61-63   Delaunay graph, tumor cells with an NR CAF neighbour
                  cells 97, 99, 101        pooled differential expression and volcano (Fig. 7b)
                  cells 106-107, 109       per-patient gene lists, Enrichr, dot plot (Fig. 7d)
Environment     : envs/deep  (squidpy 1.6.2, scanpy 1.10.4, statsmodels 0.14.6, gseapy 1.1.8)
Inputs (config) : xenium_annotated_v1_h5ad         annotated object with the subcluster names in
                                                   use when the notebook was run
                  hallmark_enrichr_per_patient_tsv Enrichr results saved by the notebook
                                                   (individual_pathway_neighbor.tsv)
Outputs         : <out_dir>/fig7/fig7b_group_sizes.tsv, fig7b_deg_neighbor_vs_nonneighbor.tsv,
                  fig7b_volcano.(png|pdf), fig7d_per_patient_up_genes.tsv,
                  fig7d_enrichment_plotted.tsv, fig7d_hallmark_dotplot.(png|pdf)
                  <out_dir>/summary/fig7b.json, fig7d.json

Cells: resection samples of the eight NR patients.  NR CAF ("SD CAF") = subclusters
"EEF1G+ CAF", "MMP14+ CAF", "MMP11+ CAF" of this object (named c0_Epi_CAF_boundary,
c3_POSTN+_CAF and c4_MMP11+_CAF in the paper).  Per sample, a Delaunay graph of all cells
(squidpy.gr.spatial_neighbors(coord_type="generic", delaunay=True)); a tumor cell is "Neighbor"
when it shares an edge with at least one NR CAF, otherwise "Non_neighbor".
Fig. 7b: scanpy.tl.rank_genes_groups(groups=["Neighbor"], reference="Non_neighbor",
method="wilcoxon") over the tumor cells of the eight samples; classes: adjusted P < 0.01 and
|log2 fold change| > 0.5.
Fig. 7d: the same test within each sample; genes with adjusted P < 0.01 and log2 fold change
> 0.5 were submitted to Enrichr (gseapy.enrichr, gene_sets=['MSigDB_Hallmark_2020',
'KEGG_2021_Human'], default background); P values of all rows of the eight result tables are
adjusted together (statsmodels multipletests, fdr_bh).

Enrichr is a web service: by default the table saved by the notebook is read, which is how the
published panel was drawn; `--query-enrichr` submits the recomputed gene lists again (internet
access required; the answer depends on the state of the Enrichr libraries at the time of the
query; not run when the release was validated).

Differences from the notebook cells that do not change a value: obs and coordinates are read
without the expression matrix, and expression is read only for the tumor cells that enter the
tests (the notebook held all cells of the eight samples in one object, sorted by label);
the per-sample maps of cell 59 are not drawn.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402
import config  # noqa: E402

C.use_agg()
import anndata as ad  # noqa: E402
import matplotlib.cm as cm  # noqa: E402
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
import squidpy as sq  # noqa: E402
from adjustText import adjust_text  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

TERMS_7D = [
    'KRAS Signaling Up',
    'IL-6/JAK/STAT3 Signaling',
    'TNF-alpha Signaling via NF-kB',
    'Hedgehog Signaling',
    'Angiogenesis',
    'Interferon Gamma Response',
    'IL-2/STAT5 Signaling',
    'Cholesterol Homeostasis',
    'Hypoxia',
    'mTORC1 Signaling',
    'Notch Signaling',
    'Interferon Alpha Response',
    'p53 Pathway',
    'Epithelial Mesenchymal Transition',
    'Wnt-beta Catenin Signaling',
    'TGF-beta Signaling']


def neighbor_SD_CAF(adata):
    """Cell 57."""
    adata.obs["CAF_annotation"] = "Other"
    adata.obs.loc[
        adata.obs["subcluster"].isin(["EEF1G+ CAF", "MMP14+ CAF", "MMP11+ CAF"]), "CAF_annotation"
    ] = "SD CAF"

    sq.gr.spatial_neighbors(
            adata, coord_type="generic", delaunay=True,
        )

    tumor_cells = adata.obs_names[adata.obs["CAF_annotation"] == "SD CAF"]

    adj = adata.obsp["spatial_connectivities"]

    is_neighbor = np.zeros(adata.n_obs, dtype=bool)

    for cell in tumor_cells:
        idx = adata.obs_names.get_loc(cell)
        neighbors = adj[idx].nonzero()[1]
        is_neighbor[neighbors] = True

    is_neighbor[adata.obs["CAF_annotation"] == "SD CAF"] = False

    adata.obs["neighbor_of_SD_CAF"] = is_neighbor
    # annotation
    adata.obs.loc[
        adata.obs["neighbor_of_SD_CAF"] & (adata.obs["subcluster"] == "Tumor"), "SD_CAF_neighbor_Tumor"] = "Neighbor"

    adata.obs.loc[
        ~(adata.obs["neighbor_of_SD_CAF"]) & (adata.obs["subcluster"] == "Tumor"), "SD_CAF_neighbor_Tumor"] = "Not_neighbor"

    adata.obs["SD_CAF_neighbor_Tumor"] = adata.obs["SD_CAF_neighbor_Tumor"].fillna("Other")
    return adata


def classify():
    """Cells 55-56, 59, 61-63: label of every cell of the NR resection samples."""
    f = config.path("xenium_annotated_v1_h5ad")
    obs = C.read_obs(f, ["Sample", "Timepoint", "Response", "Patient", "subcluster"])
    spatial = C.read_obsm(f, "spatial")
    obs["row"] = np.arange(len(obs))
    keep = ((obs["Timepoint"] == "Resection") & (obs["Response"] == "SD")).values       # cell 56
    obs, spatial = obs[keep].copy(), spatial[keep]
    obs["subcluster"] = obs["subcluster"].astype(str)

    parts, sizes = [], []
    for i in obs["Sample"].unique():                                                    # cell 59
        m = (obs["Sample"] == i).values
        adata_ = ad.AnnData(X=np.zeros((int(m.sum()), 1), dtype=np.float32), obs=obs.loc[m, ["subcluster", "row"]].copy())
        adata_.obsm["spatial"] = spatial[m]
        adata_ = neighbor_SD_CAF(adata_)
        o = adata_.obs[["row", "SD_CAF_neighbor_Tumor", "CAF_annotation"]].copy()
        # cells 62-63
        o["SD_CAF_neighbor_Tumor_CAF"] = o["SD_CAF_neighbor_Tumor"].astype(str)
        o.loc[o["CAF_annotation"] == "SD CAF", "SD_CAF_neighbor_Tumor_CAF"] = "NR CAF"
        o["SD_CAF_neighbor_Tumor_CAF"] = o["SD_CAF_neighbor_Tumor_CAF"].replace("Not_neighbor", "Non_neighbor")
        o["Sample"] = i
        parts.append(o)
        vc = o["SD_CAF_neighbor_Tumor_CAF"].value_counts()
        sizes.append({"Sample": i, "n_cells": int(m.sum()), "n_NR_CAF": int(vc.get("NR CAF", 0)),
                      "n_tumor_Neighbor": int(vc.get("Neighbor", 0)), "n_tumor_Non_neighbor": int(vc.get("Non_neighbor", 0))})
        print(f"[fig7b] {sizes[-1]}", flush=True)
    return pd.concat(parts), pd.DataFrame(sizes)


def volcano(degs, logfc_threshold, group_name):
    """Cell 101."""
    plt.figure(figsize=(7, 5))

    for color, group in degs.groupby('color'):
        plt.scatter(group['logfoldchanges'], -np.log10(group['pvals_adj']), color=color, alpha=0.7, label=color)

    plt.xlim(-3, 3)

    top_genes_up = degs[(degs['logfoldchanges'] > logfc_threshold)].sort_values(by='pvals_adj').head(4)
    top_genes_down = degs[(degs['logfoldchanges'] < logfc_threshold * -1)].sort_values(by='pvals_adj').head(20)

    texts = []
    for i, row in top_genes_up.iterrows():
        if row['color'] == 'red':
            texts.append(plt.text(row['logfoldchanges'], -np.log10(row['pvals_adj']), row['names'], fontsize=10))
    for i, row in top_genes_down.iterrows():
        if row['color'] == 'black':
            texts.append(plt.text(row['logfoldchanges'], -np.log10(row['pvals_adj']), row['names'], fontsize=10))

    add_ls = [
        "HOXD9", "HOXD10",
        "TNFRSF6B", "TNFRSF11B", "CDKN2A", "NFKB2",  "TNFRSF9",
        "SMAD3", "PDGFA", "PDGFB", "ITGA3", "ITGB4", "LAMC2", "SDC4", "ITGB6"
    ]

    for i, row in degs[degs["names"].isin(add_ls)].iterrows():
        texts.append(plt.text(row['logfoldchanges'], -np.log10(row['pvals_adj']), row['names'], fontsize=10))

    adjust_text(
        texts,
        force_text=100, force_points=100, expand_text=(1.2, 1.5),
        arrowprops=dict(arrowstyle="->", color='gray', lw=1.0)
    )

    plt.xlabel('Log2 Fold Change', fontsize=16)
    plt.ylabel('-Log10 Adjusted p-value', fontsize=16)

    plt.legend(['Non_neighbor', 'Neutral', group_name], loc='center left', bbox_to_anchor=(1, 0.5), frameon=False, fontsize=12)
    plt.tight_layout()
    return plt.gcf()


def classes(degs):
    """Cells 99 / 106."""
    pval_threshold = 1e-2
    logfc_threshold = 0.5

    degs['color'] = 'grey'
    degs.loc[(degs['pvals_adj'] < pval_threshold) & (degs['logfoldchanges'] > logfc_threshold), 'color'] = 'red'
    degs.loc[(degs['pvals_adj'] < pval_threshold) & (degs['logfoldchanges'] < -logfc_threshold), 'color'] = 'black'
    degs["pvals_adj"] = degs["pvals_adj"].replace(0, 1e-300)
    return degs, logfc_threshold


def parse_overlap(ov):
    try:
        hit, total = map(int, ov.split('/'))
        return 100 * hit / total
    except:  # noqa: E722
        return np.nan


def dotplot(df):
    """Cell 109."""
    df['Overlap_pct'] = df['Overlap'].apply(parse_overlap)

    df['adj_pval'] = multipletests(df['P-value'], method='fdr_bh')[1]
    df['-log10(adj_pval)'] = -np.log10(df['adj_pval'])
    df = df.sort_values(["group"])

    top_terms = df[df["adj_pval"] < 0.05]["Term"].unique()
    df_top = df[df['Term'].isin(top_terms)]
    df_top = df_top[df_top["Gene_set"] == "MSigDB_Hallmark_2020"]

    df_top = df_top[df_top["Term"].isin(TERMS_7D)]

    group_order = sorted(df_top['group'].unique())
    df_top['group'] = pd.Categorical(df_top['group'], categories=group_order, ordered=True)

    term_order = (
        df_top.groupby('Term')['Overlap_pct']
        .mean()
        .sort_values()
        .index
    )
    df_top['Term'] = pd.Categorical(df_top['Term'], categories=term_order, ordered=True)

    norm = plt.Normalize(df_top['-log10(adj_pval)'].min(), 10)
    cmap = plt.cm.Reds

    fig = plt.figure(figsize=(5, 6))
    gs = gridspec.GridSpec(1, 3, width_ratios=[6, 0.8, 0.3], wspace=0.6)

    ax = fig.add_subplot(gs[0])

    ax.set_xticks(range(len(group_order)))
    ax.set_xticklabels(group_order, rotation=90, ha='center', fontsize=12)
    ax.set_yticks(range(len(term_order)))
    ax.set_yticklabels(term_order, fontsize=12)

    group_map = {group: i for i, group in enumerate(group_order)}
    term_map = {term: i for i, term in enumerate(term_order)}

    for _, row in df_top.iterrows():
        color = cmap(norm(row['-log10(adj_pval)']))
        linewidth = 2 if row['adj_pval'] < 0.05 else 0.5
        edgecolor = "black"
        ax.scatter(
            group_map[row['group']],
            term_map[row['Term']],
            s=row['Overlap_pct'] * 7,
            c=[color],
            edgecolors=edgecolor,
            linewidths=linewidth,
            alpha=1,
        )

    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.grid()
    ax.set_axisbelow(True)

    legend_ax = fig.add_subplot(gs[1])
    legend_ax.axis('off')
    sizes = [0, 1, 5, 10, 20]
    markers = [
        Line2D([0], [0], marker='o', color='w',
               markerfacecolor='gray', markersize=np.sqrt(s * 7),
               markeredgecolor='black', label=f'{s}%')
        for s in sizes
    ]
    legend_ax.legend(
        handles=markers,
        title='Overlap (%)',
        loc='center',
        frameon=False, fontsize=12
    )

    sm = cm.ScalarMappable(norm=norm, cmap='Reds')
    sm.set_array([])
    cbar_ax = fig.add_axes([0.71, 0.65, 0.04, 0.2])
    cbar = plt.colorbar(sm, cax=cbar_ax)
    cbar.set_label('-log10(Adj. P-value)', loc="center", fontsize=12)

    plt.tight_layout()
    return fig, df, df_top


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--query-enrichr", action="store_true",
                    help="query the Enrichr web service again instead of reading the saved table")
    args = ap.parse_args()
    t0 = time.time()
    out = config.out_dir("fig7")
    f = config.path("xenium_annotated_v1_h5ad")

    lab, sizes = classify()
    sizes.to_csv(os.path.join(out, "fig7b_group_sizes.tsv"), sep="\t", index=False)

    # expression of the tumor cells that enter the tests
    tum = lab[lab["SD_CAF_neighbor_Tumor_CAF"].isin(["Neighbor", "Non_neighbor"])].sort_values("row")
    adata = ad.AnnData(X=C.read_x_rows(f, tum["row"].values), obs=tum[["Sample", "SD_CAF_neighbor_Tumor_CAF"]].copy(),
                       var=pd.DataFrame(index=C.var_names(f)))
    adata.obs["SD_CAF_neighbor_Tumor_CAF"] = adata.obs["SD_CAF_neighbor_Tumor_CAF"].astype("category")

    # ---------------------------------------------------------------- Fig. 7b: cells 97, 99, 101
    group_name = "Neighbor"
    sc.tl.rank_genes_groups(adata, 'SD_CAF_neighbor_Tumor_CAF', groups=[group_name], reference='Non_neighbor', method='wilcoxon')
    degs = sc.get.rank_genes_groups_df(adata, group=group_name)
    degs, logfc_threshold = classes(degs)
    degs.to_csv(os.path.join(out, "fig7b_deg_neighbor_vs_nonneighbor.tsv"), sep="\t")
    fig = volcano(degs, logfc_threshold, group_name)
    C.savefig(out, "fig7b_volcano", fig)
    C.write_summary("fig7b", {
        "test": "Wilcoxon rank-sum test (scanpy.tl.rank_genes_groups, method='wilcoxon'), Benjamini-Hochberg adjustment",
        "n_samples": int(len(sizes)),
        "n_cells_NR_resection_samples": int(sizes["n_cells"].sum()),
        "n_NR_CAF": int(sizes["n_NR_CAF"].sum()),
        "n_tumor_cells_Neighbor": int(sizes["n_tumor_Neighbor"].sum()),
        "n_tumor_cells_Non_neighbor": int(sizes["n_tumor_Non_neighbor"].sum()),
        "n_genes": int(len(degs)),
        "thresholds": "adjusted P < 0.01 and |log2 fold change| > 0.5",
        "n_up_in_Neighbor": int((degs["color"] == "red").sum()),
        "n_up_in_Non_neighbor": int((degs["color"] == "black").sum()),
    }, t0)

    # ---------------------------------------------------------------- Fig. 7d: cells 106-107, 109
    t1 = time.time()
    df = pd.DataFrame()
    rows = []
    for sample in adata.obs["Sample"].unique():
        adata_sample = adata[adata.obs["Sample"] == sample].copy()
        group_name = "Neighbor"

        sc.tl.rank_genes_groups(adata_sample, 'SD_CAF_neighbor_Tumor_CAF', groups=[group_name], reference='Non_neighbor', method='wilcoxon')
        degs = sc.get.rank_genes_groups_df(adata_sample, group=group_name)
        degs, _ = classes(degs)

        deg_ls = degs[degs["color"] == "red"]["names"].tolist()
        rows.append({"Patient": sample.split("_")[0], "n_up_genes": len(deg_ls), "up_genes": ";".join(deg_ls)})
        if args.query_enrichr:
            import gseapy as gp
            enr = gp.enrichr(gene_list=deg_ls,
                             gene_sets=['MSigDB_Hallmark_2020', "KEGG_2021_Human"],
                             organism='human',
                             outdir=None,
                             )
            df_temp = enr.results.copy()
            df_temp["group"] = sample
            df = pd.concat([df, df_temp])
    up = pd.DataFrame(rows)
    up.to_csv(os.path.join(out, "fig7d_per_patient_up_genes.tsv"), sep="\t", index=False)

    if args.query_enrichr:
        df["group"] = [i.split("_")[0] for i in df["group"]]                           # cell 107
    else:
        df = pd.read_table(config.path("hallmark_enrichr_per_patient_tsv"))
        df = df.drop(columns=[c for c in ["Unnamed: 0", "Overlap_pct", "adj_pval", "-log10(adj_pval)"] if c in df.columns])
    saved_genes_in_lists = all(
        set(g for x in df.loc[df["group"] == r["Patient"], "Genes"].astype(str) for g in x.split(";")) <= set(r["up_genes"].split(";"))
        for _, r in up.iterrows())

    fig, df, df_top = dotplot(df)
    C.savefig(out, "fig7d_hallmark_dotplot", fig)
    tab = df_top[["Term", "group", "Overlap", "Overlap_pct", "P-value", "adj_pval", "-log10(adj_pval)",
                  "Adjusted P-value", "Odds Ratio", "Genes"]]
    tab.to_csv(os.path.join(out, "fig7d_enrichment_plotted.tsv"), sep="\t", index=False)
    order = list(df_top["Term"].cat.categories)[::-1]
    C.write_summary("fig7d", {
        "source_of_enrichr_tables": "Enrichr queried in this run" if args.query_enrichr else "table saved by the notebook",
        "test": "Enrichr over-representation test (gseapy.enrichr; MSigDB_Hallmark_2020 and KEGG_2021_Human); "
                "Benjamini-Hochberg adjustment over all rows of the eight result tables",
        "n_rows_adjusted_together": int(len(df)),
        "n_patients": int(df["group"].nunique()),
        "n_terms_plotted": int(tab["Term"].nunique()),
        "n_dots": int(len(tab)),
        "terms_top_to_bottom": order,
        "n_patients_with_adjP_below_0.05_per_term": {t: int(((tab["Term"] == t) & (tab["adj_pval"] < 0.05)).sum()) for t in order},
        "n_up_genes_per_patient_min_max": [int(up["n_up_genes"].min()), int(up["n_up_genes"].max())],
        "enrichr_overlap_genes_are_subsets_of_recomputed_gene_lists": bool(saved_genes_in_lists),
    }, t1)


if __name__ == "__main__":
    main()
