#!/usr/bin/env python3
"""Fig. 5f - genes differentially expressed between NR CAFs and pCR CAFs, volcano plot.

Source notebook : 20250328_CAF_analysis.ipynb, cells 77, 79-81, 83 (0-based cell index)
Environment     : envs/deep  (scanpy 1.10.4, anndata 0.11.4)
Inputs (config) : xenium_caf_h5ad
Outputs         : <out_dir>/fig5/fig5f_deg_nrcaf_vs_pcrcaf.tsv   (5,001 genes)
                  <out_dir>/fig5/fig5f_volcano.(png|pdf)
                  <out_dir>/summary/fig5f.json

Cells: all stromal cells of the 52 samples; NR CAF ("SD CAF") = Leiden clusters CAF c0, c3, c4
(c0_Epi_CAF_boundary, c3_POSTN+_CAF, c4_MMP11+_CAF); pCR CAF ("CR CAF") = cluster CAF c1
(c1_PI16+_CAF).  A random 10 % of the stromal cells is drawn with
scanpy.pp.subsample(fraction=0.1, random_state=0) and the two groups are compared with
scanpy.tl.rank_genes_groups(method="wilcoxon").  Classes (cell 81): adjusted P < 1e-10 and
|log2 fold change| > 1; adjusted P = 0 is set to 1e-300.

Difference from the notebook cells: the legend drawn by cell 83 is omitted, as in the published
panel.  The DEG table was not saved by the notebook; it is written here.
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
import scanpy as sc  # noqa: E402
from adjustText import adjust_text  # noqa: E402

# genes labelled in the published panel (cell 83)
ADD_LS = [
    "POSTN", "MMP14", "MMP11",
    "COL10A1", "COL11A1", "COL7A1",
    "PDPN",

    "TNFSF4", "VEGFA",
    "EIF4A1", "DKK3",
    "WNT5A", "WNT2",

    "NOTCH3", "NOTCH1",

    "CCDC80",
    "CXCL12",
    "PI16",
    "NT5E",
    "TGFBR3",
    "TCF21",
    "FBLN2",
    "FBLN5",
    "CD34",

    "PDGFRA",
    "IL6ST",
    "LRP1",
    "SFRP1"
]


def volcano(degs, logfc_threshold):
    """Cell 83."""
    plt.figure(figsize=(6, 5))

    for color, group in degs.groupby('color'):
        plt.scatter(group['logfoldchanges'], -np.log10(group['pvals_adj']), color=color, alpha=0.7, label=color)

    plt.xlim(-7, 7)

    top_genes_up = degs[(degs['logfoldchanges'] > logfc_threshold)].sort_values(by='pvals_adj').head(0)
    top_genes_down = degs[(degs['logfoldchanges'] < logfc_threshold * -1)].sort_values(by='pvals_adj').head(0)

    texts = []
    for i, row in top_genes_up.iterrows():
        if row['color'] == '#DA9264':
            texts.append(plt.text(row['logfoldchanges'], -np.log10(row['pvals_adj']), row['names'], fontsize=11))
    for i, row in top_genes_down.iterrows():
        if row['color'] == '#68A4C7':
            texts.append(plt.text(row['logfoldchanges'], -np.log10(row['pvals_adj']), row['names'], fontsize=11))

    add_ls = ADD_LS

    for i, row in degs[degs["names"].isin(add_ls)].iterrows():
        texts.append(plt.text(row['logfoldchanges'], -np.log10(row['pvals_adj']), row['names'], fontsize=11))

    adjust_text(
        texts,
        force_text=100, force_points=100, expand_text=(1.2, 1.5),
        arrowprops=dict(arrowstyle="->", color='gray', lw=1.0)
    )

    plt.xlabel('Log2 Fold Change', fontsize=16)
    plt.ylabel('-Log10 Adjusted p-value', fontsize=16)
    plt.grid(False)
    plt.tight_layout()
    return plt.gcf()


def main():
    t0 = time.time()
    out = config.out_dir("fig5")

    # cell 77
    adata_high_filtered_caf = ad.read_h5ad(config.path("xenium_caf_h5ad"))

    # cell 79
    adata_high_filtered_caf.obs["CAF_response"] = adata_high_filtered_caf.obs["leiden"].replace({
        "CAF c0": "SD CAF", "CAF c3": "SD CAF", "CAF c4": "SD CAF", "CAF c1": "CR CAF",
    })

    # cell 80
    adata_high_filtered_caf_sub = sc.pp.subsample(adata_high_filtered_caf, fraction=0.1, random_state=0, copy=True)

    group_name = "SD CAF"

    sc.tl.rank_genes_groups(adata_high_filtered_caf_sub, 'CAF_response', groups=[group_name], reference='CR CAF', method='wilcoxon')
    degs = sc.get.rank_genes_groups_df(adata_high_filtered_caf_sub, group=group_name)

    # cell 81
    pval_threshold = 1e-10
    logfc_threshold = 1

    degs['color'] = 'grey'
    degs.loc[(degs['pvals_adj'] < pval_threshold) & (degs['logfoldchanges'] > logfc_threshold), 'color'] = '#DA9264'
    degs.loc[(degs['pvals_adj'] < pval_threshold) & (degs['logfoldchanges'] < -logfc_threshold), 'color'] = '#68A4C7'
    degs["pvals_adj"] = degs["pvals_adj"].replace(0, 1e-300)

    table = degs.copy()
    table["class"] = table["color"].map({"#DA9264": "up in NR CAF", "#68A4C7": "up in pCR CAF", "grey": "not significant"})
    table.to_csv(os.path.join(out, "fig5f_deg_nrcaf_vs_pcrcaf.tsv"), sep="\t")

    # cell 83
    fig = volcano(degs, logfc_threshold)
    C.savefig(out, "fig5f_volcano", fig)

    vc = adata_high_filtered_caf_sub.obs["CAF_response"].value_counts()
    C.write_summary("fig5f", {
        "test": "Wilcoxon rank-sum test (scanpy.tl.rank_genes_groups, method='wilcoxon'), Benjamini-Hochberg adjustment",
        "n_stromal_cells": int(adata_high_filtered_caf.n_obs),
        "n_cells_in_subsample": int(adata_high_filtered_caf_sub.n_obs),
        "n_NR_CAF_cells": int(vc["SD CAF"]),
        "n_pCR_CAF_cells": int(vc["CR CAF"]),
        "n_genes": int(len(degs)),
        "thresholds": "adjusted P < 1e-10 and |log2 fold change| > 1",
        "n_up_in_NR_CAF": int((degs["color"] == "#DA9264").sum()),
        "n_up_in_pCR_CAF": int((degs["color"] == "#68A4C7").sum()),
    }, t0)


if __name__ == "__main__":
    main()
