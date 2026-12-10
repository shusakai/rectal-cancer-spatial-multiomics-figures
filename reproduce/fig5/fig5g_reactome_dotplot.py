#!/usr/bin/env python3
"""Fig. 5g - Reactome pathway enrichment of the four gene lists of Figs. 5e and 5f, dot plot.

Source notebooks : 20250328_CAF_analysis.ipynb, cells 115-117, 119, 124 (table and plot);
                   Enrichr queries: 20250328_CAF_SKNY.ipynb cells 42-47 and
                   20250328_CAF_analysis.ipynb cells 86-90, 103-108  (0-based cell index)
Environment      : envs/deep  (statsmodels 0.14.6, gseapy 1.1.8)
Inputs (config)  : reactome_nr_caf_vs_fibroblast_tsv, reactome_nr_caf_vs_pcr_caf_tsv,
                   reactome_pcr_caf_tsv, reactome_fibroblast_tsv
                   (Enrichr result tables saved by the notebooks, library Reactome_Pathways_2024)
Outputs          : <out_dir>/fig5/fig5g_enrichment_plotted.tsv
                   <out_dir>/fig5/fig5g_reactome_dotplot.(png|pdf)
                   <out_dir>/summary/fig5g.json

The four gene lists (adjusted P < 1e-10, |log2 fold change| > 1): up in NR CAF vs fibroblast,
up in fibroblast, up in NR CAF vs pCR CAF, up in pCR CAF.  Each list was submitted to Enrichr
(gseapy.enrichr, gene_sets=['Reactome_Pathways_2024'], organism='human', default background).
The four result tables are concatenated, the P values are adjusted together
(statsmodels multipletests, method='fdr_bh'), dot size = overlap (% of the genes of the term),
colour = -log10 adjusted P (colour scale capped at 10), bold outline = adjusted P < 0.05.

Enrichr is a web service.  By default the tables saved by the notebooks are read, which is how
the published panel was drawn.  `--query-enrichr` submits the gene lists of the DEG tables
written by fig5e_volcano_nrcaf_vs_fibroblast.py and fig5f_volcano_nrcaf_vs_pcrcaf.py to Enrichr
again (internet access required); the answer depends on the state of the Enrichr library at the
time of the query.  This option was not run when the release was validated.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402
import config  # noqa: E402

C.use_agg()
import matplotlib.cm as cm  # noqa: E402
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402


def query_enrichr() -> list:
    """Enrichr queries of the notebooks, applied to the DEG tables written by the Fig. 5e / 5f scripts."""
    import gseapy as gp
    out = config.out_dir("fig5")
    e = pd.read_table(os.path.join(out, "fig5e_deg_nrcaf_vs_fibroblast.tsv"), index_col=0)
    f = pd.read_table(os.path.join(out, "fig5f_deg_nrcaf_vs_pcrcaf.tsv"), index_col=0)
    lists = [
        ("NR CAF (vs Fibroblast)", e[e["color"] == "red"]["names"].tolist()),
        ("NR CAF (vs pCR CAF)", f[f["color"] == "#DA9264"]["names"].tolist()),
        ("pCR CAF", f[f["color"] == "#68A4C7"]["names"].tolist()),
        ("Fibroblast", e[e["color"] == "blue"]["names"].tolist()),
    ]
    tabs = []
    for group, deg_ls in lists:
        enr = gp.enrichr(gene_list=deg_ls,
                         gene_sets=['Reactome_Pathways_2024'],
                         organism='human',
                         outdir=None,
                         )
        df = enr.results
        df["group"] = group
        tabs.append(df)
    return tabs


def parse_overlap(ov):
    try:
        hit, total = map(int, ov.split('/'))
        return 100 * hit / total
    except:  # noqa: E722
        return np.nan


def plot(df):
    """Cell 124."""
    group_order = ['Fibroblast', 'pCR CAF', 'NR CAF', ' NR CAF']
    term_order = [
        'Interleukin-10 Signaling',
        'Interleukin-4 and Interleukin-13 Signaling',

        'FGFR2b Ligand Binding and Activation',
        "FGFR1b Ligand Binding and Activation",

        'Extracellular Matrix Organization',
        'Elastic Fibre Formation',
        'Molecules Associated With Elastic Fibres',

        'Collagen Formation',
        'Collagen Degradation',
        'Signaling by PDGF',
        "RUNX3 Regulates WNT Signaling",
        "WNT5 FZD7-mediated Leishmania Damping",
        "Signaling by TGFB Family Members",
        "PI3K AKT Activation",
        "MET Activates PTK2 Signaling",
        "Pre-NOTCH Processing in the Endoplasmic Reticulum",
        "Antiviral Mechanism by IFN-stimulated Genes",
    ]

    term_order.reverse()

    top_terms = df[df["adj_pval"] < 0.05]["Term"].unique()
    df_top = df[df['Term'].isin(top_terms)]
    df_top = df_top[df_top["Gene_set"] == "Reactome_Pathways_2024"]

    df_top['Term'] = pd.Categorical(df_top['Term'], categories=term_order, ordered=True)

    df_top["group"] = pd.Categorical(df_top["group"], categories=group_order, ordered=True)

    norm = plt.Normalize(df_top['-log10(adj_pval)'].min(), 10)
    cmap = plt.cm.Reds

    fig = plt.figure(figsize=(5, 5))
    gs = gridspec.GridSpec(1, 3, width_ratios=[6, 0.8, 0.3], wspace=0.6)
    ax = fig.add_subplot(gs[0])

    ax.set_xticks(range(len(group_order)))
    ax.set_xticklabels(group_order, rotation=0, ha='center', fontsize=12)
    ax.set_yticks(range(len(term_order)))
    ax.set_yticklabels(term_order, fontsize=12)

    group_map = {group: i for i, group in enumerate(group_order)}
    term_map = {term: i for i, term in enumerate(term_order)}

    for _, row in df_top.iterrows():
        if pd.isna(row['Term']) or pd.isna(row['group']):
            continue
        color = cmap(norm(row['-log10(adj_pval)']))
        linewidth = 2 if row['adj_pval'] < 0.05 else 0.5
        ax.scatter(
            group_map[row['group']],
            term_map[row['Term']],
            s=row['Overlap_pct'] * 7,
            c=[color],
            edgecolors="black",
            linewidths=linewidth,
            alpha=1
        )

    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.grid(True)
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
        title='',
        loc='center',
        frameon=False,
        fontsize=12
    )

    sm = cm.ScalarMappable(norm=norm, cmap='Reds')
    sm.set_array([])
    cbar_ax = fig.add_axes([0.71, 0.7, 0.04, 0.2])
    cbar = plt.colorbar(sm, cax=cbar_ax)
    cbar.set_label('', loc="center", fontsize=12)

    x_min, x_max = ax.get_xlim()
    ax.set_xlim(x_min - 0.3, x_max + 0.3)

    plt.tight_layout()
    return fig, df_top[~df_top["Term"].isna() & ~df_top["group"].isna()]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--query-enrichr", action="store_true",
                    help="query the Enrichr web service again instead of reading the saved tables")
    args = ap.parse_args()
    t0 = time.time()
    out = config.out_dir("fig5")

    if args.query_enrichr:
        df_NR_CAF1, df_NR_CAF2, df_pCAR_CAF, df_Fibroblast = query_enrichr()
    else:
        # cell 115
        df_NR_CAF1 = pd.read_table(config.path("reactome_nr_caf_vs_fibroblast_tsv"), index_col=0)
        df_NR_CAF2 = pd.read_table(config.path("reactome_nr_caf_vs_pcr_caf_tsv"), index_col=0)
        df_pCAR_CAF = pd.read_table(config.path("reactome_pcr_caf_tsv"), index_col=0)
        df_Fibroblast = pd.read_table(config.path("reactome_fibroblast_tsv"), index_col=0)

    # cell 116
    df = pd.concat([df_NR_CAF1, df_NR_CAF2, df_pCAR_CAF, df_Fibroblast])

    # cell 117
    df['Overlap_pct'] = df['Overlap'].apply(parse_overlap)

    df['adj_pval'] = multipletests(df['P-value'], method='fdr_bh')[1]
    df['-log10(adj_pval)'] = -np.log10(df['adj_pval'])
    df = df.sort_values(["group"])
    n_rows = len(df)
    n_rows_per_list = df["group"].value_counts().to_dict()

    # cell 119
    df["group"] = df["group"].replace({
        'NR CAF (vs Fibroblast)': 'NR CAF', 'NR CAF (vs pCR CAF)': ' NR CAF'
    })

    # cell 124
    fig, plotted = plot(df)
    C.savefig(out, "fig5g_reactome_dotplot", fig)

    tab = plotted.copy()
    tab["group"] = tab["group"].astype(str).replace({'NR CAF': 'NR CAF (vs Fibroblast)', ' NR CAF': 'NR CAF (vs pCR CAF)'})
    tab = tab[["Term", "group", "Overlap", "Overlap_pct", "P-value", "adj_pval", "-log10(adj_pval)",
               "Adjusted P-value", "Odds Ratio", "Genes"]]
    tab.to_csv(os.path.join(out, "fig5g_enrichment_plotted.tsv"), sep="\t", index=False)

    C.write_summary("fig5g", {
        "source_of_enrichr_tables": "Enrichr queried in this run" if args.query_enrichr else "tables saved by the notebooks",
        "test": "Enrichr over-representation test (gseapy.enrichr, Reactome_Pathways_2024); "
                "Benjamini-Hochberg adjustment over all rows of the four concatenated tables",
        "n_rows_adjusted_together": int(n_rows),
        "n_rows_per_gene_list": n_rows_per_list,
        "n_terms_plotted": int(tab["Term"].nunique()),
        "n_dots": int(len(tab)),
        "n_dots_adjP_below_0.05": int((tab["adj_pval"] < 0.05).sum()),
        "max_minus_log10_adjP_plotted": float(tab["-log10(adj_pval)"].max()),
    }, t0)


if __name__ == "__main__":
    main()
