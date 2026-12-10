#!/usr/bin/env python3
"""Fig. 2d-f - cell number and composition per sample; tumor cells by response; stromal cells
by time point.

Source notebook : 20250214_BICRC_integrate.ipynb, cells 5, 15-16, 19-26 (0-based cell index)
Environment     : envs/deep  (seaborn 0.13.2, statannotations 0.7.2, scipy 1.15.1)
Inputs (config) : xenium_full_h5ad
Outputs         : <out_dir>/fig2/fig2d_cell_number.(png|pdf)
                  <out_dir>/fig2/fig2d_cell_proportion.(png|pdf)
                  <out_dir>/fig2/fig2e_tumor_cells_by_response.(png|pdf)
                  <out_dir>/fig2/fig2f_stromal_cells_by_timepoint.(png|pdf)
                  <out_dir>/fig2/fig2d_cells_per_sample.tsv
                  <out_dir>/summary/fig2def.json

Only obs is read from the input object.  The relapse status used to colour the sample labels
is taken from obs['Relapse'] of the object (the notebook cell typed it in as a dictionary).
"""
import itertools
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402
import config  # noqa: E402

C.use_agg()
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
import seaborn as sns  # noqa: E402
from statannotations.Annotator import Annotator  # noqa: E402


def violin_box(df_res, x, y, order, ylabel):
    """Cells 23 and 26: violin + box plot with Mann-Whitney annotation."""
    plt.figure(figsize=(3, 4))
    ax = sns.violinplot(
        x=x, y=y, data=df_res, alpha=0.5, inner=None, linewidth=1.2,
        palette=["red", "yellow", "blue"],
        order=order
    )
    sns.boxplot(
        x=x, y=y, data=df_res,
        order=order, width=0.2, fliersize=4, boxprops=dict(alpha=.5),
        palette=["red", "yellow", "blue"],
        linewidth=2, ax=ax
    )

    response_groups = df_res[x].unique()
    pairs = list(itertools.combinations(response_groups, 2))

    annotator = Annotator(ax, pairs, data=df_res, x=x, y=y, order=order)
    annotator.configure(test='Mann-Whitney', text_format='star', loc='outside', comparisons_correction="BH")
    _, annotations = annotator.apply_and_annotate()

    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    plt.tick_params(labelsize=10, axis="y")
    plt.xticks(rotation=30, ha='right')
    plt.gca().spines['right'].set_visible(False)
    plt.gca().spines['top'].set_visible(False)
    plt.grid(False)
    plt.tight_layout()

    stats = {}
    for a in annotations:
        g1, g2 = [g[0] if isinstance(g, tuple) else g for g in (a.structs[0]["group"], a.structs[1]["group"])]
        stats[f"{g1} vs {g2}"] = {
            "test": "Mann-Whitney U, two-sided (statannotations)",
            "n1": int((df_res[x] == g1).sum()), "n2": int((df_res[x] == g2).sum()),
            "U": float(a.data.stat_value), "P": float(a.data.pvalue),
        }
    return plt.gcf(), stats


def main():
    t0 = time.time()
    out = config.out_dir("fig2")
    src = config.path("xenium_full_h5ad")

    # cell 5: load, exclude the doublet cluster
    obs = C.read_obs(src, ["Cell_type_integrate", "Sample", "Patient", "Relapse"])
    obs = obs[obs["Cell_type_integrate"] != "Tumor-infiltrating immune cell"].copy()

    # cells 15-16
    obs["Major_cluster_pathol"] = obs["Cell_type_integrate"].replace({
        "Endothelial": "Stromal", "CAF": "Stromal", "Fibroblast": "Stromal",
        "Epithelial": "Normal"
    })
    obs["Major_cluster_pathol"] = pd.Categorical(
        obs["Major_cluster_pathol"],
        categories=["Tumor", 'Normal', 'Stromal', 'Myeloid', 'T cell', 'B cell']
    )

    # ------------------------------------------------------------------ cell 19
    cell_type_ls = ['Tumor', 'Normal', 'Stromal', 'Myeloid', 'T cell', 'B cell']

    df_res = pd.DataFrame()
    for cell_type in cell_type_ls:
        grid_res = obs[obs["Major_cluster_pathol"] == cell_type]
        df = pd.DataFrame(grid_res["Sample"].value_counts())
        df.columns = [cell_type]
        df_res = pd.concat([df_res, df], axis=1)

    df_res = df_res.fillna(0)

    sample_name_ls = [
        'Pt-17_Resection', 'Pt-18_Resection', 'Pt-19_Resection', 'Pt-20_Resection',
        'Pt-21_Resection', 'Pt-22_Resection', 'Pt-23_Resection', 'Pt-24_Resection',
    ]
    for i in sample_name_ls:
        df_res.loc[i, "Tumor"] = 0

    df_res["Patient"] = [i.split("_")[0] for i in df_res.index]
    relapse_of = obs.groupby("Patient", observed=True)["Relapse"].first().astype(str).to_dict()   # 'PD' / 'DFS'
    df_res["Relapse"] = df_res["Patient"].replace(relapse_of)
    df_res["Response"] = df_res["Patient"].replace(
        {p: {"NR": "SD", "MPR": "MPR", "pCR": "CR"}[C.response_of(p)] for p in C.ALL_PATIENTS})

    pre_sample_name_ls = [f'Pt-{i}_Pre' for i in range(1, 25)]
    just_sample_name_ls = ['Pt-3_JustAfter', 'Pt-5_JustAfter', 'Pt-11_JustAfter', 'Pt-13_JustAfter']
    resection_sample_name_ls = [f'Pt-{i}_Resection' for i in range(1, 25)]

    relapse_colors = {"PD": "red", "DFS": "black"}

    color = {
        'Normal': '#9DC3E6',
        'Tumor': '#F4B183',
        "Stromal": sc.pl.palettes.default_20[1],
        "Myeloid": sc.pl.palettes.default_20[2],
        "T cell": sc.pl.palettes.default_20[3],
        "B cell": sc.pl.palettes.default_20[4],
    }

    hatch_colors = {
        "Tumor": '#F4B183',
        "Normal": '#9DC3E6',
    }

    bar_width = 0.8

    def plot_bar_with_hatch(ax, sample_list, title, table, ax_all):
        plot_df = table.loc[sample_list][cell_type_ls].fillna(0)
        x = np.arange(len(sample_list))
        bottom = np.zeros(len(sample_list))

        for cell_type in cell_type_ls:
            heights = plot_df[cell_type].values
            ax.bar(
                x, heights, bar_width, bottom=bottom,
                color=color[cell_type] if cell_type not in hatch_colors else 'white',
                edgecolor=hatch_colors.get(cell_type, 'black') if cell_type in hatch_colors else color[cell_type],
                hatch='///' if cell_type in hatch_colors else None,
                label=cell_type if ax == ax_all[0] else None
            )
            bottom += heights

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(sample_list, rotation=90)

        for tick, sample in zip(ax.get_xticklabels(), sample_list):
            if sample in table.index:
                relapse_status = table.loc[sample, "Relapse"]
                tick.set_color(relapse_colors.get(relapse_status, "black"))

    # upper bar chart (cell number)
    fig, ax_all = plt.subplots(1, 3, figsize=(15, 5), sharey=True, gridspec_kw=dict(width_ratios=[6, 1, 6]))
    plot_bar_with_hatch(ax_all[0], pre_sample_name_ls, "Pre", df_res, ax_all)
    plot_bar_with_hatch(ax_all[1], just_sample_name_ls, "JustAfter", df_res, ax_all)
    plot_bar_with_hatch(ax_all[2], resection_sample_name_ls, "Resection", df_res, ax_all)
    handles, labels = ax_all[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.1), ncol=4)
    for ax in ax_all:
        ax.set_ylabel("")
        ax.grid(False)
        ax.label_outer()
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    C.savefig(out, "fig2d_cell_number", fig)

    # ------------------------------------------------------------------ cell 20
    df_res_p = df_res[cell_type_ls]
    df_res_p = df_res_p.apply(lambda x: x / sum(x), axis=1)
    df_res_p = pd.merge(
        df_res_p, df_res[["Relapse"]],
        right_index=True, left_index=True, how="left"
    )

    fig, ax_all = plt.subplots(1, 3, figsize=(15, 5), sharey=True, gridspec_kw=dict(width_ratios=[6, 1, 6]))
    plot_bar_with_hatch(ax_all[0], pre_sample_name_ls, "Pre", df_res_p, ax_all)
    plot_bar_with_hatch(ax_all[1], just_sample_name_ls, "JustAfter", df_res_p, ax_all)
    plot_bar_with_hatch(ax_all[2], resection_sample_name_ls, "Resection", df_res_p, ax_all)
    handles, labels = ax_all[0].get_legend_handles_labels()
    for ax in ax_all:
        ax.set_ylabel("")
        ax.grid(False)
        ax.label_outer()
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.1), ncol=6)
    C.savefig(out, "fig2d_cell_proportion", fig)

    table = df_res[cell_type_ls].astype(int).join(df_res_p[cell_type_ls].add_suffix(" (proportion)"))
    table.loc[pre_sample_name_ls + just_sample_name_ls + resection_sample_name_ls].to_csv(
        os.path.join(out, "fig2d_cells_per_sample.tsv"), sep="\t", index_label="Sample")

    # ------------------------------------------------------------------ cells 21-23 (Fig. 2f)
    df_res["Timepoint"] = [i.split("_")[-1] for i in df_res.index]
    df_res["Response"] = df_res["Response"].replace({
        "SD": "NR",
        "CR": "pCR"
    })
    fig, stats_f = violin_box(df_res, "Timepoint", "Stromal", ["Pre", "JustAfter", "Resection"], "Stromal cell")
    C.savefig(out, "fig2f_stromal_cells_by_timepoint", fig)

    # ------------------------------------------------------------------ cells 25-26 (Fig. 2e)
    df_res = df_res[df_res["Timepoint"] == "Resection"]
    fig, stats_e = violin_box(df_res, "Response", "Tumor", ["NR", "MPR", "pCR"], "Tumor cell")
    C.savefig(out, "fig2e_tumor_cells_by_response", fig)

    C.write_summary("fig2def", {
        "n_cells": int(len(obs)),
        "n_samples": int(obs["Sample"].nunique()),
        "fig2e": stats_e,
        "fig2f": stats_f,
    }, t0)


if __name__ == "__main__":
    main()
