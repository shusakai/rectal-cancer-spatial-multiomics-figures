#!/usr/bin/env python3
"""Supplementary Fig. 4 - subcluster abundance per sample across time points, by response group:
a proportion, b cell number, c density.

Source notebook : 20250214_BICRC_integrate.ipynb, section "Timepoint" (0-based cell index):
                  cells 331-332 (T cell), 334-337 (myeloid), 339-340 (stromal); the object is
                  the one loaded in cell 243 (same file as in cells 59 and 302)
Environment     : envs/deep  (scipy 1.15.1, matplotlib 3.10.0, scanpy 1.10.4 for the figure style)
Inputs (config) : xenium_annotated_h5ad (obs only), cell_area_txt, cell_count_txt
Outputs         : <out_dir>/supp/sfig04/sfig04a_proportion_<subcluster>.png
                  <out_dir>/supp/sfig04/sfig04b_count_<subcluster>.png
                  <out_dir>/supp/sfig04/sfig04c_density_<subcluster>.png
                  <out_dir>/supp/sfig04/sfig04_per_sample.tsv   (count, proportion, density)
                  <out_dir>/supp/sfig04/sfig04_tests.tsv        (all subclusters, three variants)
                  <out_dir>/summary/sfig04.json
Run time        : 22 s, peak memory 1.1 GB (measured; default = the 19 published plots)

The three plotting cells (332, 337, 340) are identical.  Each builds three tables per sample,
    count      = number of cells of the subcluster                      (panel b)
    proportion = count / number of cells of the sample (cell_count.txt) (panel a)
    density    = count / segmented cell area of the sample (cell_area.txt, um^2)  (panel c)
and its loop starts with three consecutive assignments of `df` (count, proportion, density),
so the table that is plotted is the last assignment that is active.  The saved notebook state
has all three active (= density, panel c); panels a and b were drawn with the same cell and
the proportion / count table.  Here the table is chosen by the `variant` argument.

Tests printed in the plots (as in the cell): paired t test Pre vs Resection within each
response group (text in each sub-plot) and Welch's t test NR vs MPR and NR vs pCR at Pre and
at Resection (four-line figure title).

By default only the subclusters shown in the published panels are drawn; --all draws every
subcluster for the three variants.  The test table always covers all subclusters.

Differences from the cells: only obs is read from the input object; the relapse status that
sets the marker shape (o / x) is taken from obs['Relapse'] (the cell typed it in as lists);
the output file name (the cell wrote "<subcluster>_myeloid_count.png" for every variant).
Figure style as in the notebook session: sc.settings.set_figure_params(dpi=100,
facecolor="white"), i.e. Arial if installed, otherwise the next font of scanpy's list.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _supp_common as S  # noqa: E402
from _supp_common import C, config  # noqa: E402

C.use_agg()
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
from scipy.stats import ttest_ind, ttest_rel  # noqa: E402

# subclusters of the published panels (order of the figure)
PANEL_A = ["c1_Treg", "c0_KLRG1+_CD8_T", "c7_OLR1+_Mye", "c2_CD1C+_DC", "c3_POSTN+_CAF", "c1_PI16+_CAF"]
PANEL_B = PANEL_A
PANEL_C = ["c3_POSTN+_CAF", "c4_MMP11+_CAF", "c0_Epi_CAF_boundary", "c7_OLR1+_Mye",
           "c3_Epi_Mye_boundary", "c5_CAF_Mye_boundary", "c1_PI16+_CAF"]
VARIANTS = {"proportion": ("a", PANEL_A), "count": ("b", PANEL_B), "density": ("c", PANEL_C)}


def tables(obs_ct, df_cellarea, df_cellcount):
    """First part of cells 332 / 337 / 340: the three per-sample tables of one major cell type."""
    df_cell_leiden = pd.crosstab(
        obs_ct["Sample"],
        obs_ct["subcluster"],
    )
    df_cell_density_leiden = df_cell_leiden.copy()
    df_cell_prop_leiden = df_cell_leiden.copy()

    df_cell_leiden["Timepoint"] = [i.split("_")[-1] for i in df_cell_leiden.index]
    response_ls = ["NR"] * 18 + ["MPR"] * 18 + ["pCR"] * 16
    df_cell_leiden["Response"] = response_ls
    df_cell_leiden["Patient"] = [i.split("_")[0] for i in df_cell_leiden.index]
    # the positional list relies on the sample order of the object (NR, MPR, pCR)
    assert df_cell_leiden["Response"].tolist() == [C.response_of(p) for p in df_cell_leiden["Patient"]]

    df_cell_density_leiden = (df_cell_density_leiden.T / df_cellarea["cell_area"]).T

    df_cell_density_leiden["Timepoint"] = [i.split("_")[-1] for i in df_cell_density_leiden.index]
    response_ls = ["NR"] * 18 + ["MPR"] * 18 + ["pCR"] * 16
    df_cell_density_leiden["Response"] = response_ls
    df_cell_density_leiden["Patient"] = [i.split("_")[0] for i in df_cell_density_leiden.index]

    # the column of cell_count.txt (number of cells per sample) is also named "cell_area"
    df_cell_prop_leiden = (df_cell_prop_leiden.T / df_cellcount["cell_area"]).T

    df_cell_prop_leiden["Timepoint"] = [i.split("_")[-1] for i in df_cell_prop_leiden.index]
    response_ls = ["NR"] * 18 + ["MPR"] * 18 + ["pCR"] * 16
    df_cell_prop_leiden["Response"] = response_ls
    df_cell_prop_leiden["Patient"] = [i.split("_")[0] for i in df_cell_prop_leiden.index]

    return {"count": df_cell_leiden, "proportion": df_cell_prop_leiden, "density": df_cell_density_leiden}


def plot_one(table, gene, relapse_of, path=None):
    """Loop body of cells 332 / 337 / 340 for one subcluster; returns the P values.

    path=None: tests only (no figure)."""
    df = table[["Patient", "Timepoint", "Response", gene]].copy()
    # order of the time points
    timepoint_order = ["Pre", "JustAfter", "Resection"]
    df["Timepoint"] = pd.Categorical(df["Timepoint"], categories=timepoint_order, ordered=True)

    # explicit sort
    df = df.sort_values(by=["Patient", "Timepoint"])

    responses = df["Response"].unique()

    stats_results = {}
    tests = []

    # paired test (Pre vs Resection within each response group)
    for response in ["NR", "MPR", "pCR"]:
        response_df = df[df["Response"] == response]
        pre_values = response_df[response_df["Timepoint"] == "Pre"][gene]
        resection_values = response_df[response_df["Timepoint"] == "Resection"][gene]
        if len(pre_values) == len(resection_values):  # only when the numbers of patients are equal
            t_stat, p_val = ttest_rel(pre_values, resection_values)
            stats_results[f"{response}_Pre_vs_Resection"] = p_val
            tests.append({"subcluster": gene, "comparison": f"{response}: Pre vs Resection",
                          "test": "paired t test, two-sided", "n": f"{len(pre_values)}",
                          "statistic": t_stat, "P": p_val})

    # tests between response groups (Pre with Pre, Resection with Resection)
    for timepoint in ["Pre", "Resection"]:
        group1 = df[(df["Timepoint"] == timepoint) & (df["Response"] == responses[0])][gene]
        group2 = df[(df["Timepoint"] == timepoint) & (df["Response"] == responses[1])][gene]
        t_stat, p_val = ttest_ind(group1, group2, equal_var=False)
        stats_results[f"{timepoint}_SD_vs_MPR"] = p_val
        tests.append({"subcluster": gene, "comparison": f"{timepoint}: {responses[0]} vs {responses[1]}",
                      "test": "Welch's t test, two-sided", "n": f"{len(group1)}/{len(group2)}",
                      "statistic": t_stat, "P": p_val})
        group1 = df[(df["Timepoint"] == timepoint) & (df["Response"] == responses[0])][gene]
        group2 = df[(df["Timepoint"] == timepoint) & (df["Response"] == responses[2])][gene]
        t_stat, p_val = ttest_ind(group1, group2, equal_var=False)
        stats_results[f"{timepoint}_SD_vs_CR"] = p_val
        tests.append({"subcluster": gene, "comparison": f"{timepoint}: {responses[0]} vs {responses[2]}",
                      "test": "Welch's t test, two-sided", "n": f"{len(group1)}/{len(group2)}",
                      "statistic": t_stat, "P": p_val})

    if path is None:
        return tests

    # GridSpec for the widths of the sub-plots
    fig = plt.figure(figsize=(8, 5))
    spec = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 0.66])
    axes = [fig.add_subplot(spec[i]) for i in range(3)]

    # shared y axis
    for ax in axes[1:]:
        ax.sharey(axes[0])

    for i, response in enumerate(responses):
        response_df = df[df["Response"] == response]

        if response == "NR":
            patients = [
                'Pt-3', 'Pt-1', 'Pt-2', 'Pt-4', 'Pt-5', 'Pt-6', 'Pt-7', 'Pt-8',
            ]
        elif response == "MPR":
            patients = [
                'Pt-11', 'Pt-9', 'Pt-10', 'Pt-12', 'Pt-13', 'Pt-14', 'Pt-15', 'Pt-16',
            ]
        elif response == "pCR":
            patients = [
                'Pt-17', 'Pt-18', 'Pt-19', 'Pt-20', 'Pt-21', 'Pt-22', 'Pt-23', 'Pt-24'
            ]
        relapses = [relapse_of[p] for p in patients]     # 'DFS' / 'PD', from obs['Relapse']

        for patient, relapse in zip(patients, relapses):
            sub_df = response_df[response_df["Patient"] == patient]
            timepoints = sub_df["Timepoint"].tolist()
            tigit_values = sub_df[gene].tolist()

            # missing values are skipped
            valid_indices = [i for i, val in enumerate(tigit_values) if not np.isnan(val)]
            axes[i].plot(
                [timepoints[i] for i in valid_indices],
                [tigit_values[i] for i in valid_indices],
                marker='o' if relapse == "DFS" else "x",
                color='orange' if response == "MPR" else "red" if response == "NR" else "blue", linestyle='-', markersize=5, alpha=0.5
            )
        axes[i].set_title(f"{response}")

        if response == "pCR":
            axes[i].set_xticks(["Pre", "Resection"])
        else:
            axes[i].set_xticks(timepoint_order)

        axes[i].grid(True, linestyle="--", alpha=0.5)

        if response == "NR":
            axes[i].spines["top"].set_visible(False)
            axes[i].spines["right"].set_visible(False)
            axes[i].spines["left"].set_visible(True)
            axes[i].spines["bottom"].set_visible(True)
            axes[i].set_ylabel(gene)
        else:
            axes[i].spines["top"].set_visible(False)
            axes[i].spines["right"].set_visible(False)
            axes[i].spines["left"].set_visible(False)
            axes[i].spines["bottom"].set_visible(True)
            axes[i].tick_params(bottom=True, left=False, right=False, top=False)
            axes[i].tick_params(labelleft=False)

        # test result (Pre vs Resection)
        if f"{response}_Pre_vs_Resection" in stats_results:
            p_val = stats_results[f"{response}_Pre_vs_Resection"]
            axes[i].text(0.5, 0.9, f"Pre vs Resection: P={p_val:.3f}", transform=axes[i].transAxes,
                         ha='center', fontsize=10, color="black")

    # results between response groups (Pre, Resection)
    for timepoint, ax_pos in zip(["Pre", "Resection"], [0.5, 0.5]):
        if f"{timepoint}_SD_vs_MPR" in stats_results:
            p_val_pre = stats_results["Pre_SD_vs_MPR"]
            p_val_resection = stats_results["Resection_SD_vs_MPR"]
            p_val_pre_cr = stats_results["Pre_SD_vs_CR"]
            p_val_resection_cr = stats_results["Resection_SD_vs_CR"]
            plt.suptitle(f"Pre (SD) vs Pre (MPR): P={p_val_pre:.3f}\n Resection (SD) vs Resection (MPR): P={p_val_resection:.3f}\n Pre (SD) vs Pre (CR): P={p_val_pre_cr:.3f}\n Resection (SD) vs Resection (CR): P={p_val_resection_cr:.3f}",
                         y=0.90, fontsize=10)

    plt.subplots_adjust(wspace=0.3)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(path, dpi=300)
    plt.close(fig)
    return tests


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--all", action="store_true", help="draw every subcluster for the three variants")
    args = ap.parse_args()

    t0 = time.time()
    outdir = config.out_dir("supp", "sfig04")
    sc.settings.set_figure_params(dpi=100, facecolor="white")

    # cell 243: the annotated object
    src = config.path("xenium_annotated_h5ad")
    obs = C.read_obs(src, ["Cell_type_integrate", "Sample", "subcluster"])
    relapse_of = S.relapse_by_patient(src)

    # cell 335
    df_cellarea = pd.read_table(config.path("cell_area_txt"), index_col="Sample")
    df_cellcount = pd.read_table(config.path("cell_count_txt"), index_col="Sample")

    per_sample, tests = [], []
    for cell_type in ["T cell", "Myeloid", "CAF"]:          # cells 331, 334, 339
        obs_ct = obs[obs["Cell_type_integrate"] == cell_type].copy()
        obs_ct["subcluster"] = obs_ct["subcluster"].cat.remove_unused_categories()
        tabs = tables(obs_ct, df_cellarea, df_cellcount)
        for variant, (letter, shown) in VARIANTS.items():
            for gene in obs_ct["subcluster"].unique():
                draw = args.all or gene in shown
                path = os.path.join(outdir, f"sfig04{letter}_{variant}_{gene}.png") if draw else None
                for t in plot_one(tabs[variant], gene, relapse_of, path):
                    tests.append({"panel": letter, "variant": variant,
                                  "cell_type": "Stromal" if cell_type == "CAF" else cell_type, **t})
            long = tabs[variant].drop(columns=["Timepoint", "Response", "Patient"]).stack().rename("value").reset_index()
            long.columns = ["Sample", "subcluster", "value"]
            long["variant"] = variant
            per_sample.append(long)

    per_sample = pd.concat(per_sample, ignore_index=True).pivot(index=["Sample", "subcluster"], columns="variant", values="value")
    per_sample = per_sample[["count", "proportion", "density"]]
    per_sample.to_csv(os.path.join(outdir, "sfig04_per_sample.tsv"), sep="\t")
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(outdir, "sfig04_tests.tsv"), sep="\t", index=False)

    def shown_p(variant, shown):
        t = tests[(tests["variant"] == variant) & tests["subcluster"].isin(shown)]
        return {s: {r.comparison: round(float(r.P), 6) for r in t[t["subcluster"] == s].itertuples()} for s in shown}

    S.write_summary("sfig04", {
        "n_samples": int(per_sample.index.get_level_values("Sample").nunique()),
        "n_subclusters": int(per_sample.index.get_level_values("subcluster").nunique()),
        "a_proportion_P": shown_p("proportion", PANEL_A),
        "b_count_P": shown_p("count", PANEL_B),
        "c_density_P": shown_p("density", PANEL_C),
    }, t0)


if __name__ == "__main__":
    main()
