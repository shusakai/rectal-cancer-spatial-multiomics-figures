#!/usr/bin/env python3
"""Fig. 3c (and the per-subcluster line plots behind Supplementary Fig. 4c) - cell density of
every T-cell, myeloid and stromal subcluster per sample across time points, by response group.

Source notebook : 20250214_BICRC_integrate.ipynb, cells 331-332 (T cell), 334-337 (myeloid),
                  339-340 (stromal) (0-based cell index; the three plotting cells are identical)
Environment     : envs/deep  (scipy 1.15.1, matplotlib 3.10.0, scanpy 1.10.4 for the figure style)
Inputs (config) : xenium_annotated_h5ad, cell_area_txt, cell_count_txt
Outputs         : <out_dir>/fig3/fig3c/<subcluster>_density.png      (one figure per subcluster)
                  <out_dir>/fig3/fig3c_density_per_sample.tsv
                  <out_dir>/fig3/fig3c_tests.tsv
                  <out_dir>/summary/fig3c.json

Density = number of cells of the subcluster in the sample / total segmented cell area of the
sample (cell_area.txt, um^2).  Tests as in the notebook: paired t test Pre vs Resection within
each response group (printed in each sub-panel) and Welch t tests between response groups at
Pre and at Resection (printed in the figure title).

Fig. 3c of the paper shows six of these subclusters: c1_Treg, c0_KLRG1+_CD8_T, c7_OLR1+_Mye,
c2_CD1C+_DC, c3_POSTN+_CAF and c1_PI16+_CAF.

Only obs is read from the input object.  The relapse status that sets the marker shape is
taken from obs['Relapse'] (the notebook cell typed it in as lists).  Figure style as in the
notebook session: sc.settings.set_figure_params(dpi=100, facecolor="white"), i.e. Arial if
installed, otherwise the next font of scanpy's list.  The cell wrote every figure as
"<subcluster>_myeloid_count.png"; the name used here is "<subcluster>_density.png".
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402
import config  # noqa: E402

C.use_agg()
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
from scipy.stats import ttest_ind, ttest_rel  # noqa: E402

SHOWN_IN_FIG3C = ["c1_Treg", "c0_KLRG1+_CD8_T", "c7_OLR1+_Mye", "c2_CD1C+_DC", "c3_POSTN+_CAF", "c1_PI16+_CAF"]


def timecourse(obs_ct, df_cellarea, df_cellcount, relapse_of, outdir):
    """Cells 332 / 337 / 340 for the cells of one major cell type."""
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
    # the positional assignment above relies on the sample order of the object (NR, MPR, pCR)
    assert df_cell_leiden["Response"].tolist() == [C.response_of(p) for p in df_cell_leiden["Patient"]]

    df_cell_density_leiden = (df_cell_density_leiden.T / df_cellarea["cell_area"]).T

    df_cell_density_leiden["Timepoint"] = [i.split("_")[-1] for i in df_cell_density_leiden.index]
    df_cell_density_leiden["Response"] = response_ls
    df_cell_density_leiden["Patient"] = [i.split("_")[0] for i in df_cell_density_leiden.index]

    df_cell_prop_leiden = (df_cell_prop_leiden.T / df_cellcount["cell_area"]).T

    df_cell_prop_leiden["Timepoint"] = [i.split("_")[-1] for i in df_cell_prop_leiden.index]
    df_cell_prop_leiden["Response"] = response_ls
    df_cell_prop_leiden["Patient"] = [i.split("_")[0] for i in df_cell_prop_leiden.index]

    tests = []
    for gene in obs_ct["subcluster"].unique():
        df = df_cell_density_leiden[["Patient", "Timepoint", "Response", gene]].copy()
        timepoint_order = ["Pre", "JustAfter", "Resection"]
        df["Timepoint"] = pd.Categorical(df["Timepoint"], categories=timepoint_order, ordered=True)

        df = df.sort_values(by=["Patient", "Timepoint"])

        responses = df["Response"].unique()

        stats_results = {}

        # paired test (Pre vs Resection within each response group)
        for response in ["NR", "MPR", "pCR"]:
            response_df = df[df["Response"] == response]
            pre_values = response_df[response_df["Timepoint"] == "Pre"][gene]
            resection_values = response_df[response_df["Timepoint"] == "Resection"][gene]
            if len(pre_values) == len(resection_values):
                t_stat, p_val = ttest_rel(pre_values, resection_values)
                stats_results[f"{response}_Pre_vs_Resection"] = p_val
                tests.append({"subcluster": gene, "comparison": f"{response}: Pre vs Resection",
                              "test": "paired t test, two-sided", "n": len(pre_values), "statistic": t_stat, "P": p_val})

        # tests between response groups (Pre with Pre, Resection with Resection)
        for timepoint in ["Pre", "Resection"]:
            group1 = df[(df["Timepoint"] == timepoint) & (df["Response"] == responses[0])][gene]
            group2 = df[(df["Timepoint"] == timepoint) & (df["Response"] == responses[1])][gene]
            t_stat, p_val = ttest_ind(group1, group2, equal_var=False)
            stats_results[f"{timepoint}_SD_vs_MPR"] = p_val
            tests.append({"subcluster": gene, "comparison": f"{timepoint}: {responses[0]} vs {responses[1]}",
                          "test": "Welch t test, two-sided", "n": len(group1), "statistic": t_stat, "P": p_val})
            group1 = df[(df["Timepoint"] == timepoint) & (df["Response"] == responses[0])][gene]
            group2 = df[(df["Timepoint"] == timepoint) & (df["Response"] == responses[2])][gene]
            t_stat, p_val = ttest_ind(group1, group2, equal_var=False)
            stats_results[f"{timepoint}_SD_vs_CR"] = p_val
            tests.append({"subcluster": gene, "comparison": f"{timepoint}: {responses[0]} vs {responses[2]}",
                          "test": "Welch t test, two-sided", "n": len(group1), "statistic": t_stat, "P": p_val})

        fig = plt.figure(figsize=(8, 5))
        spec = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 0.66])
        axes = [fig.add_subplot(spec[i]) for i in range(3)]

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
            relapses = [relapse_of[p] for p in patients]

            for patient, relapse in zip(patients, relapses):
                sub_df = response_df[response_df["Patient"] == patient]
                timepoints = sub_df["Timepoint"].tolist()
                tigit_values = sub_df[gene].tolist()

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

            if f"{response}_Pre_vs_Resection" in stats_results:
                p_val = stats_results[f"{response}_Pre_vs_Resection"]
                axes[i].text(0.5, 0.9, f"Pre vs Resection: P={p_val:.3f}", transform=axes[i].transAxes,
                             ha='center', fontsize=10, color="black")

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
        plt.savefig(os.path.join(outdir, f"{gene}_density.png"), dpi=300)
        plt.close(fig)

    return df_cell_density_leiden, pd.DataFrame(tests)


def main():
    t0 = time.time()
    out = config.out_dir("fig3")
    outdir = config.out_dir("fig3", "fig3c")
    sc.settings.set_figure_params(dpi=100, facecolor="white")      # figure style of the notebook session

    # cell 59 (integrate notebook): the annotated object
    obs = C.read_obs(config.path("xenium_annotated_h5ad"), ["Cell_type_integrate", "Sample", "Patient", "Relapse", "subcluster"])
    relapse_of = obs.groupby("Patient", observed=True)["Relapse"].first().astype(str).to_dict()   # 'PD' / 'DFS'

    # cell 335
    df_cellarea = pd.read_table(config.path("cell_area_txt"), index_col="Sample")
    df_cellcount = pd.read_table(config.path("cell_count_txt"), index_col="Sample")

    dens, tests = [], []
    for cell_type in ["T cell", "Myeloid", "CAF"]:          # cells 331, 334, 339
        obs_ct = obs[obs["Cell_type_integrate"] == cell_type].copy()
        obs_ct["subcluster"] = obs_ct["subcluster"].cat.remove_unused_categories()
        d, t = timecourse(obs_ct, df_cellarea, df_cellcount, relapse_of, outdir)
        t.insert(0, "cell_type", "Stromal" if cell_type == "CAF" else cell_type)
        dens.append(d.drop(columns=["Timepoint", "Response", "Patient"]))
        tests.append(t)

    dens = pd.concat(dens, axis=1)
    dens.to_csv(os.path.join(out, "fig3c_density_per_sample.tsv"), sep="\t", index_label="Sample")
    tests = pd.concat(tests, ignore_index=True)
    tests.to_csv(os.path.join(out, "fig3c_tests.tsv"), sep="\t", index=False)

    paired = tests[tests["test"].str.startswith("paired")]
    C.write_summary("fig3c", {
        "n_subclusters": int(dens.shape[1]),
        "n_samples": int(dens.shape[0]),
        "paired_t_test_Pre_vs_Resection_P": {
            s: {r.comparison.split(":")[0]: float(r.P) for r in paired[paired["subcluster"] == s].itertuples()}
            for s in SHOWN_IN_FIG3C},
        "n_patients_per_group": sorted(set(int(n) for n in paired["n"])),
    }, t0)


if __name__ == "__main__":
    main()
