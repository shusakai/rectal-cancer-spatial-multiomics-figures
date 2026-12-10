#!/usr/bin/env python3
"""Fig. 6c (maps of the fate probabilities in the pre-treatment samples) and Fig. 6d (fate
probabilities of pre-treatment "Other CAF" cells, NR vs pCR patients).

Source notebook : 20251112_BICRC_trajectory.ipynb, cells 48 (Fig. 6d) and 53-60, 65-66 (Fig. 6c)
                  (0-based cell index)
Environment     : envs/deep  (or envs/stories-rsc-cuda126)
Inputs (config) : fate_probability_tsv   table of the published STORIES / CellRank session
                                         (fate_prob.tsv, written by notebook cell 51); with
                                         `--table FILE` any table written by
                                         fig6_stories_trajectory.py can be given instead
                  xenium_caf_h5ad, xenium_tumor_h5ad   (obs only; Fig. 6c)
Outputs         : <out_dir>/fig6/fig6d_fate_probability.(png|pdf)
                  <out_dir>/fig6/fig6c_fate_map_{NR,CR}_CAF.png
                  <out_dir>/summary/fig6d.json

Fig. 6d (cell 48): cells with Timepoint "Pre", annotation "Other CAF" (neither NR CAF clusters
c3/c4 nor pCR CAF cluster c1) and response SD (NR; Pt-4, Pt-6, Pt-7) or CR (pCR; Pt-22, Pt-24);
one dot per cell; two-sided Mann-Whitney U test (scipy.stats.mannwhitneyu) for each of the two
fate probabilities.

Fig. 6c (cells 53-60, 65-66): all stromal and tumor cells of the five pre-treatment samples
(clusters c0, c10-c13, c15, c16 removed); cells with a fate probability are coloured, the other
cells are light grey.

Differences from the notebook cells: obs columns are read without the expression matrices;
the two panels of each figure, written out twice in the cells, are drawn in a loop with the
same calls; with `--table` the script labels its outputs as a re-run.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402
import config  # noqa: E402

C.use_agg()
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402


def p_to_stars(p):
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    else:
        return "ns"


def add_sig_annotation(ax, data, y, order=("SD", "CR"), pval=1.0, line_color="black"):
    y_max = data[y].max()
    y_min = data[y].min()
    yr = y_max - y_min
    if yr == 0:
        yr = 0.1

    bar_y = y_max + 0.08 * yr
    bar_h = 0.04 * yr
    text_y = bar_y + bar_h + 0.02 * yr

    x1, x2 = 0, 1
    ax.plot([x1, x1, x2, x2], [bar_y, bar_y + bar_h, bar_y + bar_h, bar_y],
            lw=1.3, c=line_color, clip_on=False)
    ax.text(
        (x1 + x2) / 2,
        text_y,
        f"{p_to_stars(pval)}\nP = {pval:.2e}",
        ha="center",
        va="bottom",
        fontsize=11
    )
    ax.set_ylim(y_min - 0.05 * yr, y_max + 0.28 * yr)


def fig6d(obs):
    """Cell 48."""
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42
    mpl.rcParams["font.size"] = 12
    mpl.rcParams["axes.linewidth"] = 1.2
    mpl.rcParams["xtick.major.width"] = 1.2
    mpl.rcParams["ytick.major.width"] = 1.2
    mpl.rcParams["xtick.major.size"] = 4
    mpl.rcParams["ytick.major.size"] = 4

    sns.set_style("white")

    obs = obs.copy()
    obs["Timepoint"] = obs["Timepoint"].astype(str).str.strip()
    obs["CAF_anno"] = obs["CAF_anno"].astype(str).str.strip()
    obs["Response"] = obs["Response"].astype(str).str.strip()

    plot_df = obs[
        (obs["Timepoint"] == "Pre") &
        (obs["CAF_anno"].isin(["Other CAF"])) &
        (obs["Response"].isin(["SD", "CR"]))
    ].copy()

    plot_df["fate_prob_NR_CAF"] = pd.to_numeric(plot_df["fate_prob_NR_CAF"], errors="coerce")
    plot_df["fate_prob_CR_CAF"] = pd.to_numeric(plot_df["fate_prob_CR_CAF"], errors="coerce")
    plot_df = plot_df.dropna(subset=["fate_prob_NR_CAF", "fate_prob_CR_CAF"])

    sd1 = plot_df.loc[plot_df["Response"] == "SD", "fate_prob_NR_CAF"]
    cr1 = plot_df.loc[plot_df["Response"] == "CR", "fate_prob_NR_CAF"]
    r1 = mannwhitneyu(sd1, cr1, alternative="two-sided")
    p1 = r1.pvalue

    sd2 = plot_df.loc[plot_df["Response"] == "SD", "fate_prob_CR_CAF"]
    cr2 = plot_df.loc[plot_df["Response"] == "CR", "fate_prob_CR_CAF"]
    r2 = mannwhitneyu(sd2, cr2, alternative="two-sided")
    p2 = r2.pvalue

    palette = {
        "SD": "#d95f5f",
        "CR": "#4c78a8",
    }

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.8), dpi=300)

    for ax, col, title, pval in [(axes[0], "fate_prob_NR_CAF", "Fate probability to NR CAF", p1),
                                 (axes[1], "fate_prob_CR_CAF", "Fate probability to CR CAF", p2)]:
        sns.violinplot(
            data=plot_df,
            x="Response",
            y=col,
            order=["SD", "CR"],
            palette=palette,
            inner=None,
            cut=0,
            linewidth=1.2,
            saturation=1,
            ax=ax
        )
        sns.boxplot(
            data=plot_df,
            x="Response",
            y=col,
            order=["SD", "CR"],
            width=0.22,
            showcaps=True,
            boxprops={"facecolor": "white", "edgecolor": "black", "linewidth": 1.1, "zorder": 3},
            whiskerprops={"color": "black", "linewidth": 1.1},
            capprops={"color": "black", "linewidth": 1.1},
            medianprops={"color": "black", "linewidth": 1.3},
            showfliers=False,
            ax=ax
        )
        sns.stripplot(
            data=plot_df,
            x="Response",
            y=col,
            order=["SD", "CR"],
            color="black",
            size=2.2,
            alpha=0.35,
            jitter=0.22,
            ax=ax
        )
        ax.set_title(title, fontsize=13, pad=10)
        ax.set_xlabel("")
        ax.set_ylabel("Fate probability", fontsize=12)
        add_sig_annotation(ax, plot_df, col, pval=pval)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", labelsize=11)
        ax.grid(False)

    fig.suptitle("Pre-treatment Other CAF", fontsize=14, y=1.02)
    plt.tight_layout()

    stats = {
        "test": "Mann-Whitney U test, two-sided (scipy.stats.mannwhitneyu), NR (SD) vs pCR (CR), one value per cell",
        "n_cells_NR": int(len(sd1)), "n_cells_pCR": int(len(cr1)),
        "n_patients_NR": int(plot_df.loc[plot_df["Response"] == "SD", "Patient"].nunique()),
        "n_patients_pCR": int(plot_df.loc[plot_df["Response"] == "CR", "Patient"].nunique()),
        "fate_prob_NR_CAF": {"U": float(r1.statistic), "P": float(p1)},
        "fate_prob_CR_CAF": {"U": float(r2.statistic), "P": float(p2)},
        "range_of_plotted_values": [float(plot_df[["fate_prob_NR_CAF", "fate_prob_CR_CAF"]].min().min()),
                                    float(plot_df[["fate_prob_NR_CAF", "fate_prob_CR_CAF"]].max().max())],
    }
    return fig, stats


def add_scalebar(ax, length_um=200, pixel_size=0.2125):
    length_px = length_um / pixel_size

    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()

    x = x1 - (x1 - x0) * 0.05 - length_px
    y = y0 + (y1 - y0) * 0.05

    ax.plot(
        [x, x + length_px],
        [y, y],
        color="black",
        linewidth=3
    )

    ax.text(
        x + length_px / 2,
        y + (y1 - y0) * 0.03,
        f"{length_um} µm",
        ha="center",
        va="bottom",
        fontsize=9
    )


def fig6c(obs_fate, outdir, tag):
    """Cells 53-60 (table) and 65-66 (maps)."""
    cols = ["Sample", "Patient", "Timepoint", "leiden", "imagecol", "imagerow"]
    obs = pd.concat([C.read_obs(config.path("xenium_caf_h5ad"), cols), C.read_obs(config.path("xenium_tumor_h5ad"), cols)])
    obs.index = obs.index + "_" + obs["Sample"].astype(str)                        # cell 56
    obs.index = obs.index.str.lower()                                               # cell 57
    obs_fate = obs_fate.copy()
    obs_fate.index = obs_fate.index.str.lower()                                     # cell 58
    obs = pd.merge(                                                                 # cell 59
        obs, obs_fate[["fate_prob_CR_CAF", "fate_prob_NR_CAF"]],
        right_index=True, left_index=True, how="left"
    )
    patients = ["Pt-7", "Pt-6", "Pt-4", "Pt-22", "Pt-24"]
    obs = obs[obs["Patient"].isin(patients)].copy()                                 # cell 60
    obs = obs[~obs["leiden"].astype(str).isin([
        "CAF c10", "CAF c0",
        "CAF c11",
        "CAF c12", "CAF c13", "CAF c15", "CAF c16",
    ])]

    plot_df = obs[
        (obs["Patient"].isin(patients)) &
        (obs["Timepoint"] == "Pre")
    ].copy()

    for col, cmap, alpha, scalebar in [("fate_prob_NR_CAF", "Reds", None, True), ("fate_prob_CR_CAF", "Blues", 0.1, False)]:
        vmin = plot_df[col].min()
        vmax = plot_df[col].max()

        centers = {}
        widths = []
        heights = []

        for pt in patients:
            df_pt = plot_df[plot_df["Patient"] == pt]

            xmin_pt = df_pt["imagecol"].min()
            xmax_pt = df_pt["imagecol"].max()
            ymin_pt = df_pt["imagerow"].min()
            ymax_pt = df_pt["imagerow"].max()

            xcenter = (xmin_pt + xmax_pt) / 2
            ycenter = (ymin_pt + ymax_pt) / 2

            centers[pt] = (xcenter, ycenter)
            widths.append(xmax_pt - xmin_pt)
            heights.append(ymax_pt - ymin_pt)

        global_width = max(widths)
        global_height = max(heights)
        global_range = max(global_width, global_height)

        half_x = global_range / 2
        half_y = global_range / 2

        fig, axes = plt.subplots(1, len(patients), figsize=(14, 3.2))

        scat = None

        for ax, pt in zip(axes, patients):
            df = plot_df[plot_df["Patient"] == pt].copy()

            nan_df = df[df[col].isna()]
            ax.scatter(
                nan_df["imagecol"],
                nan_df["imagerow"],
                s=5,
                alpha=alpha,
                c="lightgray",
                linewidths=0
            )

            val_df = df[df[col].notna()]
            scat = ax.scatter(
                val_df["imagecol"],
                val_df["imagerow"],
                c=val_df[col],
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                s=5, linewidths=0
            )

            xcenter, ycenter = centers[pt]
            ax.set_xlim(xcenter - half_x, xcenter + half_x)
            ax.set_ylim(ycenter - half_y, ycenter + half_y)

            ax.set_aspect("equal")
            ax.invert_yaxis()
            ax.axis("off")
            ax.set_title(pt)
            if scalebar:
                add_scalebar(ax, length_um=200)

        cbar = fig.colorbar(scat, ax=axes, fraction=0.015, pad=0.005)
        cbar.set_label(col)

        formatter = ScalarFormatter(useMathText=False)
        formatter.set_scientific(False)
        cbar.ax.yaxis.set_major_formatter(formatter)
        cbar.update_ticks()

        fig.subplots_adjust(
            left=0.01,
            right=0.92,
            bottom=0.02,
            top=0.90,
            wspace=-0.5
        )
        C.savefig(outdir, f"fig6c_fate_map_{col.replace('fate_prob_', '')}{tag}", fig, formats=("png",))
    return {"n_cells_drawn": int(len(plot_df)), "n_cells_with_fate_probability": int(plot_df["fate_prob_NR_CAF"].notna().sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", help="fate-probability table of a re-run (default: the table of the published session)")
    ap.add_argument("--no-maps", action="store_true", help="skip Fig. 6c")
    args = ap.parse_args()
    t0 = time.time()
    out = config.out_dir("fig6")
    tag = "_rerun" if args.table else ""

    obs = pd.read_table(args.table or config.path("fate_probability_tsv"), index_col=0)   # cell 54
    fig, stats = fig6d(obs)
    C.savefig(out, f"fig6d_fate_probability{tag}", fig)
    stats["table"] = "re-run of the model" if args.table else "published session (fate_prob.tsv)"
    stats["n_cells_in_table"] = int(len(obs))
    if not args.no_maps:
        stats["fig6c"] = fig6c(obs, out, tag)
    C.write_summary(f"fig6d{tag}", stats, t0)


if __name__ == "__main__":
    main()
