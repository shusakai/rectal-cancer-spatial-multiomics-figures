# %% [markdown]
# # R1-combined — EMT versus distance from POSTN+ stroma: Xenium and Visium HD in one figure
#
# Places the distance gradient (R1-6 section 1; R1-1 section C) and the
# distance-matched contrast (R3-8; R1-1 section D) of the two platforms in one
# 2 x 2 figure, so that the axes of a row have the same height.
#
# | | distance gradient (left) | distance-matched contrast (right) |
# |---|---|---|
# | **Xenium** (top; 5,001-gene panel, cells) | EMT of tumour cells against distance to the nearest POSTN+ CAF | tumour cells within 10 um of some CAF, split by whether the nearest CAF is a POSTN+ CAF or another CAF |
# | **Visium HD** (bottom; whole transcriptome, 16 um bins) | EMT of tumour bins against distance to the nearest POSTN+ stromal bin | tumour bins at the tumour-stroma interface, split by whether the nearest stromal bin is POSTN+ or POSTN- |
#
# POSTN+ is defined per platform: the cell annotation (`c3_POSTN+_CAF`) in Xenium, a
# raw POSTN count >= 2 UMI per bin in Visium HD. Visium HD has no 0-16 um stratum,
# because the centres of two different bins of a 16 um grid are at least 16 um
# apart. All eight NR resections are used, with no minimum number of bins per
# distance stratum; the number of bins per stratum is printed below.
#
# Inputs: `xenium_distance_strata.csv`, `xenium_nearest_caf.csv`
# (`r1_06_compute_xenium_distance.py`); `visiumhd_C_emt_gradient.csv`,
# `visiumhd_D_matched_boundary.csv` (`r1_01_compute_visiumhd.py`).

# %%
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

sys.path.insert(0, os.path.abspath("."))
from _xenium_common import FIGURES_DIR, RESULTS_DIR

sns.set_theme(style="ticks", context="talk")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["pdf.fonttype"] = 42

EMT_FULL = "Epithelial Mesenchymal Transition"
EMT_INTR = "EMT_tumor_intrinsic"
XEN_DIST = ["0-10", "10-20", "20-30", ">30"]

VIS_DIST = ["16-32", "32-64", "64-128", ">128"]   # 0-16 is empty by construction

# --- Xenium: tumour cells by distance to the nearest POSTN+ CAF cell
S = pd.read_csv(os.path.join(RESULTS_DIR, "xenium_distance_strata.csv"))
# --- Xenium: tumour cells within 10 um of some CAF, by the identity of that CAF
N = pd.read_csv(os.path.join(RESULTS_DIR, "xenium_nearest_caf.csv"))
# --- Visium HD: tumour bins by distance to the nearest POSTN+ stromal bin
C = pd.read_csv(os.path.join(RESULTS_DIR, "visiumhd_C_emt_gradient.csv"))
C_nr = C.query("reference == 'POSTNpos' and Response == 'NR' "
               "and Timepoint == 'Resection'")
# --- Visium HD: boundary tumour bins by the identity of the nearest stromal bin
D = pd.read_csv(os.path.join(RESULTS_DIR, "visiumhd_D_matched_boundary.csv"))
D_nr = D.query("Response == 'NR' and Timepoint == 'Resection'")
print(f"Xenium {S.Sample.nunique()} / {N.Sample.nunique()} samples   "
      f"Visium HD {C_nr.Sample.nunique()} / {D_nr.Sample.nunique()} "
      "NR resections")


def paired(w: pd.DataFrame, a: str, b: str, sd: float) -> dict:
    d = w[[a, b]].dropna()
    diff = d[a] - d[b]
    return dict(n=len(d), delta=diff.mean(), delta_SD=diff.mean() / sd,
                p=stats.ttest_rel(d[a], d[b]).pvalue,
                n_higher=int((diff > 0).sum()))


# %% [markdown]
# ## Figure
#
# The four axes are placed in one figure, so the axes of a row have the same height.
# The y axis is not shared between platforms (per cell in the top row, per bin in the
# bottom row). Writes `R1-combined_EMT_distance`.

# %%
RED = "#C4544F"


def gradient_panel(ax, w, order, xlabel, sd, title):
    """Per-sample lines across distance strata, with the cohort mean on top."""
    for _, row in w.iterrows():
        ax.plot(range(len(order)), row.to_numpy(), color="0.72", lw=1,
                marker="o", ms=4)
    ax.plot(range(len(order)), w.mean().to_numpy(), color=RED, lw=3,
            marker="o", ms=10)
    st = paired(w, order[0], order[-1], sd)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, fontsize=12)
    ax.set_xlabel(xlabel, fontsize=13)
    ax.set_title(f"{title}\nΔ = {st['delta_SD']:+.2f} SD, P = {st['p']:.1e}"
                 f"  ({st['n_higher']}/{st['n']})", fontsize=13, loc="left")


def paired_panel(ax, w, a, b, labels, title):
    """Two matched groups, one line per sample."""
    for _, row in w.iterrows():
        ax.plot([0, 1], [row[b], row[a]], color="0.72", marker="o", ms=6,
                lw=1.3)
    ax.plot([0, 1], [w[b].mean(), w[a].mean()], color=RED, marker="o", ms=12,
            lw=3)
    p = stats.ttest_rel(w[a], w[b]).pvalue
    n_hi = int((w[a] > w[b]).sum())
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_xlim(-0.35, 1.35)
    ax.set_title(f"{title}\nP = {p:.3f}  ({n_hi}/{len(w)})", fontsize=13,
                 loc="left")


fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.5),
                         gridspec_kw={"width_ratios": [1, 0.78],
                                      "wspace": 0.30, "hspace": 0.45})

# ---- row 1: Xenium
sub = S[S["reference"] == "POSTN_CAF"]
gradient_panel(axes[0, 0],
               sub.pivot(index="Sample", columns="dist_um",
                         values=EMT_FULL)[XEN_DIST],
               XEN_DIST, "distance to nearest POSTN⁺ CAF (µm)",
               sub[EMT_FULL + "__sd"].mean(),
               "Xenium — distance gradient")
axes[0, 0].set_ylabel("mean Hallmark EMT\nin tumour cells", fontsize=13)

wN = N.pivot(index="Sample", columns="group", values=EMT_FULL)
paired_panel(axes[0, 1], wN, "nearest_POSTN_CAF", "nearest_other_CAF",
             ["nearest CAF\nis other CAF", "nearest CAF\nis POSTN⁺"],
             "Xenium — distance-matched")

# ---- row 2: Visium HD
wC = C_nr.pivot(index="Sample", columns="dist_um", values=EMT_FULL)[VIS_DIST]
print("bins per stratum (Visium HD, POSTN⁺ reference):")
print(C_nr.pivot(index="Sample", columns="dist_um",
                 values="n_bins")[VIS_DIST].to_string())
gradient_panel(axes[1, 0], wC.dropna(), VIS_DIST,
               "distance to nearest POSTN⁺ stromal bin (µm)",
               C_nr[EMT_FULL].std(), "Visium HD — distance gradient")
axes[1, 0].set_ylabel("mean Hallmark EMT\nin tumour bins", fontsize=13)

wD = D_nr.pivot_table(index="Sample", columns="group",
                      values=EMT_FULL).dropna()
paired_panel(axes[1, 1], wD, "nearest_POSTNpos", "nearest_POSTNneg",
             ["nearest stroma\nPOSTN⁻", "nearest stroma\nPOSTN⁺"],
             "Visium HD — distance-matched")

axes = axes.ravel()
for a_ in axes:
    a_.tick_params(labelsize=13)
sns.despine(fig)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIGURES_DIR, f"R1-combined_EMT_distance.{ext}"),
                bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Check of the axis heights
#
# Prints the heights of the drawn axes.

# %%
fig.canvas.draw()
for i, a_ in enumerate(axes):
    bb = a_.get_window_extent()
    print(f"panel {'abcd'[i]}: axes height = {bb.height:.1f} px, "
          f"y0 = {bb.y0:.1f}, y1 = {bb.y1:.1f}")
heights = {round(a_.get_window_extent().height, 3) for a_ in axes}
print("\nall the same height" if len(heights) == 1 else f"heights do not match: {heights}")
