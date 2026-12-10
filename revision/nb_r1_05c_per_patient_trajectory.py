# %% [markdown]
# # R1-5c — Per-patient CAF trajectory with Pre → JustAfter → Resection
#
# Inputs: `perpatient_trajectory_cells.csv`, `perpatient_trajectory_summary.csv`
# (`r1_05c_per_patient_trajectory.py`, GPU) and, for the last section, the renders
# written by `r1_05d_blender_render.py`.
#
# ### Design
# For each patient with a JustAfter biopsy, a STORIES SpaceTime model is fitted on
# that patient alone, with the three timepoints as the temporal ordering
# (`time` = 0, 1, 2). Everything else follows the published trajectory analysis
# (Fig. 6):
#
# * cells: CAFs adjacent to tumour cells (within 10 um), after removing leiden
#   clusters c0, c10, c11, c12, c13, c15, c16. Results using all CAFs of the section
#   are reported alongside as a sensitivity analysis;
# * `X_pca`: the stored integrated PCA, first 20 components, divided by its maximum;
# * `spatial`: per-sample offset, then centred and scaled within each timepoint;
# * `stories.SpaceTime(quadratic_weight=1e-3)` fitted with
#   `optax.adamw(optax.cosine_decay_schedule(1e-2, 10_000))`.
#
# ### Read-outs
# STORIES couples consecutive timepoints with optimal transport, so the fitted
# `potential` is reported together with two quantities that the model does not
# constrain:
#
# * `axis_position` — projection onto the line joining that patient's own Pre and
#   Resection centroids in PCA space (0 = Pre, 1 = Resection);
# * W2 distances — 2-Wasserstein distances between the three timepoint
#   distributions. If JustAfter lies on the path from Pre to Resection,
#   W2(Pre,JA) + W2(JA,Res) is close to W2(Pre,Res).

# %%
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, os.path.abspath("."))
from _xenium_common import FIGURES_DIR, RESULTS_DIR

sns.set_theme(style="ticks", context="talk")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["pdf.fonttype"] = 42

TP = ["Pre", "JustAfter", "Resection"]
TP_COLOR = {"Pre": "#4C72B0", "JustAfter": "#DD8452", "Resection": "#C44E52"}
RESPONSE = {"Pt-3": "NR", "Pt-5": "NR", "Pt-11": "MPR", "Pt-13": "MPR"}

S = pd.read_csv(os.path.join(RESULTS_DIR, "perpatient_trajectory_summary.csv"))
cells = pd.read_csv(os.path.join(RESULTS_DIR, "perpatient_trajectory_cells.csv"),
                    index_col=0)
S["Timepoint"] = pd.Categorical(S["Timepoint"], TP, ordered=True)
cells["Timepoint"] = pd.Categorical(cells["Timepoint"], TP, ordered=True)
S["Response"] = S["Patient"].map(RESPONSE)
S = S.sort_values(["definition", "Patient", "Timepoint"])
print("fitted configurations:")
print(S.groupby(["definition", "Patient"], observed=True)["n"].sum().to_string())
print("\nPt-13 cannot be fitted on tumour-adjacent CAFs: its JustAfter biopsy "
      "contains no CAF within 10 um of a tumour cell.")

# %% [markdown]
# ### Cluster selection
#
# Mapping of the `leiden` labels of the CAF object onto the manuscript subclusters,
# with the clusters that are removed before fitting. `CAF c0` (`c0_Epi_CAF_boundary`)
# is in the drop list, so the NR CAF state of the trajectory analysis is POSTN+ CAF
# plus MMP11+ CAF.

# %%
mapping = pd.DataFrame([
    ("CAF c0", "c0_Epi_CAF_boundary", "dropped", "—"),
    ("CAF c1", "c1_PI16+_CAF", "kept", "pCR CAF"),
    ("CAF c2", "c2_SFRP4+_CAF", "kept", "Other CAF"),
    ("CAF c3", "c3_POSTN+_CAF", "kept", "NR CAF"),
    ("CAF c4", "c4_MMP11+_CAF", "kept", "NR CAF"),
    ("CAF c5", "c5_GREM1+_CAF", "kept", "Other CAF"),
    ("CAF c6", "c6_CCN1+_CAF", "kept", "Other CAF"),
    ("CAF c7", "c7_PTX3+_Str", "kept", "Other CAF"),
    ("CAF c8", "c8_ADAMDEC1+_Str", "kept", "Other CAF"),
    ("CAF c9", "c9_CXCL5+_Str", "kept", "Other CAF"),
    ("CAF c10", "c10_Epi_Str_boundary", "dropped", "—"),
    ("CAF c11", "c11_L1CAM+_Str", "dropped", "—"),
    ("CAF c12", "c12_boundary", "dropped", "—"),
    ("CAF c13", "c13_LDB3+_SM", "dropped", "—"),
    ("CAF c14", "c14_LIF+_CAF", "kept", "Other CAF"),
    ("CAF c15", "c15_PLN+_SM", "dropped", "—"),
    ("CAF c16", "c16_DC_Str_boundary", "dropped", "—"),
], columns=["leiden", "manuscript subcluster", "trajectory", "CAF_anno"])
mapping

# %% [markdown]
# ## 1. Position of JustAfter on each patient's own Pre-Resection axis
#
# Mean position, standardised separation and distribution overlap for each fitted
# configuration. Writes `R1-5c_effect_sizes.csv` and `R1-5c_axis_position`.

# %%
piv = S.pivot_table(index=["definition", "Patient"], columns="Timepoint",
                    values="axis_position", observed=True)[TP]
piv["intermediate"] = ((piv["JustAfter"] > piv["Pre"]) &
                       (piv["JustAfter"] < piv["Resection"]))
piv.round(3)

# %%
rows = []
for (defn, pt), g in cells.groupby(["definition", "Patient"], observed=True):
    v = {t: g.loc[g["Timepoint"] == t, "axis_position"] for t in TP}
    if any(len(v[t]) == 0 for t in TP):
        continue
    bins = np.linspace(min(x.min() for x in v.values()),
                       max(x.max() for x in v.values()), 60)
    w = np.diff(bins)
    h = {t: np.histogram(v[t], bins, density=True)[0] for t in TP}
    pooled = lambda a, b: np.sqrt((a.var() + b.var()) / 2)  # noqa: E731
    rows.append(dict(
        definition=defn, Patient=pt, Response=RESPONSE[pt],
        JA_position=v["JustAfter"].mean(),
        d_JA_vs_Pre=(v["JustAfter"].mean() - v["Pre"].mean()) /
        pooled(v["JustAfter"], v["Pre"]),
        d_JA_vs_Res=(v["JustAfter"].mean() - v["Resection"].mean()) /
        pooled(v["JustAfter"], v["Resection"]),
        overlap_JA_Pre=np.minimum(h["JustAfter"], h["Pre"]).dot(w),
        overlap_JA_Res=np.minimum(h["JustAfter"], h["Resection"]).dot(w),
        overlap_Pre_Res=np.minimum(h["Pre"], h["Resection"]).dot(w)))
effect = pd.DataFrame(rows).sort_values(["definition", "Patient"])
effect.to_csv(os.path.join(RESULTS_DIR, "R1-5c_effect_sizes.csv"), index=False)
effect.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, defn in zip(axes, ["tumour_adjacent", "all_CAF"]):
    d = S[S["definition"] == defn]
    for pt, g in d.groupby("Patient", observed=True):
        g = g.set_index("Timepoint").reindex(TP)
        ax.plot(range(3), g["axis_position"], marker="o", ms=10, lw=2.5,
                label=f"{pt} ({RESPONSE[pt]})")
    ax.axhline(0, color=TP_COLOR["Pre"], ls="--", lw=1.2)
    ax.axhline(1, color=TP_COLOR["Resection"], ls="--", lw=1.2)
    ax.set_xticks(range(3))
    ax.set_xticklabels(TP)
    ax.set_title(("tumour-adjacent CAFs (as Fig. 6)" if defn == "tumour_adjacent"
                  else "all CAFs (sensitivity)"), fontsize=13)
    ax.legend(fontsize=10)
axes[0].set_ylabel("position on the patient's own\nPre→Resection axis", fontsize=12)
fig.suptitle("Per-patient trajectory: where do the JustAfter CAFs sit?", y=1.03,
             fontsize=15)
sns.despine(fig)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "R1-5c_axis_position.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R1-5c_axis_position.png"), bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 2. Fitted STORIES potential
#
# Writes `R1-5c_potential`.

# %%
S.pivot_table(index=["definition", "Patient"], columns="Timepoint",
              values="potential_mean", observed=True)[TP].round(4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, defn in zip(axes, ["tumour_adjacent", "all_CAF"]):
    d = cells[cells["definition"] == defn]
    if not len(d):
        continue
    sns.violinplot(data=d, x="Patient", y="potential", hue="Timepoint",
                   hue_order=TP, palette=TP_COLOR, cut=0, inner="quartile",
                   density_norm="width", ax=ax)
    ax.set_title(("tumour-adjacent CAFs (as Fig. 6)" if defn == "tumour_adjacent"
                  else "all CAFs (sensitivity)"), fontsize=13)
    ax.set_xlabel("")
    ax.set_ylabel("STORIES potential" if ax is axes[0] else "")
    ax.legend(fontsize=9, title="")
fig.suptitle("STORIES potential per timepoint, model fitted within patient "
             "on Pre → JustAfter → Resection", y=1.03, fontsize=14)
sns.despine(fig)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "R1-5c_potential.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R1-5c_potential.png"), bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3. Wasserstein distances between the timepoints
#
# `excess = [W2(Pre,JA) + W2(JA,Res)] / W2(Pre,Res)`; a value near 1 means that
# JustAfter lies close to the straight path.

# %%
rows = []
for (defn, pt), g in S.groupby(["definition", "Patient"], observed=True):
    g = g.set_index("Timepoint")
    w_pre_res = float(g.loc["Resection", "W2_to_Pre"])
    w_pre_ja = float(g.loc["JustAfter", "W2_to_Pre"])
    w_ja_res = float(g.loc["JustAfter", "W2_to_Resection"])
    rows.append(dict(definition=defn, Patient=pt, Response=RESPONSE[pt],
                     W2_Pre_JA=w_pre_ja, W2_JA_Res=w_ja_res,
                     W2_Pre_Res=w_pre_res,
                     detour_ratio=(w_pre_ja + w_ja_res) / w_pre_res))
w2 = pd.DataFrame(rows)
w2.round(3)

# %% [markdown]
# ## 4. NR CAF fraction over the three timepoints
#
# Writes `R1-5c_nrcaf_fraction`.

# %%
comp = S.pivot_table(index=["definition", "Patient"], columns="Timepoint",
                     values="frac_NR_CAF", observed=True)[TP]
comp.round(4)

# %%
fig, ax = plt.subplots(figsize=(8.5, 5))
d = S[S["definition"] == "tumour_adjacent"]
for pt, g in d.groupby("Patient", observed=True):
    g = g.set_index("Timepoint").reindex(TP)
    ax.plot(range(3), 100 * g["frac_NR_CAF"], marker="o", ms=11, lw=2.5,
            label=f"{pt} ({RESPONSE[pt]})")
ax.set_xticks(range(3))
ax.set_xticklabels(TP)
ax.set_ylabel("NR CAF (POSTN⁺ + MMP11⁺) \n% of retained CAFs", fontsize=12)
ax.set_title("NR CAF state across the three timepoints\n(tumour-adjacent CAFs, as Fig. 6)", fontsize=13)
ax.legend(fontsize=10)
sns.despine(fig)
fig.savefig(os.path.join(FIGURES_DIR, "R1-5c_nrcaf_fraction.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R1-5c_nrcaf_fraction.png"), bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Blender renders of the trajectory landscapes
#
# `r1_05d_blender_render.py` follows the rendering style of Fig. 6: the STORIES
# potential is turned into a 3D landscape by RBF interpolation over the Isomap
# embedding, cells are drawn as spheres coloured by timepoint, and the scene is
# rendered with Cycles on a transparent background. It needs the `bpy` environment:
#
# ```
# python r1_05d_blender_render.py
# ```
#
# Differences from the script of Fig. 6: three timepoints instead of two, spheres
# sized per timepoint, and lossless PNG output.
#
# Two bases are rendered. The Isomap layout is the one of Fig. 6. In the `axisbasis`
# renders the Pre-Resection axis is the horizontal axis and the vertical axis is the
# orthogonal Isomap coordinate, so the position of JustAfter along the axis can be
# read from the figure. The last cell writes the `R1-5c_*.csv` tables.

# %%
from IPython.display import Image, display  # noqa: E402

for pt in ["Pt-3", "Pt-5", "Pt-11"]:
    for tag, label in [("", "Isomap layout, as Fig. 6"),
                       ("_axisbasis", "Pre→Resection axis on the horizontal axis")]:
        angle = "235" if tag == "" else "270"
        f = os.path.join(
            FIGURES_DIR,
            f"R1-5d_trajectory_{pt}_tumour_adjacent{tag}_view{angle}.png")
        if os.path.exists(f):
            print(f"{pt} — tumour-adjacent CAFs — {label} "
                  f"(blue = Pre, orange = JustAfter, red = Resection)")
            display(Image(filename=f, width=520))

# %%
piv.to_csv(os.path.join(RESULTS_DIR, "R1-5c_axis_position.csv"))
w2.to_csv(os.path.join(RESULTS_DIR, "R1-5c_w2.csv"), index=False)
comp.to_csv(os.path.join(RESULTS_DIR, "R1-5c_nrcaf_fraction.csv"))
print("saved")
