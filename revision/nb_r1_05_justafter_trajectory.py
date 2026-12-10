# %% [markdown]
# # R1-5 / R3-5 — Projection of the JustAfter biopsies onto the CAF trajectory of Fig. 6
#
# Inputs: `trajectory_justafter_cells.csv`, `trajectory_justafter_summary.csv`
# (`r1_05_compute_justafter_trajectory.py`, GPU) and `trajectory_axis_residual.csv`
# (`r1_05b_axis_residual.py`).
#
# ### Design
# The trajectory model is fitted as for Fig. 6 on the reference patients, none of
# which has a JustAfter biopsy. The patients with a JustAfter biopsy are projected
# onto it as held-out data. The projection uses the integrated PCA embedding that is
# the input of STORIES, so held-out cells do not influence the trajectory. Because
# the held-out patients also contribute Pre and Resection samples, the ordering can
# be examined within patient.
#
# Two read-outs:
#
# * `potential` — the STORIES potential, i.e. the inferred trajectory coordinate;
# * `axis_position` — projection onto the straight line joining the Pre and Resection
#   centroids in PCA space, scaled so that Pre = 0 and Resection = 1; `axis_residual`
#   is the component that line does not explain.
#
# Two cell definitions are reported: the one used for the published trajectory (CAFs
# within 10 um of tumour, or in the annotated tumour bed) and a relaxed one (all
# CAFs).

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

TP_ORDER = ["Pre", "JustAfter", "Resection"]
TP_COLOR = {"Pre": "#4C72B0", "JustAfter": "#DD8452", "Resection": "#C44E52"}

cells = pd.read_csv(os.path.join(RESULTS_DIR, "trajectory_justafter_cells.csv"),
                    index_col=0)
cells["Timepoint"] = pd.Categorical(cells["Timepoint"], TP_ORDER, ordered=True)
ref = cells[cells["set"] == "reference"]
print(f"reference {len(ref):,} cells from {ref['Patient'].nunique()} patients")
print(f"held out  {len(cells) - len(ref):,} cells from "
      f"{cells[cells['set'] == 'held_out']['Patient'].nunique()} patients")
print("\nreference means (the trajectory endpoints):")
print(ref.groupby("Timepoint", observed=True)[
    ["potential", "axis_position"]].mean().round(4).to_string())

# %% [markdown]
# ### Reference timepoints
#
# Potential and axis position of the Pre and Resection CAFs of the reference
# patients.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, col, label in zip(axes, ["potential", "axis_position"],
                          ["STORIES potential", "Pre→Resection axis position"]):
    w = ref.pivot_table(index="Patient", columns="Timepoint", values=col,
                        observed=True)[["Pre", "Resection"]]
    for p, row in w.iterrows():
        ax.plot([0, 1], row.to_numpy(), color="0.6", marker="o", ms=7, lw=1.5)
        ax.annotate(p, (1, row["Resection"]), fontsize=9,
                    xytext=(6, -3), textcoords="offset points")
    ax.plot([0, 1], w.mean().to_numpy(), color="k", marker="o", ms=11, lw=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Pre", "Resection"])
    ax.set_xlim(-0.3, 1.5)
    ax.set_ylabel(label, fontsize=12)
    ax.set_title(f"reference patients (n = {len(w)})", fontsize=12)
sns.despine(fig)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## Position of the JustAfter CAFs
#
# Potential and axis position of the held-out patients at the three timepoints.
# Writes `R1-5_justafter_projection`.

# %%
def per_sample(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.pivot_table(index="Patient", columns="Timepoint", values=col,
                          observed=True).reindex(columns=TP_ORDER)


strict = cells[cells["CAF_adjacent_to_tumor"] | cells["Tumor_bed"]]
held = {"all CAFs": cells[cells["set"] == "held_out"],
        "tumour-adjacent CAFs only": strict[strict["set"] == "held_out"]}

rows = []
for defn, h in held.items():
    for col in ["potential", "axis_position"]:
        w = per_sample(h, col)
        n = h.pivot_table(index="Patient", columns="Timepoint",
                          values=col, aggfunc="size",
                          observed=True).reindex(columns=TP_ORDER)
        ok = w.dropna()
        between = ((ok["JustAfter"] - ok["Pre"]) *
                   (ok["JustAfter"] - ok["Resection"]) < 0)
        for p in w.index:
            rows.append(dict(definition=defn, read_out=col, Patient=p,
                             Pre=w.loc[p, "Pre"], JustAfter=w.loc[p, "JustAfter"],
                             Resection=w.loc[p, "Resection"],
                             n_Pre=n.loc[p, "Pre"], n_JustAfter=n.loc[p, "JustAfter"],
                             n_Resection=n.loc[p, "Resection"],
                             intermediate=bool(between.get(p, False))))
pos = pd.DataFrame(rows)
pos.round(4).to_string(index=False)

# %%
for defn in held:
    for col in ["potential", "axis_position"]:
        d = pos[(pos["definition"] == defn) & (pos["read_out"] == col)].dropna(
            subset=["Pre", "JustAfter", "Resection"])
        print(f"{defn:28s} {col:15s} JustAfter strictly between Pre and "
              f"Resection in {int(d['intermediate'].sum())}/{len(d)} patients "
              f"({', '.join(d.loc[d['intermediate'], 'Patient'])})")

# %%
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for i, (defn, h) in enumerate(held.items()):
    for j, (col, label) in enumerate([("potential", "STORIES potential"),
                                      ("axis_position",
                                       "Pre→Resection axis position")]):
        ax = axes[i, j]
        w = per_sample(h, col)
        for p, row in w.iterrows():
            v = row.reindex(TP_ORDER)
            m = v.notna()
            ax.plot(np.arange(3)[m], v[m].to_numpy(), marker="o", ms=8, lw=2,
                    label=p)
        rm = per_sample(ref, col).mean()
        ax.axhline(rm["Pre"], color=TP_COLOR["Pre"], ls="--", lw=1.5,
                   label="reference Pre" if (i, j) == (0, 0) else None)
        ax.axhline(rm["Resection"], color=TP_COLOR["Resection"], ls="--", lw=1.5,
                   label="reference Resection" if (i, j) == (0, 0) else None)
        ax.set_xticks(range(3))
        ax.set_xticklabels(TP_ORDER)
        ax.set_ylabel(label, fontsize=11)
        ax.set_title(f"{defn}", fontsize=12)
        if (i, j) == (0, 0):
            ax.legend(fontsize=9, ncol=2, loc="best")
fig.suptitle("Held-out patients projected onto the published trajectory\n"
             "dashed lines: reference Pre and Resection means", y=1.03,
             fontsize=15)
sns.despine(fig)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "R1-5_justafter_projection.pdf"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R1-5_justafter_projection.png"),
            bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Distance from the Pre-Resection line
#
# `centroid_residual` is the distance of each sample centroid from the line joining
# the two end points, in the units of the axis (1 = the Pre-to-Resection distance).
# Writes `R1-5_axis_residual`.

# %%
resid = pd.read_csv(os.path.join(RESULTS_DIR, "trajectory_axis_residual.csv"))
resid["Timepoint"] = pd.Categorical(resid["Timepoint"], TP_ORDER, ordered=True)
resid.round(4).to_string(index=False)

# %%
fig, ax = plt.subplots(figsize=(9, 5.5))
for tp in TP_ORDER:
    for st, marker, alpha in (("reference", "o", 1.0), ("held_out", "^", 0.9)):
        d = resid[(resid["Timepoint"] == tp) & (resid["set"] == st)]
        if not len(d):
            continue
        ax.scatter(d["centroid_position"], d["centroid_residual"],
                   color=TP_COLOR[tp], marker=marker, s=160, alpha=alpha,
                   edgecolor="k", linewidth=0.6,
                   label=f"{tp} ({'fitted' if st == 'reference' else 'held out'})")
        for _, r in d.iterrows():
            ax.annotate(r["Patient"], (r["centroid_position"],
                                       r["centroid_residual"]),
                        fontsize=8, xytext=(5, 4), textcoords="offset points")
ax.axvline(0, color="0.7", ls=":", lw=1)
ax.axvline(1, color="0.7", ls=":", lw=1)
ax.set_xlabel("position along the Pre→Resection axis\n(0 = Pre, 1 = Resection)",
              fontsize=12)
ax.set_ylabel("distance off the axis", fontsize=12)
ax.set_title("Sample centroids relative to the Pre→Resection axis", fontsize=13)
ax.legend(fontsize=9, bbox_to_anchor=(1.01, 1), loc="upper left")
sns.despine(fig)
fig.savefig(os.path.join(FIGURES_DIR, "R1-5_axis_residual.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R1-5_axis_residual.png"), bbox_inches="tight")
plt.show()

r_ref = resid[resid["set"] == "reference"]
r_ja = resid[resid["Timepoint"] == "JustAfter"]
print(f"centroid residual — reference Pre {r_ref.loc[r_ref['Timepoint'] == 'Pre', 'centroid_residual'].mean():.2f}, "
      f"reference Resection {r_ref.loc[r_ref['Timepoint'] == 'Resection', 'centroid_residual'].mean():.2f}, "
      f"held-out JustAfter {r_ja['centroid_residual'].mean():.2f}")

# %% [markdown]
# ### CAF-state composition over the three timepoints
#
# The last cell writes `R1-5_justafter_positions.csv` and `R1-5_caf_composition.csv`.

# %%
comp = cells[cells["set"] == "held_out"].groupby(
    ["Patient", "Timepoint"], observed=True)["CAF_anno"].value_counts(
        normalize=True).unstack(fill_value=0).reset_index()
comp.round(4).to_string(index=False)

# %%
pos.to_csv(os.path.join(RESULTS_DIR, "R1-5_justafter_positions.csv"), index=False)
comp.to_csv(os.path.join(RESULTS_DIR, "R1-5_caf_composition.csv"), index=False)
print("saved")
