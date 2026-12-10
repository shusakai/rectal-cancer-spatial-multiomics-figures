# %% [markdown]
# # R1-6 / R1-7 / R3-8 — Distance-resolved tumour-cell programmes around POSTN+ CAFs (Xenium)
#
# Inputs: `xenium_distance_strata.csv`, `xenium_nearest_caf.csv`,
# `xenium_postn_high_low.csv` (`r1_06_compute_xenium_distance.py`).
#
# ### Design
# All eight NR resection specimens; unit of analysis = patient; Hallmark scores from
# `scanpy.tl.score_genes` on the genes of each set present on the 5,001-gene panel.
# Tumour cells are stratified by distance to the nearest POSTN+ CAF (0-10, 10-20,
# 20-30 and >30 um).
#
# The Hallmark EMT set contains ECM genes that CAFs express strongly, and in
# imaging-based spatial transcriptomics transcripts can be assigned across a
# segmentation boundary. Two EMT scores are therefore reported throughout:
#
# * `Epithelial Mesenchymal Transition` — the full Hallmark set;
# * `EMT_tumor_intrinsic` — the same set after removing every gene that is enriched
#   in NR CAFs relative to all other cells (AUROC >= 0.6).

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

DIST_ORDER = ["0-10", "10-20", "20-30", ">30"]
EMT_FULL = "Epithelial Mesenchymal Transition"
EMT_INTR = "EMT_tumor_intrinsic"

S = pd.read_csv(os.path.join(RESULTS_DIR, "xenium_distance_strata.csv"))
N = pd.read_csv(os.path.join(RESULTS_DIR, "xenium_nearest_caf.csv"))
H = pd.read_csv(os.path.join(RESULTS_DIR, "xenium_postn_high_low.csv"))
PATHWAYS = [c for c in S.columns if not c.endswith("__sd") and c not in {
    "Sample", "reference", "dist_um", "n_tumor_cells", "n_reference_cells"}]
print(f"{S['Sample'].nunique()} NR resection specimens; "
      f"{len(PATHWAYS)} programmes")


def paired(w: pd.DataFrame, a: str, b: str, sd: float) -> dict:
    d = w[[a, b]].dropna()
    diff = d[a] - d[b]
    return dict(n=len(d), delta=diff.mean(), delta_SD=diff.mean() / sd,
                p=stats.ttest_rel(d[a], d[b]).pvalue,
                n_higher=int((diff > 0).sum()))


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(len(p))
    out[o] = np.clip(q, 0, 1)
    return out


# %% [markdown]
# ## 1. Distance-dependent gradient from POSTN+ CAFs (R1-6)
#
# Writes `R1-6_EMT_distance_POSTN_CAF`.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.77))
for ax, score in zip(axes, [EMT_FULL, EMT_INTR]):
    sub = S[S["reference"] == "POSTN_CAF"]
    w = sub.pivot(index="Sample", columns="dist_um", values=score)[DIST_ORDER]
    for s, row in w.iterrows():
        ax.plot(range(4), row.to_numpy(), color="0.72", lw=1, marker="o", ms=4)
    ax.plot(range(4), w.mean().to_numpy(), color="#d62728", lw=3, marker="o", ms=10)
    sd = sub[score + "__sd"].mean()
    st = paired(w, DIST_ORDER[0], DIST_ORDER[-1], sd)
    ax.set_xticks(range(4))
    ax.set_xticklabels(DIST_ORDER)
    ax.set_title(f"{score}\nΔ = {st['delta_SD']:+.2f} SD, P = {st['p']:.1e} "
                 f"({st['n_higher']}/{st['n']})", fontsize=12)
    ax.set_xlabel("distance to nearest POSTN⁺ CAF (µm)", fontsize=12)
axes[0].set_ylabel("mean score in tumour cells", fontsize=12)
fig.suptitle("Xenium: tumour-cell EMT vs distance to POSTN⁺ CAFs "
             "(NR resections, n = 8)", y=1.06, fontsize=14)
sns.despine(fig)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "R1-6_EMT_distance_POSTN_CAF.pdf"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R1-6_EMT_distance_POSTN_CAF.png"),
            bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Gradient by reference population
#
# The same gradient with distance measured to each of the other reference
# populations (including `any_CAF` and `other_CAF`). Writes
# `R1-6_gradient_by_reference`.

# %%
rows = []
for ref, sub in S.groupby("reference"):
    for score in PATHWAYS:
        w = sub.pivot(index="Sample", columns="dist_um", values=score)
        cols = [c for c in DIST_ORDER if c in w.columns]
        w = w[cols].dropna()
        if len(w) < 4:
            continue
        rows.append(dict(reference=ref, pathway=score,
                         **paired(w, cols[0], cols[-1], sub[score + "__sd"].mean())))
grad = pd.DataFrame(rows)
grad["q"] = bh(grad["p"].to_numpy())
gr = grad[grad["pathway"].isin([EMT_FULL, EMT_INTR])].pivot(
    index="reference", columns="pathway", values=["delta_SD", "p"])
gr.round(4)

# %%
order = ["POSTN_CAF", "MMP11_CAF", "EpiCAF_boundary", "NR_CAF",
         "NR_CAF_noBoundary", "other_CAF", "any_CAF"]
order = [o for o in order if o in grad["reference"].unique()]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
for ax, score in zip(axes, [EMT_FULL, EMT_INTR]):
    d = grad[(grad["pathway"] == score)].set_index("reference").loc[order]
    colors = ["#d62728" if i == "POSTN_CAF" else "0.65" for i in d.index]
    ax.bar(range(len(d)), d["delta_SD"], color=colors)
    for i, (_, r) in enumerate(d.iterrows()):
        ax.text(i, r["delta_SD"] + 0.03, f"P={r['p']:.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels(d.index, rotation=40, ha="right", fontsize=10)
    ax.set_title(score, fontsize=12)
axes[0].set_ylabel("EMT gradient\n(0–10 µm − >30 µm, SD units)", fontsize=12)
fig.suptitle("Steepness of the EMT gradient by reference population", y=1.04,
             fontsize=14)
sns.despine(fig)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "R1-6_gradient_by_reference.pdf"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R1-6_gradient_by_reference.png"),
            bbox_inches="tight")
plt.show()

# %% [markdown]
# ### All Hallmark programmes versus distance from POSTN+ CAFs
#
# Writes `R1-6_all_pathways`.

# %%
d = grad[grad["reference"] == "POSTN_CAF"].set_index("pathway").sort_values(
    "delta_SD", ascending=False)
fig, ax = plt.subplots(figsize=(7.5, 5.5))
colors = ["#d62728" if q < 0.05 else "0.7" for q in d["q"]]
ax.barh(d.index[::-1], d["delta_SD"][::-1], color=colors[::-1])
ax.axvline(0, color="k", lw=1)
ax.set_xlabel("gradient, 0–10 µm − >30 µm (SD units)")
ax.set_title("Tumour-cell programmes vs distance to POSTN⁺ CAFs\n"
             "(red: BH-FDR < 0.05, patient-level paired t-test, n = 8)", fontsize=12)
sns.despine(fig)
fig.savefig(os.path.join(FIGURES_DIR, "R1-6_all_pathways.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R1-6_all_pathways.png"), bbox_inches="tight")
plt.show()
d.round(4)

# %% [markdown]
# ## 2. Distance-matched specificity test (R3-8)
#
# Restricted to tumour cells within 10 um of *some* CAF and split by the identity of
# the nearest CAF, so that distance is matched by construction. Writes
# `R3-8_distance_matched`.

# %%
print(N.pivot(index="Sample", columns="group",
              values="mean_dist_um").round(2).to_string())

rows = []
for score in PATHWAYS:
    w = N.pivot(index="Sample", columns="group", values=score)
    sd = N[score + "__sd"].mean()
    for other in ["nearest_MMP11_CAF", "nearest_EpiCAF_boundary",
                  "nearest_other_CAF"]:
        if other not in w.columns:
            continue
        rows.append(dict(pathway=score, comparison=f"POSTN⁺ CAF vs {other}",
                         **paired(w, "nearest_POSTN_CAF", other, sd)))
matched = pd.DataFrame(rows)
matched["q"] = bh(matched["p"].to_numpy())
matched[matched["pathway"].isin([EMT_FULL, EMT_INTR])].round(4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
groups = ["nearest_EpiCAF_boundary", "nearest_MMP11_CAF", "nearest_other_CAF",
          "nearest_POSTN_CAF"]
labels = ["Epi–CAF\nboundary", "MMP11⁺\nCAF", "other\nCAF", "POSTN⁺\nCAF"]
for ax, score in zip(axes, [EMT_FULL, EMT_INTR]):
    w = N.pivot(index="Sample", columns="group", values=score)[groups]
    for s, row in w.iterrows():
        ax.plot(range(len(groups)), row.to_numpy(), color="0.72", lw=1,
                marker="o", ms=4)
    ax.plot(range(len(groups)), w.mean().to_numpy(), color="#d62728", lw=3,
            marker="o", ms=10)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_title(score, fontsize=12)
    ax.set_xlabel("identity of the nearest CAF", fontsize=11)
axes[0].set_ylabel("mean score in boundary\ntumour cells", fontsize=12)
fig.suptitle("Distance-matched test: all tumour cells ≤10 µm from a CAF",
             y=1.05, fontsize=14)
sns.despine(fig)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "R3-8_distance_matched.pdf"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R3-8_distance_matched.png"),
            bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3. POSTN-high versus POSTN-negative CAF neighbours (R1-7)
#
# CAFs of a specimen are split into POSTN-high (upper quartile, strictly positive)
# and POSTN-negative (no POSTN transcript). Tumour cells touching both classes are
# excluded, so the two groups are disjoint. Writes `R1-7_POSTN_high_low`; the last
# cell writes `R1-6_gradients.csv`, `R3-8_distance_matched.csv` and
# `R1-7_postn_high_low.csv`.

# %%
rows = []
for score in PATHWAYS:
    w = H.pivot(index="Sample", columns="group", values=score).dropna(
        subset=["POSTNhigh_only", "POSTNlow_only"])
    rows.append(dict(pathway=score,
                     **paired(w, "POSTNhigh_only", "POSTNlow_only",
                              H[score + "__sd"].mean())))
hl = pd.DataFrame(rows).set_index("pathway")
hl["q"] = bh(hl["p"].to_numpy())
hl.sort_values("delta_SD", ascending=False).round(4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(9, 4.8))
for ax, score in zip(axes, [EMT_FULL, EMT_INTR]):
    w = H.pivot(index="Sample", columns="group", values=score).dropna(
        subset=["POSTNhigh_only", "POSTNlow_only"])
    for s, row in w.iterrows():
        ax.plot([0, 1], [row["POSTNlow_only"], row["POSTNhigh_only"]],
                color="0.7", marker="o", ms=6, lw=1.3)
    ax.plot([0, 1], [w["POSTNlow_only"].mean(), w["POSTNhigh_only"].mean()],
            color="#d62728", marker="o", ms=11, lw=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["POSTN-negative\nCAF neighbour",
                        "POSTN-high\nCAF neighbour"], fontsize=10)
    ax.set_xlim(-0.35, 1.35)
    st = hl.loc[score]
    ax.set_title(f"{score}\nP = {st['p']:.3f} ({int(st['n_higher'])}/{int(st['n'])})",
                 fontsize=11)
axes[0].set_ylabel("mean score in tumour cells", fontsize=12)
sns.despine(fig)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "R1-7_POSTN_high_low.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R1-7_POSTN_high_low.png"), bbox_inches="tight")
plt.show()

# %%
grad.to_csv(os.path.join(RESULTS_DIR, "R1-6_gradients.csv"), index=False)
matched.to_csv(os.path.join(RESULTS_DIR, "R3-8_distance_matched.csv"), index=False)
hl.to_csv(os.path.join(RESULTS_DIR, "R1-7_postn_high_low.csv"))
print("saved")
