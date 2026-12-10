# %% [markdown]
# # R3-9 — Public bulk-transcriptome cohorts of LARC treated with neoadjuvant CRT
#
# Eight GEO series of LARC treated with neoadjuvant CRT, harmonised to a common
# responder flag and, where available, DFS/OS. Each step is a separate script:
#
# | script | what it does |
# |---|---|
# | `r3_09a_build_signature.py` | CAF-state signatures from the Xenium data |
# | `r3_09b_parse_geo.py` | series matrices → gene-level tables + phenotype |
# | `r3_09c_score_and_test.py` | signature scoring, response tests, meta-analysis |
# | `r3_09d_deconvolution.py` | NNLS deconvolution, state-resolved readouts |
# | `r3_09e_deconv_benchmark.py` | benchmark of the readouts on simulated mixtures |
# | `r3_09f_paired_pre_post.py` | pre → post change in the paired series |
# | `r3_09g_selfcheck.py` | the same pipeline applied to pseudo-bulk profiles of the Xenium cohort |
#
# This notebook reads the `R3-9_*.csv` tables written by these scripts.

# %%
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath("__file__")) or ".")
from _xenium_common import FIGURES_DIR, RESULTS_DIR

matplotlib.rcParams.update({"figure.dpi": 120, "font.size": 9,
                            "axes.spines.top": False, "axes.spines.right": False})
pd.set_option("display.width", 200)


def res(name):
    return pd.read_csv(os.path.join(RESULTS_DIR, f"R3-9_{name}.csv"))


# %% [markdown]
# ## 1. The cohorts
#
# Response was harmonised per series from its own documentation: Responder /
# Non-responder as given (GSE35452), sensitivity (GSE119409), response to CRT
# (GSE145037), Good / Poor (GSE150082), AJCC regression 0-1 vs 2-3 (GSE133057),
# Mandard TRG1-2 vs 3-5 (GSE93375), Ryan TRG1-2 vs 3 (GSE94104), and
# pCR (ypT0 ypN0) vs residual disease (GSE87211).

# %%
d = res("datasets")
d["n_patients_with_response"] = d["n_responder"] + d["n_nonresponder"]
display(d)
print(f"total patients with a response label: "
      f"{d['n_patients_with_response'].sum()}")

# %% [markdown]
# ## 2. Correlation between signature scores within a cohort
#
# Within-cohort correlations of the signature scores in GSE87211, the largest
# series.

# %%
s = res("scores")
sigs = ["POSTN_CAF", "NR_CAF", "pCR_CAF", "panCAF",
        "POSTN_CAF_vs_CAF", "pCR_CAF_vs_CAF"]
display(s[s.gse == "GSE87211"][sigs].corr().round(2))

# %% [markdown]
# ## 3. Response in pre-treatment biopsies
#
# Effect direction is fixed in advance: non-responder minus responder (Hedges' g).
# First table: random-effects meta-analysis per signature. Second table:
# permutation null from size-matched random gene sets.

# %%
m = res("meta").set_index("signature")
display(m[["g", "ci_lo", "ci_hi", "p", "k", "I2"]].round(3))
perm = res("permutation")
display(perm.round(3))

# %% [markdown]
# Single-gene tests of the candidate markers compared in R1-3.

# %%
display(res("gene_meta").set_index("gene")[["g", "ci_lo", "ci_hi", "p", "I2"]]
        .round(3))

# %% [markdown]
# ## 4. State-resolved readouts and their benchmark
#
# Two readouts designed not to track stromal content:
#
# * **deconvolution** — NNLS against an eleven-column Xenium reference (all major
#   lineages, CAF compartment collapsed to NR / pCR / other), then the NR CAF weight
#   as a fraction of the CAF weight;
# * **state ratio** — `z(NR_CAF_vs_CAF) - z(pCR_CAF_vs_CAF)`; both terms carry the
#   same stromal component, so the difference removes it.
#
# `r3_09e_deconv_benchmark.py` simulates bulk mixtures of known composition from
# held-out Xenium cells, restricted to the genes shared by every public platform,
# and measures how well the readouts recover the true fractions.

# %%
b = res("benchmark_summary")
display(b.round(3))

# %% [markdown]
# State-resolved readouts in the public cohorts (meta-analysis).

# %%
display(res("state_meta").set_index("readout")[
    ["g", "ci_lo", "ci_hi", "p", "k", "I2"]].round(3))

# %% [markdown]
# ## 5. Survival
#
# GSE87211 is the series with long-term follow-up (pre-treatment biopsies; DFS and
# OS).

# %%
sv = pd.concat([res("survival").rename(columns={"signature": "readout"}),
                res("state_survival")])
display(sv[(sv.gse == "GSE87211") &
           sv.readout.isin(["panCAF", "POSTN_CAF", "caf_fraction",
                            "NR_CAF_of_CAF", "state_ratio_NR"])]
        .round(4).to_string(index=False))

# %% [markdown]
# ## 6. Pre → post change
#
# ### 6a. Pseudo-bulk profiles of the Xenium cohort
#
# Each Xenium section is collapsed to a pseudo-bulk profile and put through the
# identical deconvolution and scoring (`r3_09g_selfcheck.py`); the cell-level
# composition is known. First table: recovery of the true fractions. Second table:
# paired Pre → Resection change, by response.

# %%
sc_ = res("selfcheck_tests")
display(sc_[sc_.analysis == "recovery"][
    ["truth", "estimate", "n", "pearson_r", "spearman_rho", "p"]].round(3))

# %%
display(sc_[sc_.analysis == "paired_delta"][
    ["estimate", "n_pairs", "median_delta", "p_change",
     "median_delta_nonresponder", "median_delta_responder", "auc", "p"]]
    .round(4).to_string(index=False))

# %% [markdown]
# ### 6b. Public paired series
#
# GSE94104 has matched pre- and post-CRT samples from the same patients
# (`r3_09f_paired_pre_post.py`).

# %%
pt = res("paired_tests")
display(pt[["readout", "n_pairs", "median_delta", "p_change",
            "median_delta_nonresponder", "median_delta_responder",
            "auc_delta", "p_delta_by_response",
            "auc_delta_strict", "p_delta_by_response_strict"]]
        .round(4).to_string(index=False))

# %% [markdown]
# GSE93375 (microdissected stroma) has no patient identifiers and is compared
# unpaired.

# %%
display(res("gse93375_prepost").round(4).to_string(index=False))

# %% [markdown]
# ## 7. Figure
#
# Writes `R3-9_public_validation.png`.

# %%
fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))

# (a) collinearity
ax = axes[0, 0]
c = s[s.gse == "GSE87211"][sigs].corr()
im = ax.imshow(c, vmin=0, vmax=1, cmap="RdPu")
ax.set_xticks(range(len(sigs)), [x.replace("_", " ") for x in sigs],
              rotation=45, ha="right", fontsize=7)
ax.set_yticks(range(len(sigs)), [x.replace("_", " ") for x in sigs], fontsize=7)
for i in range(len(sigs)):
    for j in range(len(sigs)):
        ax.text(j, i, f"{c.iloc[i, j]:.2f}", ha="center", va="center",
                fontsize=6, color="white" if c.iloc[i, j] > 0.6 else "black")
ax.set_title("a  signature scores are collinear in bulk\n(GSE87211)",
             loc="left", fontsize=9)
plt.colorbar(im, ax=ax, fraction=0.046, label="Pearson r")

# (b) response forest plot
ax = axes[0, 1]
mm = res("meta").set_index("signature").reindex(
    ["POSTN_CAF", "NR_CAF", "pCR_CAF", "panCAF"])
sm = res("state_meta").set_index("readout").reindex(
    ["NR_CAF_of_CAF", "NR_over_pCR_CAF", "state_ratio_NR", "caf_fraction"])
lab = list(mm.index) + list(sm.index)
g = np.r_[mm["g"], sm["g"]]
lo = np.r_[mm["ci_lo"], sm["ci_lo"]]
hi = np.r_[mm["ci_hi"], sm["ci_hi"]]
y = np.arange(len(lab))[::-1]
ax.errorbar(g, y, xerr=[g - lo, hi - g], fmt="o", color="#444", ms=4, lw=1.2)
ax.axvline(0, color="0.7", lw=1)
ax.set_yticks(y, [x.replace("_", " ") for x in lab], fontsize=7.5)
ax.set_xlabel("Hedges' g  (non-responder − responder)")
ax.set_title("b  pre-treatment biopsy: no association\n"
             "9 strata, 469 patients", loc="left", fontsize=9)

# (c) benchmark recovery
ax = axes[0, 2]
bm = pd.read_csv(os.path.join(RESULTS_DIR, "R3-9_selfcheck.csv"), index_col=0)
ax.scatter(bm["true_NR_CAF_of_CAF"], bm["NR_CAF_of_CAF"], s=22,
           c=["#d62728" if t == "Resection" else "#1f77b4"
              for t in bm["Timepoint"]], alpha=0.85, edgecolor="none")
r = res("selfcheck_tests")
r = r[(r.analysis == "recovery") & (r.estimate == "NR_CAF_of_CAF")]
ax.set_xlabel("true NR CAF / all CAF  (Xenium annotation)")
ax.set_ylabel("estimated from pseudo-bulk")
ax.set_title(f"c  the readout is recoverable\nr = {float(r['pearson_r']):.2f}, "
             f"n = 52 sections", loc="left", fontsize=9)
for lb, col in (("Pre", "#1f77b4"), ("Resection", "#d62728")):
    ax.scatter([], [], c=col, label=lb, s=22)
ax.legend(frameon=False, fontsize=7.5, loc="lower right")

# (d) our own paired delta
ax = axes[1, 0]
sk = pd.read_csv(os.path.join(RESULTS_DIR, "R3-9_selfcheck.csv"), index_col=0)
w = sk[sk.Timepoint.isin(["Pre", "Resection"])]
piv = w.pivot_table(index="Patient", columns="Timepoint",
                    values="state_ratio_NR").dropna()
resp = w.groupby("Patient")["Response"].first().reindex(piv.index)
delta = piv["Resection"] - piv["Pre"]
order = ["NR", "MPR", "pCR"]
cols = {"NR": "#d62728", "MPR": "#ff7f0e", "pCR": "#2ca02c"}
for i, grp in enumerate(order):
    v = delta[resp == grp]
    ax.scatter(np.full(len(v), i) + np.random.default_rng(0).normal(0, .06, len(v)),
               v, color=cols[grp], s=28, alpha=.85, edgecolor="none")
    ax.hlines(v.median(), i - .25, i + .25, color=cols[grp], lw=2)
ax.axhline(0, color="0.7", lw=1)
ax.set_xticks(range(3), order)
ax.set_ylabel("Δ CAF state ratio  (Resection − Pre)")
ax.set_title("d  our cohort: non-responders retain\nthe POSTN+ CAF state "
             "(AUC = 1.00, P = 2e-4)", loc="left", fontsize=9)

# (e) GSE94104 paired delta
ax = axes[1, 1]
pd_ = pd.read_csv(os.path.join(RESULTS_DIR, "R3-9_paired_deltas.csv"))
pd_ = pd_[pd_.cohort == "GSE94104"]
for i, (lb, sel) in enumerate((("TRG3\n(poor)", pd_.responder_strict == 0),
                               ("TRG2", pd_.responder_strict.isna()),
                               ("TRG1\n(complete)", pd_.responder_strict == 1))):
    v = pd_.loc[sel, "state_ratio_NR"].dropna()
    col = ["#d62728", "#999999", "#2ca02c"][i]
    ax.scatter(np.full(len(v), i) + np.random.default_rng(1).normal(0, .06, len(v)),
               v, color=col, s=28, alpha=.85, edgecolor="none")
    ax.hlines(v.median(), i - .25, i + .25, color=col, lw=2)
ax.axhline(0, color="0.7", lw=1)
ax.set_xticks(range(3), ["TRG3\n(poor)", "TRG2", "TRG1\n(complete)"], fontsize=8)
ax.set_ylabel("Δ CAF state ratio  (post − pre)")
ax.set_title("e  GSE94104: the same shift happens,\n"
             "but not by response (AUC = 0.42, P = 0.52)", loc="left", fontsize=9)

# (f) treatment effect, ours vs public
ax = axes[1, 2]
lbls = ["CAF content", "NR CAF / all CAF"]
ours = [float(sc_.loc[(sc_.analysis == "paired_delta") &
                      (sc_.estimate == "caf_fraction"), "median_delta"].iloc[0]),
        float(sc_.loc[(sc_.analysis == "paired_delta") &
                      (sc_.estimate == "NR_CAF_of_CAF"), "median_delta"].iloc[0])]
pub = [float(pt.loc[pt.readout == "caf_fraction", "median_delta"].iloc[0]),
       float(pt.loc[pt.readout == "NR_CAF_of_CAF", "median_delta"].iloc[0])]
xx = np.arange(2)
ax.bar(xx - .18, ours, .34, label="our cohort (n = 24)", color="#4c72b0")
ax.bar(xx + .18, pub, .34, label="GSE94104 (n = 31–40)", color="#c44e52")
ax.axhline(0, color="0.4", lw=1)
ax.set_xticks(xx, lbls)
ax.set_ylabel("median change, post − pre")
ax.set_title("f  the treatment effect does reproduce", loc="left", fontsize=9)
ax.legend(frameon=False, fontsize=7.5)

fig.tight_layout()
out = os.path.join(FIGURES_DIR, "R3-9_public_validation.png")
fig.savefig(out, dpi=300, bbox_inches="tight")
print("wrote", out)
