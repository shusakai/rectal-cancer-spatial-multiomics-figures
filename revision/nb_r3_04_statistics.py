# %% [markdown]
# # R3-4 — Patient-level statistics, multiple testing and clinical covariates
#
# Inputs: `xenium_subcluster_abundance.csv` (`r1_02_compute_xenium_composition.py`),
# `xenium_distance_strata.csv` (`r1_06_compute_xenium_distance.py`) and the clinical
# table (`r0_build_clinical.py`).
#
# 1. Patient-level tests: each patient contributes one value per population
#    (density = cells/mm2 of the section); the n of every test is shown.
# 2. Multiple-testing correction across all subclusters tested, for the
#    Pre → Resection comparison within each response group and for the NR-vs-pCR
#    comparison at resection.
# 3. Clinical covariate adjustment for T stage, N stage, sex, MMR and RAS status.
#    Covariates are added one at a time and the complete-case n of each model is
#    reported.
# 4. Mixed-effects models for the distance-stratified EMT analysis, with a random
#    intercept per patient.

# %%
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as smapi
import statsmodels.formula.api as smf
from scipy import stats

sys.path.insert(0, os.path.abspath("."))
from _firth import firth_logit
from _xenium_common import FIGURES_DIR, RESULTS_DIR, load_clinical

sns.set_theme(style="ticks", context="talk")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["pdf.fonttype"] = 42

ab = pd.read_csv(os.path.join(RESULTS_DIR, "xenium_subcluster_abundance.csv"))
clinical = load_clinical()
print("clinical covariate completeness:")
print(clinical[["T4", "N_positive", "Male", "dMMR", "RAS_mut"]].notna().sum())
print(f"\ntotal patients: {len(clinical)}")


def bh(p):
    p = np.asarray(p, float)
    ok = ~np.isnan(p)
    q = np.full_like(p, np.nan)
    pv = p[ok]
    o = np.argsort(pv)
    adj = pv[o] * len(pv) / (np.arange(len(pv)) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(len(pv))
    out[o] = np.clip(adj, 0, 1)
    q[ok] = out
    return q


# %% [markdown]
# ## 1. Patient-level tests with multiple-testing correction
#
# ### 1a. Pre → Resection within each response group (paired t-test, per patient)

# %%
subclusters = sorted(
    p for p in ab["population"].unique()
    if p not in {"NR_CAF", "NR_CAF_noBoundary", "NR_Myeloid", "pCR_CAF"})

rows = []
for pop in subclusters:
    d = ab[ab["population"] == pop]
    for grp in ["NR", "MPR", "pCR"]:
        g = d[(d["Response"] == grp) & (d["Timepoint"].isin(["Pre", "Resection"]))]
        piv = g.pivot_table(index="Patient", columns="Timepoint",
                            values="density_per_mm2").dropna()
        if len(piv) < 5:
            continue
        t, p = stats.ttest_rel(piv["Resection"], piv["Pre"])
        rows.append(dict(population=pop, group=grp, n_patients=len(piv),
                         mean_Pre=piv["Pre"].mean(),
                         mean_Resection=piv["Resection"].mean(), P=p))
pre_res = pd.DataFrame(rows)
pre_res["q_BH_within_group"] = pre_res.groupby("group")["P"].transform(
    lambda s: bh(s.to_numpy()))
pre_res.sort_values("P").head(20).round(4)

# %% [markdown]
# The populations highlighted in the manuscript, with and without correction:

# %%
HIGHLIGHT = ["c3_POSTN+_CAF", "c7_OLR1+_Mye", "c1_Treg", "c1_PI16+_CAF",
             "c0_KLRG1+_CD8_T", "c2_CD1C+_DC"]
pre_res[pre_res["population"].isin(HIGHLIGHT)].sort_values(
    ["group", "P"]).round(4)

# %% [markdown]
# ### 1b. NR vs pCR at resection (Welch's t-test, per patient)

# %%
rows = []
for pop in subclusters:
    d = ab[(ab["population"] == pop) & (ab["Timepoint"] == "Resection")]
    nr = d.loc[d["Response"] == "NR", "density_per_mm2"]
    pcr = d.loc[d["Response"] == "pCR", "density_per_mm2"]
    if len(nr) < 5 or len(pcr) < 5:
        continue
    t, p = stats.ttest_ind(nr, pcr, equal_var=False)
    rows.append(dict(population=pop, n_NR=len(nr), n_pCR=len(pcr),
                     mean_NR=nr.mean(), mean_pCR=pcr.mean(), P=p))
nr_vs_pcr = pd.DataFrame(rows)
nr_vs_pcr["q_BH"] = bh(nr_vs_pcr["P"].to_numpy())
nr_vs_pcr = nr_vs_pcr.sort_values("P")
nr_vs_pcr.head(20).round(4)

# %% [markdown]
# #### Raw density versus log density
#
# The NR-vs-pCR comparison is repeated on the raw scale, on the log scale and with
# the rank-based Mann-Whitney test. Writes `R3-4_volcano_multipletesting`.

# %%
rows = []
for pop in subclusters:
    d = ab[(ab["population"] == pop) & (ab["Timepoint"] == "Resection")]
    nr = d.loc[d["Response"] == "NR", "density_per_mm2"]
    pcr = d.loc[d["Response"] == "pCR", "density_per_mm2"]
    if len(nr) < 5 or len(pcr) < 5:
        continue
    lnr, lpcr = np.log10(nr + 1), np.log10(pcr + 1)
    rows.append(dict(
        population=pop,
        P_raw=stats.ttest_ind(nr, pcr, equal_var=False).pvalue,
        P_log=stats.ttest_ind(lnr, lpcr, equal_var=False).pvalue,
        P_MWU=stats.mannwhitneyu(nr, pcr).pvalue))
scales = pd.DataFrame(rows).set_index("population")
for c in ["P_raw", "P_log", "P_MWU"]:
    scales["q_" + c.split("_")[1]] = bh(scales[c].to_numpy())
scales = scales.sort_values("P_log")
print("populations highlighted in the manuscript:")
print(scales.loc[[p for p in
                  ["c3_POSTN+_CAF", "c4_MMP11+_CAF", "c0_Epi_CAF_boundary",
                   "c7_OLR1+_Mye", "c3_Epi_Mye_boundary", "c5_CAF_Mye_boundary",
                   "c1_PI16+_CAF"] if p in scales.index]].round(5).to_string())
print(f"\nsurviving BH-FDR < 0.05:  raw scale {(scales['q_raw'] < 0.05).sum()}, "
      f"log scale {(scales['q_log'] < 0.05).sum()}, "
      f"Mann-Whitney {(scales['q_MWU'] < 0.05).sum()} of {len(scales)}")

# %%
sig = nr_vs_pcr[nr_vs_pcr["P"] < 0.05]
print(f"{len(sig)} of {len(nr_vs_pcr)} subclusters significant at P < 0.05; "
      f"{int((nr_vs_pcr['q_BH'] < 0.05).sum())} survive BH-FDR < 0.05")
print("\npopulations highlighted in the manuscript:")
print(nr_vs_pcr[nr_vs_pcr["population"].isin(
    ["c3_POSTN+_CAF", "c4_MMP11+_CAF", "c0_Epi_CAF_boundary", "c7_OLR1+_Mye",
     "c3_Epi_Mye_boundary", "c5_CAF_Mye_boundary", "c1_PI16+_CAF"])].round(4).to_string(
         index=False))

# %%
fig, ax = plt.subplots(figsize=(8, 6))
d = nr_vs_pcr.copy()
d["logFC"] = np.log2((d["mean_NR"] + 1) / (d["mean_pCR"] + 1))
colors = ["#d62728" if q < 0.05 else ("#ffbb78" if p < 0.05 else "0.7")
          for q, p in zip(d["q_BH"], d["P"])]
ax.scatter(d["logFC"], -np.log10(d["P"]), c=colors, s=70)
for _, r in d.iterrows():
    if r["P"] < 0.01:
        ax.annotate(r["population"], (r["logFC"], -np.log10(r["P"])),
                    fontsize=8, xytext=(4, 3), textcoords="offset points")
ax.axhline(-np.log10(0.05), ls="--", color="k", lw=1)
ax.set_xlabel("log₂ fold change, NR / pCR (density)")
ax.set_ylabel("−log₁₀ P (Welch, patient level)")
ax.set_title("NR vs pCR at resection, all subclusters\n"
             "red: BH-FDR < 0.05, orange: P < 0.05 only", fontsize=13)
sns.despine(fig)
fig.savefig(os.path.join(FIGURES_DIR, "R3-4_volcano_multipletesting.pdf"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R3-4_volcano_multipletesting.png"),
            bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 2. Clinical covariate adjustment
#
# Outcome = NR (1) vs pCR (0) at resection; predictor = z-scored log density of the
# population; covariates added one at a time. Firth-penalised logistic regression
# with penalised likelihood-ratio tests. Writes `R3-4_covariate_adjustment`.

# %%
COVARIATES = {"T4": "T4 stage", "N_positive": "node positive", "Male": "sex",
              "dMMR": "MMR status", "RAS_mut": "RAS status",
              "Age": "age"}
TARGETS = ["c3_POSTN+_CAF", "c4_MMP11+_CAF", "c7_OLR1+_Mye", "NR_CAF",
           "NR_CAF_noBoundary", "c1_PI16+_CAF"]

res = ab[(ab["Timepoint"] == "Resection") & (ab["Response"].isin(["NR", "pCR"]))]
rows = []
for pop in TARGETS:
    d = res[res["population"] == pop].set_index("Patient")
    v = np.log10(d["density_per_mm2"] + 1)
    v = (v - v.mean()) / v.std(ddof=1)
    y = (d["Response"] == "NR").astype(int)

    fit = firth_logit(v.to_numpy()[:, None], y.to_numpy(), ["pop"])
    rows.append(dict(population=pop, covariate="— (unadjusted)", n=len(v),
                     coef=fit[1]["coef"], OR=fit[1]["OR"], P=fit[1]["p"]))
    for cov, label in COVARIATES.items():
        c = clinical[cov].reindex(d.index)
        ok = c.notna().to_numpy()
        if ok.sum() < 10 or len(np.unique(y[ok])) < 2:
            continue
        cz = (c[ok] - c[ok].mean()) / (c[ok].std(ddof=1) or 1)
        X = np.c_[v.to_numpy()[ok], cz.to_numpy()]
        fit = firth_logit(X, y.to_numpy()[ok], ["pop", cov])
        d_ = {r["term"]: r for r in fit}
        rows.append(dict(population=pop, covariate=label, n=int(ok.sum()),
                         coef=d_["pop"]["coef"], OR=d_["pop"]["OR"],
                         P=d_["pop"]["p"], covariate_P=d_[cov]["p"]))
adj = pd.DataFrame(rows)
adj.round(4).to_string(index=False)

# %%
fig, ax = plt.subplots(figsize=(9, 5.5))
piv = adj.pivot(index="covariate", columns="population", values="P")
order = ["— (unadjusted)"] + [v for v in COVARIATES.values() if v in piv.index]
piv = piv.reindex(order)[[t for t in TARGETS if t in piv.columns]]
sns.heatmap(-np.log10(piv), annot=piv.round(3), fmt="", cmap="Reds",
            vmin=0, vmax=4, cbar_kws={"label": "−log₁₀ P"}, ax=ax)
ax.set_title("Association with non-response after covariate adjustment\n"
             "(Firth penalised logistic regression, values are P)", fontsize=13)
ax.set_xlabel("")
ax.set_ylabel("")
plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=9)
fig.savefig(os.path.join(FIGURES_DIR, "R3-4_covariate_adjustment.pdf"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R3-4_covariate_adjustment.png"),
            bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Association of the covariates themselves with response

# %%
rows = []
for cov in COVARIATES:
    d = clinical[clinical["Response"].isin(["NR", "pCR"])]
    c = d[cov].dropna()
    y = (d.loc[c.index, "Response"] == "NR").astype(int)
    if len(np.unique(y)) < 2 or c.nunique() < 2:
        continue
    if c.nunique() == 2:
        tab = pd.crosstab(c, y)
        p = stats.fisher_exact(tab)[1] if tab.shape == (2, 2) else np.nan
    else:
        p = stats.ttest_ind(c[y == 1], c[y == 0], equal_var=False).pvalue
    rows.append(dict(covariate=cov, n=len(c), P_vs_response=p))
pd.DataFrame(rows).round(4)

# %% [markdown]
# ## 3. Mixed-effects models for the distance-stratified analysis
#
# Linear mixed model on the per-patient x distance-stratum means with a random
# intercept per patient, so that the distance effect is estimated within patient.
# The last cell writes the `R3-4_*.csv` tables.

# %%
S = pd.read_csv(os.path.join(RESULTS_DIR, "xenium_distance_strata.csv"))
DIST_MID = {"0-10": 5.0, "10-20": 15.0, "20-30": 25.0, ">30": 45.0}
S["dist_mid"] = S["dist_um"].map(DIST_MID)
S["log_dist"] = np.log2(S["dist_mid"])

rows = []
for ref in S["reference"].unique():
    for score in ["Epithelial Mesenchymal Transition", "EMT_tumor_intrinsic"]:
        d = S[S["reference"] == ref][["Sample", "log_dist", score]].dropna()
        d = d.rename(columns={score: "y"})
        if d["Sample"].nunique() < 4:
            continue
        m = smf.mixedlm("y ~ log_dist", d, groups=d["Sample"]).fit(reml=False)
        rows.append(dict(reference=ref, score=score,
                         n_patients=d["Sample"].nunique(), n_obs=len(d),
                         slope_per_doubling=float(m.params["log_dist"]),
                         P=float(m.pvalues["log_dist"])))
lmm = pd.DataFrame(rows)
lmm["q_BH"] = bh(lmm["P"].to_numpy())
lmm.sort_values(["score", "slope_per_doubling"]).round(5)

# %%
pre_res.to_csv(os.path.join(RESULTS_DIR, "R3-4_pre_vs_resection.csv"), index=False)
nr_vs_pcr.to_csv(os.path.join(RESULTS_DIR, "R3-4_nr_vs_pcr.csv"), index=False)
scales.to_csv(os.path.join(RESULTS_DIR, "R3-4_scale_comparison.csv"))
adj.to_csv(os.path.join(RESULTS_DIR, "R3-4_covariate_adjustment.csv"), index=False)
lmm.to_csv(os.path.join(RESULTS_DIR, "R3-4_mixed_models.csv"), index=False)
print("saved")
