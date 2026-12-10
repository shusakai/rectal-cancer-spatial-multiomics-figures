# %% [markdown]
# # R1-2 — Patient-level multivariable analysis of NR CAF abundance and response
#
# Tests whether the abundance of NR CAFs (`c3_POSTN+_CAF` + `c4_MMP11+_CAF` +
# `c0_Epi_CAF_boundary`) remains associated with treatment response after adjusting
# for other stromal and immune populations.
#
# Input: `xenium_subcluster_abundance.csv` (`r1_02_compute_xenium_composition.py`).
#
# ### Design
# * Unit of analysis: one patient (resection specimen). Density is cells/mm2 with the
#   section area used for Fig. 3c; proportions are used in a sensitivity analysis.
# * Predictors are `log10(density + 1)`, z-scored across patients.
# * Primary outcome: NR vs pCR (8 vs 8). Secondary: ordinal response over all 24
#   patients (pCR < MPR < NR).
# * Ordinary logistic regression separates completely at 8 vs 8, so Firth penalised
#   logistic regression with the penalised likelihood-ratio test is used (`_firth.py`).
# * The adjustment set contains no component of the NR CAF definition. It is derived
#   mechanically: every subcluster associated with response in the patient-level
#   screen (BH q < 0.05), plus Treg.
# * Bivariable models (one competing population at a time) are the main analysis at
#   n = 16; models with more terms are descriptive.

# %%
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, os.path.abspath("."))
from _firth import firth_logit
from _xenium_common import (FIGURES_DIR, NR_CAF_NO_BOUNDARY,
                            NR_CAF_SUBCLUSTERS, RESULTS_DIR)

sns.set_theme(style="ticks", context="talk")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["pdf.fonttype"] = 42
for cand in ("Noto Sans CJK JP", "IPAexGothic", "TakaoPGothic",
             "Yu Gothic", "MS Gothic"):
    if cand in {f.name for f in
                __import__("matplotlib").font_manager.fontManager.ttflist}:
        plt.rcParams["font.family"] = cand
        break

PRIMARY = "NR_CAF"
COMPOSITES = ["NR_CAF", "NR_CAF_noBoundary", "NR_Myeloid", "pCR_CAF", "Tumor"]
NR_CAF_MEMBERS = list(NR_CAF_SUBCLUSTERS)

LABEL = {
    "NR_CAF": "NR CAF (composite)",
    "NR_CAF_noBoundary": "NR CAF, no boundary",
    "NR_Myeloid": "NR myeloid (composite)",
    "pCR_CAF": "pCR CAF (PI16+)",
    "Tumor": "residual tumour",
    "CAF_all": "all CAF",
    "c3_POSTN+_CAF": "POSTN+ CAF",
    "c4_MMP11+_CAF": "MMP11+ CAF",
    "c0_Epi_CAF_boundary": "Epi-CAF boundary",
    "c7_OLR1+_Mye": "OLR1+ myeloid",
    "c3_Epi_Mye_boundary": "Epi-Mye boundary",
    "c5_CAF_Mye_boundary": "CAF-Mye boundary",
    "c1_Treg": "Treg",
    "c1_PI16+_CAF": "PI16+ CAF",
}

ab = pd.read_csv(os.path.join(RESULTS_DIR, "xenium_subcluster_abundance.csv"))
res = ab.query("Timepoint == 'Resection'").copy()

# All CAF subclusters. Used to separate "CAFs increased" from "CAFs are in the NR state".
# c0_Epi_CAF_boundary is part of the NR CAF definition, so the ratio is meaningful only if it is also in the denominator.
CAF_SUBCLUSTERS = sorted(
    [p for p in res["population"].unique() if p.endswith("_CAF")
     and p not in COMPOSITES] + ["c0_Epi_CAF_boundary"])
print("CAF subclusters:", CAF_SUBCLUSTERS)


def wide(value_col: str) -> pd.DataFrame:
    d = res.pivot(index="Patient", columns="population", values=value_col)
    d["CAF_all"] = d[CAF_SUBCLUSTERS].sum(axis=1)
    meta = res.drop_duplicates("Patient").set_index("Patient")[
        ["Response", "Relapse_event", "T4", "N_positive", "Male", "Age",
         "dMMR", "RAS_mut"]]
    return d.join(meta)


def zlog(d: pd.DataFrame, cols) -> pd.DataFrame:
    out = d.copy()
    for c in cols:
        v = np.log10(out[c] + 1)
        out[c] = (v - v.mean()) / v.std(ddof=1)
    return out


RAW = wide("density_per_mm2")
NUMERIC = [c for c in RAW.columns if c not in
           ("Response", "Relapse_event", "T4", "N_positive", "Male", "Age",
            "dMMR", "RAS_mut")]
D = zlog(RAW, NUMERIC)
print("number of patients:", D["Response"].value_counts().to_dict())


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(len(p))
    out[o] = np.clip(q, 0, 1)
    return out


# %% [markdown]
# ## 1. Univariable screen and definition of the adjustment set
#
# NR vs pCR is compared at patient level for every subcluster (Welch's t-test,
# Mann-Whitney U test, AUC, Spearman correlation with the ordinal response) with
# BH-FDR correction. Composite populations are kept out of the multiple-testing
# family so that they do not compete with their own components.

# %%
subclusters = [c for c in NUMERIC if c not in COMPOSITES + ["CAF_all"]]
ordinal = D["Response"].map({"pCR": 0, "MPR": 1, "NR": 2})
mask = D["Response"] != "MPR"
y_all = (D.loc[mask, "Response"] == "NR").astype(int).to_numpy()

rows = []
for pop in subclusters + COMPOSITES + ["CAF_all"]:
    nr = D.loc[D["Response"] == "NR", pop]
    pcr = D.loc[D["Response"] == "pCR", pop]
    t, p_t = stats.ttest_ind(nr, pcr, equal_var=False)
    u, p_u = stats.mannwhitneyu(nr, pcr)
    rho, p_rho = stats.spearmanr(ordinal, D[pop])
    rows.append(dict(population=LABEL.get(pop, pop), key=pop,
                     is_composite=pop in COMPOSITES + ["CAF_all"],
                     is_NR_CAF_member=pop in NR_CAF_MEMBERS,
                     mean_NR=nr.mean(), mean_pCR=pcr.mean(),
                     p_ttest=p_t, p_MWU=p_u,
                     AUC_NR_vs_pCR=roc_auc_score(y_all, D.loc[mask, pop]),
                     spearman_rho=rho, p_ordinal=p_rho))
uni = pd.DataFrame(rows).set_index("population")
m = ~uni["is_composite"]
uni.loc[m, "q_ttest"] = bh(uni.loc[m, "p_ttest"])
uni.loc[m, "q_ordinal"] = bh(uni.loc[m, "p_ordinal"])

# adjustment set = populations associated with response that are not components of the NR CAF
ADJUST = [k for k, r in uni.set_index("key").iterrows()
          if (not r["is_composite"]) and (not r["is_NR_CAF_member"])
          and r["q_ttest"] < 0.05]
if "c1_Treg" not in ADJUST:              # Treg is always part of the adjustment set
    ADJUST.append("c1_Treg")
print(f"adjustment set ({len(ADJUST)} populations, none of them a component of the NR CAF):")
for k in ADJUST:
    print("   ", LABEL.get(k, k))
uni.sort_values("p_ttest").head(18).round(4)

# %% [markdown]
# ## 2. Collinearity of NR CAF with the adjustment set
#
# Spearman correlation matrix of the primary predictor and the adjustment
# populations. The components of NR CAF are part of the primary predictor and are
# not in the matrix. Writes `R1-2_collinearity`.

# %%
show = [PRIMARY] + ADJUST
corr = D[show].corr(method="spearman")
corr.index = [LABEL.get(i, i) for i in corr.index]
corr.columns = [LABEL.get(c, c) for c in corr.columns]

fig, ax = plt.subplots(figsize=(1.05 * len(show) + 3, 0.85 * len(show) + 2))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1,
            vmax=1, cbar_kws={"label": "Spearman rho"},
            annot_kws={"size": 8}, ax=ax)
ax.set_title("NR CAF vs the populations it is adjusted for\n"
             "(patient-level log density, resection, n = 24)", fontsize=12)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIGURES_DIR, f"R1-2_collinearity.{ext}"),
                bbox_inches="tight")
plt.show()

rho_primary = corr.iloc[0, 1:].abs()
print(f"|rho| between NR CAF and the covariates: median {rho_primary.median():.2f}, "
      f"range {rho_primary.min():.2f}-{rho_primary.max():.2f}")

# %% [markdown]
# ## 3. Bivariable Firth models
#
# Outcome NR (1) vs pCR (0), n = 16. NR CAF is adjusted for one competing population
# at a time; `primary_p` is the adjusted P value of NR CAF.

# %%
sub = D[D["Response"] != "MPR"].copy()
y = (sub["Response"] == "NR").astype(int).to_numpy()


def bivariable(primary: str, others: list[str]) -> pd.DataFrame:
    fit0 = {r["term"]: r for r in
            firth_logit(sub[[primary]].to_numpy(), y, ["primary"])}
    out = [dict(adjusted_for="-- (unadjusted)",
                primary_coef=fit0["primary"]["coef"],
                primary_OR=fit0["primary"]["OR"], primary_p=fit0["primary"]["p"],
                competitor_coef=np.nan, competitor_p=np.nan)]
    for pop in others:
        f = {r["term"]: r for r in firth_logit(
            sub[[primary, pop]].to_numpy(), y, ["primary", "competitor"])}
        out.append(dict(adjusted_for=LABEL.get(pop, pop),
                        primary_coef=f["primary"]["coef"],
                        primary_OR=f["primary"]["OR"],
                        primary_p=f["primary"]["p"],
                        competitor_coef=f["competitor"]["coef"],
                        competitor_p=f["competitor"]["p"]))
    return pd.DataFrame(out)


biv = bivariable(PRIMARY, ADJUST)
biv.insert(0, "primary", "NR CAF")
biv.set_index("adjusted_for").round(4)

# %% [markdown]
# ## 4. Multivariable model of the composite populations (descriptive)
#
# NR CAF, NR myeloid and pCR CAF entered together.

# %%
COMPOSITE_MODEL = ["NR_CAF", "NR_Myeloid", "pCR_CAF"]
full = pd.DataFrame(firth_logit(
    sub[COMPOSITE_MODEL].to_numpy(), y,
    [LABEL[c] for c in COMPOSITE_MODEL]))
full.set_index("term").round(4)

# %% [markdown]
# ## 5. Amount of CAF versus state of CAF
#
# Two ways of separating the size of the stromal compartment from its composition:
#
# * NR CAF adjusted for total CAF density (sum over all CAF subclusters);
# * NR CAF expressed as a fraction of all CAFs, which carries no information on how
#   many CAFs there are.

# %%
frac = RAW[NR_CAF_SUBCLUSTERS].sum(axis=1) / RAW["CAF_all"].replace(0, np.nan)
D["NR_CAF_fraction"] = ((frac - frac.mean()) / frac.std(ddof=1))
sub["NR_CAF_fraction"] = D.loc[sub.index, "NR_CAF_fraction"]

rows = []
f = {r["term"]: r for r in firth_logit(
    sub[["NR_CAF", "CAF_all"]].to_numpy(), y, ["NR_CAF", "CAF_all"])}
rows.append(dict(model="NR CAF + total CAF", term="NR CAF",
                 coef=f["NR_CAF"]["coef"], OR=f["NR_CAF"]["OR"],
                 p=f["NR_CAF"]["p"]))
rows.append(dict(model="NR CAF + total CAF", term="total CAF",
                 coef=f["CAF_all"]["coef"], OR=f["CAF_all"]["OR"],
                 p=f["CAF_all"]["p"]))
for name, col in (("total CAF alone", "CAF_all"),
                  ("NR CAF fraction of CAF", "NR_CAF_fraction")):
    g = {r["term"]: r for r in
         firth_logit(sub[[col]].to_numpy(), y, [col])}
    rows.append(dict(model=name, term=name, coef=g[col]["coef"],
                     OR=g[col]["OR"], p=g[col]["p"]))
state = pd.DataFrame(rows)
state["AUC"] = [roc_auc_score(y, sub["NR_CAF"]),
                roc_auc_score(y, sub["CAF_all"]),
                roc_auc_score(y, sub["CAF_all"]),
                roc_auc_score(y, sub["NR_CAF_fraction"])]
state.round(4)

# %% [markdown]
# ## 6. Residual tumour
#
# Model with NR CAF and residual-tumour density. pCR is defined by the absence of
# residual tumour; the model is included for completeness.

# %%
f = {r["term"]: r for r in firth_logit(
    sub[["NR_CAF", "Tumor"]].to_numpy(), y, ["NR_CAF", "Tumor"])}
tumour_adj = pd.DataFrame([
    dict(term="NR CAF", coef=f["NR_CAF"]["coef"], OR=f["NR_CAF"]["OR"],
         p=f["NR_CAF"]["p"]),
    dict(term="residual tumour", coef=f["Tumor"]["coef"], OR=f["Tumor"]["OR"],
         p=f["Tumor"]["p"])])
tumour_adj.round(4)

# %% [markdown]
# ## 7. Ordinal trend over all 24 patients
#
# Spearman correlation with the ordinal response (pCR < MPR < NR), which also uses
# the MPR patients.

# %%
rows = []
for pop in [PRIMARY, "NR_CAF_fraction"] + ADJUST:
    rho, p = stats.spearmanr(ordinal, D[pop])
    rows.append(dict(population=LABEL.get(pop, pop), spearman_rho=rho, p=p))
ordn = pd.DataFrame(rows)
ordn["q"] = bh(ordn["p"])
ordn.sort_values("p").round(4)

# %% [markdown]
# ## 8. Cross-validated discrimination
#
# Discrimination of NR vs pCR by each single population, repeated stratified 4-fold
# cross-validation. Writes `R1-2_cv_auc`.

# %%
def cv_auc(v, y, n_repeats=25):
    X = np.asarray(v).reshape(-1, 1)
    rskf = RepeatedStratifiedKFold(n_splits=4, n_repeats=n_repeats,
                                   random_state=0)
    aucs, pred = [], np.zeros(len(y))
    for k, (tr, te) in enumerate(rskf.split(X, y)):
        clf = LogisticRegression(C=1.0, max_iter=1000).fit(X[tr], y[tr])
        pred[te] = clf.predict_proba(X[te])[:, 1]
        if (k + 1) % 4 == 0:
            aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


cv_pops = ["NR_CAF", "NR_CAF_noBoundary", "NR_CAF_fraction", "NR_Myeloid",
           "CAF_all", "pCR_CAF"] + ADJUST + NR_CAF_MEMBERS
rows = []
for pop in dict.fromkeys(cv_pops):
    v = sub[pop].to_numpy()
    rows.append(dict(population=LABEL.get(pop, pop), key=pop,
                     CV_AUC=cv_auc(v, y), univariable_AUC=roc_auc_score(y, v)))
cvauc = pd.DataFrame(rows).set_index("population").sort_values(
    "CV_AUC", ascending=False)

fig, ax = plt.subplots(figsize=(8, 0.42 * len(cvauc) + 1.6))
o = cvauc.sort_values("CV_AUC")
colors = ["#c0392b" if k == "NR_CAF" else
          "#e59866" if k in NR_CAF_MEMBERS + ["NR_CAF_noBoundary",
                                              "NR_CAF_fraction"] else "0.65"
          for k in o["key"]]
ax.barh(o.index, o["CV_AUC"], color=colors)
ax.axvline(0.5, ls="--", color="k", lw=1)
ax.set_xlabel("repeated 4-fold CV AUC (NR vs pCR)")
ax.set_xlim(0, 1.02)
ax.set_title("Single-population discrimination of treatment response",
             fontsize=12)
sns.despine(fig)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIGURES_DIR, f"R1-2_cv_auc.{ext}"),
                bbox_inches="tight")
plt.show()
cvauc.round(3)

# %% [markdown]
# ## 9. Sensitivity analyses
#
# (a) NR CAF defined without the boundary population (R3-3);
# (b) proportions instead of densities;
# (c) POSTN+ CAF alone, adjusted for the same set of populations. The decomposition
# of the NR CAF definition itself is in `nb_r3_02_nrcaf_definition.py`.

# %%
biv_nb = bivariable("NR_CAF_noBoundary", ADJUST)
biv_nb.insert(0, "primary", "NR CAF (no boundary)")
biv_postn = bivariable("c3_POSTN+_CAF", ADJUST)
biv_postn.insert(0, "primary", "POSTN+ CAF")

Dp = zlog(wide("proportion"), NUMERIC)
subp = Dp[Dp["Response"] != "MPR"]
yp = (subp["Response"] == "NR").astype(int).to_numpy()
rows = []
for pop in [PRIMARY, "NR_CAF_noBoundary"] + ADJUST:
    nr = Dp.loc[Dp["Response"] == "NR", pop]
    pcr = Dp.loc[Dp["Response"] == "pCR", pop]
    rows.append(dict(population=LABEL.get(pop, pop),
                     p_ttest=stats.ttest_ind(nr, pcr, equal_var=False).pvalue,
                     AUC=roc_auc_score(yp, subp[pop])))
sens = pd.DataFrame(rows).set_index("population")
sens["q"] = bh(sens["p_ttest"])

print("NR CAF without the boundary populations, adjusted:")
display(biv_nb.set_index("adjusted_for")[["primary_OR", "primary_p"]].round(4))
print("\nPOSTN+ CAF adjusted for the same adjustment set:")
display(biv_postn.set_index("adjusted_for")[
    ["primary_OR", "primary_p"]].round(4))
sens.round(4)

# %% [markdown]
# ## 10. Summary figure
#
# Left: adjusted odds ratios of NR CAF (log axis). Right: discrimination by total CAF
# density, NR CAF density and the NR CAF fraction of all CAFs. Writes `R1-2_summary`;
# the last cell writes the `R1-2_*.csv` tables.

# %%
fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2),
                         gridspec_kw={"width_ratios": [1.55, 1]})

# --- (a) forest of adjusted odds ratios
b = biv.copy()
b["sig"] = b["primary_p"] < 0.05
b = b.iloc[::-1]
yy = np.arange(len(b))
cols = ["#c0392b" if s else "0.65" for s in b["sig"]]
axes[0].scatter(b["primary_OR"], yy, s=70, color=cols, zorder=3)
for i, (orr, p, lab) in enumerate(zip(b["primary_OR"], b["primary_p"],
                                      b["adjusted_for"])):
    axes[0].text(orr * 1.5, i, f"P = {p:.3g}", va="center", fontsize=9,
                 color="#c0392b" if p < 0.05 else "0.45")
axes[0].axvline(1, color="k", lw=1, ls="--")
axes[0].set_xscale("log")
axes[0].set_yticks(yy)
axes[0].set_yticklabels(b["adjusted_for"], fontsize=10)
axes[0].set_xlim(0.05, 4e4)
axes[0].set_xlabel("NR CAF odds ratio per SD (adjusted)")
axes[0].set_title("a  NR CAF, adjusted one population at a time",
                  loc="left", fontweight="bold", fontsize=12)

# --- (b) content versus state
names = ["total CAF\n(density)", "NR CAF\n(density)",
         "NR CAF fraction\nof all CAF"]
aucs = [roc_auc_score(y, sub["CAF_all"]), roc_auc_score(y, sub["NR_CAF"]),
        roc_auc_score(y, sub["NR_CAF_fraction"])]
ps = [state.loc[state.model == "total CAF alone", "p"].iloc[0],
      biv.loc[biv.adjusted_for == "-- (unadjusted)", "primary_p"].iloc[0],
      state.loc[state.model == "NR CAF fraction of CAF", "p"].iloc[0]]
cols = ["0.65", "#e59866", "#c0392b"]
axes[1].bar(names, aucs, color=cols, width=0.6)
for i, (a, p) in enumerate(zip(aucs, ps)):
    axes[1].text(i, a + 0.02, f"AUC {a:.2f}\nP = {p:.3g}", ha="center",
                 fontsize=9.5)
axes[1].axhline(0.5, ls="--", color="k", lw=1)
axes[1].set_ylim(0, 1.2)
axes[1].set_ylabel("AUC, NR vs pCR")
axes[1].set_title("b  Amount of CAF vs state of CAF", loc="left",
                  fontweight="bold", fontsize=12)
sns.despine(fig)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIGURES_DIR, f"R1-2_summary.{ext}"),
                bbox_inches="tight")
plt.show()

# %%
uni.to_csv(os.path.join(RESULTS_DIR, "R1-2_univariable.csv"))
pd.concat([biv, biv_nb, biv_postn], ignore_index=True).to_csv(
    os.path.join(RESULTS_DIR, "R1-2_bivariable_firth.csv"), index=False)
full.to_csv(os.path.join(RESULTS_DIR, "R1-2_multivariable_firth.csv"),
            index=False)
state.to_csv(os.path.join(RESULTS_DIR, "R1-2_content_vs_state.csv"),
             index=False)
tumour_adj.to_csv(os.path.join(RESULTS_DIR, "R1-2_tumour_adjusted.csv"),
                  index=False)
ordn.to_csv(os.path.join(RESULTS_DIR, "R1-2_ordinal.csv"), index=False)
cvauc.to_csv(os.path.join(RESULTS_DIR, "R1-2_cv_auc.csv"))
sens.to_csv(os.path.join(RESULTS_DIR, "R1-2_sensitivity_proportion.csv"))
corr.to_csv(os.path.join(RESULTS_DIR, "R1-2_collinearity.csv"))
print("saved")
