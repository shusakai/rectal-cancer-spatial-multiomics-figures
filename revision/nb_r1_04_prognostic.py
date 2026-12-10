# %% [markdown]
# # R1-4 — Prognostic read-outs: total POSTN expression versus POSTN+ CAF abundance
#
# Inputs: `xenium_prognostic_predictors.csv`, `postn_caf_signature.txt`
# (`r1_04_compute_prognostic.py`); `tcga_coadread_expression.csv`,
# `tcga_coadread_clinical.csv` (`r1_04_fetch_tcga.py`); the TCGA POSTN tables of
# Fig. 5j (config keys `tcga_colon_postn_txt`, `tcga_rectum_postn_txt`).
#
# ### Design
# All read-outs are computed per patient from the resection specimens and evaluated
# with the convention of Fig. 5i (section-level statistic, cut-off by the Youden
# index, log-rank test), and in addition by a median split, a continuous Cox model
# and Harrell's C-index. The end point is relapse-free survival.
#
# | family | read-outs |
# |---|---|
# | total POSTN expression (as in Fig. 5i) | `POSTN_total_sum`, `POSTN_total_mean` |
# | CAF-restricted POSTN expression | `POSTN_CAF_sum`, `POSTN_CAF_mean` |
# | POSTN+ CAF abundance | `POSTNCAF_count`, `POSTNCAF_density`, `POSTNCAF_proportion` |
# | spatially localised POSTN+ CAF density | `POSTNCAF_tumoradj_count`, `POSTNCAF_tumoradj_density` |
# | POSTN+ CAF transcriptional signature | `POSTNCAF_sig_sum`, `POSTNCAF_sig_mean`, `POSTNCAF_sig_CAF_mean` |
# | reference (NR CAF) | `NRCAF_count`, `NRCAF_density` |
#
# "Spatially localised" = POSTN+ CAFs within 30 um of a residual tumour cell, the
# radius of the SKNY zones used elsewhere in the manuscript.

# %%
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.plotting import add_at_risk_counts
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from sklearn.metrics import roc_curve

sys.path.insert(0, os.path.abspath("."))
from _xenium_common import FIGURES_DIR, RESULTS_DIR
import config

sns.set_theme(style="ticks", context="talk")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["pdf.fonttype"] = 42

D = pd.read_csv(os.path.join(RESULTS_DIR, "xenium_prognostic_predictors.csv"),
                index_col="Patient")
signature = [g.strip() for g in
             open(os.path.join(RESULTS_DIR, "postn_caf_signature.txt")) if g.strip()]
print(f"{len(D)} patients, {int(D['DFS_event'].sum())} relapse events")
print(f"POSTN+ CAF signature ({len(signature)} genes): {', '.join(signature)}")

PREDICTORS = {
    "POSTN_total_sum": "total POSTN expression (as Fig. 5i)",
    "POSTN_total_mean": "total POSTN, per-cell mean",
    "POSTN_CAF_sum": "CAF-restricted POSTN, section sum",
    "POSTN_CAF_mean": "CAF-restricted POSTN, per-cell mean",
    "POSTNCAF_count": "POSTN⁺ CAF number",
    "POSTNCAF_density": "POSTN⁺ CAF density (cells/mm²)",
    "POSTNCAF_proportion": "POSTN⁺ CAF proportion",
    "POSTNCAF_tumoradj_count": "tumour-adjacent POSTN⁺ CAF number",
    "POSTNCAF_tumoradj_density": "tumour-adjacent POSTN⁺ CAF density",
    "POSTNCAF_sig_sum": "POSTN⁺ CAF signature, section sum",
    "POSTNCAF_sig_mean": "POSTN⁺ CAF signature, per-cell mean",
    "POSTNCAF_sig_CAF_mean": "POSTN⁺ CAF signature within CAFs",
    "NRCAF_count": "NR CAF number (published analysis)",
    "NRCAF_density": "NR CAF density",
}

T, E = D["DFS_month"], D["DFS_event"]


# %%
def youden_cut(v: np.ndarray, e: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(e, v)
    return thr[int(np.argmax(tpr - fpr))]


def evaluate(v: pd.Series, t: pd.Series, e: pd.Series) -> dict:
    ok = v.notna() & t.notna()
    v, t, e = v[ok].to_numpy(), t[ok].to_numpy(), e[ok].to_numpy()

    cut = youden_cut(v, e)
    hi = v > cut
    p_youden = logrank_test(t[hi], t[~hi], e[hi], e[~hi]).p_value if 0 < hi.sum() < len(hi) else np.nan

    med = v > np.median(v)
    p_median = logrank_test(t[med], t[~med], e[med], e[~med]).p_value

    z = (v - v.mean()) / v.std(ddof=1)
    cox = CoxPHFitter().fit(pd.DataFrame({"z": z, "T": t, "E": e}), "T", "E")
    return dict(n=len(v), youden_cut=cut, n_high=int(hi.sum()),
                P_youden=p_youden, P_median=p_median,
                HR=float(np.exp(cox.params_["z"])),
                P_cox=float(cox.summary.loc["z", "p"]),
                C_index=concordance_index(t, -z, e))


res = pd.DataFrame({k: evaluate(D[k], T, E) for k in PREDICTORS}).T
res.insert(0, "read_out", [PREDICTORS[k] for k in res.index])
res = res.sort_values("C_index", ascending=False)
res.round(4)

# %% [markdown]
# ### Comparison of the read-outs
#
# Read-outs ranked by C-index. Writes `R1-4_readout_comparison`.

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
o = res.sort_values("C_index")
labels = [PREDICTORS[i] for i in o.index]
colors = ["#d62728" if "POSTN⁺ CAF" in l else
          ("#1f77b4" if "Fig. 5i" in l else "0.65") for l in labels]

axes[0].barh(labels, o["C_index"], color=colors)
axes[0].axvline(0.5, ls="--", color="k", lw=1)
axes[0].set_xlim(0.3, 1.0)
axes[0].set_xlabel("Harrell's C-index (RFS)")
axes[0].set_title("Discrimination", fontsize=13)

o2 = res.loc[o.index]
axes[1].barh(labels, -np.log10(o2["P_cox"].astype(float)), color=colors)
axes[1].axvline(-np.log10(0.05), ls="--", color="k", lw=1)
axes[1].set_xlabel("−log₁₀ P (continuous Cox)")
axes[1].set_title("Continuous-model significance", fontsize=13)
axes[1].set_yticklabels([])
fig.suptitle("Prognostic read-outs of POSTN and POSTN⁺ CAFs (RFS, n = 24, "
             "12 events)", y=1.02, fontsize=15)
sns.despine(fig)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "R1-4_readout_comparison.pdf"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R1-4_readout_comparison.png"),
            bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Kaplan-Meier curves
#
# Left: total POSTN expression, as in Fig. 5i. Right: the read-out with the highest
# C-index, same cut-off convention. Writes `R1-4_KM_total_vs_POSTNCAF`.

# %%
best = res.index[0]
panels = [("POSTN_total_sum", "Total POSTN expression"),
          (best, PREDICTORS[best])]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
for ax, (key, title) in zip(axes, panels):
    v = D[key].to_numpy()
    cut = youden_cut(v, E.to_numpy())
    hi = v > cut
    kh, kl = KaplanMeierFitter(), KaplanMeierFitter()
    kh.fit(T[hi], E[hi], label="high")
    kl.fit(T[~hi], E[~hi], label="low")
    kh.plot(ax=ax, color="#DA9264")
    kl.plot(ax=ax, color="#68A4C7")
    p = logrank_test(T[hi], T[~hi], E[hi], E[~hi]).p_value
    ax.text(0.55, 0.12, f"P = {p:.4f}", transform=ax.transAxes, fontsize=15)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Months")
    ax.set_ylabel("Relapse-free survival")
    ax.grid(False)
    ax.legend(frameon=False)
    add_at_risk_counts(kh, kl, ax=ax)
for ax in fig.axes:
    ax.grid(False)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "R1-4_KM_total_vs_POSTNCAF.pdf"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R1-4_KM_total_vs_POSTNCAF.png"),
            bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Bivariable Cox models
#
# Each read-out is entered together with total POSTN expression.

# %%
rows = []
for key in ["POSTNCAF_density", "POSTNCAF_tumoradj_density", "POSTNCAF_count",
            "POSTNCAF_sig_CAF_mean", "POSTN_CAF_mean"]:
    d = D[[key, "POSTN_total_sum", "DFS_month", "DFS_event"]].dropna()
    for c in [key, "POSTN_total_sum"]:
        d[c] = (d[c] - d[c].mean()) / d[c].std(ddof=1)
    cox = CoxPHFitter(penalizer=0.1).fit(d, "DFS_month", "DFS_event")
    s = cox.summary
    rows.append(dict(read_out=key,
                     HR_readout=float(np.exp(s.loc[key, "coef"])),
                     P_readout=float(s.loc[key, "p"]),
                     HR_totalPOSTN=float(np.exp(s.loc["POSTN_total_sum", "coef"])),
                     P_totalPOSTN=float(s.loc["POSTN_total_sum", "p"]),
                     C_index=cox.concordance_index_))
biv = pd.DataFrame(rows).set_index("read_out")
biv.round(4)

# %% [markdown]
# ## TCGA colorectal cancer: POSTN alone versus the POSTN+ CAF signature
#
# The signature consists of the genes that best distinguish POSTN+ CAFs from all
# other cells in the Xenium data (`postn_caf_signature.txt`). Data: TCGA COADREAD
# (PanCancer Atlas), retrieved from cBioPortal by `r1_04_fetch_tcga.py`.

# %% [markdown]
# The TCGA analysis of Fig. 5j is first recomputed from its input files (POSTN TPM
# and the survival information embedded in the sample description) as the reference
# for the analyses below.

# %%
def load_published_tcga() -> pd.DataFrame:
    parts = []
    for f in ["tcga_colon_postn_txt", "tcga_rectum_postn_txt"]:
        parts.append(pd.read_table(config.path(f)))
    t = pd.concat(parts, ignore_index=True)
    desc = t["Description"].str.split(", ")
    t["OS_status"] = desc.str[-2]
    t["OS_day"] = desc.str[-1].str.split(" ").str[0].astype(float)
    t["OS_month"] = (t["OS_day"] / 30).round()
    t["OS_event"] = t["OS_status"].map({"alive": 0, "dead": 1})
    return t.dropna(subset=["OS_month", "OS_event"])


pub = load_published_tcga()
v, t_, e_ = pub["TPM"].to_numpy(), pub["OS_month"], pub["OS_event"].astype(int)
cut = youden_cut(v, e_.to_numpy())
hi = v > cut
p_pub = logrank_test(t_[hi], t_[~hi], e_[hi], e_[~hi]).p_value
print(f"published TCGA analysis: n = {len(pub)}, Youden cut-off = {cut:.1f}, "
      f"log-rank P = {p_pub:.4f}")

# %%
expr = pd.read_csv(os.path.join(RESULTS_DIR, "tcga_coadread_expression.csv"))
clin = pd.read_csv(os.path.join(RESULTS_DIR, "tcga_coadread_clinical.csv"),
                   index_col="patientId")
expr = expr.set_index("patientId").drop(columns=["sampleId"])
print("expression", expr.shape, "clinical", clin.shape)

log_expr = np.log2(expr.clip(lower=0) + 1)
z = (log_expr - log_expr.mean()) / log_expr.std(ddof=1)
sig_genes = [g for g in signature if g in z.columns]
z["POSTNCAF_signature"] = z[sig_genes].mean(axis=1)
z["stroma_general"] = z[[g for g in ["DCN", "LUM", "COL1A1", "PDGFRA", "PDGFRB"]
                         if g in z.columns]].mean(axis=1)
print(f"signature genes available in TCGA: {len(sig_genes)}/{len(signature)}")

tc = z.join(clin, how="inner")
tc["OS_MONTHS"] = pd.to_numeric(tc["OS_MONTHS"], errors="coerce")
tc["OS_event"] = tc["OS_STATUS"].astype(str).str.startswith("1").astype(int)
tc["PFS_MONTHS"] = pd.to_numeric(tc["PFS_MONTHS"], errors="coerce")
tc["PFS_event"] = tc["PFS_STATUS"].astype(str).str.startswith("1").astype(int)
tc = tc.dropna(subset=["OS_MONTHS"])
print(f"{len(tc)} TCGA patients, {int(tc['OS_event'].sum())} deaths, "
      f"{int(tc['PFS_event'].sum())} progression events")

# %%
rows = []
for key in ["POSTN", "POSTNCAF_signature", "stroma_general", "PDPN", "ACTA2",
            "WNT5A", "PI16", "CXCL12"]:
    if key not in tc.columns:
        continue
    for endpoint, tcol, ecol in (("OS", "OS_MONTHS", "OS_event"),
                                 ("PFS", "PFS_MONTHS", "PFS_event")):
        d = tc[[key, tcol, ecol]].dropna()
        r = evaluate(d[key], d[tcol], d[ecol])
        rows.append(dict(gene_or_signature=key, endpoint=endpoint, **r))
tcga = pd.DataFrame(rows)
tcga.round(4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
for ax, key in zip(axes, ["POSTN", "POSTNCAF_signature"]):
    d = tc[[key, "OS_MONTHS", "OS_event"]].dropna()
    cut = youden_cut(d[key].to_numpy(), d["OS_event"].to_numpy())
    hi = d[key] > cut
    kh, kl = KaplanMeierFitter(), KaplanMeierFitter()
    kh.fit(d.loc[hi, "OS_MONTHS"], d.loc[hi, "OS_event"], label="high")
    kl.fit(d.loc[~hi, "OS_MONTHS"], d.loc[~hi, "OS_event"], label="low")
    kh.plot(ax=ax, color="#DA9264")
    kl.plot(ax=ax, color="#68A4C7")
    p = logrank_test(d.loc[hi, "OS_MONTHS"], d.loc[~hi, "OS_MONTHS"],
                     d.loc[hi, "OS_event"], d.loc[~hi, "OS_event"]).p_value
    ax.text(0.55, 0.12, f"P = {p:.4f}", transform=ax.transAxes, fontsize=15)
    ax.set_title(f"TCGA colorectal cancer — {key}", fontsize=13)
    ax.set_xlabel("Months")
    ax.set_ylabel("Overall survival")
    ax.grid(False)
    ax.legend(frameon=False)
    add_at_risk_counts(kh, kl, ax=ax)
for ax in fig.axes:
    ax.grid(False)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "R1-4_TCGA_signature.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R1-4_TCGA_signature.png"), bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Signature versus general stromal content
#
# The signature is compared with a general fibroblast score (DCN, LUM, COL1A1,
# PDGFRA, PDGFRB). The two are strongly correlated, so two analyses are reported: a
# joint Cox model (with bootstrap intervals) and the signature residualised on the
# general fibroblast score.

# %%
print("correlation with the generic fibroblast score (collinearity check):")
for key in ["POSTN", "POSTNCAF_signature", "PDPN", "ACTA2"]:
    if key in tc.columns:
        print(f"  {key:20s} Pearson r = {tc[key].corr(tc['stroma_general']):+.3f}")

rows = []
for key in ["POSTN", "POSTNCAF_signature"]:
    d = tc[[key, "stroma_general", "OS_MONTHS", "OS_event"]].dropna()
    cox = CoxPHFitter().fit(d, "OS_MONTHS", "OS_event")
    s = cox.summary
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(400):
        bs = d.sample(len(d), replace=True, random_state=int(rng.integers(1e9)))
        try:
            boot.append(CoxPHFitter().fit(bs, "OS_MONTHS", "OS_event").params_[key])
        except Exception:
            pass
    lo, hi_ = np.percentile(boot, [2.5, 97.5])
    rows.append(dict(variable=key,
                     HR=float(np.exp(s.loc[key, "coef"])),
                     P=float(s.loc[key, "p"]),
                     HR_boot_lo=float(np.exp(lo)), HR_boot_hi=float(np.exp(hi_)),
                     HR_stroma=float(np.exp(s.loc["stroma_general", "coef"])),
                     P_stroma=float(s.loc["stroma_general", "p"]),
                     C_index=cox.concordance_index_))
adj = pd.DataFrame(rows).set_index("variable")
adj.round(4)

# %% [markdown]
# #### Signature residualised on the general fibroblast score

# %%
d = tc[["POSTN", "POSTNCAF_signature", "stroma_general",
        "OS_MONTHS", "OS_event", "PFS_MONTHS", "PFS_event"]].dropna(
            subset=["stroma_general", "OS_MONTHS"])
X = np.c_[np.ones(len(d)), d["stroma_general"].to_numpy()]
rows = []
for key in ["POSTN", "POSTNCAF_signature"]:
    beta, *_ = np.linalg.lstsq(X, d[key].to_numpy(), rcond=None)
    resid = d[key].to_numpy() - X @ beta
    resid = (resid - resid.mean()) / resid.std(ddof=1)
    for endpoint, tcol, ecol in (("OS", "OS_MONTHS", "OS_event"),
                                 ("PFS", "PFS_MONTHS", "PFS_event")):
        dd = pd.DataFrame({"r": resid, "T": d[tcol].to_numpy(),
                           "E": d[ecol].to_numpy()}).dropna()
        cox = CoxPHFitter().fit(dd, "T", "E")
        s = cox.summary
        rows.append(dict(variable=f"{key} (residualised)", endpoint=endpoint,
                         HR=float(np.exp(s.loc["r", "coef"])),
                         CI_lo=float(np.exp(s.loc["r", "coef lower 95%"])),
                         CI_hi=float(np.exp(s.loc["r", "coef upper 95%"])),
                         P=float(s.loc["r", "p"]),
                         C_index=cox.concordance_index_))
resid_tab = pd.DataFrame(rows).set_index(["variable", "endpoint"])
resid_tab.round(4)

# %%
res.to_csv(os.path.join(RESULTS_DIR, "R1-4_readout_comparison.csv"))
biv.to_csv(os.path.join(RESULTS_DIR, "R1-4_bivariable_cox.csv"))
tcga.to_csv(os.path.join(RESULTS_DIR, "R1-4_tcga.csv"), index=False)
adj.to_csv(os.path.join(RESULTS_DIR, "R1-4_tcga_stroma_adjusted.csv"))
resid_tab.to_csv(os.path.join(RESULTS_DIR, "R1-4_tcga_residualised.csv"))
print("saved")

# %% [markdown]
# ## Summary figure
#
# Left: ranking of the read-outs in the study cohort (C-index). Right: TCGA, POSTN
# alone and the POSTN+ CAF signature before and after adjustment for stromal content.
# Writes `R1-4_summary`.

# %%
fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2),
                         gridspec_kw={"width_ratios": [1.35, 1]})

# --- (a) own cohort: C-index ranking
ax = axes[0]
o = res.sort_values("C_index")
fam = []
for k in o.index:
    if k.startswith("POSTN_total"):
        fam.append("#c0392b")           # whole-tissue POSTN
    elif k.startswith("POSTN_CAF"):
        fam.append("#e67e22")           # CAF-restricted POSTN
    elif k.startswith("NRCAF"):
        fam.append("#7f8c8d")           # reference
    else:
        fam.append("#2471a3")           # cell level / signature
ax.barh(range(len(o)), o["C_index"].astype(float), color=fam)
ax.axvline(0.5, ls="--", color="k", lw=1)
ax.set_yticks(range(len(o)))
ax.set_yticklabels(o["read_out"], fontsize=8.5)
ax.set_xlim(0.35, 0.85)
ax.set_xlabel("Harrell's C-index (RFS, n = 24, 12 events)")
ax.set_title("a  Own cohort: which read-out ranks highest",
             loc="left", fontweight="bold", fontsize=12)
h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in
     ["#c0392b", "#e67e22", "#2471a3", "#7f8c8d"]]
ax.legend(h, ["total POSTN", "CAF-restricted POSTN",
              "cell-level / signature", "published NR CAF"],
          fontsize=8, frameon=False, loc="lower right")

# --- (b) TCGA: before and after adjustment for stromal content
ax = axes[1]
raw = tcga.set_index(["gene_or_signature", "endpoint"])
rs = resid_tab.reset_index()
pairs = [
    ("POSTN", "OS", raw.loc[("POSTN", "OS"), "HR"],
     raw.loc[("POSTN", "OS"), "P_cox"]),
    ("POSTN⁺ CAF sig.", "OS", raw.loc[("POSTNCAF_signature", "OS"), "HR"],
     raw.loc[("POSTNCAF_signature", "OS"), "P_cox"]),
]
resid_pairs = [
    ("POSTN", "OS",
     rs.query("variable == 'POSTN (residualised)' and endpoint == 'OS'")["HR"].iloc[0],
     rs.query("variable == 'POSTN (residualised)' and endpoint == 'OS'")["P"].iloc[0]),
    ("POSTN⁺ CAF sig.", "OS",
     rs.query("variable == 'POSTNCAF_signature (residualised)' and endpoint == 'OS'")["HR"].iloc[0],
     rs.query("variable == 'POSTNCAF_signature (residualised)' and endpoint == 'OS'")["P"].iloc[0]),
]
x = np.arange(2)
w = 0.36
for k, (grp, col, lab) in enumerate([(pairs, "0.72", "unadjusted"),
                                     (resid_pairs, "#c0392b",
                                      "residualised on stromal content")]):
    vals = [float(g[2]) for g in grp]
    ax.bar(x + (k - 0.5) * w, vals, w, color=col, label=lab)
    for xi, (g, v) in enumerate(zip(grp, vals)):
        ax.text(xi + (k - 0.5) * w, v + 0.02, f"P = {float(g[3]):.3g}",
                ha="center", fontsize=8.5,
                color="#c0392b" if float(g[3]) < 0.05 else "0.35")
ax.axhline(1.0, ls="--", color="k", lw=1)
ax.set_xticks(x)
ax.set_xticklabels(["POSTN", "POSTN⁺ CAF\nsignature"])
ax.set_ylabel("Hazard ratio per SD (TCGA OS, n = 588)")
ax.set_ylim(0.9, 1.55)
ax.legend(fontsize=8.5, frameon=False, loc="upper left")
ax.set_title("b  TCGA: only the signature survives\n    adjustment for stromal content",
             loc="left", fontweight="bold", fontsize=12)
sns.despine(fig)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIGURES_DIR, f"R1-4_summary.{ext}"),
                bbox_inches="tight")
plt.show()
