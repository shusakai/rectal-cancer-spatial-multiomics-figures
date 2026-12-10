# %% [markdown]
# # R3-2 / R3-3 — Decomposition of the NR CAF definition; boundary populations
#
# Four associations (non-response, tumour adjacency, EMT of adjacent tumour cells,
# relapse) are evaluated separately for each component of the NR CAF definition and
# for two composite definitions. All statistics are patient-level.
#
# | population | |
# |---|---|
# | `POSTN_CAF` | c3_POSTN+_CAF alone |
# | `MMP11_CAF` | c4_MMP11+_CAF alone |
# | `EpiCAF_boundary` | c0_Epi_CAF_boundary alone |
# | `NR_CAF` | the composite definition used in the manuscript |
# | `NR_CAF_noBoundary` | POSTN+ and MMP11+ only (sensitivity analysis R3-3) |
#
# Inputs: `xenium_subcluster_abundance.csv` (`r1_02_compute_xenium_composition.py`),
# `xenium_adjacency_by_population.csv` (`r3_02_compute_adjacency.py`),
# `R1-6_gradients.csv`, `R3-8_distance_matched.csv` (`nb_r1_06_distance_emt.py`),
# `xenium_boundary_qc.csv` (`r3_03_compute_boundary_qc.py`) and the clinical table
# (`r0_build_clinical.py`).

# %%
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, os.path.abspath("."))
from _xenium_common import FIGURES_DIR, RESULTS_DIR, load_clinical

sns.set_theme(style="ticks", context="talk")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["pdf.fonttype"] = 42

POPS = {
    "POSTN_CAF": "c3_POSTN+_CAF",
    "MMP11_CAF": "c4_MMP11+_CAF",
    "EpiCAF_boundary": "c0_Epi_CAF_boundary",
    "NR_CAF": "NR_CAF",
    "NR_CAF_noBoundary": "NR_CAF_noBoundary",
}
LABEL = {"POSTN_CAF": "POSTN⁺ CAF", "MMP11_CAF": "MMP11⁺ CAF",
         "EpiCAF_boundary": "Epi–CAF boundary", "NR_CAF": "NR CAF (combined)",
         "NR_CAF_noBoundary": "NR CAF w/o boundary"}

ab = pd.read_csv(os.path.join(RESULTS_DIR, "xenium_subcluster_abundance.csv"))
adjc = pd.read_csv(os.path.join(RESULTS_DIR, "xenium_adjacency_by_population.csv"))
grad = pd.read_csv(os.path.join(RESULTS_DIR, "R1-6_gradients.csv"))
matched = pd.read_csv(os.path.join(RESULTS_DIR, "R3-8_distance_matched.csv"))
qc = pd.read_csv(os.path.join(RESULTS_DIR, "xenium_boundary_qc.csv"), index_col=0)
clinical = load_clinical()
res = ab.query("Timepoint == 'Resection'")
print(f"{res['Sample'].nunique()} resection specimens")

# %% [markdown]
# ### 1. Association with non-response (NR vs pCR at resection)
#
# Patient-level density, 8 NR versus 8 pCR.

# %%
rows = []
for key, pop in POPS.items():
    d = res[res["population"] == pop].set_index("Patient")
    v = np.log10(d["density_per_mm2"] + 1)
    resp = d["Response"]
    sel = resp.isin(["NR", "pCR"])
    y = (resp[sel] == "NR").astype(int)
    rows.append(dict(population=key,
                     AUC=roc_auc_score(y, v[sel]),
                     P=stats.ttest_ind(v[sel][y == 1], v[sel][y == 0],
                                       equal_var=False).pvalue,
                     mean_NR=d.loc[resp == "NR", "density_per_mm2"].mean(),
                     mean_pCR=d.loc[resp == "pCR", "density_per_mm2"].mean()))
claim1 = pd.DataFrame(rows).set_index("population")
claim1.round(4)

# %% [markdown]
# ### 2. Tumour adjacency
#
# Fraction of the population within 30 um of a residual tumour cell, compared with
# all CAFs of the same section (paired test over the NR resections).
# `enrichment` = adjacency rate of the population / adjacency rate of all CAFs.
# pCR CAF (PI16+) and `other_CAF` are included as controls.

# %%
nr_adj = adjc.query("Response == 'NR'")
w = nr_adj.pivot_table(index="Sample", columns="population",
                       values="frac_within_30um")
rows = []
for key in POPS:
    if key not in w.columns:
        continue
    d = w[[key, "all_CAF"]].dropna()
    rows.append(dict(population=key, n=len(d),
                     frac_within_30um=d[key].mean(),
                     frac_allCAF=d["all_CAF"].mean(),
                     enrichment=d[key].mean() / d["all_CAF"].mean(),
                     P=stats.ttest_rel(d[key], d["all_CAF"]).pvalue,
                     n_higher=int((d[key] > d["all_CAF"]).sum())))
# reference populations for context
for key in ["pCR_CAF", "other_CAF"]:
    d = w[[key, "all_CAF"]].dropna()
    rows.append(dict(population=key, n=len(d),
                     frac_within_30um=d[key].mean(),
                     frac_allCAF=d["all_CAF"].mean(),
                     enrichment=d[key].mean() / d["all_CAF"].mean(),
                     P=stats.ttest_rel(d[key], d["all_CAF"]).pvalue,
                     n_higher=int((d[key] > d["all_CAF"]).sum())))
claim2 = pd.DataFrame(rows).set_index("population")
claim2.round(4)

# %% [markdown]
# ### 3. EMT of adjacent tumour cells
#
# Steepness of the EMT gradient against distance from each population (from
# `nb_r1_06_distance_emt.py`), for the full Hallmark set and for
# `EMT_tumor_intrinsic` (genes expressed by CAFs removed). `delta_SD` is the
# difference between the nearest and the farthest stratum in SD units.

# %%
claim3 = grad[grad["pathway"].isin(["Epithelial Mesenchymal Transition",
                                    "EMT_tumor_intrinsic"])].pivot(
    index="reference", columns="pathway", values=["delta_SD", "p"])
claim3 = claim3.reindex([k for k in POPS if k in claim3.index])
claim3.round(4)

# %% [markdown]
# ### 4. Relapse
#
# Continuous Cox model for relapse-free survival (patient level) and log-rank test
# with the Youden cut-off convention of Fig. 5i.

# %%
rows = []
for key, pop in POPS.items():
    d = res[res["population"] == pop].set_index("Patient")
    v = np.log10(d["density_per_mm2"] + 1)
    cl = clinical.reindex(d.index)
    dd = pd.DataFrame({"z": (v - v.mean()) / v.std(ddof=1),
                       "T": cl["DFS_month"], "E": cl["DFS_event"]}).dropna()
    cox = CoxPHFitter().fit(dd, "T", "E")
    n = d["n_cells"].to_numpy()
    fpr, tpr, thr = roc_curve(cl["DFS_event"], n)
    cut = thr[int(np.argmax(tpr - fpr))]
    hi = n > cut
    p_lr = logrank_test(cl["DFS_month"][hi], cl["DFS_month"][~hi],
                        cl["DFS_event"][hi], cl["DFS_event"][~hi]).p_value
    rows.append(dict(population=key,
                     cox_HR=float(np.exp(cox.params_["z"])),
                     cox_P=float(cox.summary.loc["z", "p"]),
                     C_index=cox.concordance_index_,
                     logrank_P_youden=p_lr))
claim4 = pd.DataFrame(rows).set_index("population")
claim4.round(4)

# %% [markdown]
# ### The four associations side by side
#
# Writes `R3-2_decomposition`.

# %%
summary = pd.DataFrame({
    "non-response (AUC)": claim1["AUC"],
    "non-response (P)": claim1["P"],
    "tumour adjacency (enrichment)": claim2["enrichment"],
    "tumour adjacency (P)": claim2["P"],
    "EMT gradient (SD)": claim3[("delta_SD", "EMT_tumor_intrinsic")],
    "EMT gradient (P)": claim3[("p", "EMT_tumor_intrinsic")],
    "relapse (Cox HR)": claim4["cox_HR"],
    "relapse (P)": claim4["cox_P"],
}).loc[list(POPS)]
summary.round(4)

# %%
fig, axes = plt.subplots(1, 4, figsize=(19, 4.6))
panels = [("non-response (AUC)", "non-response (P)", "AUC (NR vs pCR)", 0.5),
          ("tumour adjacency (enrichment)", "tumour adjacency (P)",
           "enrichment vs all CAF", 1.0),
          ("EMT gradient (SD)", "EMT gradient (P)",
           "EMT gradient (SD units)", 0.0),
          ("relapse (Cox HR)", "relapse (P)", "Cox hazard ratio", 1.0)]
order = list(POPS)[::-1]
for ax, (vcol, pcol, xlabel, ref) in zip(axes, panels):
    vals = summary.loc[order, vcol]
    ps = summary.loc[order, pcol]
    colors = ["#d62728" if i == "POSTN_CAF" else
              ("#7f7f7f" if i == "EpiCAF_boundary" else "0.6") for i in order]
    ax.barh([LABEL[i] for i in order], vals, color=colors)
    ax.axvline(ref, ls="--", color="k", lw=1)
    for j, (v, p) in enumerate(zip(vals, ps)):
        ax.text(v, j, f"  P={p:.3f}", va="center", fontsize=9)
    ax.set_xlabel(xlabel, fontsize=11)
    if ax is not axes[0]:
        ax.set_yticklabels([])
fig.suptitle("Decomposition of the NR CAF definition across the four claims "
             "(R3-2)", y=1.04, fontsize=15)
sns.despine(fig)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "R3-2_decomposition.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R3-2_decomposition.png"), bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Boundary populations (R3-3)
#
# For every subcluster, `r3_03_compute_boundary_qc.py` computes (i) the fraction of
# cells positive for two or more lineages and (ii) the number of transcripts per
# cell; boundary clusters are compared with single-lineage clusters. The 5,001-gene
# panel lacks COL1A1/COL1A2/DCN/LUM/ACTA2/VIM/PTPRC, so the lineage scores are built
# from the available substitute genes (see the script). Writes `R3-3_boundary_qc`;
# the last cell writes the `R3-2_*.csv` tables.

# %%
qc_show = qc[["n_cells", "total_counts", "n_genes", "score_epithelial",
              "score_fibroblast", "score_myeloid", "score_tcell",
              "frac_multi_lineage", "frac_epi_and_fib", "is_boundary"]]
qc_show.round(3).head(20)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, col, xlabel in zip(
        axes, ["frac_multi_lineage", "total_counts"],
        ["fraction of cells positive for ≥2 lineages",
         "mean transcripts per cell"]):
    for is_b, color, label in ((False, "0.65", "single-lineage clusters"),
                               (True, "#d62728", "boundary clusters")):
        v = qc.loc[qc["is_boundary"] == is_b, col]
        ax.scatter(v, np.random.default_rng(0).normal(int(is_b), 0.06, len(v)),
                   color=color, s=60, alpha=0.85, label=label)
    key_pops = ["c3_POSTN+_CAF", "c0_Epi_CAF_boundary", "Tumor"]
    for p in key_pops:
        if p in qc.index:
            ax.annotate(p, (qc.loc[p, col], int(qc.loc[p, "is_boundary"])),
                        fontsize=9, xytext=(4, 8), textcoords="offset points")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["single\nlineage", "boundary"])
    ax.set_xlabel(xlabel, fontsize=12)
axes[0].legend(fontsize=10, loc="lower right")
fig.suptitle("Do the boundary clusters look like doublets or merged segments?",
             y=1.03, fontsize=14)
sns.despine(fig)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "R3-3_boundary_qc.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R3-3_boundary_qc.png"), bbox_inches="tight")
plt.show()

b = qc[qc["is_boundary"]]
s = qc[~qc["is_boundary"]]
print(f"multi-lineage fraction: boundary {b['frac_multi_lineage'].mean():.3f} "
      f"vs single-lineage {s['frac_multi_lineage'].mean():.3f}  "
      f"(P = {stats.mannwhitneyu(b['frac_multi_lineage'], s['frac_multi_lineage']).pvalue:.4f})")
print(f"transcripts per cell:   boundary {b['total_counts'].mean():.1f} "
      f"vs single-lineage {s['total_counts'].mean():.1f}  "
      f"(P = {stats.mannwhitneyu(b['total_counts'], s['total_counts']).pvalue:.4f})")

# %%
claim1.to_csv(os.path.join(RESULTS_DIR, "R3-2_claim1_nonresponse.csv"))
claim2.to_csv(os.path.join(RESULTS_DIR, "R3-2_claim2_adjacency.csv"))
claim4.to_csv(os.path.join(RESULTS_DIR, "R3-2_claim4_relapse.csv"))
summary.to_csv(os.path.join(RESULTS_DIR, "R3-2_summary.csv"))
print("saved")
