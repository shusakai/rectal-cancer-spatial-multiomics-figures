# %% [markdown]
# # R1-3 — Systematic comparison of candidate NR-CAF markers
#
# Inputs: `xenium_marker_metrics.csv`, `xenium_compartment_fraction.csv`,
# `xenium_patient_caf_expression.csv` (`r1_03_compute_xenium_markers.py`) and the
# Visium HD statistics `R1-1_statsA_marker_distance.csv`, `R1-1_statsB_NR_vs_pCR.csv`
# (`nb_r1_01_visiumhd_validation.py`).
#
# ### Design
# Every candidate is scored on six pre-specified criteria rather than on differential
# expression alone:
#
# | criterion | question | source |
# |---|---|---|
# | **C1** effect size, NR CAF vs pCR CAF | is the gene enriched in the NR CAF state? | Xenium |
# | **C2** cell-type specificity (AUROC NR CAF vs all other cells) | can the gene serve as a marker of the population? | Xenium |
# | **C3** fraction of tissue signal contributed by NR CAFs | how much of a bulk measurement reflects NR CAFs? | Xenium |
# | **C4** patient-level NR vs pCR discrimination (CAF-restricted) | does it separate patients, not just cells? | Xenium |
# | **C5** tumour-proximity gradient | is it spatially organised around residual tumour? | Visium HD |
# | **C6** replication of the NR vs pCR difference | does it reproduce on a second platform? | Visium HD |

# %%
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.abspath("."))
from _xenium_common import FIGURES_DIR, RESULTS_DIR, load_clinical

sns.set_theme(style="ticks", context="talk")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["pdf.fonttype"] = 42

CANDIDATES = ["POSTN", "MMP11", "WNT5A", "COL10A1", "COL5A1", "SULF1",
              "MMP14", "COL4A1", "TNFSF4"]
CONTROLS = ["PI16", "SFRP1", "CXCL12"]
ALL_GENES = CANDIDATES + CONTROLS

metrics = pd.read_csv(os.path.join(RESULTS_DIR, "xenium_marker_metrics.csv"),
                      index_col="gene")
comp = pd.read_csv(os.path.join(RESULTS_DIR, "xenium_compartment_fraction.csv"),
                   index_col="gene")
pat = pd.read_csv(os.path.join(RESULTS_DIR, "xenium_patient_caf_expression.csv"),
                  index_col=["Sample", "subset"])
clinical = load_clinical()
print(metrics.shape, comp.shape, pat.shape)

# %% [markdown]
# ### C1-C2: differential expression and cell-type specificity (Xenium)

# %%
tab = metrics.loc[ALL_GENES, [
    "mean_NRCAF", "mean_pCRCAF", "log2FC_NRCAF_vs_pCRCAF",
    "AUROC_NRCAF_vs_pCRCAF", "AUROC_NRCAF_vs_rest",
    "frac_NRCAF", "frac_pCRCAF", "AUROC_POSTNCAF_vs_rest"]].copy()
tab.sort_values("AUROC_NRCAF_vs_rest", ascending=False).round(3)

# %% [markdown]
# ### C3: fraction of the tissue signal contributed by each compartment
#
# For each gene, the fraction of its total transcript signal in NR resection
# specimens that is contributed by each compartment. Writes
# `R1-3_compartment_fraction`.

# %%
comp_cols = ["NR_CAF", "other_CAF", "Tumor", "Myeloid", "T_cell"]
cf = comp.loc[ALL_GENES, comp_cols]
cf["POSTN_CAF_only"] = comp.loc[ALL_GENES, "POSTN_CAF"]
cf_show = cf.sort_values("NR_CAF", ascending=False)
cf_show.round(3)

# %%
fig, ax = plt.subplots(figsize=(11, 5.5))
plot = cf_show[comp_cols]
bottom = np.zeros(len(plot))
colors = {"NR_CAF": "#d62728", "other_CAF": "#ff9896", "Tumor": "#7f7f7f",
          "Myeloid": "#2ca02c", "T_cell": "#1f77b4"}
for c in comp_cols:
    ax.bar(plot.index, plot[c], bottom=bottom, label=c.replace("_", " "),
           color=colors[c])
    bottom += plot[c].to_numpy()
ax.set_ylabel("fraction of tissue signal")
ax.set_title("Which compartment produces each marker?\n"
             "(NR resection specimens, Xenium)", fontsize=14)
ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=11)
plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
for lbl in ax.get_xticklabels():
    if lbl.get_text() in CONTROLS:
        lbl.set_color("#1f77b4")
sns.despine(fig)
fig.savefig(os.path.join(FIGURES_DIR, "R1-3_compartment_fraction.pdf"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R1-3_compartment_fraction.png"),
            bbox_inches="tight")
plt.show()

# %% [markdown]
# ### C4: patient-level discrimination from CAF-restricted expression (Xenium)
#
# Mean expression within all CAFs of a resection specimen, one value per patient.

# %%
caf = pat.xs("all_CAF", level="subset")
caf.index = [s.split("_")[0] for s in caf.index]
caf = caf.join(clinical[["Response", "DFS_month", "DFS_event"]])
sub = caf[caf["Response"].isin(["NR", "pCR"])]
y = (sub["Response"] == "NR").astype(int).to_numpy()

rows = []
for g in ALL_GENES:
    v = sub[g].to_numpy()
    t, p = stats.ttest_ind(v[y == 1], v[y == 0], equal_var=False)
    rows.append(dict(gene=g, AUC_patient=roc_auc_score(y, v), p_patient=p,
                     mean_NR=v[y == 1].mean(), mean_pCR=v[y == 0].mean()))
c4 = pd.DataFrame(rows).set_index("gene")
c4.round(3)

# %% [markdown]
# ### C5-C6: Visium HD
#
# Statistics written by `nb_r1_01_visiumhd_validation.py`.

# %%
vA = pd.read_csv(os.path.join(RESULTS_DIR, "R1-1_statsA_marker_distance.csv"),
                 index_col="gene")
vB = pd.read_csv(os.path.join(RESULTS_DIR, "R1-1_statsB_NR_vs_pCR.csv"),
                 index_col="gene")

# scale-free version of the gradient: log2 ratio of nearest to farthest stratum
vA["log2_near_over_far"] = np.log2((np.expm1(vA["near"]) + 1e-3) /
                                   (np.expm1(vA["far"]) + 1e-3))
v = pd.DataFrame({
    "VIS_gradient_log2": vA["log2_near_over_far"],
    "VIS_gradient_p": vA["p_paired"],
    "VIS_monotonic_n": vA["n_monotonic"],
    "VIS_NRvspCR_p": vB["p_NR_vs_pCR"],
    "VIS_NRvspCR_log2FC": vB["log2FC_NR_vs_pCR"],
}).loc[ALL_GENES]
v.round(3)

# %% [markdown]
# ### Composite ranking
#
# Each criterion is converted to a rank across the candidates (controls are excluded
# from the ranking and shown separately for reference). Writes
# `R1-3_marker_ranking`.

# %%
S = pd.DataFrame(index=CANDIDATES)
S["C1 DE effect (AUROC NR vs pCR CAF)"] = tab.loc[CANDIDATES, "AUROC_NRCAF_vs_pCRCAF"]
S["C2 specificity (AUROC vs all cells)"] = tab.loc[CANDIDATES, "AUROC_NRCAF_vs_rest"]
S["C3 NR-CAF share of tissue signal"] = cf.loc[CANDIDATES, "NR_CAF"]
S["C4 patient AUC (Xenium)"] = c4.loc[CANDIDATES, "AUC_patient"]
S["C5 tumour-proximity gradient (Visium)"] = v.loc[CANDIDATES, "VIS_gradient_log2"]
S["C6 NR vs pCR replication (Visium, -log10 P)"] = -np.log10(
    v.loc[CANDIDATES, "VIS_NRvspCR_p"])

ranks = S.rank(ascending=False)
S["mean rank"] = ranks.mean(axis=1)
S = S.sort_values("mean rank")
S.round(3)

# %%
z = (S.drop(columns="mean rank") - S.drop(columns="mean rank").mean()) / \
    S.drop(columns="mean rank").std(ddof=0)
fig, ax = plt.subplots(figsize=(10.5, 5.5))
sns.heatmap(z.loc[S.index], annot=S.drop(columns="mean rank").loc[S.index].round(2),
            fmt="", cmap="RdBu_r", center=0,
            cbar_kws={"label": "z-score across candidates"}, ax=ax)
ax.set_title("Systematic comparison of candidate NR-CAF markers\n"
             "(rows ordered by mean rank across the six criteria)", fontsize=14)
ax.set_ylabel("")
plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=10)
fig.savefig(os.path.join(FIGURES_DIR, "R1-3_marker_ranking.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R1-3_marker_ranking.png"), bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Relapse-free survival in the study cohort, per candidate
#
# Section-level pseudobulk (all cells of the resection specimen), median split,
# log-rank test. The last cell writes the `R1-3_*.csv` tables.

# %%
from lifelines import CoxPHFitter  # noqa: E402
from lifelines.statistics import logrank_test  # noqa: E402

allcell = pat.xs("all_cells", level="subset")
allcell.index = [s.split("_")[0] for s in allcell.index]
sur = allcell.join(clinical[["DFS_month", "DFS_event", "Response"]]).dropna(
    subset=["DFS_month"])

rows = []
for g in ALL_GENES:
    hi = sur[g] > sur[g].median()
    lr = logrank_test(sur.loc[hi, "DFS_month"], sur.loc[~hi, "DFS_month"],
                      sur.loc[hi, "DFS_event"], sur.loc[~hi, "DFS_event"])
    d = sur[[g, "DFS_month", "DFS_event"]].copy()
    d[g] = (d[g] - d[g].mean()) / d[g].std(ddof=1)
    cox = CoxPHFitter().fit(d, "DFS_month", "DFS_event")
    rows.append(dict(gene=g, logrank_p=lr.p_value,
                     cox_HR=float(np.exp(cox.params_[g])),
                     cox_p=float(cox.summary.loc[g, "p"])))
sv = pd.DataFrame(rows).set_index("gene")
sv.sort_values("cox_p").round(4)

# %%
final = S.join(sv[["cox_HR", "cox_p"]]).join(v)
final.to_csv(os.path.join(RESULTS_DIR, "R1-3_marker_comparison.csv"))
tab.to_csv(os.path.join(RESULTS_DIR, "R1-3_xenium_de_metrics.csv"))
cf.to_csv(os.path.join(RESULTS_DIR, "R1-3_compartment_fraction.csv"))
c4.to_csv(os.path.join(RESULTS_DIR, "R1-3_patient_level_auc.csv"))
sv.to_csv(os.path.join(RESULTS_DIR, "R1-3_survival_per_marker.csv"))
final.round(3)
