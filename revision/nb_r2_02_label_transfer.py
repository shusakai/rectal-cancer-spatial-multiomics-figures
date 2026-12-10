# %% [markdown]
# # R2-2 — Correspondence of the CAF and myeloid subclusters to published CRC cell states
#
# Inputs (`r2_02_label_transfer.py`): `R2-2_scanvi_summary.csv`,
# `R2-2_scanvi_predictions.csv`, `R2-2_pseudobulk_correlation.csv`,
# `R2-2_signature_scores.csv`.
#
# ### References
# | dataset | content |
# |---|---|
# | Pelka et al. 2021, Cell (GSE178341) | CRC stromal and myeloid cell states (CAF taxonomy cS21-cS31) |
# | Lee et al. 2020, Nat Genet (GSE132465 SMC + GSE144735 KUL3) | SPP1+ versus pro-inflammatory macrophage split, myofibroblast label |
#
# ### Three read-outs
# 1. **scANVI label transfer** (scvi-tools) — per-cell predicted reference subtype.
#    Query counts are reconstructed from the log-normalised matrix
#    (`expm1(X) x total_counts / median_total_counts`) before fitting the NB
#    likelihood.
# 2. **Pseudobulk correlation** — subcluster-to-subtype correlation of gene-wise
#    z-scored mean expression over the shared genes; no integration model.
# 3. **Signature scoring** — published myCAF / iCAF / FAP+ CAF / matrix CAF and
#    SPP1+ / C1QC+ / inflammatory macrophage programmes.
#
# ### Panel limitation
# The Xenium panel does not contain SPP1, APOE, C1QA/B/C, S100A8/9, CXCL8, ACTA2,
# COL1A1 or the class-II HLA genes. The apCAF programme is therefore not measurable
# and is omitted. Read-outs 1 and 2 use the reference's own SPP1+ macrophage
# definition over the shared genes.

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

CAF_SUBS = ["c3_POSTN+_CAF", "c4_MMP11+_CAF", "c0_Epi_CAF_boundary",
            "c2_SFRP4+_CAF", "c5_GREM1+_CAF", "c6_CCN1+_CAF", "c14_LIF+_CAF",
            "c1_PI16+_CAF"]
MYE_SUBS = ["c7_OLR1+_Mye", "c0_F13A1+_MΦ", "c4_THBS+_Mye", "c8_CHIT1+_Mye",
            "c12_IL11+_MΦ", "c10_ADAMDEC1+_Mye", "c2_CD1C+_DC", "c9_CXCL5+_DC"]

pred = pd.read_csv(os.path.join(RESULTS_DIR, "R2-2_scanvi_summary.csv"))
corr = pd.read_csv(os.path.join(RESULTS_DIR, "R2-2_pseudobulk_correlation.csv"))
sig = pd.read_csv(os.path.join(RESULTS_DIR, "R2-2_signature_scores.csv"),
                  index_col=0)
percell = pd.read_csv(os.path.join(RESULTS_DIR, "R2-2_scanvi_predictions.csv"))
print(f"{percell['subcluster'].nunique()} query subclusters, "
      f"{len(percell) // percell['reference'].nunique():,} cells per reference")
print("mean scANVI confidence per reference:")
print(percell.groupby("reference")["confidence"].mean().round(3).to_string())

# %% [markdown]
# ## 1. scANVI label transfer
#
# Writes `R2-2_scanvi_CAF` and `R2-2_scanvi_myeloid`.

# %%
def transfer_heatmap(reference: str, subs: list[str], ax, min_frac: float = 0.03):
    d = pred[(pred["reference"] == reference) & (pred["subcluster"].isin(subs))]
    m = d.pivot_table(index="subcluster", columns="pred", values="fraction",
                      fill_value=0.0).reindex([s for s in subs
                                               if s in d["subcluster"].values])
    m = m.loc[:, m.max(axis=0) >= min_frac]
    # order columns by which query subcluster they are the top match for, so the
    # heatmap reads roughly diagonally
    m = m[sorted(m.columns,
                 key=lambda c: (int(np.argmax(m[c].to_numpy())),
                                -float(m[c].max())))]
    sns.heatmap(m, cmap="Blues", vmin=0, vmax=1, annot=True, fmt=".2f",
                annot_kws={"size": 8}, cbar_kws={"label": "fraction of cells"},
                ax=ax)
    ax.set_title(f"scANVI predictions — {reference}", fontsize=13)
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    return m


fig, axes = plt.subplots(2, 1, figsize=(13, 11))
mp = transfer_heatmap("Pelka2021", CAF_SUBS, axes[0])
ml = transfer_heatmap("Lee2020", CAF_SUBS, axes[1])
fig.suptitle("CAF subclusters mapped onto published CRC references", y=1.01,
             fontsize=15)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "R2-2_scanvi_CAF.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R2-2_scanvi_CAF.png"), bbox_inches="tight")
plt.show()

# %%
fig, axes = plt.subplots(2, 1, figsize=(13, 11))
transfer_heatmap("Pelka2021", MYE_SUBS, axes[0])
transfer_heatmap("Lee2020", MYE_SUBS, axes[1])
fig.suptitle("Myeloid subclusters mapped onto published CRC references", y=1.01,
             fontsize=15)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "R2-2_scanvi_myeloid.pdf"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R2-2_scanvi_myeloid.png"),
            bbox_inches="tight")
plt.show()

# %% [markdown]
# ### POSTN+ CAF and OLR1+ myeloid cells

# %%
rows = []
for sub in ["c3_POSTN+_CAF", "c4_MMP11+_CAF", "c1_PI16+_CAF", "c7_OLR1+_Mye"]:
    for ref in pred["reference"].unique():
        d = pred[(pred["reference"] == ref) & (pred["subcluster"] == sub)]
        d = d.sort_values("fraction", ascending=False).head(3)
        rows.append(dict(subcluster=sub, reference=ref,
                         top_assignments="; ".join(
                             f"{r['pred']} ({100 * r['fraction']:.0f}%)"
                             for _, r in d.iterrows())))
pd.DataFrame(rows).style.hide(axis="index") if False else pd.DataFrame(rows)

# %% [markdown]
# ## 2. Pseudobulk correlation (no integration model)
#
# Writes `R2-2_pseudobulk_correlation`.

# %%
fig, axes = plt.subplots(1, 2, figsize=(20, 7))
for ax, ref in zip(axes, ["Pelka2021", "Lee2020"]):
    d = corr[corr["reference"] == ref]
    m = d.pivot(index="subcluster", columns="ref_subtype", values="correlation")
    m = m.reindex([s for s in CAF_SUBS + MYE_SUBS if s in m.index])
    m = m.loc[:, m.max(axis=0) >= 0.2]
    sns.heatmap(m, cmap="RdBu_r", center=0, vmin=-0.6, vmax=0.6,
                cbar_kws={"label": "correlation of z-scored profiles"}, ax=ax)
    ax.set_title(ref, fontsize=13)
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.setp(ax.get_xticklabels(), rotation=90, fontsize=8)
fig.suptitle("Pseudobulk correspondence between our subclusters and the "
             "reference subtypes", y=1.02, fontsize=15)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "R2-2_pseudobulk_correlation.pdf"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R2-2_pseudobulk_correlation.png"),
            bbox_inches="tight")
plt.show()

# %%
best = (corr.sort_values("correlation", ascending=False)
        .groupby(["reference", "subcluster"], observed=True).head(2)
        .sort_values(["reference", "subcluster", "correlation"],
                     ascending=[True, True, False]))
best[best["subcluster"].isin(CAF_SUBS + MYE_SUBS)].round(3)

# %% [markdown]
# ## 3. Signature scores of published programmes
#
# `scanpy.tl.score_genes` is computed per cell and averaged within each subcluster.
# The score is the mean expression of the signature genes minus the mean expression
# of an expression-matched control gene set (`random_state=0`). The heat-map colour
# is the z-score across subclusters; the number in each cell is the raw score.
# Writes `R2-2_signatures`.
#
# The gene lists collect widely used marker genes of each programme, restricted to
# the genes on the Xenium panel:
#
# | programme | source |
# |---|---|
# | `myCAF` / `iCAF` | Öhlund et al., J Exp Med 2017; Elyada et al., Cancer Discov 2019 |
# | `FAP_CAF` | Costa et al., Cancer Cell 2018; Kieffer et al., Cancer Discov 2020 |
# | `matrix_CAF` | Kieffer et al., Cancer Discov 2020; Cords et al., Nat Commun 2023 |
# | `SPP1_Mac` / `C1QC_Mac` / `Inflammatory_Mac` | Zhang et al., Cell 2020 |
#
# The `SPP1_Mac` list does not contain SPP1 itself (not on the panel). The gene sets
# are defined in `r2_02_label_transfer.py` (`SIGNATURES`) and exported as a table by
# `make_supp_table3.py`.

# %%
cols = [c for c in sig.columns if c != "n_cells"]
m = sig.loc[[s for s in CAF_SUBS + MYE_SUBS if s in sig.index], cols]
z = (m - m.mean()) / m.std(ddof=0)
# NOTE: keep the canvas small. Enlarging figsize together with the font sizes
# leaves the text the same size *relative to the plot*, which is what the
# reader actually sees once the image is scaled to the page.
fig, ax = plt.subplots(figsize=(11, 8.5))
sns.heatmap(z, cmap="RdBu_r", center=0, annot=m.round(2), fmt="",
            annot_kws={"size": 15},
            cbar_kws={"label": "z-score across subclusters"}, ax=ax)
ax.set_title("Published programmes scored on the Xenium panel\n"
             "(annotations are the raw scores)", fontsize=20)
ax.set_xlabel("")
ax.set_ylabel("")
plt.setp(ax.get_xticklabels(), rotation=35, ha="right", fontsize=19)
plt.setp(ax.get_yticklabels(), fontsize=19)
cbar = ax.collections[0].colorbar
cbar.ax.tick_params(labelsize=15)
cbar.set_label("z-score across subclusters", fontsize=17)
fig.savefig(os.path.join(FIGURES_DIR, "R2-2_signatures.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R2-2_signatures.png"), bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Consensus across the three methods
#
# Writes `R2-2_consensus.csv`.

# %%
def consensus(sub: str) -> dict:
    out = {"subcluster": sub}
    for ref in ["Pelka2021", "Lee2020"]:
        p = pred[(pred["reference"] == ref) & (pred["subcluster"] == sub)]
        c = corr[(corr["reference"] == ref) & (corr["subcluster"] == sub)]
        if len(p):
            top = p.sort_values("fraction", ascending=False).iloc[0]
            out[f"{ref}_scANVI"] = f"{top['pred']} ({100 * top['fraction']:.0f}%)"
        if len(c):
            topc = c.sort_values("correlation", ascending=False).iloc[0]
            out[f"{ref}_corr"] = f"{topc['ref_subtype']} ({topc['correlation']:.2f})"
    if sub in sig.index:
        s = sig.loc[sub, cols]
        out["top_signature"] = f"{s.idxmax()} ({s.max():.2f})"
    return out


cons = pd.DataFrame([consensus(s) for s in CAF_SUBS + MYE_SUBS])
cons.to_csv(os.path.join(RESULTS_DIR, "R2-2_consensus.csv"), index=False)
cons
