# %% [markdown]
# # R1-1 / R3-7 — Visium HD: NR CAF markers and EMT programmes
#
# Figures and statistics of the Visium HD analyses. Every input is a table written
# by one of the compute scripts, which have to be run first:
#
# | script | tables read here |
# |---|---|
# | `r1_01_compute_visiumhd.py` | `visiumhd_A_dist_stroma.csv`, `visiumhd_B_pseudobulk_stroma.csv`, `visiumhd_C_emt_gradient.csv`, `visiumhd_D_matched_boundary.csv` |
# | `r1_01b_annotation_qc.py` | `R1-1b_umap.csv`, `R1-1b_dotplot.csv`, `R1-1b_spatial_<section>.csv`, `R1-1b_composition.csv` |
# | `r1_01c_marker_spatial.py` | `R1-1c_markers_<section>.csv`, `R1-1c_marker_summary.csv` |
# | `r1_01d_he_overlay.py` | `R1-1d_he_<section>.csv`, `R1-1d_he_<section>.png`, `R1-1d_he_scalefactors.csv` |
# | `r1_01e_boundary_sensitivity.py` | `R1-1e_boundary_counts.csv`, `R1-1e_boundary_thresholds.csv` |
#
# Figures are written to `<out_dir>/revision/figures`, statistics tables to
# `<out_dir>/revision/results`.

# %%
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

sys.path.insert(0, os.path.abspath("."))
from _visium_common import FIGURES_DIR, RESULTS_DIR

sns.set_theme(style="ticks", context="talk")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

# distance strata actually populated: two distinct 16 um bins are >= 16 um apart,
# so the 0-16 um stratum is empty by construction and is dropped.
DIST_ORDER = ["16-32", "32-64", "64-128", ">128"]
DIST_MID = {"16-32": 24.0, "32-64": 48.0, "64-128": 96.0, ">128": 192.0}

A = pd.read_csv(os.path.join(RESULTS_DIR, "visiumhd_A_dist_stroma.csv"))
B = pd.read_csv(os.path.join(RESULTS_DIR, "visiumhd_B_pseudobulk_stroma.csv"))
C = pd.read_csv(os.path.join(RESULTS_DIR, "visiumhd_C_emt_gradient.csv"))
for df in (A, C):
    df["dist_um"] = pd.Categorical(df["dist_um"], DIST_ORDER, ordered=True)
print(f"A {A.shape}   B {B.shape}   C {C.shape}")


# %%
def trend_stats(wide: pd.DataFrame) -> dict:
    """Patient-level trend across distance strata.

    * per-sample Spearman rho of value vs distance, tested against 0 (one-sample t)
    * paired t-test / Wilcoxon of the nearest vs the farthest stratum
    """
    wide = wide[DIST_ORDER].dropna()
    mids = np.array([DIST_MID[d] for d in DIST_ORDER])
    rho = np.array([stats.spearmanr(mids, row)[0] for row in wide.to_numpy()])
    t_rho, p_rho = stats.ttest_1samp(rho, 0.0)
    near, far = wide[DIST_ORDER[0]].to_numpy(), wide[DIST_ORDER[-1]].to_numpy()
    t_pair, p_pair = stats.ttest_rel(near, far)
    try:
        p_wil = stats.wilcoxon(near, far).pvalue
    except ValueError:
        p_wil = np.nan
    return dict(n=len(wide), mean_rho=rho.mean(), p_rho=p_rho,
                near=near.mean(), far=far.mean(),
                delta=near.mean() - far.mean(), p_paired=p_pair,
                p_wilcoxon=p_wil, n_monotonic=int((rho == -1).sum()))


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR."""
    p = np.asarray(p, float)
    ok = ~np.isnan(p)
    q = np.full_like(p, np.nan)
    pv = p[ok]
    order = np.argsort(pv)
    n = len(pv)
    adj = pv[order] * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(adj, 0, 1)
    q[ok] = out
    return q


# %% [markdown]
# ## 0. Bin annotation
#
# All analyses below depend on `obs['strict_group']`, which is built in two steps:
#
# 1. epithelial or not: graph-based clustering of all bins; clusters are called
#    epithelial from keratin / EPCAM expression (`obs['is_epithelial']`);
# 2. tumour or normal epithelium: epithelial bins are classified with SPATNIC v0.1.1
#    (`obs['spatnic_pred']`) into `Epi-Tumor`, `Epi-Normal` and `Epi-Ambiguous`.
#
# "Stroma" in this notebook means `Non-epithelial`. It is a compartment rather than a
# cell type (fibroblasts, immune cells, endothelium, smooth muscle), because a 16 um
# bin is smaller than most cells. The three checks below are computed by
# `r1_01b_annotation_qc.py`.

# %%
comp = pd.read_csv(os.path.join(RESULTS_DIR, "R1-1b_composition.csv"))
umap = pd.read_csv(os.path.join(RESULTS_DIR, "R1-1b_umap.csv"), index_col=0)
dot = pd.read_csv(os.path.join(RESULTS_DIR, "R1-1b_dotplot.csv"))

GROUP_ORDER = ["Epi-Tumor", "Epi-Normal", "Epi-Ambiguous", "Non-epithelial"]
GROUP_COL = {"Epi-Tumor": "#c0392b", "Epi-Normal": "#27ae60",
             "Epi-Ambiguous": "#f0ad4e", "Non-epithelial": "#5a6b7d"}

tot = comp[GROUP_ORDER].sum()
print("bins per annotation, whole cohort:")
print((tot.to_frame("bins").assign(pct=(100 * tot / tot.sum()).round(1))))
print(f"\n{len(comp)} sections; embedding subsample = {len(umap):,} bins")
comp.head(8)

# %% [markdown]
# ### 0a. UMAP
#
# Stratified subsample of 3,000 bins per section, embedded from expression only:
# highly variable genes, PCA (50 PCs), Harmony across sections, UMAP. The annotation
# is not used to build the embedding. Writes `R1-1_E1_umap_annotation`.

# %%
markers_show = [g for g in ("EPCAM", "COL1A1", "PTPRC", "PECAM1", "POSTN")
                if g in umap.columns]
NCOL = max(4, len(markers_show))
fig, axes = plt.subplots(2, NCOL, figsize=(4.7 * NCOL, 9))
sub = umap.sample(frac=1.0, random_state=0)          # avoid draw-order artefacts

ax = axes[0, 0]
for g in GROUP_ORDER:
    s = sub[sub.strict_group == g]
    ax.scatter(s.UMAP1, s.UMAP2, s=0.6, lw=0, alpha=0.5,
               color=GROUP_COL[g], label=f"{g} ({len(s):,})", rasterized=True)
ax.legend(markerscale=12, fontsize=8, loc="best", frameon=False)
ax.set_title("strict_group", fontweight="bold", fontsize=11)

ax = axes[0, 1]
cl = sub.graphclust.astype(str)
cats = sorted(cl.unique(), key=lambda v: int(v) if v.isdigit() else 99)
cmap = plt.get_cmap("tab20")
for i, c in enumerate(cats):
    s = sub[cl == c]
    ax.scatter(s.UMAP1, s.UMAP2, s=0.6, lw=0, alpha=0.5,
               color=cmap(i % 20), rasterized=True)
ax.set_title(f"graph clusters (n = {len(cats)})", fontweight="bold",
             fontsize=11)

ax = axes[0, 2]
sc_ = ax.scatter(sub.UMAP1, sub.UMAP2, s=0.6, lw=0, alpha=0.5,
                 c=sub.Sample.astype("category").cat.codes, cmap="gist_ncar",
                 rasterized=True)
ax.set_title("section (52), Harmony-corrected", fontweight="bold",
             fontsize=11)

ax = axes[0, 3]
sp = sub.spatnic_pred.astype(str)
for lab, col in (("Tumor", "#c0392b"), ("Normal", "#27ae60")):
    s = sub[sp == lab]
    ax.scatter(s.UMAP1, s.UMAP2, s=0.6, lw=0, alpha=0.5, color=col,
               label=lab, rasterized=True)
ax.legend(markerscale=12, fontsize=9, frameon=False)
ax.set_title("SPATNIC v0.1.1 call", fontweight="bold", fontsize=11)

for k, g in enumerate(markers_show):
    ax = axes[1, k]
    o = sub.sort_values(g)
    # sparse markers have a long right tail; clip at the 99th percentile of the
    # detected bins so the panel shows where the gene is, not one outlier bin
    hi = np.percentile(o.loc[o[g] > 0, g], 99) if (o[g] > 0).any() else 1.0
    im = ax.scatter(o.UMAP1, o.UMAP2, s=0.6, lw=0, c=o[g], cmap="viridis",
                    vmin=0, vmax=max(hi, 1e-6), rasterized=True)
    ax.set_title(f"{g}  (detected in {100 * (o[g] > 0).mean():.0f}% of bins)",
                 style="italic", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.7)
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
for k in range(len(markers_show), NCOL):      # unused marker slots
    axes[1, k].set_visible(False)
for k in range(4, NCOL):                      # unused annotation slots
    axes[0, k].set_visible(False)
fig.suptitle("Visium HD bin annotation — transcriptome-only embedding",
             fontweight="bold")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIGURES_DIR, f"R1-1_E1_umap_annotation.{ext}"),
                bbox_inches="tight")
print("wrote R1-1_E1_umap_annotation")

# %% [markdown]
# ### 0b. Dot plot of lineage markers
#
# Colour = mean log-normalised expression, z-scored per gene across the four groups;
# dot size = detection rate. Computed on all bins. Writes `R1-1_E2_dotplot`.

# %%
LIN_ORDER = ["Epithelium", "Fibroblast", "NR CAF", "pCR CAF", "Immune",
             "Endothelium", "Smooth muscle"]
d = dot[dot.group.isin(GROUP_ORDER)].copy()
d["z"] = d.groupby("gene")["mean_expr"].transform(
    lambda v: (v - v.mean()) / (v.std() if v.std() else 1))
genes = [g for lin in LIN_ORDER
         for g in d[d.lineage == lin].gene.drop_duplicates()]
gx = {g: i for i, g in enumerate(genes)}
gy = {g: i for i, g in enumerate(GROUP_ORDER[::-1])}

fig, ax = plt.subplots(figsize=(0.42 * len(genes) + 3, 3.6))
sctr = ax.scatter([gx[g] for g in d.gene], [gy[g] for g in d.group],
                  s=d.frac_expr * 330, c=d.z, cmap="RdBu_r",
                  vmin=-1.6, vmax=1.6, edgecolor="none")
ax.set_xticks(range(len(genes)))
ax.set_xticklabels(genes, rotation=90, style="italic", fontsize=9)
ax.set_yticks(range(len(GROUP_ORDER)))
ax.set_yticklabels(GROUP_ORDER[::-1], fontsize=10)
# lineage separators
edges, run = [], 0
for lin in LIN_ORDER:
    run += d[d.lineage == lin].gene.nunique()
    edges.append(run - 0.5)
for e in edges[:-1]:
    ax.axvline(e, color="0.75", lw=0.8)
for lin, e in zip(LIN_ORDER, edges):
    n = d[d.lineage == lin].gene.nunique()
    ax.text(e - n / 2, len(GROUP_ORDER) - 0.35, lin, ha="center", fontsize=8.5,
            color="0.3")
ax.set_ylim(-0.6, len(GROUP_ORDER) - 0.1)
cb = fig.colorbar(sctr, ax=ax, shrink=0.8, pad=0.02)
cb.set_label("mean expression (z per gene)", fontsize=9)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
h = [plt.scatter([], [], s=f * 330, color="0.5") for f in (0.25, 0.5, 0.75)]
ax.legend(h, ["25%", "50%", "75%"], title="detected", loc="upper left",
          bbox_to_anchor=(1.16, 1.0), frameon=False, fontsize=8,
          title_fontsize=8)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIGURES_DIR, f"R1-1_E2_dotplot.{ext}"),
                bbox_inches="tight")
print("wrote R1-1_E2_dotplot")

# %% [markdown]
# ### 0c. Spatial distribution of the annotation in one section
#
# Writes `R1-1_E3_spatial_annotation`.

# %%
SP_SAMPLE = "Pt-4_Resection"
sp = pd.read_csv(os.path.join(RESULTS_DIR, f"R1-1b_spatial_{SP_SAMPLE}.csv"),
                 index_col=0)
print(f"{SP_SAMPLE}: {len(sp):,} bins")

fig, axes = plt.subplots(1, 2, figsize=(15, 7.2))
ax = axes[0]
for g in GROUP_ORDER:
    s = sp[sp.strict_group == g]
    ax.scatter(s.x_um, s.y_um, s=0.35, lw=0, color=GROUP_COL[g],
               label=f"{g} ({len(s):,})", rasterized=True)
ax.legend(markerscale=18, fontsize=8.5, frameon=False, loc="best")
ax.set_title(f"{SP_SAMPLE} — bin annotation", fontweight="bold")

ax = axes[1]
s = sp[sp.strict_group == "Non-epithelial"]
ax.scatter(s.x_um, s.y_um, s=0.35, lw=0, color="0.86", rasterized=True)
t = sp[sp.strict_group == "Epi-Tumor"]
ax.scatter(t.x_um, t.y_um, s=0.35, lw=0, color="#f5b7b1", rasterized=True)
p = sp[sp.is_postn_pos_stroma]
ax.scatter(p.x_um, p.y_um, s=1.6, lw=0, color="#6c3483", rasterized=True)
ax.set_title(f"POSTN⁺ stromal bins (n = {len(p):,}, "
             f"{100 * len(p) / len(s):.1f}% of stroma)", fontweight="bold")
ax.text(0.02, 0.02, "grey = stroma   pink = residual tumour   "
        "purple = POSTN⁺ stroma", transform=ax.transAxes, fontsize=8.5)
for ax in axes:
    ax.set_aspect("equal"); ax.invert_yaxis()
    ax.set_xticks([]); ax.set_yticks([])
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIGURES_DIR, f"R1-1_E3_spatial_annotation.{ext}"),
                bbox_inches="tight")
print("wrote R1-1_E3_spatial_annotation")

# %% [markdown]
# ## A. NR CAF markers versus distance from residual tumour
#
# NR resection specimens only. For every non-epithelial bin the distance to the
# nearest residual-tumour bin is computed, and log-normalised expression is averaged
# per section within distance strata. Writes `R1-1_A_marker_distance_gradient`.

# %%
A_nr = A.query("Response == 'NR' and Timepoint == 'Resection'")
print("samples:", sorted(A_nr["Sample"].unique()))

rows = []
for gene, g in A_nr.groupby("gene"):
    wide = g.pivot(index="Sample", columns="dist_um", values="mean_expr")
    rows.append(dict(gene=gene, **trend_stats(wide)))
statsA = pd.DataFrame(rows).set_index("gene")
statsA["q_paired"] = bh(statsA["p_paired"].to_numpy())
statsA = statsA.sort_values("delta", ascending=False)
statsA.round(4)

# %%
FOCUS = ["POSTN", "MMP11", "WNT5A"]
CONTROL = ["PI16", "SFRP1", "CXCL12"]

fig, axes = plt.subplots(1, 6, figsize=(22, 4.0), sharex=True)
for ax, gene in zip(axes, FOCUS + CONTROL):
    g = A_nr.query("gene == @gene")
    wide = g.pivot(index="Sample", columns="dist_um", values="mean_expr")[DIST_ORDER]
    for s, row in wide.iterrows():
        ax.plot(range(len(DIST_ORDER)), row.to_numpy(), color="0.7", lw=1,
                marker="o", ms=3, zorder=1)
    ax.plot(range(len(DIST_ORDER)), wide.mean().to_numpy(), color="#d62728",
            lw=3, marker="o", ms=8, zorder=2)
    st = statsA.loc[gene]
    ax.set_title(f"{gene}\nP = {st['p_paired']:.1e}", fontsize=14,
                 color="#d62728" if gene in FOCUS else "#1f77b4")
    ax.set_xticks(range(len(DIST_ORDER)))
    ax.set_xticklabels(DIST_ORDER, rotation=45, ha="right", fontsize=11)
    ax.set_xlabel("")
axes[0].set_ylabel("mean log expression\n(stromal bins)", fontsize=13)
fig.suptitle("Visium HD: stromal expression vs distance to residual tumour "
             "(NR resections, n = 8)\nred = NR-CAF markers, blue = pCR-CAF / "
             "normal-fibroblast markers", y=1.14, fontsize=15)
fig.supxlabel("distance to nearest residual-tumour bin (µm)", y=-0.16, fontsize=14)
sns.despine(fig)
fig.savefig(os.path.join(FIGURES_DIR, "R1-1_A_marker_distance_gradient.pdf"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R1-1_A_marker_distance_gradient.png"),
            bbox_inches="tight")
plt.show()

# %% [markdown]
# ## A2. Spatial maps of POSTN, MMP11 and WNT5A
#
# Bins of 16 um are sparse, so each marker is shown both raw and smoothed over the
# stromal neighbourhood (mean of the 40 nearest *stromal* bins). Smoothing is
# restricted to stromal bins so that expression is not averaged across the
# tumour-stroma boundary; raw and smoothed values are both written by
# `r1_01c_marker_spatial.py`.
#
# Sections shown: `Pt-4_Pre` and `Pt-4_Resection` (NR, before and after treatment)
# and `Pt-24_Resection` (pCR). The colour scale of each marker is shared across
# sections.

# %%
SPATIAL_SET = ["Pt-4_Pre", "Pt-4_Resection", "Pt-24_Resection"]
NR3 = ["POSTN", "MMP11", "WNT5A"]
MARKER_ROWS = NR3 + ["PI16"]

mk = {}
for s in SPATIAL_SET + ["Pt-7_Resection", "Pt-1_Resection"]:
    f = os.path.join(RESULTS_DIR, f"R1-1c_markers_{s}.csv")
    if os.path.exists(f):
        mk[s] = pd.read_csv(f, index_col=0)
msum = pd.read_csv(os.path.join(RESULTS_DIR, "R1-1c_marker_summary.csv"))
print("sections loaded:", list(mk))
msum[["Sample", "Response", "Timepoint", "n_tumour", "n_stroma"]
     + [c for c in msum.columns if c.endswith("_stroma_detected")
        and c.split("_")[0] in NR3]].round(4)

# %% [markdown]
# ### A2-1. Marker x section grid
#
# Grey = residual-tumour bins; colour = smoothed expression in stromal bins. The top
# three rows are NR CAF markers; PI16 (pCR-side CAF marker) is shown for contrast.
# Writes `R1-1_G1_marker_spatial_grid`.

# %%
def marker_grid(samples, markers, fname, title):
    # shared scale: 1st–99th percentile of the stromal bins pooled over all sections shown
    lims = {}
    for g in markers:
        v = np.concatenate([mk[s][f"{g}_smooth"].dropna().to_numpy()
                            for s in samples if f"{g}_smooth" in mk[s]])
        lims[g] = (np.percentile(v, 1), np.percentile(v, 99))

    fig, axes = plt.subplots(len(markers), len(samples),
                             figsize=(5.4 * len(samples), 5.0 * len(markers)))
    axes = np.atleast_2d(axes)
    for i, g in enumerate(markers):
        for j, s in enumerate(samples):
            ax = axes[i, j]
            d = mk[s]
            tum = d[d.strict_group == "Epi-Tumor"]
            st = d[d.strict_group == "Non-epithelial"].sort_values(f"{g}_smooth")
            ax.scatter(d.x_um, d.y_um, s=0.25, lw=0, color="0.94",
                       rasterized=True)
            ax.scatter(tum.x_um, tum.y_um, s=0.25, lw=0, color="#9fb3c8",
                       rasterized=True)
            im = ax.scatter(st.x_um, st.y_um, s=0.3, lw=0,
                            c=st[f"{g}_smooth"], cmap="YlOrRd",
                            vmin=lims[g][0], vmax=lims[g][1], rasterized=True)
            ax.set_aspect("equal"); ax.invert_yaxis()
            ax.set_xticks([]); ax.set_yticks([])
            for sp_ in ax.spines.values():
                sp_.set_visible(False)
            if i == 0:
                r = d["Response"].iloc[0]
                t = d["Timepoint"].iloc[0]
                ax.set_title(f"{s}\n{r} / {t}  (tumour bins "
                             f"{len(tum):,})", fontsize=11, fontweight="bold")
            if j == 0:
                ax.set_ylabel(g, fontsize=14, style="italic",
                              fontweight="bold")
            if j == len(samples) - 1:
                fig.colorbar(im, ax=ax, shrink=0.62, label="smoothed expr.")
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGURES_DIR, f"{fname}.{ext}"),
                    bbox_inches="tight")
    plt.show()


marker_grid(SPATIAL_SET, MARKER_ROWS, "R1-1_G1_marker_spatial_grid",
            "Spatial distribution of NR CAF markers\n"
            "(blue-grey = residual tumour, colour = smoothed stromal expression)")

# %% [markdown]
# ### A2-2. Co-localisation of the three markers
#
# For each marker the threshold is the 75th percentile of the stromal bins pooled
# over the displayed sections (one common threshold, not one per section). Each
# stromal bin is coloured by the number of markers above threshold. Writes
# `R1-1_G2_marker_coexpression`.

# %%
COEXPR_SET = [s for s in ["Pt-4_Pre", "Pt-4_Resection", "Pt-7_Resection",
                          "Pt-1_Resection", "Pt-24_Resection"] if s in mk]

# shared threshold (75th percentile of the stromal bins pooled over the sections shown)
thr = {}
for g in NR3:
    v = np.concatenate([mk[s][f"{g}_smooth"].dropna().to_numpy()
                        for s in COEXPR_SET])
    thr[g] = float(np.percentile(v, 75))
print("shared threshold (pooled 75th percentile):",
      {g: round(t, 3) for g, t in thr.items()})

COUNT_COL = ["#eef1f4", "#fcd9a4", "#f08c3c", "#a5281c"]   # 0,1,2,3 markers
cmap_cnt = matplotlib.colors.ListedColormap(COUNT_COL)

fig, axes = plt.subplots(1, len(COEXPR_SET) + 1,
                         figsize=(4.9 * len(COEXPR_SET) + 5, 5.8),
                         gridspec_kw={"width_ratios":
                                      [1] * len(COEXPR_SET) + [0.75]})
triple = []
for ax, s in zip(axes[:-1], COEXPR_SET):
    d = mk[s]
    st = d[d.strict_group == "Non-epithelial"].copy()
    st["n_high"] = sum((st[f"{g}_smooth"] > thr[g]).astype(int) for g in NR3)
    tum = d[d.strict_group == "Epi-Tumor"]
    ax.scatter(d.x_um, d.y_um, s=0.25, lw=0, color="0.97", rasterized=True)
    ax.scatter(tum.x_um, tum.y_um, s=0.25, lw=0, color="#9fb3c8",
               rasterized=True)
    o = st.sort_values("n_high")
    ax.scatter(o.x_um, o.y_um, s=0.3, lw=0, c=o["n_high"], cmap=cmap_cnt,
               vmin=-0.5, vmax=3.5, rasterized=True)
    ax.set_aspect("equal"); ax.invert_yaxis()
    ax.set_xticks([]); ax.set_yticks([])
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    pct3 = 100 * (st["n_high"] == 3).mean()
    triple.append(dict(Sample=s, Response=d["Response"].iloc[0],
                       Timepoint=d["Timepoint"].iloc[0], pct_triple=pct3,
                       n_stroma=len(st)))
    ax.set_title(f"{s}\n{d['Response'].iloc[0]} / {d['Timepoint'].iloc[0]}"
                 f"   triple-high {pct3:.1f}%", fontsize=10.5,
                 fontweight="bold")

tr = pd.DataFrame(triple)
ax = axes[-1]
cols = ["#a5281c" if r == "NR" else "#9fb3c8" for r in tr.Response]
ax.barh(range(len(tr))[::-1], tr.pct_triple, color=cols, height=0.6)
for i, (v, s) in enumerate(zip(tr.pct_triple, tr.Sample)):
    ax.text(v + 0.4, len(tr) - 1 - i, f"{v:.1f}%", va="center", fontsize=9)
ax.set_yticks(range(len(tr))[::-1])
ax.set_yticklabels([f"{r.Sample}\n({r.Response}/{r.Timepoint})"
                    for r in tr.itertuples()], fontsize=8.5)
ax.set_xlabel("% of stromal bins with\nall three markers high", fontsize=9.5)
sns.despine(ax=ax)

handles = [plt.Line2D([], [], marker="o", ls="", ms=8, color=c,
                      label=f"{i} of 3 markers high")
           for i, c in enumerate(COUNT_COL)]
handles.append(plt.Line2D([], [], marker="o", ls="", ms=8, color="#9fb3c8",
                          label="residual tumour"))
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
           fontsize=10, bbox_to_anchor=(0.5, -0.03))
fig.suptitle("Co-localisation of POSTN, MMP11 and WNT5A in stroma "
             "(shared thresholds across sections)",
             fontsize=13, fontweight="bold")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIGURES_DIR, f"R1-1_G2_marker_coexpression.{ext}"),
                bbox_inches="tight")
plt.show()
tr.round(2)

# %% [markdown]
# ### A2-4. Expression overlaid on the H&E image (one NR and one pCR resection)
#
# Bin coordinates come from the Space Ranger `tissue_positions.parquet`, joined by
# bin barcode and scaled to the hires image with `tissue_hires_scalef`
# (`r1_01d_he_overlay.py`). Expression is neighbourhood-smoothed as in A2 (40 nearest
# stromal bins); the colour scale of each marker is shared between the two sections,
# and low-expression bins are transparent. Writes `R1-1_H_he_overlay`.

# %%
HE_SAMPLES = ["Pt-4_Resection", "Pt-24_Resection"]
HE_MARKERS = ["POSTN", "MMP11", "WNT5A", "COL10A1", "PI16"]
# annotation colours, from the manuscript's palette. Only tumour and normal
# epithelium are drawn; stroma and Epi-Ambiguous stay transparent so the
# histology underneath is visible.
ANNOT_COL = {"Epi-Tumor": "#F4B183", "Epi-Normal": "#9DC3E6"}
ANNOT_ALPHA = {"Epi-Tumor": 0.80, "Epi-Normal": 0.80}
ANNOT_LABEL = {"Epi-Tumor": "cancer cell", "Epi-Normal": "normal epithelium"}

he_img, he_tab = {}, {}
for s in HE_SAMPLES:
    he_img[s] = plt.imread(os.path.join(RESULTS_DIR, f"R1-1d_he_{s}.png"))
    he_tab[s] = pd.read_csv(os.path.join(RESULTS_DIR, f"R1-1d_he_{s}.csv"),
                            index_col=0)
he_sf = pd.read_csv(os.path.join(RESULTS_DIR, "R1-1d_he_scalefactors.csv"))
print({s: he_img[s].shape for s in HE_SAMPLES})
he_sf

# %%
# shared scale per marker (2nd–99.5th percentile of the stromal bins pooled over the two sections)
lims = {}
for g in HE_MARKERS:
    v = np.concatenate([he_tab[s][f"{g}_smooth_all"].dropna().to_numpy()
                        for s in HE_SAMPLES])
    lims[g] = (float(np.percentile(v, 2)), float(np.percentile(v, 99.5)))

cmap = plt.get_cmap("viridis")          # contrasts with the pink to purple of the H&E
fig, axes = plt.subplots(len(HE_SAMPLES), len(HE_MARKERS) + 1,
                         figsize=(3.5 * (len(HE_MARKERS) + 1),
                                  3.7 * len(HE_SAMPLES)))

for i, s in enumerate(HE_SAMPLES):
    img = he_img[s]
    d = he_tab[s]
    pad = 30
    x0, x1 = d.img_x.min() - pad, d.img_x.max() + pad
    y0, y1 = d.img_y.min() - pad, d.img_y.max() + pad

    for j, g in enumerate(["H&E"] + HE_MARKERS):
        ax = axes[i, j]
        ax.imshow(img)
        if g == "H&E":
            # the epithelial annotation; stroma and Epi-Ambiguous stay transparent
            for lab, col in ANNOT_COL.items():
                e = d[d.strict_group == lab]
                if len(e):
                    ax.scatter(e.img_x, e.img_y, s=1.2, lw=0, color=col,
                               alpha=ANNOT_ALPHA[lab], rasterized=True)
        else:
            # every bin is shown, not only stroma: blanking the tumour nests
            # reads as "not measured" rather than "measured and low"
            v = d[f"{g}_smooth_all"].to_numpy()
            lo, hi = lims[g]
            vn = np.clip((v - lo) / max(hi - lo, 1e-9), 0, 1)
            rgba = cmap(vn)
            rgba[:, 3] = vn ** 1.4          # the lower the expression, the more transparent
            o = np.argsort(vn)              # high expression is drawn on top
            ax.scatter(d.img_x.to_numpy()[o], d.img_y.to_numpy()[o],
                       s=1.2, lw=0, c=rgba[o], rasterized=True)
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
        ax.set_xticks([]); ax.set_yticks([])
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        if i == 0:
            ax.set_title(g, fontsize=13, fontweight="bold",
                         style="normal" if g == "H&E" else "italic")
        if j == 0:
            r = d["Response"].iloc[0]
            ax.set_ylabel(f"{s}\n({r})", fontsize=11, fontweight="bold")

# one vertical colour bar for expression on the right of the figure
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
cb = fig.colorbar(sm, ax=axes, orientation="vertical", fraction=0.014,
                  pad=0.012, aspect=32)
cb.set_label("smoothed expression\n(scaled per marker, shared between sections)",
             fontsize=9.5)
# legend of the epithelial annotation
handles = [plt.Line2D([], [], marker="o", ls="", ms=8, color=c,
                      label=ANNOT_LABEL[k]) for k, c in ANNOT_COL.items()]
fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.045, 0.02),
           frameon=False, fontsize=10, ncol=3)
fig.suptitle("Marker expression overlaid on H&E — NR versus pCR resection",
             fontsize=15, fontweight="bold")
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIGURES_DIR, f"R1-1_H_he_overlay.{ext}"),
                bbox_inches="tight")
plt.show()

# %% [markdown]
# Detection rate and mean expression in stromal bins of the two sections.

# %%
rows = []
for s in HE_SAMPLES:
    d = he_tab[s]
    st = d[d.strict_group == "Non-epithelial"]
    for g in HE_MARKERS:
        rows.append(dict(Sample=s, Response=d["Response"].iloc[0], gene=g,
                         detected_pct=100 * (st[g] > 0).mean(),
                         mean_expr=st[g].mean()))
he_stats = pd.DataFrame(rows)
he_stats.pivot(index="gene", columns="Sample",
               values=["detected_pct", "mean_expr"]).round(3)

# %% [markdown]
# ### A2-3. Distance profiles in the displayed sections
#
# Left: smoothed expression against distance from residual tumour (stromal bins,
# 10 um moving average). Right: raw values in the distance strata of section A.
# Writes `R1-1_G3_distance_profile`.

# %%
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
COLS = {"POSTN": "#c0392b", "MMP11": "#e67e22", "WNT5A": "#8e44ad",
        "PI16": "#2471a3"}
s = "Pt-4_Resection"
d = mk[s]
st = d[(d.strict_group == "Non-epithelial") & d.dist_to_tumour.notna()]
bins = np.arange(0, 320, 16)
mid = bins[:-1] + 8
for g in MARKER_ROWS:
    idx = np.digitize(st.dist_to_tumour, bins) - 1
    prof = [st.loc[idx == k, f"{g}_smooth"].mean() for k in range(len(mid))]
    axes[0].plot(mid, prof, "o-", ms=4, color=COLS[g], label=g)
axes[0].set_xlabel("distance to residual tumour (µm)")
axes[0].set_ylabel("smoothed expression (stromal bins)")
axes[0].set_title(f"a  {s} — distance profile", loc="left",
                  fontweight="bold")
axes[0].legend(frameon=False, fontsize=10)

# distance strata of section A (all NR resection specimens, patient-level means)
A_nr2 = A.query("Response == 'NR' and Timepoint == 'Resection'")
for g in MARKER_ROWS:
    sub_g = A_nr2[A_nr2.gene == g]
    if not len(sub_g):
        continue
    w = sub_g.pivot_table(index="Sample", columns="dist_um",
                          values="mean_expr", observed=False)[DIST_ORDER]
    axes[1].errorbar(range(len(DIST_ORDER)), w.mean(), yerr=w.sem(),
                     fmt="o-", ms=5, capsize=3, color=COLS[g], label=g)
axes[1].set_xticks(range(len(DIST_ORDER)))
axes[1].set_xticklabels(DIST_ORDER)
axes[1].set_xlabel("distance to residual tumour (µm, stratum)")
axes[1].set_ylabel("raw mean expression")
axes[1].set_title("b  8 NR resections (same values as section A)",
                  loc="left", fontweight="bold")
axes[1].legend(frameon=False, fontsize=10)
sns.despine(fig)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIGURES_DIR, f"R1-1_G3_distance_profile.{ext}"),
                bbox_inches="tight")
plt.show()

# %% [markdown]
# ## B. NR vs pCR, and Pre vs Resection (stromal pseudobulk)
#
# One value per section (mean log-normalised expression over all non-epithelial
# bins). `NR vs pCR` at resection: Welch's t-test (8 vs 8). `Pre vs Resection`:
# paired t-test within the NR group. Writes `R1-1_B_NR_vs_pCR_stroma`.

# %%
rows = []
for gene, g in B.groupby("gene"):
    res = g.query("Timepoint == 'Resection'")
    nr = res.query("Response == 'NR'")["mean_expr"].to_numpy()
    pcr = res.query("Response == 'pCR'")["mean_expr"].to_numpy()
    t_g, p_g = stats.ttest_ind(nr, pcr, equal_var=False)

    nrs = g.query("Response == 'NR'")
    piv = nrs.pivot_table(index="Patient", columns="Timepoint",
                          values="mean_expr")
    piv = piv.reindex(columns=["Pre", "Resection"]).dropna()
    t_t, p_t = stats.ttest_rel(piv["Resection"], piv["Pre"])

    rows.append(dict(gene=gene, NR_res=nr.mean(), pCR_res=pcr.mean(),
                     log2FC_NR_vs_pCR=np.log2((np.expm1(nr.mean()) + 1e-4) /
                                              (np.expm1(pcr.mean()) + 1e-4)),
                     p_NR_vs_pCR=p_g, n_paired=len(piv),
                     NR_pre=piv["Pre"].mean(), NR_resection=piv["Resection"].mean(),
                     p_pre_vs_res=p_t))
statsB = pd.DataFrame(rows).set_index("gene")
statsB["q_NR_vs_pCR"] = bh(statsB["p_NR_vs_pCR"].to_numpy())
statsB["q_pre_vs_res"] = bh(statsB["p_pre_vs_res"].to_numpy())
statsB.sort_values("p_NR_vs_pCR").round(4)

# %%
plot_genes = ["POSTN", "MMP11", "WNT5A", "COL10A1", "PI16"]
res_B = B.query("Timepoint == 'Resection' and Response in ['NR', 'pCR']")
fig, axes = plt.subplots(1, len(plot_genes), figsize=(3.1 * len(plot_genes), 4.2))
for ax, gene in zip(axes, plot_genes):
    d = res_B.query("gene == @gene")
    sns.boxplot(data=d, x="Response", y="mean_expr", order=["NR", "pCR"],
                palette=["#d62728", "#1f77b4"], width=.55, fliersize=0, ax=ax)
    sns.stripplot(data=d, x="Response", y="mean_expr", order=["NR", "pCR"],
                  color="0.2", size=6, ax=ax)
    st = statsB.loc[gene]
    ax.set_title(f"{gene}\nP = {st['p_NR_vs_pCR']:.3f}", fontsize=14)
    ax.set_xlabel("")
    ax.set_ylabel("mean log expression\n(stromal bins)" if ax is axes[0] else "")
fig.suptitle("Visium HD: stromal pseudobulk at resection (8 NR vs 8 pCR patients)",
             y=1.05, fontsize=15)
sns.despine(fig)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "R1-1_B_NR_vs_pCR_stroma.pdf"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R1-1_B_NR_vs_pCR_stroma.png"),
            bbox_inches="tight")
plt.show()

# %% [markdown]
# ## C0. Distance references used in section C
#
# The bins measured in section C are always the residual-tumour bins (`Epi-Tumor`)
# of a section. The names below are the references to which distance is measured.
#
# | reference | distance measured to | role |
# |---|---|---|
# | `POSTNpos` | nearest POSTN+ stromal bin (raw POSTN count >= 2) | main test |
# | `POSTNneg` | nearest POSTN- stromal bin (< 2 UMI) | the same stroma without POSTN |
# | `AnyStroma` | nearest stromal bin of any kind | generic tumour-stroma interface |
# | `POSTNpos_boundaryOnly` | nearest POSTN+ stromal bin, restricted to tumour bins that already touch stroma (within 1.5 bin widths = 24 um) | boundary effect held constant |
#
# The POSTN+ threshold is set on raw counts, not on normalised expression. Writes
# `R1-1_F_distance_references`.

# %%
fig, axes = plt.subplots(2, 3, figsize=(18.5, 12))
stroma = sp[sp.strict_group == "Non-epithelial"]
tum = sp[sp.strict_group == "Epi-Tumor"]
pos = sp[sp.is_postn_pos_stroma]
neg = stroma[~stroma.is_postn_pos_stroma]
bnd = tum[tum.touches_stroma == True]                             # noqa: E712


def base(ax):
    ax.scatter(sp.x_um, sp.y_um, s=0.3, lw=0, color="0.92", rasterized=True)


# --- the three reference sets, and the tumour subset used by the fourth
for ax, (title, sel, col) in zip(
        axes[0],
        [(f"POSTNpos — reference bins (n = {len(pos):,})", pos, "#6c3483"),
         (f"POSTNneg — reference bins (n = {len(neg):,})", neg, "#1f6f8b"),
         (f"AnyStroma — reference bins (n = {len(stroma):,})", stroma,
          "#5a6b7d")]):
    base(ax)
    ax.scatter(tum.x_um, tum.y_um, s=0.3, lw=0, color="#f5b7b1",
               rasterized=True)
    ax.scatter(sel.x_um, sel.y_um, s=0.5, lw=0, color=col, rasterized=True)
    ax.set_title(title, fontweight="bold", fontsize=11)

ax = axes[1, 0]
base(ax)
ax.scatter(tum.x_um, tum.y_um, s=0.3, lw=0, color="#f5b7b1", rasterized=True)
ax.scatter(bnd.x_um, bnd.y_um, s=0.5, lw=0, color="#b03a2e", rasterized=True)
ax.set_title(f"POSTNpos_boundaryOnly — the tumour bins kept\n"
             f"(touch stroma ≤ 24 µm; n = {len(bnd):,} of {len(tum):,})",
             fontweight="bold", fontsize=11)

# --- what the distance axis looks like, and the readout on it
ax = axes[1, 1]
base(ax)
o = tum.sort_values("dist_POSTNpos", ascending=False)
im = ax.scatter(o.x_um, o.y_um, s=0.5, lw=0, c=np.clip(o.dist_POSTNpos, 0, 400),
                cmap="magma_r", rasterized=True)
fig.colorbar(im, ax=ax, shrink=0.65, label="distance to POSTN⁺ stroma (µm)")
ax.set_title("tumour bins, coloured by the POSTNpos distance",
             fontweight="bold", fontsize=11)

ax = axes[1, 2]
base(ax)
o = tum.sort_values("EMT")
v = np.nanpercentile(tum.EMT, [2, 98])
im = ax.scatter(o.x_um, o.y_um, s=0.5, lw=0, c=o.EMT, cmap="RdBu_r",
                vmin=v[0], vmax=v[1], rasterized=True)
fig.colorbar(im, ax=ax, shrink=0.65, label="Hallmark EMT score")
ax.set_title("tumour bins, coloured by EMT", fontweight="bold", fontsize=11)

for ax in axes.ravel():
    ax.set_aspect("equal"); ax.invert_yaxis()
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(False)
fig.suptitle(f"{SP_SAMPLE} — the four distance references of section C "
             "(grey = all bins, pink = residual tumour)",
             fontweight="bold", fontsize=13)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIGURES_DIR,
                             f"R1-1_F_distance_references.{ext}"),
                bbox_inches="tight")
print("wrote R1-1_F_distance_references")

# %% [markdown]
# Section C averages the read-out within distance strata per section and tests the
# trend across patients. The next cell lists the POSTN+ stromal bins of each section
# that enters section C.

# %%
# how much of the stroma is POSTN+ in each section that enters section C
frac = (C[C.reference == "POSTNpos"]
        .groupby(["Sample", "Response"], observed=True)
        .agg(n_POSTNpos_stroma=("n_postn_pos_stroma", "first"),
             frac_of_stroma=("frac_postn_pos_stroma", "first"))
        .reset_index().sort_values("frac_of_stroma", ascending=False))
frac["frac_of_stroma"] = (100 * frac["frac_of_stroma"]).round(2)
print("POSTN⁺ stromal bins per section entering section C:")
frac

# %% [markdown]
# ## C. Hallmark programmes of residual-tumour bins versus distance from POSTN+ stroma
#
# For each NR resection, the distance from every residual-tumour bin is measured to
# the four references of section C0. Hallmark scores are computed with
# `scanpy.tl.score_genes` on the whole transcriptome. Writes
# `R1-1_C_EMT_distance_gradient`.

# %%
HALLMARKS = [c for c in C.columns if c not in {
    "Sample", "Patient", "Timepoint", "Response", "reference", "dist_um",
    "n_bins", "n_postn_pos_stroma", "frac_postn_pos_stroma"}]
C_nr = C.query("Response == 'NR' and Timepoint == 'Resection'")
print("samples:", sorted(C_nr["Sample"].unique()))

rows = []
for ref, g in C_nr.groupby("reference"):
    for hm in HALLMARKS:
        wide = g.pivot_table(index="Sample", columns="dist_um", values=hm)
        rows.append(dict(reference=ref, pathway=hm, **trend_stats(wide)))
statsC = pd.DataFrame(rows)
statsC["q_paired"] = bh(statsC["p_paired"].to_numpy())
statsC.query("reference == 'POSTNpos'").set_index("pathway").sort_values(
    "delta", ascending=False).round(4)

# %%
emt = "Epithelial Mesenchymal Transition"
refs = ["POSTNpos", "POSTNneg", "AnyStroma", "POSTNpos_boundaryOnly"]
# the summary dot plot drops the boundary-only variant: it answers a
# different question (does POSTN+ stroma add to being at an interface)
# and is reported in section D rather than alongside the three references
refs_dot = ["POSTNpos", "POSTNneg", "AnyStroma"]
titles = {"POSTNpos": "distance to POSTN⁺ stroma",
          "POSTNneg": "distance to POSTN⁻ stroma (control)",
          "AnyStroma": "distance to any stroma (control)",
          "POSTNpos_boundaryOnly": "POSTN⁺ distance,\nstroma-touching tumour bins only"}

fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
for ax, ref in zip(axes, refs):
    g = C_nr.query("reference == @ref")
    wide = g.pivot_table(index="Sample", columns="dist_um",
                         values=emt).reindex(columns=DIST_ORDER)
    for s, row in wide.iterrows():
        ax.plot(range(len(DIST_ORDER)), row.to_numpy(), color="0.75", lw=1,
                marker="o", ms=3)
    ax.plot(range(len(DIST_ORDER)), wide.mean().to_numpy(), color="#d62728",
            lw=3, marker="o", ms=8)
    st = statsC.query("reference == @ref and pathway == @emt").iloc[0]
    ax.set_title(f"{titles[ref]}\nΔ = {st['delta']:.3f}, P = {st['p_paired']:.1e}",
                 fontsize=13)
    ax.set_xticks(range(len(DIST_ORDER)))
    ax.set_xticklabels(DIST_ORDER, rotation=45, ha="right", fontsize=11)
axes[0].set_ylabel("Hallmark EMT score\n(residual-tumour bins)", fontsize=13)
fig.suptitle("Visium HD: EMT in residual tumour vs distance to POSTN⁺ stroma "
             "(NR resections, n = 8)", y=1.10, fontsize=15)
fig.supxlabel("distance (µm)", y=-0.16, fontsize=14)
sns.despine(fig)
fig.savefig(os.path.join(FIGURES_DIR, "R1-1_C_EMT_distance_gradient.pdf"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R1-1_C_EMT_distance_gradient.png"),
            bbox_inches="tight")
plt.show()

# %% [markdown]
# ### All Hallmark programmes (nearest minus farthest stratum)
#
# Writes `R1-1_C_hallmark_dotplot`.

# %%
piv = statsC.pivot(index="pathway", columns="reference", values="delta")
piv = piv[refs_dot].sort_values("POSTNpos", ascending=False)
qval = statsC.pivot(index="pathway", columns="reference",
                    values="q_paired")[refs_dot].loc[piv.index]

REF_LABEL = {"POSTNpos": "POSTN⁺ stroma", "POSTNneg": "POSTN⁻ stroma",
             "AnyStroma": "any stroma"}
vmax = float(np.nanmax(np.abs(piv.to_numpy())))
xs, ys, cs, ss = [], [], [], []
for i, path in enumerate(piv.index):
    for j, ref in enumerate(piv.columns):
        xs.append(j); ys.append(len(piv) - 1 - i)
        cs.append(piv.loc[path, ref])
        ss.append(-np.log10(max(qval.loc[path, ref], 1e-6)))

fig, ax = plt.subplots(figsize=(7.8, 6.4))
sc_ = ax.scatter(xs, ys, c=cs, s=np.array(ss) * 60, cmap="RdBu_r",
                 vmin=-vmax, vmax=vmax, edgecolor="none", zorder=3)
# ring the dots that pass BH-FDR, so significance is readable without the legend
qflat = [qval.iloc[i, j] for i in range(len(piv)) for j in range(piv.shape[1])]
for x, y, q in zip(xs, ys, qflat):
    if q < 0.05:
        ax.scatter([x], [y], s=(-np.log10(max(q, 1e-6))) * 60, facecolor="none",
                   edgecolor="k", lw=1.1, zorder=4)
ax.set_xticks(range(len(piv.columns)))
ax.set_xticklabels([REF_LABEL[c] for c in piv.columns], rotation=25,
                   ha="right", fontsize=13)
ax.set_yticks(range(len(piv)))
ax.set_yticklabels(piv.index[::-1], fontsize=13)
ax.tick_params(length=0)
ax.set_xlim(-0.6, len(piv.columns) - 0.4)
ax.set_ylim(-0.7, len(piv) - 0.3)
ax.grid(True, color="0.93", lw=0.6)
ax.set_axisbelow(True)
for sp_ in ax.spines.values():       # keep the plot frame
    sp_.set_visible(True)
    sp_.set_linewidth(0.9)
    sp_.set_color("0.35")

cb = fig.colorbar(sc_, ax=ax, shrink=0.62, pad=0.03, aspect=16)
cb.set_label("Δ score (nearest − farthest)", fontsize=10.5)
cb.ax.tick_params(labelsize=9.5)
h = [plt.scatter([], [], s=v * 60, facecolor="0.6", edgecolor="none")
     for v in (1, 2, 3)]
leg = ax.legend(h, ["0.1", "0.01", "0.001"], title="BH-FDR q",
                loc="upper left", bbox_to_anchor=(1.30, 1.02), frameon=False,
                fontsize=10, title_fontsize=10, labelspacing=1.2,
                borderpad=0.4, handletextpad=0.8)
ax.set_title("Hallmark programmes in residual tumour bins\n"
             "(ringed: BH-FDR < 0.05; paired t-test, n = 8)", fontsize=12.5)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIGURES_DIR, f"R1-1_C_hallmark_dotplot.{ext}"),
                bbox_inches="tight")
plt.show()

# %% [markdown]
# ## D. Distance-matched specificity test at the tumour-stroma boundary (R3-8)
#
# Residual-tumour bins that touch the tumour-stroma interface (<= 24 um from stroma)
# are split by whether their nearest stromal bin is POSTN+ or POSTN-. Both arms are
# boundary bins, so the distance to stroma is matched by construction. All eight NR
# resections are used (paired test) with no minimum number of bins per arm; the
# effect of such a minimum is examined in section D-2. Writes
# `R1-1_D_matched_boundary_EMT` and the statistics tables `R1-1_statsA_*.csv` to
# `R1-1_statsD_*.csv`.

# %%
D = pd.read_csv(os.path.join(RESULTS_DIR, "visiumhd_D_matched_boundary.csv"))
D_nr = D.query("Response == 'NR' and Timepoint == 'Resection'")

rows = []
for hm in HALLMARKS:
    w = D_nr.pivot_table(index="Sample", columns="group", values=hm).dropna()
    t, p = stats.ttest_rel(w["nearest_POSTNpos"], w["nearest_POSTNneg"])
    rows.append(dict(pathway=hm, n=len(w),
                     POSTNpos=w["nearest_POSTNpos"].mean(),
                     POSTNneg=w["nearest_POSTNneg"].mean(),
                     delta=(w["nearest_POSTNpos"] - w["nearest_POSTNneg"]).mean(),
                     p_paired=p,
                     n_higher=int((w["nearest_POSTNpos"] >
                                   w["nearest_POSTNneg"]).sum())))
statsD = pd.DataFrame(rows).set_index("pathway").sort_values("delta", ascending=False)
statsD["q_paired"] = bh(statsD["p_paired"].to_numpy())
n_pos_bins = D_nr.loc[D_nr["group"] == "nearest_POSTNpos", "n_bins"].tolist()
print(f"tumour bins per sample adjacent to POSTN+ stroma: {n_pos_bins}")
statsD.round(4)

# %%
w = D_nr.pivot_table(index="Sample", columns="group", values=emt).dropna()
fig, ax = plt.subplots(figsize=(4.6, 5))
for s, row in w.iterrows():
    ax.plot([0, 1], [row["nearest_POSTNneg"], row["nearest_POSTNpos"]],
            color="0.6", marker="o", ms=7, lw=1.5)
ax.plot([0, 1], [w["nearest_POSTNneg"].mean(), w["nearest_POSTNpos"].mean()],
        color="#d62728", marker="o", ms=12, lw=3)
ax.set_xticks([0, 1])
ax.set_xticklabels(["nearest stroma\nPOSTN⁻", "nearest stroma\nPOSTN⁺"], fontsize=12)
ax.set_xlim(-0.35, 1.35)
ax.set_ylabel("Hallmark EMT score", fontsize=13)
st = statsD.loc[emt]
ax.set_title(f"Boundary tumour bins only\nP = {st['p_paired']:.3f} "
             f"(paired, n = {int(st['n'])})", fontsize=13)
sns.despine(fig)
fig.savefig(os.path.join(FIGURES_DIR, "R1-1_D_matched_boundary_EMT.pdf"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R1-1_D_matched_boundary_EMT.png"),
            bbox_inches="tight")
plt.show()

# %%
statsD.to_csv(os.path.join(RESULTS_DIR, "R1-1_statsD_matched_boundary.csv"))
statsA.to_csv(os.path.join(RESULTS_DIR, "R1-1_statsA_marker_distance.csv"))
statsB.to_csv(os.path.join(RESULTS_DIR, "R1-1_statsB_NR_vs_pCR.csv"))
statsC.to_csv(os.path.join(RESULTS_DIR, "R1-1_statsC_hallmark_distance.csv"),
              index=False)
print("saved statistics tables")

# %% [markdown]
# ### D-2. Sensitivity to the minimum number of bins per arm
#
# `r1_01e_boundary_sensitivity.py` recomputes analysis D for all eight NR resections
# without a minimum and repeats the paired test over a range of thresholds.

# %%
bcnt = pd.read_csv(os.path.join(RESULTS_DIR, "R1-1e_boundary_counts.csv"))
bthr = pd.read_csv(os.path.join(RESULTS_DIR, "R1-1e_boundary_thresholds.csv"))
EMTNAME = "Epithelial Mesenchymal Transition"

arms = bcnt.pivot(index="Sample", columns="group", values="n_bins")
meta = bcnt.drop_duplicates("Sample").set_index("Sample")[
    ["n_tumour", "n_boundary", "n_postn_pos_stroma", "frac_postn_pos_stroma"]]
emt_w = bcnt.pivot(index="Sample", columns="group", values=EMTNAME)
tab = meta.join(arms).join(emt_w.add_prefix("EMT_"))
tab["EMT_delta"] = tab["EMT_nearest_POSTNpos"] - tab["EMT_nearest_POSTNneg"]
tab["included_at_50"] = tab["nearest_POSTNpos"] >= 50
tab["frac_postn_pos_stroma"] = (100 * tab["frac_postn_pos_stroma"]).round(2)
tab.sort_values("nearest_POSTNpos").round(4)

# %% [markdown]
# Figure: (a) number of bins in the POSTN+ arm of each section, (b) paired EMT
# scores of all eight sections, (c) test result as a function of the threshold.
# Writes `R1-1_D2_boundary_sensitivity`.

# %%
fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.2))

# (a) number of bins on the POSTN+ side per specimen
ax = axes[0]
o = tab.sort_values("nearest_POSTNpos")
cols = ["#c0392b" if v else "0.65" for v in o["included_at_50"]]
ax.barh(range(len(o)), o["nearest_POSTNpos"], color=cols)
ax.axvline(50, ls="--", color="k", lw=1.2)
ax.text(52, 0.1, "previous threshold = 50\n(grey = would be dropped)",
        fontsize=8.5)
ax.set_xscale("log")
ax.set_yticks(range(len(o)))
ax.set_yticklabels(o.index, fontsize=9)
ax.set_xlabel("boundary bins with POSTN⁺ nearest stroma")
ax.set_title("a  arm size per section", loc="left", fontweight="bold")

# (b) paired EMT of all 8 cases
ax = axes[1]
for s, r in tab.iterrows():
    c = "#c0392b" if r["included_at_50"] else "#2471a3"
    ax.plot([0, 1], [r["EMT_nearest_POSTNneg"], r["EMT_nearest_POSTNpos"]],
            marker="o", ms=6, lw=1.4, color=c,
            label=None if r["included_at_50"] else s)
ax.plot([0, 1], [tab["EMT_nearest_POSTNneg"].mean(),
                 tab["EMT_nearest_POSTNpos"].mean()],
        marker="o", ms=11, lw=3, color="k", zorder=5)
ax.set_xticks([0, 1])
ax.set_xticklabels(["nearest stroma\nPOSTN⁻", "nearest stroma\nPOSTN⁺"])
ax.set_ylabel("Hallmark EMT")
ax.legend(fontsize=8, frameon=False, title="excluded at ≥50",
          title_fontsize=8)
ax.set_title("b  all 8 NR resections", loc="left", fontweight="bold")

# (c) test results when the threshold is varied
ax = axes[2]
e = bthr[bthr.pathway == EMTNAME].sort_values("min_bins")
ax.plot(e.min_bins, e.p_paired, "o-", color="#c0392b", ms=7)
seen = None
for _, r in e.iterrows():                     # label only where n changes
    if r["n"] != seen:
        ax.annotate(f"n={int(r['n'])}", (r.min_bins, r.p_paired),
                    textcoords="offset points", xytext=(0, 10), ha="center",
                    fontsize=9)
        seen = r["n"]
ax.axhline(0.05, ls="--", color="k", lw=1)
ax.set_xscale("log")
ax.set_xlabel("minimum bins required per arm")
ax.set_ylabel("paired t-test P (EMT)")
ax.set_ylim(0, max(0.09, e.p_paired.max() * 1.25))
ax.set_title("c  the conclusion does not depend on the threshold", loc="left",
             fontweight="bold")
sns.despine(fig)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIGURES_DIR, f"R1-1_D2_boundary_sensitivity.{ext}"),
                bbox_inches="tight")
plt.show()

e.round(4)
