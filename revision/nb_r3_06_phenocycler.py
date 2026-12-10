# %% [markdown]
# # R3-6 — Quantification of the PhenoCycler data on the Xenium cells
#
# The PhenoCycler whole-slide images are registered to the matched Xenium runs with
# [VALIS](https://doi.org/10.1038/s41467-023-40218-9), and marker intensities are
# read at the position of every Xenium cell. Scripts, in the order in which they
# are run:
#
# | script | what it does |
# |---|---|
# | `r3_06a_extract_images.py` | DAPI of both modalities resampled to a common 2 um/px grid |
# | `r3_06b_locate_sections.py` | locates each Xenium section within the PhenoCycler whole slide (rotation + translation search on tissue masks) |
# | `r3_06c_valis_register.py` | VALIS rigid + non-rigid refinement; every Xenium cell centroid mapped into PhenoCycler coordinates |
# | `r3_06i_shift_correction.py` | residual translation of each section estimated and corrected |
# | `r3_06d_quantify.py` | 15 marker channels sampled per cell (mean over a 6 um disc) and joined to the Xenium annotation |
# | `r3_06j_registration_accuracy.py` | table of the registration accuracy per section |
# | `r3_06e_qc_plots.py`, `r3_06f_fig4d_roi.py`, `r3_06g_section_overview.py` | QC overlays, cell-scale ROI figure, section overviews |
# | `r3_06k_roi_quantification.py` | the same quantification restricted to the ROI of Fig. 4d |
#
# Four PhenoCycler slides are processed (NR and MPR patients; there is no
# PhenoCycler run for the pCR patients), so comparisons are made between cell
# subclusters within these slides, not between response groups. All comparisons are
# made within sample: each section contributes one value per population.

# %%
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

sys.path.insert(0, os.path.abspath("."))
from _xenium_common import (
    FIGURES_DIR, NR_CAF_SUBCLUSTERS, NR_MYELOID_SUBCLUSTERS, RESULTS_DIR,
)

sns.set_theme(style="ticks", context="talk")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["pdf.fonttype"] = 42

MARKERS = ["DAPI", "SMA", "Collagen I", "Podoplanin", "IDO1",
           "Mac2/Galectin-3", "Vimentin", "CD68", "CD14", "CD163",
           "Pan-Cytokeratin", "EpCAM", "CD31", "CD3e", "CD45"]

d = pd.read_parquet(os.path.join(RESULTS_DIR,
                                 "phenocycler_cell_intensities.parquet"))
print(f"{len(d):,} Xenium cells with PhenoCycler intensities, "
      f"{d['Sample'].nunique()} sections, {d['Patient'].nunique()} patients")
print(d["Cell_type_integrate"].value_counts().to_string())

# %% [markdown]
# ### Registration quality per section
#
# Dice coefficient (`qc_dice`) and correlation (`qc_pearson`) recorded for each
# section by the registration step.

# %%
qc = (d.groupby(["slide", "region"], observed=True)[["qc_dice", "qc_pearson"]]
      .first().reset_index().sort_values("qc_dice"))
print(f"dice: median {qc['qc_dice'].median():.3f}, "
      f"range {qc['qc_dice'].min():.3f}–{qc['qc_dice'].max():.3f}")
qc.round(3)

# %% [markdown]
# ### Registration accuracy at the level of cells
#
# The Dice coefficient measures the overlap of the tissue masks. As a cell-level
# measure, `r3_06i_shift_correction.py` uses the PhenoCycler DAPI intensity read at
# the Xenium cell centroids. The whole-section registration is computed at
# 2 um/px; the script estimates and corrects the residual translation of each
# section. The quantification of sections 1-3 samples the images at these corrected
# coordinates (`pheno_x_work`), i.e. with the same registration as the cell-scale
# ROI figure.

# %%
shift = pd.read_csv(os.path.join(RESULTS_DIR, "R3-6_shift_correction.csv"))
print(f"{len(shift)} sections")
print(f"corrected residual translation: median {shift.shift_um.median():.2f} µm "
      f"(range {shift.shift_um.min():.2f}–{shift.shift_um.max():.2f})")
print(f"DAPI intensity at the centroid positions: median improvement {shift.gain_pct.median():.1f}% "
      f"(range {shift.gain_pct.min():.1f}–{shift.gain_pct.max():.1f}%)")
shift[["slide", "region", "dx_um", "dy_um", "shift_um",
       "score_before", "score_after", "gain_pct", "n_cells_used"]].round(2)

# %% [markdown]
# ### Overlay images
#
# Images written by `r3_06e_qc_plots.py` and `r3_06f_fig4d_roi.py`: the DAPI overlay
# of all sections (red = Xenium, green = warped PhenoCycler, yellow = agreement);
# Xenium cell types drawn on PhenoCycler channels for a representative section; and
# the Xenium cell polygons on the PhenoCycler channels in the field of Fig. 4d.

# %%
for fname, cap in [
        ("R3-6_qc_overlay_contactsheet.jpg",
         "All 32 sections — PhenoCycler ↔ Xenium DAPI overlay"),
        ("R3-6_qc_spatial_Pt-1_Resection.jpg",
         "Representative section — Xenium cell types on PhenoCycler channels"),
        ("R3-6_fig4d_Pt-1_Resection.jpg",
         "Cell-scale check — Xenium cell polygons on the PhenoCycler channels "
         "(the Fig. 4d field of Pt-1_Resection)")]:
    path = os.path.join(FIGURES_DIR, fname)
    if not os.path.exists(path):
        print(f"missing: {fname} (run r3_06e_qc_plots.py)")
        continue
    im = plt.imread(path)
    h, w = im.shape[:2]
    fig, ax = plt.subplots(figsize=(17, 17 * h / w))
    ax.imshow(im)
    ax.axis("off")
    ax.set_title(cap, fontsize=14, fontweight="bold")
    plt.show()

# %% [markdown]
# ## 1. Lineage markers by Xenium compartment
#
# Each canonical marker is compared between the compartment expected to express it
# and the other compartments. Writes `R3-6_lineage_specificity`.

# %%
spec = d.groupby("Cell_type_integrate", observed=True)[MARKERS].mean()
z = (spec - spec.mean()) / spec.std(ddof=0)
# height scales with the number of markers so every channel name is drawn
fig, ax = plt.subplots(figsize=(11, 0.62 * len(MARKERS) + 2.2))
sns.heatmap(z.T, cmap="RdBu_r", center=0, annot=spec.T.round(0), fmt="g",
            annot_kws={"size": 12},
            cbar_kws={"label": "z-score across compartments"}, ax=ax)
ax.set_title("PhenoCycler intensity by Xenium cell compartment\n"
             "(annotations are raw mean intensities)", fontsize=15)
ax.set_xlabel("")
ax.set_ylabel("")
plt.setp(ax.get_yticklabels(), rotation=0, fontsize=14)
plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=14)
cb = ax.collections[0].colorbar
cb.ax.tick_params(labelsize=11)
cb.set_label("z-score across compartments", fontsize=12)
fig.savefig(os.path.join(FIGURES_DIR, "R3-6_lineage_specificity.pdf"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R3-6_lineage_specificity.png"),
            bbox_inches="tight")
plt.show()

EXPECTED = {"SMA": "CAF", "Collagen I": "CAF", "Podoplanin": "CAF",
            "CD68": "Myeloid", "CD14": "Myeloid", "CD3e": "T cell",
            "CD45": "T cell", "Pan-Cytokeratin": "Tumor", "EpCAM": "Tumor"}
rows = []
for m, exp in EXPECTED.items():
    s = spec[m]
    rows.append(dict(marker=m, expected=exp, observed_top=s.idxmax(),
                     correct=s.idxmax() == exp,
                     fold_vs_others=s[exp] / s.drop(exp).mean()))
val = pd.DataFrame(rows)
print(f"{val['correct'].sum()}/{len(val)} lineage markers are highest in the "
      f"expected compartment")
val.round(2)

# %% [markdown]
# ## 2. CAF states: aSMA, collagen I, podoplanin, galectin-3, vimentin
#
# Populations follow the manuscript: NR CAF = POSTN+ + MMP11+ + Epi-CAF boundary,
# pCR CAF = PI16+ CAF, other CAF = every remaining CAF subcluster. Each section
# contributes one mean per population, and populations are compared with paired
# tests across sections. Writes `R3-6_CAF_proteins`.

# %%
sub = d["subcluster"].astype(str)
group = pd.Series("other CAF", index=d.index)
group[sub.isin(NR_CAF_SUBCLUSTERS)] = "NR CAF"
group[sub == "c1_PI16+_CAF"] = "pCR CAF"
group[d["Cell_type_integrate"].astype(str) != "CAF"] = np.nan
d["caf_group"] = group

CAF_MARKERS = ["SMA", "Collagen I", "Podoplanin", "Mac2/Galectin-3", "Vimentin"]
caf = d[d["caf_group"].notna()]
per_sample = (caf.groupby(["Sample", "caf_group"], observed=True)[CAF_MARKERS]
              .mean().reset_index())
counts = (caf.groupby(["Sample", "caf_group"], observed=True).size()
          .rename("n").reset_index())
per_sample = per_sample.merge(counts).query("n >= 30")
print(f"{per_sample['Sample'].nunique()} sections contribute")
per_sample.groupby("caf_group", observed=True)[CAF_MARKERS + ["n"]].mean().round(1)

# %%
rows = []
for m in CAF_MARKERS:
    w = per_sample.pivot(index="Sample", columns="caf_group", values=m)
    for a, b in [("NR CAF", "pCR CAF"), ("NR CAF", "other CAF"),
                 ("POSTN+ CAF", "pCR CAF"), ("POSTN+ CAF", "other CAF")]:
        if a not in w.columns or b not in w.columns:
            continue
        p = w[[a, b]].dropna()
        if len(p) < 5:
            continue
        rows.append(dict(marker=m, comparison=f"{a} vs {b}", n=len(p),
                         mean_a=p[a].mean(), mean_b=p[b].mean(),
                         log2FC=np.log2((p[a].mean() + 1) / (p[b].mean() + 1)),
                         P=stats.ttest_rel(p[a], p[b]).pvalue,
                         n_higher=int((p[a] > p[b]).sum())))
caf_stats = pd.DataFrame(rows)
caf_stats["q_BH"] = caf_stats.groupby("comparison")["P"].transform(
    lambda s: np.minimum.accumulate(
        (np.sort(s)[::-1] * len(s) / np.arange(len(s), 0, -1)))[
            np.argsort(np.argsort(-s.to_numpy()))])
caf_stats.round(4)

# %%
fig, axes = plt.subplots(1, len(CAF_MARKERS), figsize=(4.0 * len(CAF_MARKERS), 5))
# the figure contrasts NR CAF with all remaining CAFs; the pCR CAF comparison is
# kept in the statistics table because the revised Results quote it
order = ["NR CAF", "other CAF"]
pal = {"NR CAF": "#C4544F", "other CAF": "#7FA7C1"}
for ax, m in zip(axes, CAF_MARKERS):
    dd = per_sample[per_sample["caf_group"].isin(order)]
    sns.boxplot(data=dd, x="caf_group", y=m, order=order, palette=pal,
                width=.6, fliersize=0, ax=ax)
    for s, g in dd.groupby("Sample", observed=True):
        g = g.set_index("caf_group").reindex(order)
        ax.plot(range(len(order)), g[m].to_numpy(), color="0.5", lw=0.8,
                alpha=0.5, marker="o", ms=3)
    st = caf_stats[(caf_stats["marker"] == m) &
                   (caf_stats["comparison"] == "NR CAF vs other CAF")]
    ttl = f"{m}"
    if len(st):
        ttl += f"\nNR vs other CAF: P = {st.iloc[0]['P']:.4f}"
    ax.set_title(ttl, fontsize=12)
    ax.set_xlabel("")
    ax.set_ylabel("mean intensity" if ax is axes[0] else "")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=10)
fig.suptitle("Quantitative PhenoCycler protein levels by CAF state "
             "(one point per section, paired)", y=1.04, fontsize=15)
sns.despine(fig)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "R3-6_CAF_proteins.pdf"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R3-6_CAF_proteins.png"),
            bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3. Myeloid states: CD68, CD14, IDO1
#
# NR myeloid = OLR1+ + Epi-Mye boundary + CAF-Mye boundary, versus all other myeloid
# subclusters. Writes `R3-6_myeloid_proteins`; the following cell writes the
# `R3-6_*.csv` tables.

# %%
mgroup = pd.Series("other myeloid", index=d.index)
mgroup[sub.isin(NR_MYELOID_SUBCLUSTERS)] = "NR myeloid"
mgroup[d["Cell_type_integrate"].astype(str) != "Myeloid"] = np.nan
d["mye_group"] = mgroup

MYE_MARKERS = ["CD68", "CD14", "IDO1"]
mye = d[d["mye_group"].notna()]
mps = (mye.groupby(["Sample", "mye_group"], observed=True)[MYE_MARKERS]
       .mean().reset_index())
mc = (mye.groupby(["Sample", "mye_group"], observed=True).size()
      .rename("n").reset_index())
mps = mps.merge(mc).query("n >= 30")

rows = []
for m in MYE_MARKERS:
    w = mps.pivot(index="Sample", columns="mye_group", values=m)
    for a, b in [("NR myeloid", "other myeloid")]:
        if a not in w.columns or b not in w.columns:
            continue
        p = w[[a, b]].dropna()
        if len(p) < 5:
            continue
        rows.append(dict(marker=m, comparison=f"{a} vs {b}", n=len(p),
                         mean_a=p[a].mean(), mean_b=p[b].mean(),
                         P=stats.ttest_rel(p[a], p[b]).pvalue,
                         n_higher=int((p[a] > p[b]).sum())))
mye_stats = pd.DataFrame(rows)
mye_stats.round(4)

# %%
fig, axes = plt.subplots(1, len(MYE_MARKERS), figsize=(4.0 * len(MYE_MARKERS), 5))
morder = ["NR myeloid", "other myeloid"]
mpal = {"NR myeloid": "#C4544F", "other myeloid": "#7FA7C1"}
for ax, m in zip(axes, MYE_MARKERS):
    dd = mps[mps["mye_group"].isin(morder)]
    sns.boxplot(data=dd, x="mye_group", y=m, order=morder, palette=mpal,
                width=.6, fliersize=0, ax=ax)
    for s, g in dd.groupby("Sample", observed=True):
        g = g.set_index("mye_group").reindex(morder)
        ax.plot(range(len(morder)), g[m].to_numpy(), color="0.5", lw=0.8,
                alpha=0.5, marker="o", ms=3)
    st = mye_stats[(mye_stats["marker"] == m) &
                   (mye_stats["comparison"] == "NR myeloid vs other myeloid")]
    ttl = m + (f"\nP = {st.iloc[0]['P']:.4f}" if len(st) else "")
    ax.set_title(ttl, fontsize=12)
    ax.set_xlabel("")
    ax.set_ylabel("mean intensity" if ax is axes[0] else "")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=10)
fig.suptitle("Quantitative PhenoCycler protein levels by myeloid state",
             y=1.04, fontsize=15)
sns.despine(fig)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "R3-6_myeloid_proteins.pdf"),
            bbox_inches="tight")
fig.savefig(os.path.join(FIGURES_DIR, "R3-6_myeloid_proteins.png"),
            bbox_inches="tight")
plt.show()

# %%
qc.to_csv(os.path.join(RESULTS_DIR, "R3-6_registration_qc.csv"), index=False)
val.to_csv(os.path.join(RESULTS_DIR, "R3-6_lineage_validation.csv"), index=False)
spec.to_csv(os.path.join(RESULTS_DIR, "R3-6_compartment_means.csv"))
caf_stats.to_csv(os.path.join(RESULTS_DIR, "R3-6_caf_stats.csv"), index=False)
mye_stats.to_csv(os.path.join(RESULTS_DIR, "R3-6_myeloid_stats.csv"), index=False)
per_sample.to_csv(os.path.join(RESULTS_DIR, "R3-6_caf_per_sample.csv"),
                  index=False)
mps.to_csv(os.path.join(RESULTS_DIR, "R3-6_myeloid_per_sample.csv"), index=False)
print("saved")

# %% [markdown]
# ## 4. The same quantification in the ROI of Fig. 4d
#
# The comparisons are repeated in one 500 x 500 um field (`Pt-1_Resection`, the ROI
# of Fig. 4d), using the tables of `r3_06k_roi_quantification.py`. Within one field
# the tests are per cell (rank test, rank-biserial correlation as effect size), not
# paired across sections; cells of one field are not independent of each other (see
# the docstring of the script).

# %%
roi_lin = pd.read_csv(os.path.join(RESULTS_DIR, "R3-6_roi_lineage.csv"))
roi_caf = pd.read_csv(os.path.join(RESULTS_DIR, "R3-6_roi_caf_stats.csv"))
roi_mye = pd.read_csv(os.path.join(RESULTS_DIR, "R3-6_roi_myeloid_stats.csv"))
roi_cells = pd.read_csv(os.path.join(RESULTS_DIR, "R3-6_roi_cells.csv"))
print(f"{len(roi_cells):,} cells in the ROI")
print(f"lineage markers highest in the expected compartment: "
      f"{int(roi_lin.correct.sum())}/{len(roi_lin)}")
roi_lin.round(2)

# %% [markdown]
# ### ROI figure
#
# Three groups per marker: NR state / rest of the same lineage / other
# microenvironment cells (tumour cells are excluded from the third group). The bars
# show the two contrasts that involve the NR state. Writes
# `R3-6_roi_quantification`.

# %%
def _stars(p):
    return ("****" if p < 1e-4 else "***" if p < 1e-3 else
            "**" if p < 1e-2 else "*" if p < 0.05 else "ns")


def roi_panel(ax, cells, group_col, order, markers, roi_stats, pal):
    """Per-cell distributions in the ROI, three groups per marker.

    The third group is the rest of the microenvironment **excluding tumour
    cells**: several of these channels are bright in tumour, and tumour is two
    thirds of the field, so including it would swamp the stromal comparison the
    panel is about.

    Significance bars are drawn for the two contrasts involving the NR state,
    so it is unambiguous which groups each P value refers to.
    """
    cc = cells[cells[group_col].isin(order)]
    long = cc.melt(id_vars=group_col, value_vars=markers,
                   var_name="marker", value_name="intensity")
    long["scaled"] = long.groupby("marker")["intensity"].transform(
        lambda v: v / v.median())
    sns.boxplot(data=long, x="marker", y="scaled", hue=group_col,
                order=markers, hue_order=order, palette=pal,
                fliersize=0, width=.78, ax=ax)
    ax.set_yscale("log")
    ax.set_ylabel("intensity / marker median", fontsize=20)
    ax.set_xlabel("")

    # bars sit just above the whiskers; only enough headroom for the two rows,
    # so the boxes keep the vertical space instead of the annotation
    lo, top = ax.get_ylim()
    ax.set_ylim(lo, top * 4.2)
    # ticks stop at the top of the data: the strip above holds the significance
    # bars and labelling it would imply the boxes reach that far
    decades = 10.0 ** np.arange(np.floor(np.log10(lo)),
                                np.ceil(np.log10(top)) + 1)
    ax.set_yticks([t for t in decades if lo <= t <= top])
    ax.yaxis.set_minor_locator(plt.matplotlib.ticker.NullLocator())

    off = {g: (i - 1) * 0.26 for i, g in enumerate(order)}   # 3 hues, width .78
    bars = [((order[0], order[1]), top * 1.25),
            ((order[0], order[2]), top * 2.20)]
    for i, m in enumerate(markers):
        for (a, b), f in bars:
            r = roi_stats[(roi_stats.marker == m)
                          & (roi_stats.comparison == f"{a} vs {b}")]
            if not len(r):
                continue
            pv = float(r.iloc[0].P)
            x1, x2 = i + off[a], i + off[b]
            y = f
            ax.plot([x1, x1, x2, x2],
                    [y, y * 1.13, y * 1.13, y], lw=1.2, color="0.25",
                    clip_on=False)
            ax.text((x1 + x2) / 2, y * 1.18, _stars(pv), ha="center",
                    va="bottom", fontsize=17,
                    color="#c0392b" if pv < 0.05 else "0.4")
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right", fontsize=21)
    plt.setp(ax.get_yticklabels(), fontsize=18)
    ax.legend(title="", fontsize=18, frameon=False, loc="upper left",
              bbox_to_anchor=(1.01, 1.0))


CAF_ORDER = ["NR CAF", "other CAF", "Other TME cell"]
MYE_ORDER = ["NR myeloid", "other myeloid", "Other TME cell"]
PAL = {"NR CAF": "#C4544F", "other CAF": "#7FA7C1",
       "NR myeloid": "#C4544F", "other myeloid": "#7FA7C1",
       "Other TME cell": "#B7B2AB"}

print("cells per group")
print(roi_cells.caf_group.value_counts().to_string())
print(roi_cells.mye_group.value_counts().to_string())

fig, axes = plt.subplots(2, 1, figsize=(13, 14.5))
roi_panel(axes[0], roi_cells, "caf_group", CAF_ORDER, CAF_MARKERS, roi_caf, PAL)
roi_panel(axes[1], roi_cells, "mye_group", MYE_ORDER, MYE_MARKERS, roi_mye, PAL)
fig.text(0.012, 0.005, "**** P < 1e-4   *** P < 1e-3   ** P < 0.01   "
         "* P < 0.05   ns not significant   (per-cell Mann-Whitney)",
         fontsize=16, color="0.3")
sns.despine(fig)
fig.tight_layout(rect=(0, 0.02, 1, 1))
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIGURES_DIR, f"R3-6_roi_quantification.{ext}"),
                bbox_inches="tight")
plt.show()

roi_caf.round(4)

# %%
roi_mye.round(4)
