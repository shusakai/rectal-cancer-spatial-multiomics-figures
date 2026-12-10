#!/usr/bin/env python3
"""Fig. 7f (analysis) - in-vitro co-culture RNA-seq: EMT scores, differential expression and
gene-set enrichment across culture conditions and time points.

Source script   : emt_analysis.py of the in-vitro RNA-seq analysis (kept as it was run; only
                  the file locations come from config.py, and a summary is written at the end)
Environment     : envs/invitro.pip.txt  (Python 3.12; gseapy 1.3.1, pydeseq2 0.5.4)
Inputs (config) : invitro_counts_tsv     featureCounts gene counts (genes x 36 samples; columns
                                         gene_name, gene_type, then samples)
                  invitro_tpm_tsv        TPM from the same counts (column gene_name, then samples)
                  invitro_hallmark_gmt   MSigDB Hallmark gene sets v2025.1 (gene symbols)
Outputs         : <out_dir>/fig7/invitro/sample_metadata.tsv, emt_scores_per_sample.tsv,
                  emt_scores_by_condition.tsv, de/<series>__<contrast>.tsv,
                  gsea_hallmark_all_contrasts.tsv, emt_markers_DE_all_contrasts.tsv,
                  mix_composition_nnls.tsv, mix_observed_vs_expected_emt.tsv,
                  fig1-fig4 (overview figures of the script), summary.md
                  <out_dir>/summary/fig7f_analysis.json

Steps: gene IDs are collapsed to symbols (ID with the highest total count per symbol);
single-sample GSEA of the Hallmark EMT set on log2(TPM + 1) (gseapy.ssgsea,
sample_norm_method="rank", seed=0; genes with TPM > 1 in at least 3 samples); DESeq2 per
culture series (pydeseq2, design "~stage", genes with at least 10 counts in the series; Wald
test for the three stage contrasts); preranked GSEA of the Hallmark sets on the Wald statistic
(gseapy.prerank, 1,000 permutations, seed=0, set size 10-1,000).
The published panel is drawn from these tables by fig7f_invitro_panel.py.
"""
import os, re, warnings, json
import sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common, config
t0 = time.time()
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.optimize import nnls
import gseapy as gp
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

OUT = config.out_dir("fig7", "invitro"); os.makedirs(f"{OUT}/de", exist_ok=True); os.makedirs(f"{OUT}/gsea", exist_ok=True)
GMT = config.path("invitro_hallmark_gmt")

# ---------------- palette ----------------
C = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", yellow="#eda100", magenta="#e87ba4", green="#008300", violet="#4a3aa7", red="#e34948")
TXT, TXT2, GRID = "#0b0b0b", "#52514e", "#e5e4e0"
DIV = LinearSegmentedColormap.from_list("div", ["#0d366b", "#2a78d6", "#f0efec", "#e34948", "#7a1212"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 200, "figure.facecolor": "white"})
from invitro_style import *

# ---------------- design ----------------
STAGES = ["base", "sham72", "rt72"]
STAGE_LABEL = {"base": "24h 0Gy", "sham72": "72h 0Gy×5fr", "rt72": "72h 5Gy×5fr"}
SERIES = {  # series -> (prefix->stage), display, color
    "Indirect HCT(+hCAF)": dict(map={"ID_HCT": "base", "ID_HCTC": "sham72", "ID_HCTCRT": "rt72"}, color=C["blue"],
                                stage_label={"base": "HCT-only", "sham72": "+hCAF 72h 0Gy×5fr", "rt72": "+hCAF 72h 5Gy×5fr"}),
    "Direct HCT-only":     dict(map={"D_HCT24": "base", "D_HCT72": "sham72", "D_HCT72RT": "rt72"}, color=C["orange"], stage_label=STAGE_LABEL),
    "Direct hCAF-only":    dict(map={"D_CAF24": "base", "D_CAF72": "sham72", "D_CAF72RT": "rt72"}, color=C["aqua"], stage_label=STAGE_LABEL),
    "Direct HCT+hCAF":     dict(map={"D_MIX24": "base", "D_MIX72": "sham72", "D_MIX72RT": "rt72"}, color=C["violet"], stage_label=STAGE_LABEL),
}
CONTRASTS = [("sham72", "base"), ("rt72", "base"), ("rt72", "sham72")]

# ---------------- curated EMT markers ----------------
EPI = ["CDH1", "EPCAM", "KRT8", "KRT18", "KRT19", "CLDN1", "CLDN4", "CLDN7", "OCLN", "TJP1", "DSP", "ESRP1", "ESRP2", "GRHL2", "OVOL1", "OVOL2", "CDH3", "MUC1", "ELF3", "RAB25"]
MES = ["VIM", "CDH2", "FN1", "SNAI1", "SNAI2", "TWIST1", "TWIST2", "ZEB1", "ZEB2", "MMP2", "MMP9", "MMP14", "ITGA5", "ITGB1", "SPARC", "TGFB1", "TGFBI", "COL1A1", "COL1A2", "COL3A1", "COL5A1", "ACTA2", "FOXC2", "S100A4", "SERPINE1", "POSTN", "TNC", "WNT5A", "LEF1", "PRRX1", "VCAN", "FAP", "PDGFRB", "CDH11", "AXL", "LOX", "TAGLN"]
EMT_RELATED_HALLMARKS = ["HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION", "HALLMARK_TGF_BETA_SIGNALING", "HALLMARK_TNFA_SIGNALING_VIA_NFKB", "HALLMARK_HYPOXIA",
                         "HALLMARK_IL6_JAK_STAT3_SIGNALING", "HALLMARK_WNT_BETA_CATENIN_SIGNALING", "HALLMARK_NOTCH_SIGNALING", "HALLMARK_HEDGEHOG_SIGNALING",
                         "HALLMARK_APICAL_JUNCTION", "HALLMARK_KRAS_SIGNALING_UP", "HALLMARK_INFLAMMATORY_RESPONSE", "HALLMARK_P53_PATHWAY",
                         "HALLMARK_G2M_CHECKPOINT", "HALLMARK_E2F_TARGETS", "HALLMARK_INTERFERON_GAMMA_RESPONSE", "HALLMARK_MYC_TARGETS_V1"]

# ---------------- load ----------------
cnt = pd.read_csv(config.path("invitro_counts_tsv"), sep="\t", index_col=0)
tpm = pd.read_csv(config.path("invitro_tpm_tsv"), sep="\t", index_col=0)
gene_name = cnt["gene_name"]; gene_type = cnt["gene_type"]
cnt = cnt.drop(columns=["gene_name", "gene_type"]); tpm = tpm.drop(columns=["gene_name"])
samples = list(cnt.columns)
# collapse to symbol (keep the highest-expressed ID per symbol)
order = cnt.sum(axis=1).sort_values(ascending=False).index
keep = pd.Series(order).groupby(gene_name.loc[order].values).first()
sym_ids = keep.values; sym = keep.index
cnt_s = cnt.loc[sym_ids]; cnt_s.index = sym
tpm_s = tpm.loc[sym_ids]; tpm_s.index = sym
ltpm = np.log2(tpm_s + 1)

meta = []
for s in samples:
    pref = s.rsplit("_", 1)[0]
    for ser, d in SERIES.items():
        if pref in d["map"]:
            meta.append(dict(sample=s, prefix=pref, series=ser, stage=d["map"][pref], stage_idx=STAGES.index(d["map"][pref]),
                             condition=f"{ser} | {d['stage_label'][d['map'][pref]]}", rep=s.rsplit('_', 1)[1]))
meta = pd.DataFrame(meta).set_index("sample").loc[samples]
meta.to_csv(f"{OUT}/sample_metadata.tsv", sep="\t")
cond_order = [f"{ser} | {d['stage_label'][st]}" for ser, d in SERIES.items() for st in STAGES]

# ---------------- per-sample EMT scores ----------------
hall = {}
for line in open(GMT):
    p = line.rstrip("\n").split("\t"); hall[p[0]] = p[2:]
emt_set = hall["HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION"]
expressed = ltpm.index[(tpm_s > 1).sum(axis=1) >= 3]
ss = gp.ssgsea(data=ltpm.loc[expressed], gene_sets={"HALLMARK_EMT": emt_set, "EPI_markers": EPI, "MES_markers": MES},
               outdir=None, sample_norm_method="rank", no_plot=True, threads=8, seed=0)
ssr = ss.res2d.pivot(index="Name", columns="Term", values="NES").astype(float).loc[samples]
z = ltpm.sub(ltpm.mean(axis=1), axis=0).div(ltpm.std(axis=1).replace(0, np.nan), axis=0)
epi_z = z.reindex(EPI).dropna(how="all"); mes_z = z.reindex(MES).dropna(how="all")
scores = pd.DataFrame({"hallmark_EMT_ssGSEA_NES": ssr["HALLMARK_EMT"], "EPI_ssGSEA_NES": ssr["EPI_markers"], "MES_ssGSEA_NES": ssr["MES_markers"],
                       "EPI_zscore": epi_z.mean(), "MES_zscore": mes_z.mean()})
scores["EMT_score_M_minus_E"] = scores["MES_zscore"] - scores["EPI_zscore"]
scores = meta.join(scores)
scores.to_csv(f"{OUT}/emt_scores_per_sample.tsv", sep="\t", float_format="%.4f")
score_cols = ["hallmark_EMT_ssGSEA_NES", "EPI_zscore", "MES_zscore", "EMT_score_M_minus_E"]
by_cond = scores.groupby(["series", "stage", "condition"])[score_cols].agg(["mean", "std"])
by_cond.columns = ["_".join(c) for c in by_cond.columns]
by_cond = by_cond.reset_index().set_index("condition").loc[cond_order]
by_cond.to_csv(f"{OUT}/emt_scores_by_condition.tsv", sep="\t", float_format="%.4f")

# ---------------- MIX composition (NNLS on TPM, matched stage) ----------------
comp = []
hv = tpm_s.loc[expressed]
for st in STAGES:
    h = hv[meta.index[(meta.series == "Direct HCT-only") & (meta.stage == st)]].mean(axis=1)
    c = hv[meta.index[(meta.series == "Direct hCAF-only") & (meta.stage == st)]].mean(axis=1)
    A = np.vstack([h.values, c.values]).T
    for s in meta.index[(meta.series == "Direct HCT+hCAF") & (meta.stage == st)]:
        w, _ = nnls(A, hv[s].values)
        comp.append(dict(sample=s, stage=st, w_HCT=w[0], w_CAF=w[1], frac_CAF=w[1] / w.sum()))
comp = pd.DataFrame(comp).set_index("sample"); comp.to_csv(f"{OUT}/mix_composition_nnls.tsv", sep="\t", float_format="%.4f")

# expected EMT score of an in-silico mixture with the same composition
exp_rows = []
for s, r in comp.iterrows():
    st = r.stage
    h = tpm_s[meta.index[(meta.series == "Direct HCT-only") & (meta.stage == st)]].mean(axis=1)
    c = tpm_s[meta.index[(meta.series == "Direct hCAF-only") & (meta.stage == st)]].mean(axis=1)
    mix = np.log2(r.w_HCT * h + r.w_CAF * c + 1)
    zz = (mix - ltpm.mean(axis=1)) / ltpm.std(axis=1).replace(0, np.nan)
    exp_rows.append(dict(sample=s, expected_EPI_z=zz.reindex(EPI).mean(), expected_MES_z=zz.reindex(MES).mean()))
exp_df = pd.DataFrame(exp_rows).set_index("sample")
exp_df["expected_EMT_score"] = exp_df.expected_MES_z - exp_df.expected_EPI_z
exp_df["observed_EMT_score"] = scores.loc[exp_df.index, "EMT_score_M_minus_E"]
exp_df["observed_minus_expected"] = exp_df.observed_EMT_score - exp_df.expected_EMT_score
exp_df = comp.join(exp_df.drop(columns=[]))
exp_df.to_csv(f"{OUT}/mix_observed_vs_expected_emt.tsv", sep="\t", float_format="%.4f")

# ---------------- DESeq2 per series + GSEA ----------------
de_all, gsea_all, marker_rows = {}, [], []
for ser, d in SERIES.items():
    idx = meta.index[meta.series == ser]
    cts = cnt_s[idx].T.round().astype(int)
    cts = cts.loc[:, (cts.sum(axis=0) >= 10)]
    md = meta.loc[idx, ["stage"]].copy()
    dds = DeseqDataSet(counts=cts, metadata=md, design="~stage", quiet=True)
    dds.deseq2()
    for a, b in CONTRASTS:
        st = DeseqStats(dds, contrast=["stage", a, b], quiet=True); st.summary()
        res = st.results_df.copy(); res.index.name = "gene"
        res["gene_type"] = gene_type.reindex(keep.reindex(res.index).values).values
        tag = f"{ser.replace(' ', '_').replace('(', '').replace(')', '').replace('+', 'plus')}__{a}_vs_{b}"
        res.sort_values("padj").to_csv(f"{OUT}/de/{tag}.tsv", sep="\t", float_format="%.4g")
        de_all[(ser, f"{a}_vs_{b}")] = res
        n_up = int(((res.padj < 0.05) & (res.log2FoldChange > 1)).sum()); n_dn = int(((res.padj < 0.05) & (res.log2FoldChange < -1)).sum())
        # markers
        for g in EPI + MES:
            if g in res.index:
                marker_rows.append(dict(series=ser, contrast=f"{a}_vs_{b}", gene=g, cls="E" if g in EPI else "M",
                                        log2FC=res.loc[g, "log2FoldChange"], padj=res.loc[g, "padj"], baseMean=res.loc[g, "baseMean"]))
        # GSEA prerank on Wald stat
        rnk = res["stat"].dropna().sort_values(ascending=False)
        pre = gp.prerank(rnk=rnk, gene_sets=GMT, permutation_num=1000, seed=0, outdir=None, min_size=10, max_size=1000, threads=8, verbose=False)
        g = pre.res2d[["Term", "NES", "FDR q-val", "NOM p-val", "Lead_genes"]].copy()
        g.insert(0, "contrast", f"{a}_vs_{b}"); g.insert(0, "series", ser); g["n_DE_up"] = n_up; g["n_DE_down"] = n_dn
        gsea_all.append(g)
        print(f"{ser:22s} {a} vs {b}: DE up={n_up} down={n_dn}; EMT NES={g.loc[g.Term=='HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION','NES'].values[0]:.2f} FDR={g.loc[g.Term=='HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION','FDR q-val'].values[0]:.3g}")
gsea_all = pd.concat(gsea_all); gsea_all["NES"] = gsea_all["NES"].astype(float); gsea_all["FDR q-val"] = gsea_all["FDR q-val"].astype(float)
gsea_all.to_csv(f"{OUT}/gsea_hallmark_all_contrasts.tsv", sep="\t", index=False, float_format="%.4g")
markers = pd.DataFrame(marker_rows); markers.to_csv(f"{OUT}/emt_markers_DE_all_contrasts.tsv", sep="\t", index=False, float_format="%.4g")

# ---------------- figures ----------------
# 1. time-course of EMT scores (small multiples per score, 4 series)
fig, ax = plt.subplots(1, 1, figsize=(6.8, 4.2)); axes = [ax]
for ax, col, ttl in zip(axes, ["hallmark_EMT_ssGSEA_NES"], ["Hallmark EMT (ssGSEA NES)"]):
    for ser, d in SERIES.items():
        sub = by_cond[by_cond.series == ser].set_index("stage").loc[STAGES]
        x = np.arange(3); m = sub[f"{col}_mean"].values; sd = sub[f"{col}_std"].values
        ax.errorbar(x, m, yerr=sd, color=d["color"], lw=2, marker="o", ms=6, mec="white", mew=1.5, capsize=2, label=ser)
        pts = scores[scores.series == ser]
        ax.scatter(pts.stage_idx + np.random.default_rng(0).uniform(-0.08, 0.08, len(pts)), pts[col], color=d["color"], s=10, alpha=0.5, zorder=3)
    ax.set_xticks(range(3)); ax.set_xticklabels(["24h\n0Gy", "72h\n0Gy×5fr", "72h\n5Gy×5fr"], fontsize=12); ax.tick_params(axis="y", labelsize=12); ax.set_title(""); ax.set_axisbelow(True)
axes[0].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=12, markerscale=1.3)
ax.set_ylabel("Hallmark EMT ssGSEA score", fontsize=13); fig.tight_layout(); fig.savefig(f"{OUT}/fig1_emt_scores_timecourse.png"); plt.close(fig)

# 2. heatmap of curated markers (z of condition means)
cm = ltpm.groupby(meta.condition, axis=1).mean()[cond_order]
mk = [g for g in EPI + MES if g in cm.index and tpm_s.loc[g].max() > 1]
hz = cm.loc[mk]; hz = hz.sub(hz.mean(axis=1), axis=0).div(hz.std(axis=1).replace(0, np.nan), axis=0)
fig, ax = plt.subplots(figsize=(9, 0.22 * len(mk) + 2.2))
im = ax.imshow(hz.values, cmap=DIV, norm=TwoSlopeNorm(vcenter=0, vmin=-2.2, vmax=2.2), aspect="auto")
box(ax)
ax.set_yticks(range(len(mk))); ax.set_yticklabels([f"{g}  ({'E' if g in EPI else 'M'})" for g in mk], fontsize=8.5)
ax.set_xticks(range(len(cond_order))); ax.set_xticklabels([c.replace(" | ", "\n") for c in cond_order], rotation=90, fontsize=8.5)
n_epi = sum(g in EPI for g in mk); ax.axhline(n_epi - 0.5, color=TXT, lw=0.8)
for i in [3, 6, 9]: ax.axvline(i - 0.5, color="white", lw=2)
cb = fig.colorbar(im, ax=ax, shrink=0.4, pad=0.02); cb.set_label("z-score of mean log2(TPM+1)", color=TXT2)
ax.set_title("Curated EMT markers (E = epithelial, M = mesenchymal), condition means", color=TXT, fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_emt_marker_heatmap.png"); plt.close(fig)

# 3. GSEA NES matrix (EMT-related hallmarks x 12 contrasts)
gm = gsea_all.copy(); gm["col"] = gm.series + "\n" + gm.contrast.str.replace("_vs_", " vs ")
cols = [f"{ser}\n{a} vs {b}" for ser in SERIES for a, b in CONTRASTS]
nes = gm.pivot(index="Term", columns="col", values="NES").reindex(index=EMT_RELATED_HALLMARKS, columns=cols)
fdr = gm.pivot(index="Term", columns="col", values="FDR q-val").reindex(index=EMT_RELATED_HALLMARKS, columns=cols)
fig, ax = plt.subplots(figsize=(11, 6.2))
im = ax.imshow(nes.values, cmap=DIV, norm=TwoSlopeNorm(vcenter=0, vmin=-3, vmax=3), aspect="auto")
box(ax)
for i in range(nes.shape[0]):
    for j in range(nes.shape[1]):
        v, q = nes.values[i, j], fdr.values[i, j]
        if np.isfinite(v): ax.text(j, i, f"{v:.1f}" + ("**" if q < 0.01 else "*" if q < 0.05 else ""), ha="center", va="center", fontsize=8.5, color="white" if abs(v) > 1.8 else TXT)
ax.set_yticks(range(len(EMT_RELATED_HALLMARKS))); ax.set_yticklabels([t.replace("HALLMARK_", "").replace("_", " ").title() for t in EMT_RELATED_HALLMARKS], fontsize=8.5)
ax.set_xticks(range(len(cols))); ax.set_xticklabels([c.replace("sham72", "72h 0Gy").replace("rt72", "72h 5Gy").replace("base", "24h/HCT-only") for c in cols], rotation=90, fontsize=8.5)
for i in [3, 6, 9]: ax.axvline(i - 0.5, color="white", lw=2)
cb = fig.colorbar(im, ax=ax, shrink=0.5, pad=0.02); cb.set_label("GSEA NES (* FDR<0.05, ** FDR<0.01)", color=TXT2)
ax.set_title("Hallmark pathway enrichment (GSEA on DESeq2 statistic) — EMT-related sets", color=TXT, fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_gsea_hallmark_emt_related.png"); plt.close(fig)

# 4. marker log2FC dot plot for the 3 HCT-containing series (RT effect and co-culture effect)
fig, axes = plt.subplots(1, 3, figsize=(13, 0.2 * len(mk) + 2), sharey=True)
for ax, (a, b) in zip(axes, CONTRASTS):
    for k, (ser, d) in enumerate(SERIES.items()):
        sub = markers[(markers.series == ser) & (markers.contrast == f"{a}_vs_{b}")].set_index("gene").reindex(mk)
        y = np.arange(len(mk)) + (k - 1.5) * 0.18
        sig = sub.padj < 0.05
        ax.scatter(sub.log2FC, y, s=np.where(sig, 22, 8), color=d["color"], alpha=np.where(sig, 1, 0.35), edgecolor="white", lw=0.5, label=ser if ax is axes[0] else None)
    ax.axvline(0, color=TXT2, lw=0.8); ax.set_yticks(range(len(mk))); ax.set_yticklabels(mk, fontsize=8.5); ax.invert_yaxis()
    ax.set_title(f"{a} vs {b}".replace("sham72", "72h 0Gy×5fr").replace("rt72", "72h 5Gy×5fr").replace("base", "24h / HCT-only"), color=TXT, fontsize=9)
    ax.set_xlabel("log2 fold change"); ax.set_axisbelow(True); ax.axhline(n_epi - 0.5, color=TXT, lw=0.6)
axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_emt_markers_log2fc.png"); plt.close(fig)

# ---------------- summary ----------------
emt = gsea_all[gsea_all.Term == "HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION"].set_index(["series", "contrast"])
lines = ["# EMT time-course summary (auto-generated)", "", "## Hallmark EMT GSEA per contrast", "", "| series | contrast | NES | FDR | DE genes up/down (padj<0.05, |LFC|>1) |", "|---|---|---|---|---|"]
for (ser, con), r in emt.iterrows():
    lines.append(f"| {ser} | {con} | {r.NES:.2f} | {r['FDR q-val']:.2g} | {r.n_DE_up} / {r.n_DE_down} |")
lines += ["", "## EMT scores by condition (mean ± SD)", "", "| condition | Hallmark EMT NES | EMT score (M−E) | EPI z | MES z |", "|---|---|---|---|---|"]
for c, r in by_cond.iterrows():
    lines.append(f"| {c} | {r.hallmark_EMT_ssGSEA_NES_mean:.3f} ± {r.hallmark_EMT_ssGSEA_NES_std:.3f} | {r.EMT_score_M_minus_E_mean:.2f} ± {r.EMT_score_M_minus_E_std:.2f} | {r.EPI_zscore_mean:.2f} | {r.MES_zscore_mean:.2f} |")
lines += ["", "## Direct HCT+hCAF composition (NNLS, TPM)", "", "| sample | stage | est. CAF fraction | observed EMT | expected from mixture | obs − exp |", "|---|---|---|---|---|---|"]
for s, r in exp_df.iterrows():
    lines.append(f"| {s} | {r.stage} | {r.frac_CAF:.2f} | {r.observed_EMT_score:.2f} | {r.expected_EMT_score:.2f} | {r.observed_minus_expected:+.2f} |")
open(f"{OUT}/summary.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# ---------------- summary for VALIDATION.md ----------------
common.write_summary("fig7f_analysis", {
    "n_samples": int(len(samples)), "n_gene_symbols": int(len(sym)), "n_genes_expressed": int(len(expressed)),
    "samples_per_series": {k: int(v) for k, v in meta.series.value_counts().items()},
    "hallmark_EMT_GSEA": [{"series": ser, "contrast": con, "NES": float(r.NES), "FDR_q": float(r["FDR q-val"]),
                           "n_DE_up": int(r.n_DE_up), "n_DE_down": int(r.n_DE_down)} for (ser, con), r in emt.iterrows()],
}, t0)
print("DONE")
