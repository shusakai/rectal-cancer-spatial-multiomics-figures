#!/usr/bin/env python3
"""Supplementary Fig. 5a, b - NR CAFs and NR myeloid cells: proportion by response group at
resection (a) and proportion by distance from the tumor in the eight NR resections (b).

Source notebook : 20250214_BICRC_integrate.ipynb (0-based cell index)
                  a: cells 302, 304 ("Generality of response")
                  b: cells 298, 300 ("Generality of distance from tumor")
Environment     : envs/deep  (scipy 1.15.1, seaborn 0.13.2, matplotlib 3.10.0)
Inputs (config) : xenium_annotated_h5ad             (a; obs only)
                  skny_tumor_grid_h5ad {sample}      (b; obs only, Pt-1 ... Pt-8 resections)
Outputs         : <out_dir>/supp/sfig05/sfig05a_NR_CAF.png|pdf, sfig05a_NR_Myeloid.png|pdf
                  <out_dir>/supp/sfig05/sfig05b_NR_CAF.png|pdf, sfig05b_NR_Myeloid.png|pdf
                  <out_dir>/supp/sfig05/sfig05a_fraction_per_patient.tsv, sfig05a_tests.tsv
                  <out_dir>/supp/sfig05/sfig05b_fraction_per_bin.tsv, sfig05b_tests.tsv
                  <out_dir>/summary/sfig05ab.json
Run time        : 15 s, peak memory 1.0 GB (measured)

NR CAF = c3_POSTN+_CAF, c4_MMP11+_CAF, c0_Epi_CAF_boundary; NR myeloid = c7_OLR1+_Mye,
c5_CAF_Mye_boundary, c3_Epi_Mye_boundary.

a: number of NR CAF / NR myeloid cells of a patient at resection divided by all cells of the
   annotated object of that patient at resection; Kruskal-Wallis test over the three groups
   (figure title) and two-sided Mann-Whitney U tests between pairs of groups (brackets, raw P).
   Cell 303 of the notebook is an earlier version of the same panel (BH-adjusted P in the
   brackets); the published panel shows raw P values, i.e. cell 304.
b: 10-um grid squares at a distance of (0, 15] squares from the tumor contour, in bins of three
   squares; proportion = squares of the population / all squares of the bin; two-sided Wilcoxon
   signed-rank test of each bin against the first bin (paired by patient).  Cell 298 builds the
   table and draws a first version of the plot; the published panel is drawn by cell 300.

Only obs is read from the input objects (the cells call ad.read_h5ad).  The position of the
points along x in panel a is jittered with numpy's global random generator, which the notebook
did not seed.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _supp_common as S  # noqa: E402
from _supp_common import C, config  # noqa: E402

C.use_agg()
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy.stats import kruskal, mannwhitneyu, wilcoxon  # noqa: E402


def p_to_star(p):
    if np.isnan(p): return "n/a"
    if p < 1e-4: return "****"
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 5e-2: return "*"
    return "ns"


def add_bracket(ax, x1, x2, y, h, text, fontsize=10, lw=1.2):
    ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], lw=lw, c="black", clip_on=False)
    ax.text((x1+x2)/2, y+h, text, ha="center", va="bottom", fontsize=fontsize, clip_on=False)


# --------------------------------------------------------------------------------------- panel a
def panel_a(outdir):
    """Cells 302 and 304."""
    # cell 302 (obs of the annotated object)
    adata_obs = C.read_obs(config.path("xenium_annotated_h5ad"), ["Timepoint", "Patient", "Response", "subcluster"])

    # cell 304
    mpl.rcParams.update(mpl.rcParamsDefault)
    sns.set(style="ticks")

    # 1) Resection only
    obs_res = adata_obs.copy()
    obs_res["Timepoint"] = obs_res["Timepoint"].astype(str).str.strip()
    obs_res = obs_res[obs_res["Timepoint"] == "Resection"].copy()

    # 2) Response at patient level (mode), then SD/MPR/CR -> NR/MPR/pCR
    obs_res["Patient"] = obs_res["Patient"].astype(str).str.strip()
    obs_res["Response"] = obs_res["Response"].astype(str).str.strip()

    patient_resp_raw = (
        obs_res.groupby("Patient")["Response"]
        .agg(lambda x: x.mode().iloc[0] if len(x.mode()) else x.iloc[0])
    )

    resp_map = {"SD": "NR", "MPR": "MPR", "CR": "pCR"}
    patient_resp = patient_resp_raw.map(resp_map)

    obs_res = obs_res.drop(columns=["Response"], errors="ignore")
    obs_res = obs_res.merge(
        patient_resp.rename("Response3"),
        left_on="Patient",
        right_index=True,
        how="left",
    )

    _chk = obs_res.groupby("Patient")["Response3"].nunique()
    if (_chk > 1).any():
        bad = _chk[_chk > 1]
        raise ValueError(f"Some patients have >1 Response3 after fixing: {bad.to_dict()}")

    # 3) NR CAF / NR Myeloid from subcluster
    obs_res["subcluster"] = obs_res["subcluster"].astype(str).str.strip()

    nr_caf_sub = {"c3_POSTN+_CAF", "c4_MMP11+_CAF", "c0_Epi_CAF_boundary"}
    nr_mye_sub = {"c7_OLR1+_Mye", "c5_CAF_Mye_boundary", "c3_Epi_Mye_boundary"}

    def assign_nr_group(subc: str) -> str:
        if subc in nr_caf_sub:
            return "NR CAF"
        if subc in nr_mye_sub:
            return "NR Myeloid"
        return "Other"

    obs_res["NR_group"] = obs_res["subcluster"].map(assign_nr_group)
    obs_res = obs_res[obs_res["NR_group"].isin(["NR CAF", "NR Myeloid"])].copy()

    # 4) Abundance per patient at resection:
    #    fraction_all = (NR_group count) / (all resection cells of that patient)
    denom = (
        adata_obs.copy()
        .assign(Timepoint=lambda d: d["Timepoint"].astype(str).str.strip(),
                Patient=lambda d: d["Patient"].astype(str).str.strip())
        .query("Timepoint == 'Resection'")
        .groupby("Patient")
        .size()
        .rename("total_cells_resection")
        .reset_index()
    )

    cnt = (
        obs_res.groupby(["Patient", "Response3", "NR_group"])
        .size()
        .rename("n_cells")
        .reset_index()
    )

    cnt = cnt.merge(denom, on="Patient", how="left")
    cnt["fraction_all"] = cnt["n_cells"] / cnt["total_cells_resection"]

    print("Patients per Response3 (Resection):")
    print(
        cnt.drop_duplicates(["Patient", "Response3"])[["Patient", "Response3"]]
        .groupby("Response3")["Patient"].nunique()
    )

    # 5) Plot + stats (Kruskal + pairwise MWU), annotated with raw P values
    order_resp = ["NR", "MPR", "pCR"]
    pairs = [("NR", "MPR"), ("NR", "pCR"), ("MPR", "pCR")]

    tests = []
    for grp in ["NR CAF", "NR Myeloid"]:
        dfp = cnt[cnt["NR_group"] == grp].copy()
        dfp["Response3"] = pd.Categorical(dfp["Response3"], categories=order_resp, ordered=True)

        # overall Kruskal
        arrays = [dfp.loc[dfp["Response3"] == g, "fraction_all"].dropna().to_numpy() for g in order_resp]
        if all(len(a) > 0 for a in arrays) and sum(len(a) for a in arrays) >= 3:
            kw_p = kruskal(*arrays).pvalue
        else:
            kw_p = np.nan
        tests.append({"population": grp, "comparison": "NR / MPR / pCR", "test": "Kruskal-Wallis",
                      "n": "/".join(str(len(a)) for a in arrays), "statistic": np.nan, "P": kw_p})

        # pairwise MWU (raw p)
        pvals = []
        valid_pairs = []
        for a, b in pairs:
            xa = dfp.loc[dfp["Response3"] == a, "fraction_all"].dropna()
            xb = dfp.loc[dfp["Response3"] == b, "fraction_all"].dropna()
            if len(xa) < 2 or len(xb) < 2:
                pvals.append(np.nan)
            else:
                mw = mannwhitneyu(xa, xb, alternative="two-sided")
                pvals.append(mw.pvalue)
                tests.append({"population": grp, "comparison": f"{a} vs {b}",
                              "test": "Mann-Whitney U, two-sided", "n": f"{len(xa)}/{len(xb)}",
                              "statistic": mw.statistic, "P": mw.pvalue})
            valid_pairs.append((a, b))

        # plot
        fig, ax = plt.subplots(figsize=(3, 4))

        sns.violinplot(
            data=dfp, x="Response3", y="fraction_all",
            inner=None, color="lightgray", linewidth=0, cut=0, ax=ax
        )
        sns.stripplot(
            data=dfp, x="Response3", y="fraction_all",
            jitter=0.15, size=6, ax=ax
        )

        ax.set_title(f"{grp} @ Resection  (Kruskal p={kw_p:.2g})" if np.isfinite(kw_p) else f"{grp} @ Resection")
        ax.set_xlabel("")
        ax.set_ylabel("Fraction of all cells (Resection)")
        ax.grid(True, linestyle="--", linewidth=0.8, color="lightgray", axis="y")
        sns.despine(left=True, bottom=False)

        # brackets with raw p
        ymax = dfp["fraction_all"].max() if len(dfp) else 0.0
        ymin = dfp["fraction_all"].min() if len(dfp) else 0.0
        yrange = max(1e-6, ymax - ymin)

        y_start = ymax + 0.18 * yrange
        h = 0.05 * yrange
        step = 0.10 * yrange
        ax.set_ylim(top=y_start + len(pairs) * step + 2*h)

        x_pos = {g: i for i, g in enumerate(order_resp)}

        for level, ((a, b), p) in enumerate(zip(valid_pairs, pvals)):
            xa, xb = x_pos[a], x_pos[b]
            star = p_to_star(p)
            label = f"{star}  p={p:.2g}" if np.isfinite(p) else "n/a"
            add_bracket(ax, xa, xb, y=y_start + level * step, h=h, text=label, fontsize=10, lw=1.2)

        plt.tight_layout()
        C.savefig(outdir, f"sfig05a_{grp.replace(' ', '_')}", fig)

    cnt.to_csv(os.path.join(outdir, "sfig05a_fraction_per_patient.tsv"), sep="\t", index=False)
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(outdir, "sfig05a_tests.tsv"), sep="\t", index=False)
    return cnt, tests


# --------------------------------------------------------------------------------------- panel b
def panel_b(outdir):
    """Cells 298 (table) and 300 (plot)."""
    mpl.rcParams.update(mpl.rcParamsDefault)

    # ---- cell 298: settings
    sample_ls = [
        "Pt-1_Resection", "Pt-2_Resection", "Pt-3_Resection", "Pt-4_Resection",
        "Pt-5_Resection", "Pt-6_Resection", "Pt-7_Resection", "Pt-8_Resection",
    ]

    bin_w = 3
    max_d = 15
    bin_edges = np.arange(0, max_d + bin_w, bin_w)  # [0,3,6,9,12,15]
    um_per_unit = 10

    rename_map = {
        'c3_POSTN+_CAF': "NR CAF", 'c4_MMP11+_CAF': "NR CAF", 'c0_Epi_CAF_boundary': "NR CAF",
        'c7_OLR1+_Mye': "NR Myeloid", 'c5_CAF_Mye_boundary': "NR Myeloid", 'c3_Epi_Mye_boundary': "NR Myeloid",
    }
    celltypes = ["NR CAF", "NR Myeloid"]

    abundance_mode = "bin_fraction"

    # ---- cell 298: 1) abundance per bin
    rows = []

    for s in sample_ls:
        grid_obs = C.read_obs(config.path("skny_tumor_grid_h5ad", sample=s), ["euclidean", "subcluster"])

        eu = pd.to_numeric(grid_obs["euclidean"], errors="coerce")
        sub = grid_obs["subcluster"].astype(str).replace(rename_map)

        # 0 < d <= 15
        use = (eu > 0) & (eu <= max_d) & eu.notna()
        eu = eu[use]
        sub = sub[use]

        # bin assignment: (0,3], (3,6], ...
        b = pd.cut(eu, bins=bin_edges, right=True, include_lowest=False)

        denom_global = len(sub)

        for interval in b.cat.categories:
            mask = (b == interval)
            sub_bin = sub[mask]
            denom_bin = len(sub_bin)

            denom = denom_bin if abundance_mode == "bin_fraction" else denom_global
            if denom == 0:
                for ct in celltypes:
                    rows.append({"sample": s, "bin": str(interval), "celltype": ct,
                                 "n": 0, "denom": 0, "abundance": np.nan})
                continue

            for ct in celltypes:
                n = int((sub_bin == ct).sum())
                rows.append({"sample": s, "bin": str(interval), "celltype": ct,
                             "n": n, "denom": int(denom), "abundance": n / denom})

    res = pd.DataFrame(rows)

    # ---- cell 298: 2) bin labels in um
    def interval_str_to_um_label(s: str, um_per_unit: float = 10) -> str:
        s2 = s.strip().replace("(", "").replace("]", "").replace(")", "")
        a, b = [float(x.strip()) for x in s2.split(",")]
        a_um = a * um_per_unit
        b_um = b * um_per_unit
        if a == 0:
            return f"(0, {int(b_um)}μm]"
        return f"({int(a_um)}, {int(b_um)}μm]"

    bin_intervals = list(pd.cut(pd.Series([1.0]), bins=bin_edges, right=True, include_lowest=False).cat.categories)
    bin_strs = [str(iv) for iv in bin_intervals]
    bin_labels_um = [interval_str_to_um_label(s, um_per_unit=um_per_unit) for s in bin_strs]
    bin_map = dict(zip(bin_strs, bin_labels_um))

    res["bin_um"] = res["bin"].map(bin_map)
    res["bin_um"] = pd.Categorical(res["bin_um"], categories=bin_labels_um, ordered=True)

    baseline_label = bin_labels_um[0]

    # ---- cell 300
    mpl.rcParams.update(mpl.rcParamsDefault)
    sns.set(style="ticks")

    res = res.copy()
    res["bin_um"] = pd.Categorical(res["bin_um"], categories=bin_labels_um, ordered=True)

    tests = []
    for ct in celltypes:
        df_ct = res[res["celltype"] == ct].copy()

        # wide: bin x sample
        wide = df_ct.pivot_table(index="bin_um", columns="sample", values="abundance", aggfunc="first")
        wide = wide.reindex(bin_labels_um)

        # long for violin/lines
        df_melted = wide.reset_index().melt(id_vars=["bin_um"], var_name="PatientID", value_name="Abundance")
        df_melted = df_melted.dropna(subset=["Abundance"])

        # p-values vs baseline (paired)
        pvals = {}
        base = wide.loc[baseline_label] if baseline_label in wide.index else None
        for bl in bin_labels_um[1:]:
            if base is None or bl not in wide.index:
                pvals[bl] = np.nan
                continue
            y = wide.loc[bl]
            ok = base.notna() & y.notna()
            if ok.sum() < 2:
                pvals[bl] = np.nan
            else:
                w = wilcoxon(base[ok], y[ok], zero_method="wilcox", alternative="two-sided")
                pvals[bl] = w.pvalue
                tests.append({"population": ct, "comparison": f"{baseline_label} vs {bl}",
                              "test": "Wilcoxon signed-rank, two-sided", "n": int(ok.sum()),
                              "statistic": w.statistic, "P": w.pvalue})

        # ---- figure ----
        fig, ax = plt.subplots(figsize=(7, 5))

        sns.violinplot(
            data=df_melted,
            x="bin_um",
            y="Abundance",
            inner=None,
            color="lightgray",
            linewidth=0,
            ax=ax
        )

        for patient_id, group in df_melted.groupby("PatientID"):
            ax.plot(
                group["bin_um"],
                group["Abundance"],
                marker="o",
                markersize=2,
                linewidth=1.3,
                alpha=1.0,
                label=patient_id
            )

        ax.grid(True, which="both", axis="both", linestyle="--", linewidth=0.8, color="lightgray")
        ax.set_xlabel("")
        ax.set_ylabel(
            "Proportion" if abundance_mode == "bin_fraction" else "Abundance (fraction of all cells)",
            fontsize=12
        )
        ax.set_title(f"{ct}", fontsize=13)

        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=12)
        ax.set_xlim(-0.7, len(bin_labels_um) - 0.5)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: f"{x:.3f}"))

        # ---- brackets ----
        baseline_idx = 0
        ymax = df_melted["Abundance"].max() if len(df_melted) else 0.0
        ymin = df_melted["Abundance"].min() if len(df_melted) else 0.0
        yrange = max(1e-6, ymax - ymin)

        y_start = ymax + 0.20 * yrange
        h = 0.05 * yrange
        step = 0.10 * yrange

        n_comp = len(bin_labels_um) - 1
        ax.set_ylim(top=y_start + n_comp * step + 2*h)

        level = 0
        for i, bl in enumerate(bin_labels_um):
            if i == baseline_idx:
                continue
            p = pvals.get(bl, np.nan)
            star = p_to_star(p)
            label = (f"{star}  p={p:.2g}" if np.isfinite(p) else "n/a")
            y = y_start + level * step
            add_bracket(ax, baseline_idx, i, y=y, h=h, text=label, fontsize=10, lw=1.2)
            level += 1

        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", title="Patient", frameon=False)
        sns.despine(left=True, bottom=False)
        plt.tight_layout()
        C.savefig(outdir, f"sfig05b_{ct.replace(' ', '_')}", fig)

    res.to_csv(os.path.join(outdir, "sfig05b_fraction_per_bin.tsv"), sep="\t", index=False)
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(outdir, "sfig05b_tests.tsv"), sep="\t", index=False)
    return res, tests


def main():
    t0 = time.time()
    outdir = config.out_dir("supp", "sfig05")

    cnt, tests_a = panel_a(outdir)
    res, tests_b = panel_b(outdir)

    def p_table(tests):
        return {pop: {r.comparison: float(r.P) for r in tests[tests["population"] == pop].itertuples()}
                for pop in tests["population"].unique()}

    S.write_summary("sfig05ab", {
        "a_n_patients_per_group": cnt.drop_duplicates("Patient").groupby("Response3")["Patient"].nunique().to_dict(),
        "a_tests_P": p_table(tests_a),
        "b_n_patients": int(res["sample"].nunique()),
        "b_bins": list(res["bin_um"].cat.categories),
        "b_wilcoxon_vs_first_bin_P": p_table(tests_b),
    }, t0)


if __name__ == "__main__":
    main()
