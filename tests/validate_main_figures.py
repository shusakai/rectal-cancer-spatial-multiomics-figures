#!/usr/bin/env python3
"""Compare the outputs of the reproduce/ scripts with the published Source Data of the main
figures.

Usage           : python tests/validate_main_figures.py [--panels fig2d fig5a ...]
Environment     : envs/deep (pandas, numpy, openpyxl)
Inputs (config) : source_data_xlsx   Source Data file of the main figures (published with the
                                     paper; one sheet per panel)
                  out_dir            tables and summaries written by the reproduce/ scripts
Output          : <out_dir>/validation/validation_main_figures.tsv and the same table on screen
                  (panel, check, number of values compared, largest difference, tolerance,
                  PASS / FAIL / NOT RUN).  Exit status 1 if a check fails.

Only panels with a sheet in the Source Data file are covered.  "NOT RUN" means that the output
of the corresponding script was not found in out_dir.  Differences are absolute unless stated;
P values are compared as log10(P) with P = 0 set to 1e-300.
"""
import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "reproduce"))
import config  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROWS = []
OUT = None
WB = None
RESP = [f"Pt-{i}" for i in range(1, 25)]


# ----------------------------------------------------------------------------- helpers
class NotRun(Exception):
    pass


def out_file(*parts):
    p = os.path.join(OUT, *parts)
    if not os.path.exists(p):
        raise NotRun(os.path.join(*parts))
    return p


def summary(name):
    return json.load(open(out_file("summary", name + ".json"), encoding="utf-8"))


def blocks(sheet):
    """Tables of one sheet: {title: DataFrame}.  A table is a row with one filled cell (title),
    a header row and data rows up to the next empty row."""
    rows = [list(r) for r in WB[sheet].iter_rows(values_only=True)]
    res, i = {}, 0
    while i < len(rows) - 1:
        cur = [v for v in rows[i] if v is not None]
        nxt = [v for v in rows[i + 1] if v is not None]
        if len(cur) == 1 and rows[i][0] is not None and len(nxt) > 1:
            hdr = rows[i + 1]
            n = max(j for j, v in enumerate(hdr) if v is not None) + 1
            j, data = i + 2, []
            while j < len(rows) and any(v is not None for v in rows[j]):
                data.append(rows[j][:n])
                j += 1
            res[str(cur[0])] = pd.DataFrame(data, columns=[str(h) for h in hdr[:n]])
            i = j
        else:
            i += 1
    return res


def blk(sheet, prefix):
    for title, df in blocks(sheet).items():
        if title.startswith(prefix):
            return df
    raise KeyError(f"{sheet}: no table starting with {prefix!r}")


def col(df, prefix):
    names = df.columns if hasattr(df, "columns") else df.index
    for c in names:
        if c.startswith(prefix):
            return c
    raise KeyError(f"no column starting with {prefix!r} in {list(names)}")


def record(panel, check, n, diff, tol, ok, note=""):
    ROWS.append({"panel": panel, "check": check, "n_values": n,
                 "max_difference": "" if diff is None else f"{diff:.3g}",
                 "tolerance": "" if tol is None else f"{tol:g}", "status": "PASS" if ok else "FAIL", "note": note})


def num(panel, check, mine, ref, tol, note=""):
    a = np.asarray(mine, dtype=float).ravel()
    b = np.asarray(ref, dtype=float).ravel()
    if a.shape != b.shape:
        record(panel, check, len(b), None, tol, False, f"shape {a.shape} vs {b.shape}")
        return
    nan_same = bool(np.array_equal(np.isnan(a), np.isnan(b)))
    d = float(np.nanmax(np.abs(a - b))) if len(a) and not np.all(np.isnan(a - b)) else 0.0
    record(panel, check, len(b), d, tol, nan_same and d <= tol, note)


def same(panel, check, mine, ref, note=""):
    a, b = list(mine), list(ref)
    record(panel, check, len(b), None, None, a == b, note)


def logp(x):
    return np.log10(np.clip(np.asarray(x, dtype=float), 1e-300, None))


def deg(panel, sheet, title, path):
    """Volcano tables: log2 fold change, z score, P, adjusted P and colour class per gene."""
    ref = blk(sheet, title).set_index("Gene")
    mine = pd.read_table(path, index_col=0).set_index("names").reindex(ref.index)
    same(panel, "genes of the table", sorted(pd.read_table(path, index_col=0)["names"]), sorted(ref.index))
    num(panel, "log2 fold change", mine["logfoldchanges"], ref[col(ref, "log2 fold change")], 1e-4)
    num(panel, "Wilcoxon z score", mine["scores"], ref[col(ref, "Wilcoxon rank-sum z")], 1e-3)
    num(panel, "log10 P", logp(mine["pvals"]), logp(ref[col(ref, "P value")]), 1e-6)
    num(panel, "log10 adjusted P", logp(mine["pvals_adj"]), logp(ref[col(ref, "Adjusted P value")]), 1e-6)
    tab = pd.crosstab(ref[col(ref, "Class")].values, mine["color"].values)
    one_to_one = bool(((tab > 0).sum(axis=0) == 1).all() and ((tab > 0).sum(axis=1) == 1).all())
    record(panel, "colour classes", int(tab.values.sum()), None, None, one_to_one,
           "; ".join(f"{r}: {int(tab.loc[r].max())}" for r in tab.index))


# ----------------------------------------------------------------------------- panels
def fig1c():
    ref = blk("Fig1c", "Patient characteristics").set_index("Patient")
    mine = pd.read_table(out_file("fig1", "fig1c_xenium_inventory.tsv")).set_index("Patient").reindex(ref.index)
    same("Fig. 1c", "Xenium time points profiled per patient", mine["Xenium: timepoints profiled"],
         ref[col(ref, "Xenium (rep1): timepoints")])
    for t in ["Pre", "JustAfter", "Resection"]:
        num("Fig. 1c", f"cells per patient, {t}", mine[f"Xenium: cells {t}"],
            ref[col(ref, f"Xenium (rep1): cells {t}")].fillna(0), 0)


def fig2d():
    ref = blk("Fig2d", "Cell number and proportion").set_index("Sample")
    mine = pd.read_table(out_file("fig2", "fig2d_cells_per_sample.tsv")).set_index("Sample").reindex(ref.index)
    types = ["Tumor", "Normal", "Stromal", "Myeloid", "T cell", "B cell"]
    num("Fig. 2d", "cell numbers (52 samples x 6 cell types)", mine[types], ref[[f"{t} (cell number)" for t in types]], 0)
    num("Fig. 2d", "proportions", mine[[f"{t} (proportion)" for t in types]], ref[[f"{t} (proportion)" for t in types]], 1e-12)


def fig2ef():
    s = summary("fig2def")
    for panel, sheet, key in [("Fig. 2e", "Fig2e", "fig2e"), ("Fig. 2f", "Fig2f", "fig2f")]:
        ref = blk(sheet, "Statistics").set_index("Comparison")
        comps = list(ref.index)
        same(panel, "comparisons", sorted(s[key]), sorted(comps))
        num(panel, "Mann-Whitney U", [s[key][c]["U"] for c in comps], ref[col(ref, "U statistic")], 0)
        num(panel, "log10 P", logp([s[key][c]["P"] for c in comps]), logp(ref[col(ref, "P value (unadjusted")]), 1e-9)


def fig3c():
    ref = blk("Fig3c", "Statistics")
    t = pd.read_table(out_file("fig3", "fig3c_tests.tsv"))
    t = t.set_index(["subcluster", "comparison"])
    idx = [(r[col(ref, "Subcluster ID")], f"{r['Response group']}: Pre vs Resection") for _, r in ref.iterrows()]
    num("Fig. 3c", "paired t statistic (6 subclusters x 3 groups)", t.loc[idx, "statistic"], ref[col(ref, "t statistic")], 1e-9)
    num("Fig. 3c", "log10 P", logp(t.loc[idx, "P"]), logp(ref[col(ref, "P value")]), 1e-9)
    dens = blk("Fig3c", "Cell number and density").set_index("Sample")
    mine = pd.read_table(out_file("fig3", "fig3c_density_per_sample.tsv")).set_index("Sample").reindex(dens.index)
    names = ref.drop_duplicates(col(ref, "Subcluster ID")).set_index(col(ref, "Subcluster ID"))["Subcluster"]
    num("Fig. 3c", "density per sample (52 samples x 6 subclusters)", mine[list(names.index)],
        dens[[f"{n}: density (cells/um2; plotted)" for n in names]], 1e-15)


def fig4a():
    ref = blk("Fig4a", "Tumor-adjacent counts")
    ref = ref.set_index(ref.columns[0])
    mine = pd.read_table(out_file("fig4", "fig4a_tumor_adjacent_counts.tsv")).set_index("Subcluster")
    med = ref[col(ref, "Median")]
    moved = [a for a, b in zip(mine.index, ref.index) if a != b]
    record("Fig. 4a", "x-axis order of the subclusters (descending median)", len(ref), None, None,
           sorted(mine.index) == sorted(ref.index) and list(med.loc[mine.index]) == list(med.loc[ref.index]),
           f"subclusters with the same median in another order than in the published panel: {', '.join(moved)}" if moved else "")
    pts = [f"Pt-{i}" for i in range(1, 9)]
    num("Fig. 4a", "tumor-adjacent cells (41 subclusters x 8 patients)", mine.reindex(ref.index)[pts], ref[pts], 0)


def fig4c():
    ref = blk("Fig4c", "Mean proportion")
    ref = ref.set_index(ref.columns[0])
    labels = list(ref.index)
    mine = pd.read_table(out_file("fig4", "fig4c_mean_adjacency_proportion.tsv"), index_col=0)
    same("Fig. 4c", "subclusters of the matrix", sorted(mine.index), sorted(labels))
    num("Fig. 4c", "mean adjacency proportion (40 x 40)", mine.loc[labels, labels], ref[labels], 1e-12)


def fig5a():
    ref = blk("Fig5a", "NR CAF fraction").set_index("Patient")
    mine = pd.read_table(out_file("fig5", "fig5a_grid_fractions.tsv")).set_index("Patient").reindex(ref.index)
    num("Fig. 5a", "squares within 30 um, normal and tumor side", mine[["normal_n_squares_within_30um", "tumor_n_squares_within_30um"]],
        ref[[col(ref, "Normal: 10-um grids"), col(ref, "Tumor: 10-um grids")]], 0)
    num("Fig. 5a", "NR CAF fraction, normal and tumor side", mine[["normal_fraction", "tumor_fraction"]],
        ref[[col(ref, "Normal: NR CAF fraction"), col(ref, "Tumor: NR CAF fraction")]], 1e-12)
    st = blk("Fig5a", "Statistics").iloc[0]
    s = summary("fig5a")
    num("Fig. 5a", "Wilcoxon signed-rank statistic and P", [s["statistic"], s["P"]], [st["Statistic"], st["P value"]], 1e-12)


def fig5e():
    ref = blk("Fig5e", "Grid squares per group").set_index("Patient")
    mine = pd.read_table(out_file("fig5", "fig5e_group_sizes.tsv")).set_index("Patient")
    pts = [p for p in ref.index if p in mine.index]
    num("Fig. 5e", "squares per group and patient", mine.loc[pts, ["n_NR_CAF_squares", "n_Fibroblast_squares"]],
        ref.loc[pts, [col(ref, "NR CAF squares"), col(ref, "Fibroblast squares")]], 0)
    deg("Fig. 5e", "Fig5e", "Differential expression", out_file("fig5", "fig5e_deg_nrcaf_vs_fibroblast.tsv"))


def fig5f():
    deg("Fig. 5f", "Fig5f", "Differential expression", out_file("fig5", "fig5f_deg_nrcaf_vs_pcrcaf.tsv"))


def enrich(panel, sheet, title, path, key_sheet):
    ref = blk(sheet, title)
    mine = pd.read_table(path)
    ref = ref.set_index([col(ref, "Term"), col(ref, key_sheet)])
    mine = mine.set_index(["Term", "group"])
    same(panel, "plotted dots (term, column)", sorted(mine.index), sorted(ref.index))
    mine = mine.reindex(ref.index)
    num(panel, "overlap (%)", mine["Overlap_pct"], ref[col(ref, "Overlap (%")], 1e-9)
    num(panel, "log10 P (Enrichr)", logp(mine["P-value"]), logp(ref[col(ref, "P value")]), 1e-9)
    num(panel, "log10 adjusted P (BH over all rows)", logp(mine["adj_pval"]), logp(ref[col(ref, "Adjusted P (BH")]), 1e-9)
    same(panel, "bold outline (adjusted P < 0.05)", list(mine["adj_pval"] < 0.05), [bool(v) for v in ref[col(ref, "Bold outline")]])


def fig5g():
    enrich("Fig. 5g", "Fig5g", "Enrichment results", out_file("fig5", "fig5g_enrichment_plotted.tsv"), "Gene list")


def km(panel, sheet, name, cutoff_key):
    ref = blk(sheet, "Statistics").iloc[0]
    s = summary(name)
    num(panel, "n high, n low, events high, events low", [s["n_high"], s["n_low"], s["events_high"], s["events_low"]],
        [ref["n high"], ref["n low"], ref["Events high"], ref["Events low"]], 0)
    num(panel, "Youden cutoff", [s[cutoff_key]], [ref[col(ref, "Cutoff (")]], 1e-3)
    num(panel, "log10 log-rank P", logp([s["logrank_P"]]), logp([ref["P value"]]), 1e-9)


def fig5i():
    km("Fig. 5i", "Fig5i", "fig5i", "youden_cutoff")


def fig5j():
    km("Fig. 5j", "Fig5j", "fig5j", "youden_cutoff_TPM")


def fig6d():
    ref = blk("Fig6d", "Statistics").set_index("Panel")
    s = summary("fig6d")
    num("Fig. 6d", "cells per group (NR, pCR)", [s["n_cells_NR"], s["n_cells_pCR"]],
        [ref.iloc[0][col(ref, "n NR")], ref.iloc[0][col(ref, "n pCR")]], 0)
    for label, key in [("Fate probability to NR CAF", "fate_prob_NR_CAF"), ("Fate probability to pCR CAF", "fate_prob_CR_CAF")]:
        num("Fig. 6d", f"Mann-Whitney U, {label}", [s[key]["U"]], [ref.loc[label, col(ref, "U statistic")]], 0)
        num("Fig. 6d", f"log10 P, {label}", logp([s[key]["P"]]), logp([ref.loc[label, col(ref, "P value")]]), 1e-9)


def fig7b():
    ref = blk("Fig7b", "Cells per group").set_index("Patient")
    mine = pd.read_table(out_file("fig7", "fig7b_group_sizes.tsv"))
    mine.index = mine["Sample"].str.replace("_Resection", "", regex=False)
    pts = [p for p in ref.index if p in mine.index]
    num("Fig. 7b", "cells per group and patient", mine.loc[pts, ["n_cells", "n_NR_CAF", "n_tumor_Neighbor", "n_tumor_Non_neighbor"]],
        ref.loc[pts, [col(ref, "Cells in Resection"), col(ref, "NR CAF cells"), col(ref, "Tumor cells adjacent"),
                      col(ref, "Tumor cells not adjacent")]], 0)
    deg("Fig. 7b", "Fig7b", "Differential expression", out_file("fig7", "fig7b_deg_neighbor_vs_nonneighbor.tsv"))


def fig7d():
    ref = blk("Fig7d", "Cells and gene-list size").set_index("Patient")
    mine = pd.read_table(out_file("fig7", "fig7d_per_patient_up_genes.tsv")).set_index("Patient").reindex(ref.index)
    num("Fig. 7d", "up-regulated genes per patient", mine["n_up_genes"], ref[col(ref, "Up-regulated genes")], 0)
    enrich("Fig. 7d", "Fig7d", "Enrichment results", out_file("fig7", "fig7d_enrichment_plotted.tsv"), "Patient")


def fig7e():
    ref = blk("Fig7e", "Heatmap values")
    ref = ref.set_index([col(ref, "Ligand_Receptor"), col(ref, "Patient")])
    mine = pd.read_table(out_file("fig7", "fig7e_values.tsv")).set_index(["ligand_receptor", "patient"])
    same("Fig. 7e", "displayed pairs x patients", sorted(mine.index), sorted(ref.index))
    mine = mine.reindex(ref.index)
    num("Fig. 7e", "significant spots", mine["n_significant_spots"], ref[col(ref, "Significant spots")], 0)
    num("Fig. 7e", "P", mine["P"], ref[col(ref, "P value")], 1e-12)
    num("Fig. 7e", "BH-adjusted P", mine["adjusted_P"], ref[col(ref, "BH-adjusted P")], 1e-12)
    same("Fig. 7e", "stars (adjusted P < 0.05)", [bool(v) for v in mine["star"]], [bool(v) for v in ref[col(ref, "Star")]],
         f"{int(mine['star'].sum())} stars")


def fig7f():
    d = ("fig7", "invitro")
    tag = "fig_combined_relative_annotTime_hallmarkGSEA_direct"
    stage = {"base": "24h 0Gy", "sham72": "72h 0Gy x 5fr", "rt72": "72h 5Gy x 5fr"}
    ref = blk("Fig7f", "Replicate-level values").set_index(["Panel", "Sample ID"])
    mine = pd.read_table(out_file(*d, tag + "_replicates.tsv")).set_index(["panel", "sample"])
    same("Fig. 7f", "replicate values (panel, sample)", sorted(mine.index), sorted(ref.index))
    num("Fig. 7f", "plotted replicate values", mine.reindex(ref.index)["value"], ref[col(ref, "Plotted value")], 1e-5,
        "values of the Source Data file are rounded")
    ref = blk("Fig7f", "Mean and SD").set_index(["Panel", "Series", col(blk("Fig7f", "Mean and SD"), "Condition")])
    mine = pd.read_table(out_file(*d, tag + "_values.tsv"))
    mine.index = pd.MultiIndex.from_arrays([mine["panel"], mine["series"], mine["stage"].map(stage)])
    mine = mine.reindex(ref.index)
    num("Fig. 7f", "means (table written with 4 significant digits)", mine["mean"], ref[col(ref, "Mean")], 5e-4,
        "absolute difference; values of order 0.01-10")
    num("Fig. 7f", "SDs (table written with 4 significant digits)", mine["sd"], ref[col(ref, "SD")], 5e-4)
    ref = blk("Fig7f", "Statistics").set_index(["Panel", "Comparison"])
    mine = pd.read_table(out_file(*d, tag + "_statistics.tsv"), keep_default_na=False)
    comp = mine["comparison"].map(lambda c: " vs ".join(stage[x] for x in c.split(" vs ")))
    mine.index = pd.MultiIndex.from_arrays([mine["panel"], comp])
    same("Fig. 7f", "comparisons (panel, pair of conditions)", sorted(mine.index), sorted(ref.index))
    mine = mine.reindex(ref.index)
    num("Fig. 7f", "log10 adjusted P / FDR q of the brackets", logp(mine["adjusted_P"].astype(float)),
        logp(ref[col(ref, "Adjusted P used")]), 1e-3, "DE tables are written with 4 significant digits")
    same("Fig. 7f", "brackets (stars)", [s or "none" for s in mine["stars"]], list(ref[col(ref, "Bracket")]))


PANELS = {"fig1c": fig1c, "fig2d": fig2d, "fig2ef": fig2ef, "fig3c": fig3c, "fig4a": fig4a, "fig4c": fig4c,
          "fig5a": fig5a, "fig5e": fig5e, "fig5f": fig5f, "fig5g": fig5g, "fig5i": fig5i, "fig5j": fig5j,
          "fig6d": fig6d, "fig7b": fig7b, "fig7d": fig7d, "fig7e": fig7e, "fig7f": fig7f}


def main():
    global OUT, WB
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--panels", nargs="*", choices=sorted(PANELS), help="subset of panels (default: all)")
    args = ap.parse_args()
    import openpyxl
    OUT = config.out_dir()
    WB = openpyxl.load_workbook(config.path("source_data_xlsx"), data_only=True)
    for name in (args.panels or PANELS):
        n0 = len(ROWS)
        try:
            PANELS[name]()
        except NotRun as e:
            del ROWS[n0:]
            ROWS.append({"panel": name, "check": "outputs of the script", "n_values": "", "max_difference": "",
                         "tolerance": "", "status": "NOT RUN", "note": f"not found: {e}"})
    df = pd.DataFrame(ROWS)
    dst = os.path.join(config.out_dir("validation"), "validation_main_figures.tsv")
    df.to_csv(dst, sep="\t", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 70, "display.max_rows", 500):
        print(df.to_string(index=False))
    n_fail = int((df["status"] == "FAIL").sum())
    print(f"\n{int((df['status'] == 'PASS').sum())} checks passed, {n_fail} failed, "
          f"{int((df['status'] == 'NOT RUN').sum())} panels not run -> {dst}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
