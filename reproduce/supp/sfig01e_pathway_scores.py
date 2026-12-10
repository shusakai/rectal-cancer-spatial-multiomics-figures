#!/usr/bin/env python3
"""Supplementary Fig. 1e - mean enrichment score per patient of the hallmark gene sets
"Hypoxia" and "DNA Repair" in tumor cells by response group, for Pre and Resection samples
(violin and box plots, Mann-Whitney U test).

Source notebook : 20250214_BICRC_integrate.ipynb (0-based cell index)
                  cells 82, 84, 85    enrichment of every tumor cell (gseapy, local gene-set file)
                  cells 88, 89, 91    response labels; scores of the two gene sets into obs
                  cells 95, 97, 98    Pre: mean per patient, plot, tests
                  cells 100, 101, 102 Resection: mean per patient, plot, tests
Environment     : envs/deep  (gseapy 1.1.8, seaborn 0.13.2, statannotations 0.7.2)
Inputs (config) : xenium_tumor_h5ad   (X; obs: Patient, Timepoint, Response)
                  hallmark_gmt        (MSigDB_Hallmark_2020.gmt)
Outputs         : <out_dir>/supp/sfig01/sfig01e_<Pre|Resection>_<Hypoxia|DNA_Repair>.png|pdf
                  <out_dir>/supp/sfig01/sfig01e_mean_score_per_patient.tsv
                  <out_dir>/supp/sfig01/sfig01e_tests.tsv
                  <out_dir>/supp/sfig01/sfig01e_scores_per_cell.tsv.gz
                  <out_dir>/summary/sfig01e.json
Run time        : 33 min with 12 worker processes (about 6.5 CPU-hours for the 847,682 tumor
                  cells), below 1 GB per process; 8 s with --scores-tsv

Validation: run on all tumor cells.  The statistics of the four hypoxia comparisons (U and P)
equal the values stored in the notebook for cells 98 and 102, and the two hypoxia plots,
drawn at the resolution of the notebook output (100 dpi), are pixel-identical to the stored
outputs.  No output is stored for the DNA-repair plots; they were compared by eye with the
published panel.  All eight comparisons are labelled "ns", as in the published panel.

Per cell (cell 84): the genes with a non-zero value are tested against the gene sets of the
local file with gp.enrichr(gene_list=..., gene_sets=<file>, organism='human', outdir=None)
(gseapy's off-line mode; no request is sent to the Enrichr server).  The "Combined Score" of
the terms "Hypoxia" and "DNA Repair" is merged into obs (cell 91); a cell without a gene of
the term has no value.  Per timepoint, the scores of the cells with a value are averaged per
patient (cell 97) and the response groups are compared with statannotations
(Mann-Whitney, comparisons_correction="BH"; cells 98 and 102).

Cells 97 and 101 as saved hold pathway = "Hypoxia"; the DNA-repair plots are the same cells
with pathway = "DNA Repair".  The table of per-cell results (df_res) was not saved by the
notebook; it is recomputed here.

Differences from the cells in how the data are handled:
- cell 82 converts the whole matrix to a dense table (df_exp = adata.to_df()) and cell 84
  submits one task per cell to a ProcessPoolExecutor.  Here blocks of cells are read from the
  file and processed by the worker processes (--workers, --block); every cell goes through
  the function of cell 84 unchanged.
- of the result table of each cell only the rows of the two terms are kept.
- obs is read without the expression matrix.

Options
  --workers N      worker processes (default 8)
  --block N        cells per block (default 2000)
  --scores-tsv F   read the per-cell scores from the table written by an earlier run
                   (sfig01e_scores_per_cell.tsv.gz) instead of computing them
  --test-cells N   compute only the first N cells of every sample (to check that the code
                   runs; the plots then do not correspond to the published panel)
"""
import argparse
import itertools
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _supp_common as S  # noqa: E402
from _supp_common import C, config  # noqa: E402

C.use_agg()
import gseapy as gp  # noqa: E402
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from statannotations.Annotator import Annotator  # noqa: E402

TERMS = ["Hypoxia", "DNA Repair"]
_STATE = {}


# ----------------------------------------------------------------------------- cell 84
def run_enrichr(i_row):
    i, exp_cell = i_row
    deg_ls = exp_cell[exp_cell != 0].index.tolist()
    if not deg_ls:
        return None
    enr = gp.enrichr(
        gene_list=deg_ls,
        gene_sets=_STATE["gmt"],
        organism='human',
        outdir=None
    )
    df_temp = enr.results.copy()
    df_temp["cell"] = i
    return df_temp


def enrich_block(rows):
    """run_enrichr for the cells at the row positions `rows` (sorted); rows of TERMS only."""
    x = C.read_x_rows(_STATE["path"], rows).toarray()
    names, cells = _STATE["names"], _STATE["cells"]
    out = []
    for j, r in enumerate(rows):
        df_temp = run_enrichr((cells[r], pd.Series(x[j], index=names)))
        if df_temp is None:
            continue
        out.append(df_temp.loc[df_temp["Term"].isin(TERMS), ["cell", "Term", "Combined Score"]])
    return pd.concat(out, ignore_index=True) if out else None


def per_cell_scores(path, obs, workers, block, test_cells):
    """Cells 82, 84, 85: long table (index cell; Term, Combined Score) of the two terms."""
    _STATE.update(path=path, gmt=config.path("hallmark_gmt"), names=C.var_names(path),
                  cells=obs.index.to_numpy())
    if test_cells:
        sample = obs["Patient"].astype(str) + "_" + obs["Timepoint"].astype(str)
        rows_all = np.flatnonzero((sample.groupby(sample).cumcount() < test_cells).to_numpy())
    else:
        rows_all = np.arange(len(obs))
    blocks = [rows_all[i:i + block] for i in range(0, len(rows_all), block)]
    t0 = time.time()
    df_res_list = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as executor:
        futures = [executor.submit(enrich_block, b) for b in blocks]
        for n, future in enumerate(as_completed(futures), 1):
            result = future.result()
            if result is not None:
                df_res_list.append(result)
            if n % 20 == 0 or n == len(blocks):
                print(f"[sfig01e] {n}/{len(blocks)} blocks, {time.time() - t0:.0f} s", flush=True)
    df_res = pd.concat(df_res_list, ignore_index=True)
    df_res = df_res.set_index("cell")                                        # cell 85
    return df_res, len(rows_all), time.time() - t0


# ----------------------------------------------------------------------------- cells 97 / 101
def mean_per_patient(df, pathway):
    # cells with a value
    df_valid = df[df[pathway].notna()]

    percent_low = df_valid[["Patient", pathway]].groupby("Patient").mean()

    # response of each patient
    response_per_patient = df_valid.drop_duplicates(subset="Patient")[["Patient", "Response"]].set_index("Patient")

    result = pd.concat([percent_low, response_per_patient], axis=1)
    result.columns = [f"{pathway}<0.05 (%)", "Response"]

    result = result.sort_index()
    return result


# ----------------------------------------------------------------------------- cells 98 / 102
def violin(result, pathway, figsize, palette, order):
    plt.figure(figsize=figsize)
    ax = sns.violinplot(
        x='Response', y=f"{pathway}<0.05 (%)", data=result, alpha=0.5, inner=None, linewidth=1.2,
        palette=palette,
        order=order
    )
    sns.boxplot(
        x='Response', y=f"{pathway}<0.05 (%)", data=result,
        order=order, width=0.2, fliersize=4, boxprops=dict(alpha=.5),
        palette=palette,
        linewidth=2, ax=ax
    )

    # all pairs
    response_groups = result['Response'].unique()
    pairs = list(itertools.combinations(response_groups, 2))

    annotator = Annotator(ax, pairs, data=result, x="Response", y=f"{pathway}<0.05 (%)", order=order)
    annotator.configure(test='Mann-Whitney', text_format='star', loc='outside', comparisons_correction="BH")
    _, test_results = annotator.apply_and_annotate()

    ax.set_ylabel(f"{pathway}<0.05 (%)")
    ax.set_xlabel("")
    plt.tick_params(labelsize=10, axis="y")

    plt.xticks(rotation=30, ha='right')
    plt.ylabel("Mean enrichment score")

    plt.gca().spines['right'].set_visible(False)
    plt.gca().spines['top'].set_visible(False)

    plt.grid(False)
    plt.tight_layout()
    return plt.gcf(), test_results


def test_table(test_results, timepoint, pathway, result):
    rows = []
    n = result.dropna(subset=[f"{pathway}<0.05 (%)"]).groupby("Response", observed=True).size()
    for a in test_results:
        g1, g2 = (g[0] if isinstance(g, tuple) else g for g in (a.structs[0]["group"], a.structs[1]["group"]))
        rows.append({"timepoint": timepoint, "pathway": pathway, "group1": g1, "group2": g2,
                     "n1": int(n.get(g1, 0)), "n2": int(n.get(g2, 0)),
                     "test": a.data.test_short_name, "U": a.data.stat_value, "P": a.data.pvalue,
                     "correction": a.data.correction_method, "label": a.text})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--block", type=int, default=2000)
    ap.add_argument("--scores-tsv", default=None)
    ap.add_argument("--test-cells", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    outdir = config.out_dir("supp", "sfig01")
    path = config.path("xenium_tumor_h5ad")
    obs = C.read_obs(path, ["Patient", "Timepoint", "Response"])            # obs of adata_high_filtered_tumor

    # ===== cells 82, 84, 85: enrichment of every cell =====
    summary = {"n_cells": int(len(obs)), "terms": TERMS}
    if args.scores_tsv:
        wide = pd.read_csv(args.scores_tsv, sep="\t", index_col=0)
        df_res = wide.rename_axis("cell").reset_index().melt(id_vars="cell", var_name="Term", value_name="Combined Score")
        df_res = df_res.dropna(subset=["Combined Score"]).set_index("cell")
        summary["per_cell_scores"] = "read from --scores-tsv"
    else:
        df_res, n_done, seconds = per_cell_scores(path, obs, args.workers, args.block, args.test_cells)
        wide = df_res.reset_index().pivot(index="cell", columns="Term", values="Combined Score").reindex(columns=TERMS)
        wide.to_csv(os.path.join(outdir, "sfig01e_scores_per_cell.tsv.gz"), sep="\t")
        summary.update(per_cell_scores="computed", n_cells_computed=int(n_done), workers=args.workers,
                       enrichment_seconds=round(seconds, 1), test_cells_per_sample=args.test_cells)

    # ===== cells 88, 89 =====
    obs["Response"] = obs["Response"].replace({
        "SD": "NR",
        "CR": "pCR"
    })
    obs["Response"] = pd.Categorical(
        obs["Response"],
        categories=["NR", "MPR", "pCR"]
    )

    # ===== cell 91 =====
    obs = pd.merge(
        obs, df_res[df_res["Term"] == "Hypoxia"][["Combined Score"]],
        right_index=True, left_index=True, how="left"
    )
    obs = obs.rename(columns={"Combined Score": "Hypoxia"})
    obs = pd.merge(
        obs, df_res[df_res["Term"] == "DNA Repair"][["Combined Score"]],
        right_index=True, left_index=True, how="left"
    )
    obs = obs.rename(columns={"Combined Score": "DNA Repair"})
    summary["n_cells_with_score"] = {t: int(obs[t].notna().sum()) for t in TERMS}

    # ===== cells 95-98 (Pre), 100-102 (Resection) =====
    mpl.rcParams.update(mpl.rcParamsDefault)
    settings = {
        "Pre": dict(figsize=(2, 3), palette=["red", "yellow", "blue"], order=["NR", "MPR", "pCR"]),
        "Resection": dict(figsize=(1.5, 2.2), palette=["red", "yellow"], order=["NR", "MPR"]),
    }
    tests, tables = [], []
    for timepoint, kw in settings.items():
        df = obs[obs["Timepoint"] == timepoint]
        for pathway in TERMS:
            result = mean_per_patient(df, pathway)
            fig, test_results = violin(result, pathway, **kw)
            C.savefig(outdir, f"sfig01e_{timepoint}_{pathway.replace(' ', '_')}", fig)
            plt.close(fig)
            tests += test_table(test_results, timepoint, pathway, result)
            tables.append(result.rename(columns={f"{pathway}<0.05 (%)": "mean_score"}).assign(
                timepoint=timepoint, pathway=pathway).rename_axis("Patient").reset_index())

    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(outdir, "sfig01e_tests.tsv"), sep="\t", index=False)
    pd.concat(tables, ignore_index=True)[["timepoint", "pathway", "Patient", "Response", "mean_score"]].dropna(
        subset=["mean_score"]).to_csv(os.path.join(outdir, "sfig01e_mean_score_per_patient.tsv"), sep="\t", index=False)

    summary["tests"] = [
        {k: (round(float(v), 4) if k in ("U", "P") else v) for k, v in r.items()
         if k in ("timepoint", "pathway", "group1", "group2", "n1", "n2", "U", "P", "label")}
        for r in tests.to_dict("records")]
    S.write_summary("sfig01e", summary, t0)


if __name__ == "__main__":
    main()
