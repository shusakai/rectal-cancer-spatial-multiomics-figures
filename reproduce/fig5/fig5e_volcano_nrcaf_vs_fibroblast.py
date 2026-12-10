#!/usr/bin/env python3
"""Fig. 5e - genes differentially expressed between NR CAF squares and fibroblast squares of the
10-um grid (resection samples of the eight NR patients), volcano plot.

Source notebooks : 20250328_CAF_SKNY.ipynb, cells 33-34, 37-38 (grid expression, groups, test,
                   classes; the notebook saved this result as NR_CAF_vs_Fibro.tsv)
                   20250328_CAF_analysis.ipynb, cells 98-99, 102 (volcano of the saved table)
                   (0-based cell index)
Environment      : envs/skny (as the notebook; scanpy 1.9.8) or envs/deep (scanpy 1.10.4)
Inputs (config)  : xenium_caf_h5ad, xenium_tumor_normal_h5ad
                   fig5a_grid_obs_tsv {patient}   per-square tables written by fig5a_grid_density.py
                   nr_caf_vs_fibroblast_deg_tsv   optional: table saved by the notebook (comparison)
Outputs          : <out_dir>/fig5/fig5e_deg_nrcaf_vs_fibroblast.tsv   (5,001 genes)
                   <out_dir>/fig5/fig5e_group_sizes.tsv               (squares per patient)
                   <out_dir>/fig5/fig5e_volcano.(png|pdf)
                   <out_dir>/summary/fig5e.json

Groups (cell 34): "Fibroblast" = squares with a stromal label, 0 < distance to normal epithelium
<= 3 squares and > 3 squares from tumor; "SD CAF" (NR CAF) = squares labelled CAF c0, c3 or c4
(assigned after "Fibroblast").  Expression of a square = sum of the expression values (X of the
processed objects) of its cells.  Test (cell 37): scanpy.tl.rank_genes_groups(groups=["SD CAF"],
reference="Fibroblast", method="wilcoxon").  Classes (cell 38): adjusted P < 1e-10 and
|log2 fold change| > 1; adjusted P = 0 is set to 1e-300.

Differences from the notebook cells that do not change a value:
  * The notebook obtained the summed expression of every occupied square from
    stlearn.tl.cci.grid and concatenated the eight grids (about 465,000 squares x 5,001 genes,
    dense) before the test.  Here every cell is assigned to its square with the rule of
    stlearn.tl.cci.grid (integer-truncated coordinates, numpy.histogram2d edges, the same edge
    conventions) and the expression is summed only for the squares of the two groups that
    enter the test.  The assignment is checked against the per-square tables of
    fig5a_grid_density.py, which come from stlearn itself (set of occupied squares, number of
    cells and label of every square); the script stops if any of them differs.
  * The legend drawn by cell 102 is omitted, as in the published panel.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402
import config  # noqa: E402

C.use_agg()
import anndata as ad  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from adjustText import adjust_text  # noqa: E402

PATIENTS = ['Pt-1', 'Pt-2', 'Pt-3', 'Pt-4', 'Pt-5', 'Pt-6', 'Pt-7', 'Pt-8']

# genes labelled in the published panel (CAF_analysis notebook, cell 102)
ADD_LS = [
    "IL6ST",
    "HIF1A",
    "PTGS2",
    "CXCL12",
    "CD44",
    "IL1R1",
    "IL11",

    "FGF2",
    "FGF7",
    "FGFR2",

    "IL13RA2",
    "CCL19",

    "ADAMTS1",
    "THBS1",
    "SFRP1",
    "COL5A1", "COL5A2", "COL10A1", "COL11A1", "COL7A1",
    "LOX", "LOXL1", "LOXL2",
    "ADAMTS2", "ADAMTS12",
    "MMP14", "MMP11",

    "PDGFRB",
    "FAP",

    "WNT2", "WNT5A",

    "POSTN",
    "PIK3R2",
    "NOTCH3",
    "LEF1",
]


def assign_squares(xs, ys, n_col, n_row):
    """Square number (i * n_row + j) of every cell, with the edge rules of stlearn's grid_parallel.

    Returns the square of each cell and a mask of the cells that stlearn places in a square
    (cells exactly on the lower edge of the last row / column are not placed).
    """
    _, xedges, yedges = np.histogram2d(xs, ys, bins=[n_col, n_row])
    xedges, yedges = xedges.astype(float), yedges.astype(float)
    gi = np.searchsorted(xedges, xs, side="right") - 1          # xedges[gi] <= x < xedges[gi + 1]
    gj = np.searchsorted(yedges, ys, side="right") - 1
    xmax, ymax = xs == xedges[-1], ys == yedges[-1]
    gi[xmax], gj[ymax] = n_col - 1, n_row - 1
    last_col, last_row = gi == n_col - 1, gj == n_row - 1
    ok = np.ones(len(xs), dtype=bool)
    ok[last_row & ~last_col & (ys == yedges[n_row - 1])] = False   # last row: (y_down, y_up]
    ok[last_col & ~last_row & (xs == xedges[n_col - 1])] = False   # last column: (x_left, x_right]
    ok[last_col & last_row & (xmax | ymax)] = False                # corner square: [x_left, x_right) x [y_down, y_up)
    return gi * n_row + gj, ok


def grid_expression():
    """Summed expression of the "SD CAF" and "Fibroblast" squares of the eight samples (cells 33-34)."""
    cols = ["imagecol", "imagerow", "Patient", "Timepoint"]
    f_caf, f_tn = config.path("xenium_caf_h5ad"), config.path("xenium_tumor_normal_h5ad")
    caf = C.read_obs(f_caf, cols + ["leiden"], with_index=False)
    caf["Cell_type"] = caf["leiden"].astype(str)
    tn = C.read_obs(f_tn, cols + ["Cell_type_integrate"], with_index=False)
    tn["Cell_type"] = tn["Cell_type_integrate"].astype(str)
    genes = C.var_names(f_caf)
    assert (genes == C.var_names(f_tn)).all()

    parts, labels, patients_col, sizes = [], [], [], []
    for patient in PATIENTS:
        t0 = time.time()
        r_caf = np.where(((caf["Patient"].astype(str) == patient) & (caf["Timepoint"].astype(str) == "Resection")).values)[0]
        r_tn = np.where(((tn["Patient"].astype(str) == patient) & (tn["Timepoint"].astype(str) == "Resection")).values)[0]
        # order of ad.concat([caf, tumor_normal]) in the notebook: stromal cells, then tumor / normal cells
        o = pd.concat([caf.iloc[r_caf][["imagecol", "imagerow", "Cell_type"]], tn.iloc[r_tn][["imagecol", "imagerow", "Cell_type"]]],
                      ignore_index=True)
        N_COL = int((o.imagecol.max() - o.imagecol.min()) / 10)
        N_ROW = int((o.imagerow.max() - o.imagerow.min()) / 10)
        sq, ok = assign_squares(o.imagecol.values.astype(int), o.imagerow.values.astype(int), N_COL, N_ROW)

        # --- the assignment must equal that of stlearn.tl.cci.grid (per-square table of Fig. 5a) ---
        g = pd.read_csv(config.path("fig5a_grid_obs_tsv", patient=patient), sep="\t", index_col=0)
        gid = g.index.str.replace("grid_", "", regex=False).astype(int).values
        cnt = np.bincount(sq[ok], minlength=N_COL * N_ROW)
        assert (np.sort(np.where(cnt > 0)[0]) == np.sort(gid)).all(), f"{patient}: set of occupied squares differs"
        assert (cnt[gid] == g["n_cells"].values).all(), f"{patient}: cells per square differ"
        lab_set = np.unique(o["Cell_type"].values.astype(str))
        lab_code = np.searchsorted(lab_set, o["Cell_type"].values.astype(str))
        comp = sp.csr_matrix((np.ones(int(ok.sum())), (sq[ok], lab_code[ok])), shape=(N_COL * N_ROW, len(lab_set)))
        dom = lab_set[np.asarray(comp[gid].toarray()).argmax(axis=1)]
        assert (dom == g["Cell_type"].values.astype(str)).all(), f"{patient}: label of a square differs"

        # --- cell 34 ---
        is_nr = g["Cell_type"].isin(["CAF c0", "CAF c3", "CAF c4"]).values
        is_fib = ((g["Cell_type"].astype(str).str.contains("CAF")) & (g["euclidean_normal"] <= 3) & (g["euclidean_normal"] > 0)
                  & (g["euclidean_tumor"] > 3)).values & ~is_nr
        sel = gid[is_nr | is_fib]
        lab = np.where(is_nr[is_nr | is_fib], "SD CAF", "Fibroblast")
        sizes.append({"Patient": patient, "n_cells": len(o), "n_squares_with_cells": len(g),
                      "n_NR_CAF_squares": int(is_nr.sum()), "n_Fibroblast_squares": int(is_fib.sum())})

        # --- summed expression of the selected squares (cells in their original order) ---
        X = sp.vstack([C.read_x_rows(f_caf, r_caf), C.read_x_rows(f_tn, r_tn)]).tocsr()
        pos = np.full(N_COL * N_ROW, -1, dtype=np.int64)
        pos[sel] = np.arange(len(sel))
        keep = ok & (pos[sq] >= 0)
        cells = np.where(keep)[0]
        A = sp.csr_matrix((np.ones(len(cells), dtype=X.dtype), (pos[sq[cells]], cells)), shape=(len(sel), X.shape[0]))
        A.sort_indices()
        parts.append((A @ X).tocsr())
        labels.append(lab)
        patients_col += [patient] * len(sel)
        print(f"[fig5e] {patient}: {sizes[-1]} | {time.time() - t0:.0f} s", flush=True)
        del X, A

    G = sp.vstack(parts).tocsr().astype(np.float64)
    grid_res = ad.AnnData(
        X=G,
        obs=pd.DataFrame({"CAF_annotation_": pd.Categorical(np.concatenate(labels)), "Patient": patients_col},
                         index=[f"g{i}" for i in range(G.shape[0])]),
        var=pd.DataFrame(index=genes))
    return grid_res, pd.DataFrame(sizes)


def volcano(degs, logfc_threshold):
    """CAF_analysis notebook, cell 102."""
    plt.figure(figsize=(6, 5))

    for color, group in degs.groupby('color'):
        plt.scatter(group['logfoldchanges'], -np.log10(group['pvals_adj']), color=color, alpha=0.7, label=color)

    plt.xlim(-7, 7)

    top_genes_up = degs[(degs['logfoldchanges'] > logfc_threshold)].sort_values(by='pvals_adj').head(0)
    top_genes_down = degs[(degs['logfoldchanges'] < logfc_threshold * -1)].sort_values(by='pvals_adj').head(0)

    texts = []
    for i, row in top_genes_up.iterrows():
        if row['color'] == '#DA9264':
            texts.append(plt.text(row['logfoldchanges'], -np.log10(row['pvals_adj']), row['names'], fontsize=11))
    for i, row in top_genes_down.iterrows():
        if row['color'] == '#5D8A4B':
            texts.append(plt.text(row['logfoldchanges'], -np.log10(row['pvals_adj']), row['names'], fontsize=11))

    add_ls = ADD_LS

    for i, row in degs[degs["names"].isin(add_ls)].iterrows():
        texts.append(plt.text(row['logfoldchanges'], -np.log10(row['pvals_adj']), row['names'], fontsize=11))

    adjust_text(
        texts,
        force_text=100, force_points=100, expand_text=(1.2, 1.5),
        arrowprops=dict(arrowstyle="->", color='gray', lw=1.0)
    )

    plt.xlabel('Log2 Fold Change', fontsize=16)
    plt.ylabel('-Log10 Adjusted p-value', fontsize=16)
    plt.grid(False)
    plt.tight_layout()
    return plt.gcf()


def main():
    t0 = time.time()
    out = config.out_dir("fig5")
    grid_res, sizes = grid_expression()
    sizes.to_csv(os.path.join(out, "fig5e_group_sizes.tsv"), sep="\t", index=False)

    # CAF_SKNY cell 37
    group_name = "SD CAF"
    sc.tl.rank_genes_groups(grid_res, 'CAF_annotation_', groups=[group_name], reference='Fibroblast', method='wilcoxon')
    degs = sc.get.rank_genes_groups_df(grid_res, group=group_name)

    # CAF_SKNY cell 38
    pval_threshold = 1e-10
    logfc_threshold = 1

    degs['color'] = 'grey'
    degs.loc[(degs['pvals_adj'] < pval_threshold) & (degs['logfoldchanges'] > logfc_threshold), 'color'] = 'red'
    degs.loc[(degs['pvals_adj'] < pval_threshold) & (degs['logfoldchanges'] < -logfc_threshold), 'color'] = 'blue'
    degs["pvals_adj"] = degs["pvals_adj"].replace(0, 1e-300)
    degs.to_csv(os.path.join(out, "fig5e_deg_nrcaf_vs_fibroblast.tsv"), sep="\t")

    summary = {
        "test": "Wilcoxon rank-sum test (scanpy.tl.rank_genes_groups, method='wilcoxon'), Benjamini-Hochberg adjustment",
        "n_NR_CAF_squares": int(sizes["n_NR_CAF_squares"].sum()),
        "n_Fibroblast_squares": int(sizes["n_Fibroblast_squares"].sum()),
        "n_squares_with_cells": int(sizes["n_squares_with_cells"].sum()),
        "n_genes": int(len(degs)),
        "thresholds": "adjusted P < 1e-10 and |log2 fold change| > 1",
        "n_up_in_NR_CAF": int((degs["color"] == "red").sum()),
        "n_up_in_Fibroblast": int((degs["color"] == "blue").sum()),
    }

    # comparison with the table saved by the notebook
    if config.exists("nr_caf_vs_fibroblast_deg_tsv"):
        old = pd.read_table(config.path("nr_caf_vs_fibroblast_deg_tsv"), index_col=0).set_index("names")
        m = old.join(degs.set_index("names"), lsuffix="_saved", rsuffix="_recomputed")
        cmp = {"n_genes_compared": int(len(m))}
        for c in ["scores", "logfoldchanges"]:
            cmp[f"max_abs_diff_{c}"] = float((m[c + "_saved"] - m[c + "_recomputed"]).abs().max())
        for c in ["pvals", "pvals_adj"]:
            a, b = m[c + "_saved"].clip(lower=1e-300), m[c + "_recomputed"].clip(lower=1e-300)
            cmp[f"max_abs_diff_log10_{c}"] = float((np.log10(a) - np.log10(b)).abs().max())
        cmp["same_classes"] = bool((m["color_saved"] == m["color_recomputed"]).all())
        summary["comparison_with_notebook_table"] = cmp
        print("[fig5e] comparison with the saved table:", cmp, flush=True)

    # CAF_analysis cell 99 (colours of the published panel) and cell 102
    degs['color'] = 'grey'
    degs.loc[(degs['pvals_adj'] < pval_threshold) & (degs['logfoldchanges'] > logfc_threshold), 'color'] = '#DA9264'
    degs.loc[(degs['pvals_adj'] < pval_threshold) & (degs['logfoldchanges'] < -logfc_threshold), 'color'] = '#5D8A4B'
    fig = volcano(degs, logfc_threshold)
    C.savefig(out, "fig5e_volcano", fig)
    C.write_summary("fig5e", summary, t0)


if __name__ == "__main__":
    main()
