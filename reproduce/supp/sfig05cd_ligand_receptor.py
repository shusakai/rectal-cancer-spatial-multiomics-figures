#!/usr/bin/env python3
"""Supplementary Fig. 5c, d - ligand-receptor analysis among NR CAFs, NR myeloid cells and tumor
in the eight NR resections: c cell-cell interaction networks per patient (CrossTalkeR),
d dot plot of the 15 ligand-receptor pairs with the highest summed score (generality across
patients and median score).

Source notebook : 20250214_BICRC_integrate.ipynb, section "Ligand receptor analysis /
                  8 patients" (0-based cell index)
                  d: cells 285 (LIANA per patient), 286 (topN = 15), 287 (order of rows and
                     columns), 288 (dot plot)
                  c: cell 290
Environment     : envs/deep  (liana 1.7.0, pycrosstalker 2.0.0, networkx, scipy 1.15.1)
Inputs (config) : skny_tumor_grid_h5ad {sample}   10-um grids of Pt-1 ... Pt-8 resections with the
                  expression per square (obs: euclidean, subcluster; obsm: spatial; X), as
                  written by reproduce/fig4/skny_tumor_grids.py --with-expression
Outputs         : <out_dir>/supp/sfig05/sfig05d_lr_dotplot.png|pdf
                  <out_dir>/supp/sfig05/sfig05d_lr_heatmap_top15.png          (cell 287)
                  <out_dir>/supp/sfig05/sfig05d_generality_median.tsv
                  <out_dir>/supp/sfig05/sfig05c_network_<sample>.png          (one per patient)
                  <out_dir>/supp/sfig05/sfig05c_network_legends.tsv
                  <out_dir>/supp/sfig05/crosstalker/<sample>/                 (files written by pyCrossTalkeR)
                  <out_dir>/supp/sfig05/liana/<sample>.tsv                    (significant pairs)
                  <out_dir>/summary/sfig05cd.json
Run time        : 5-11 min, 5.7 GB peak memory (LIANA about 40 s per patient)

Validation: run on the grid files of the original analysis.  The eight network pictures are
pixel-identical to the outputs stored in the notebook for cell 290, and the numbers of their
legends equal those of the published panel.  The dot plot, drawn at the resolution of the
notebook output (200 dpi), is pixel-identical to the output stored for cell 288 (15
ligand-receptor pairs, 9 cell pairs, 100 dots, in the order of the published panel).

Per patient (cells 285 and 290, same steps): squares of the subclusters listed in keep_sub;
c3_POSTN+_CAF, c4_MMP11+_CAF, c0_Epi_CAF_boundary -> "NR CAF"; c7_OLR1+_Mye,
c5_CAF_Mye_boundary, c3_Epi_Mye_boundary -> "NR Myeloid"; squares of NR CAF, NR Myeloid and
Tumor are kept; li.method.cellphonedb(grid, groupby="subcluster", expr_prop=0.1,
resource_name="consensus") with LIANA's defaults (1,000 permutations, seed 1337); pairs with
cellphone_pvals <= 0.05 are kept, score = lr_means.
The grids hold the square coordinates in obsm["spatial"], which is LIANA's default
spatial_key.  With LIANA 1.7.0 the score of a ligand-receptor pair between two groups is
therefore the mean of the ligand and receptor means multiplied by the spatial proximity of
the two groups (liana.utils.spatial_neighbors.spatial_pair_proximity with its defaults:
Gaussian kernel of the trimmed mean nearest-neighbour distance, bandwidth 250 in the units of
obsm["spatial"]); the permuted scores are multiplied by the same factor.  Without
obsm["spatial"] the legend numbers of panel c are not those of the published panel.
The cells also set a column obs["neighbor"] from the distance to the tumor
(-1 <= euclidean <= 3); it is not used to select squares in either cell.

d: matrix cell pair x ligand-receptor pair per patient (maximum of MeanLR); the 15 pairs with
   the highest score summed over patients (topN = 15, cell 286; cell 285 as saved shows the
   first run with topN = 30); rows ordered by source and summed score, columns by average
   linkage of the mean matrix (cell 287); dot size = number of patients in which the pair is
   significant, colour = median MeanLR among these patients (cell 288).
c: the significant pairs of each patient are passed to pyCrossTalkeR
   (cttl.analise_LR(..., org="hsa", threshold=25)) after the patch of cell 290 (comparison
   steps are skipped for a single condition) and drawn with ctpl.plot.plot_cci.  plot_cci
   opens its own 6 x 6 inch figure per patient; these figures are the published tiles and are
   saved here (the 2 x 4 grid prepared by the cell stays empty, as in the stored output).
   The numbers of the two legends of each tile are also written to a table.

LIANA is run once per patient and its result is used for both panels (the cells run it once
in cell 285 and again in cell 290 with identical arguments).  Only the squares of the
subclusters in keep_sub are read from each grid (X as a sparse matrix, the obs columns
euclidean and subcluster, obsm["spatial"]); the cells call ad.read_h5ad on the dense grid
and subset afterwards.  Patient labels, the colour key of panel c and the axis titles of
panel d of the published figure were added in the figure file.
"""
import importlib
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _supp_common as S  # noqa: E402
from _supp_common import C, config  # noqa: E402

C.use_agg()
import anndata as ad  # noqa: E402
import liana as li  # noqa: E402
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.cluster.hierarchy import linkage, leaves_list  # noqa: E402
from scipy.spatial.distance import pdist  # noqa: E402

from pycrosstalker import tools as cttl  # noqa: E402

# ---- plots import (both possible module names) ----
try:
    from pycrosstalker import plots as ctpl
except Exception:
    import pycrosstalker.plot as ctpl

# ===== settings (cells 285 / 290) =====
sample_ls = [
    "Pt-1_Resection", "Pt-2_Resection", "Pt-3_Resection", "Pt-4_Resection",
    "Pt-5_Resection", "Pt-6_Resection", "Pt-7_Resection", "Pt-8_Resection",
]
topN = 15                                   # cell 286

keep_sub = [
    'c3_POSTN+_CAF', 'c2_SFRP4+_CAF', 'c0_Epi_CAF_boundary',
    'c7_OLR1+_Mye', 'c4_MMP11+_CAF', 'c5_CAF_Mye_boundary',
    'c1_Treg', 'c3_Epi_Mye_boundary', 'c0_KLRG1+_CD8_T',
    'c3_Str_T_boundary', 'c5_GREM1+_CAF', 'c6_Epi_T_boundary', "Tumor"
]
rename_map = {
    'c3_POSTN+_CAF': "NR CAF", 'c4_MMP11+_CAF': "NR CAF", 'c0_Epi_CAF_boundary': "NR CAF",
    'c7_OLR1+_Mye': "NR Myeloid", 'c5_CAF_Mye_boundary': "NR Myeloid", 'c3_Epi_Mye_boundary': "NR Myeloid",
}
final_keep = ["NR CAF", "NR Myeloid", "Tumor"]


def run_liana(grid):
    """First part of make_mat_from_grid (cell 285) = first part of build_lrpaths_yes (cell 290).
    Returns the LIANA table and the number of squares per group."""
    grid = grid.copy()
    grid.obs.loc[(grid.obs["euclidean"] <= 3) & (grid.obs["euclidean"] >= -1), "neighbor"] = "yes"
    grid.obs["neighbor"] = grid.obs["neighbor"].fillna("no")

    # subclusters
    grid = grid[grid.obs["subcluster"].isin(keep_sub)].copy()
    grid.obs["subcluster"] = grid.obs["subcluster"].replace(rename_map)
    grid = grid[grid.obs["subcluster"].isin(final_keep)].copy()

    # LIANA (CellPhoneDB)
    grid.raw = grid
    lr = li.method.cellphonedb(
        grid,
        groupby="subcluster",
        expr_prop=0.1,
        verbose=False,
        resource_name="consensus",
        inplace=False,
    )
    return lr, grid.obs["subcluster"].astype(str).value_counts()


def make_mat(lr):
    """Second part of make_mat_from_grid (cell 285): matrix cell pair x ligand-receptor pair and
    the table of significant pairs."""
    # pyCrossTalkeR format
    evfull = lr.loc[:, ["ligand", "receptor_complex", "source", "target", "lr_means", "cellphone_pvals"]].copy()
    evfull = evfull.loc[evfull["cellphone_pvals"].to_numpy() <= 0.05, :].copy()
    evfull["gene_A"] = evfull["ligand"].astype(str)
    evfull["gene_B"] = evfull["receptor_complex"].astype(str)
    evfull["MeanLR"] = pd.to_numeric(evfull["lr_means"], errors="coerce")
    evfull["source"] = evfull["source"].astype(str)
    evfull["target"] = evfull["target"].astype(str)

    # cellpair / lrpair
    evfull["cellpair"] = evfull["source"] + " → " + evfull["target"]
    evfull["lrpair"] = evfull["gene_A"] + " → " + evfull["gene_B"]

    # matrix (maximum for identical combinations)
    mat = evfull.pivot_table(
        index="cellpair", columns="lrpair", values="MeanLR",
        aggfunc="max", fill_value=0.0
    )
    return mat, evfull


# ============================ cell 290: patch of pyCrossTalkeR utils
import pycrosstalker.tools.utils as u  # noqa: E402
importlib.reload(u)


def _pick_score_col(df: pd.DataFrame) -> str:
    candidates = [
        "Pagerank", "PageRank", "pageRank", "page_rank", "pagerank", "PR",
        "score", "Score", "weight", "Weight",
        "median", "Median", "med"
    ]
    for c in candidates:
        if c in df.columns:
            return c
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not num_cols:
        raise KeyError(f"No numeric score column found. columns={df.columns.tolist()}")
    return num_cols[0]


def comparative_pagerank_safe(rankings, slotname, graphname, curr_rkg):
    keys = list(rankings.keys())
    gkeys = [k for k in keys if graphname in k]
    if len(gkeys) < 2:
        return curr_rkg

    def pick(preferred_terms):
        for term in preferred_terms:
            for k in gkeys:
                if term in k.lower():
                    return k
        return None

    p_ctr = pick(["ctr", "control", "ref", "baseline"]) or gkeys[0]
    q_exp = pick(["exp", "case", "treat", "stim"]) or (gkeys[1] if gkeys[1] != p_ctr else gkeys[0])

    p_df = rankings[p_ctr].copy()
    q_df = rankings[q_exp].copy()

    for df_ in (p_df, q_df):
        if "nodes" not in df_.columns:
            for alt in ["node", "Node", "vertex", "Vertex"]:
                if alt in df_.columns:
                    df_.rename(columns={alt: "nodes"}, inplace=True)
                    break

    p_score = _pick_score_col(p_df)
    q_score = _pick_score_col(q_df)

    p = p_df[["nodes", p_score]].rename(columns={p_score: "p_ctr"}).copy()
    q = q_df[["nodes", q_score]].rename(columns={q_score: "q_exp"}).copy()

    idx = p.index.union(q.index)
    p2 = p.reindex(idx)
    q2 = q.reindex(idx)

    out = pd.DataFrame(index=idx)
    out["nodes"] = p2["nodes"].combine_first(q2["nodes"])
    out["p_ctr"] = p2["p_ctr"].fillna(0.0)
    out["q_exp"] = q2["q_exp"].fillna(0.0)
    out["delta_score"] = out["q_exp"] - out["p_ctr"]
    out["abs_delta_score"] = np.abs(out["delta_score"])
    return out


# patch
u.comparative_pagerank = comparative_pagerank_safe

# keep originals if exist
u._orig_comparative_pagerank = u.comparative_pagerank
u._orig_comparative_med = u.comparative_med


def comparative_pagerank_noop(rankings, slotname, graphname, curr_rkg):
    if "_ggi" in slotname:
        return curr_rkg
    return comparative_pagerank_safe(rankings, slotname, graphname, curr_rkg)


def comparative_med_noop(rankings, slotname, graphname, curr_rkg):
    if "_ggi" in slotname:
        return curr_rkg
    return u._orig_comparative_med(rankings, slotname, graphname, curr_rkg)


u.comparative_pagerank = comparative_pagerank_noop
u.comparative_med = comparative_med_noop


def sanitize_lr_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    req = ["source", "target", "type_gene_A", "type_gene_B", "gene_A", "gene_B", "MeanLR"]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}. columns={df.columns.tolist()}")

    df["source"] = df["source"].astype(str).str.replace("@", "_", regex=False).str.strip()
    df["target"] = df["target"].astype(str).str.replace("@", "_", regex=False).str.strip()

    df = df[(df["source"] != "") & (df["target"] != "")]
    df = df[~df["source"].isin(["nan", "None"]) & ~df["target"].isin(["nan", "None"])]

    df["MeanLR"] = pd.to_numeric(df["MeanLR"], errors="coerce")
    df = df.dropna(subset=["MeanLR"])
    return df


def build_lrpaths_yes(lr):
    """Second part of build_lrpaths_yes (cell 290)."""
    # build evfull in pyCrossTalkeR format
    evfull = lr.loc[:, ["ligand", "receptor_complex", "source", "target", "lr_means", "cellphone_pvals"]].copy()
    evfull["type_gene_A"] = "Ligand"
    evfull["type_gene_B"] = "Receptor"
    evfull["gene_A"] = evfull["ligand"].astype(str)
    evfull["gene_B"] = evfull["receptor_complex"].astype(str)
    evfull["MeanLR"] = pd.to_numeric(evfull["lr_means"], errors="coerce")

    # pval filter
    evfull = evfull.loc[evfull["cellphone_pvals"].to_numpy() <= 0.05, :].copy()
    evfull = evfull.loc[:, ["source", "target", "type_gene_A", "type_gene_B", "gene_A", "gene_B", "MeanLR"]]

    lrpaths = {"yes": evfull}
    lrpaths_clean = {k: sanitize_lr_df(v) for k, v in lrpaths.items()}
    return lrpaths_clean, evfull


def network(sample, lr, outdir):
    """Loop body of cell 290 for one patient; returns the numbers of the two legends."""
    lrpaths_clean, _ = build_lrpaths_yes(lr)

    # run pyCrossTalkeR on a single condition
    one = {"tp1": lrpaths_clean["yes"]}
    ct_dir = os.path.join(outdir, "crosstalker", sample)
    os.makedirs(ct_dir, exist_ok=True)

    report = cttl.analise_LR(one, out_path=ct_dir, org="hsa", threshold=25)
    res = report["results"] if isinstance(report, dict) and "results" in report else report

    cond = "tp1"

    # pagerank table key robustness
    pg_dict = res["rankings"][cond]
    pg_key = "Pagerank" if "Pagerank" in pg_dict else list(pg_dict.keys())[0]

    ctpl.plot.plot_cci(
        graph=res["graphs"][cond],
        colors=res["colors"],
        plt_name=sample,
        coords=res["coords"],
        emax=None,
        leg=False,
        low=0,
        high=0,
        ignore_alpha=False,
        log=False,
        efactor=2,
        vfactor=0.03,
        pg=pg_dict[pg_key],
        figsize=None,
        scale_factor=2.0,
        node_size=5.0,
        font_size=8,
    )
    fig = plt.gcf()                      # the 6 x 6 inch figure opened by plot_cci
    fig.savefig(os.path.join(outdir, f"sfig05c_network_{sample}.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # numbers of the two legends, computed as in plot_cci
    graph = res["graphs"][cond]
    pg = pg_dict[pg_key]
    emax = 0
    for _, _, d in graph.edges(data=True):
        weight = d.get('weight', 0)
        if isinstance(weight, (int, float)):
            emax = max(emax, abs(weight))
    inter = [d['inter'] for _, _, d in graph.edges(data=True) if d.get('inter', 0) != 0]
    min_pg, max_pg = min(pg), max(pg)
    return {"sample": sample,
            "interactions_min": round(min(inter), 2), "interactions_mid": round(min(inter) + (emax / 2), 2),
            "interactions_max": round(emax, 2),
            "pagerank_min": round(min_pg, 2), "pagerank_mid": round((min_pg + max_pg) / 2, 2),
            "pagerank_max": round(max_pg, 2),
            "n_nodes": graph.number_of_nodes(), "n_edges": graph.number_of_edges()}


def main():
    t0 = time.time()
    outdir = config.out_dir("supp", "sfig05")
    os.makedirs(os.path.join(outdir, "liana"), exist_ok=True)
    mpl.rcParams.update(mpl.rcParamsDefault)

    # ===== 1) LIANA per patient (cells 285 / 290) =====
    mats, lrs, n_squares = {}, {}, {}
    for s in sample_ls:
        path = config.path("skny_tumor_grid_h5ad", sample=s)
        keep = C.read_obs(path, ["subcluster"], with_index=False)["subcluster"].isin(keep_sub).to_numpy()
        grid = S.rows_adata(path, ["euclidean", "subcluster"], keep)
        grid.obsm["spatial"] = C.read_obsm(path, "spatial")[keep]      # read by LIANA (spatial_key="spatial")
        lrs[s], n_squares[s] = run_liana(grid)
        del grid
        mats[s], evfull = make_mat(lrs[s])
        evfull.to_csv(os.path.join(outdir, "liana", f"{s}.tsv"), sep="\t", index=False)
        print(f"[sfig05cd] {s}: {int(n_squares[s].sum())} squares, {len(evfull)} significant pairs, "
              f"{time.time() - t0:.0f} s", flush=True)

    # ===== 2) columns shown for all patients (topN), cell 287 =====
    all_cols = sorted(set().union(*[set(m.columns) for m in mats.values()]))
    col_scores = pd.Series(0.0, index=all_cols)
    for m in mats.values():
        col_scores.loc[m.columns] += m.sum(axis=0)
    top_cols = col_scores.sort_values(ascending=False).head(topN).index.tolist()

    # rows (cellpair): grouped by source, descending summed score
    all_rows = sorted(set().union(*[set(m.index) for m in mats.values()]))
    tmp = pd.Series(0.0, index=all_rows)
    for m in mats.values():
        tmp.loc[m.index] += m.sum(axis=1)
    row_order = sorted(all_rows, key=lambda x: (x.split(" → ")[0], -tmp.loc[x]))

    # columns ordered by clustering (mean over patients)
    mean_mat = pd.DataFrame(0.0, index=row_order, columns=top_cols)
    for m in mats.values():
        mean_mat.loc[m.index, m.columns.intersection(top_cols)] += m.loc[:, m.columns.intersection(top_cols)]
    mean_mat /= len(mats)

    if mean_mat.shape[1] >= 2:
        col_linkage = linkage(pdist(mean_mat.values.T), method="average")
        col_order = leaves_list(col_linkage)
        col_order = [top_cols[i] for i in col_order]
    else:
        col_order = top_cols

    # ===== 3) eight heat maps (cell 287) =====
    n = len(sample_ls)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4*ncol, 3.5*nrow), constrained_layout=True)
    axes = np.array(axes).reshape(-1)

    vmax = max(m.loc[:, m.columns.intersection(col_order)].to_numpy().max() for m in mats.values())

    for ax, s in zip(axes, sample_ls):
        m = mats[s].reindex(index=row_order, columns=col_order, fill_value=0.0)
        im = ax.imshow(m.values, aspect="auto", cmap="Reds", vmin=0, vmax=vmax)
        ax.set_title(s, fontsize=11)
        ax.set_yticks(np.arange(len(row_order)))
        ax.set_yticklabels(row_order, fontsize=7)
        ax.set_xticks(np.arange(len(col_order)))
        ax.set_xticklabels(col_order, rotation=90, fontsize=7)

    for ax in axes[len(sample_ls):]:
        ax.axis("off")

    cbar = fig.colorbar(im, ax=axes[:len(sample_ls)], shrink=0.6, label="MeanLR")
    fig.savefig(os.path.join(outdir, f"sfig05d_lr_heatmap_top{topN}.png"), dpi=300)
    plt.close(fig)

    # ===== cell 288: generality (dot size) x median MeanLR (dot colour) =====
    mpl.rcParams.update(mpl.rcParamsDefault)

    samples = list(mats.keys())
    n_patients = len(samples)

    # stack shape = (n_patients, n_rows, n_cols)
    stack = []
    for s in samples:
        m = mats[s].reindex(index=row_order, columns=col_order, fill_value=0.0)
        stack.append(m.values.astype(float))
    stack = np.stack(stack, axis=0)

    presence_thr = 0.0
    present = stack > presence_thr

    # dot size = number of patients where present
    generality = present.sum(axis=0)

    # dot colour = median MeanLR among the patients where present
    median_lr = np.where(present, stack, np.nan)
    median_lr = np.nanmedian(median_lr, axis=0)

    median_lr = np.nan_to_num(median_lr, nan=0.0)

    rows = np.arange(len(row_order))
    cols = np.arange(len(col_order))
    yy, xx = np.meshgrid(rows, cols, indexing="ij")

    df_plot = pd.DataFrame({
        "y": yy.ravel(),
        "x": xx.ravel(),
        "cellpair": np.repeat(row_order, len(col_order)),
        "lrpair": np.tile(col_order, len(row_order)),
        "generality": generality.ravel().astype(int),
        "median_lr": median_lr.ravel().astype(float),
    })

    # drop non-present interactions (size = 0)
    df_plot = df_plot[df_plot["generality"] > 0].copy()

    size_min = 0
    size_max = 100
    df_plot["size"] = size_min + (df_plot["generality"] / n_patients) * (size_max - size_min)

    fig_w = max(9, 0.35 * len(col_order))
    fig_h = max(3.5, 0.35 * len(row_order))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    sc = ax.scatter(
        df_plot["x"], df_plot["y"],
        s=df_plot["size"],
        c=df_plot["median_lr"],
        cmap="Reds",
        edgecolor="black",
        linewidth=0.3,
    )

    ax.invert_yaxis()

    ax.set_xticks(np.arange(len(col_order)))
    ax.set_xticklabels(col_order, rotation=90, fontsize=10)
    ax.set_yticks(np.arange(len(row_order)))
    ax.set_yticklabels(row_order, fontsize=10)

    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Median MeanLR")

    # dot-size legend outside the axes
    legend_vals = [1, 2, 4, 6, n_patients]
    handles = []
    labels = []
    for g in legend_vals:
        s = size_min + (g / n_patients) * (size_max - size_min)
        h = ax.scatter([], [], s=s, c="white", edgecolor="black", linewidth=0.3)
        handles.append(h)
        labels.append(f"{g}/{n_patients}")

    leg = ax.legend(
        handles, labels,
        title="Generality",
        loc="upper left",
        bbox_to_anchor=(1.02, -0.1),
        borderaxespad=0.0,
        frameon=False
    )

    plt.margins(y=0.1)

    fig.tight_layout(rect=[0, 0, 0.82, 1])
    C.savefig(outdir, "sfig05d_lr_dotplot", fig)
    df_plot[["cellpair", "lrpair", "generality", "median_lr"]].to_csv(
        os.path.join(outdir, "sfig05d_generality_median.tsv"), sep="\t", index=False)

    # ===== cell 290: networks =====
    mpl.rcParams.update(mpl.rcParamsDefault)
    legends = [network(s, lrs[s], outdir) for s in sample_ls]
    legends = pd.DataFrame(legends)
    legends.to_csv(os.path.join(outdir, "sfig05c_network_legends.tsv"), sep="\t", index=False)

    S.write_summary("sfig05cd", {
        "n_patients": n_patients,
        "liana": {"method": "cellphonedb", "resource": "consensus", "expr_prop": 0.1, "n_perms": 1000, "seed": 1337},
        "d_column_order": col_order,
        "d_row_order": row_order,
        "d_median_MeanLR_range": [round(float(df_plot["median_lr"].min()), 3), round(float(df_plot["median_lr"].max()), 3)],
        "d_n_dots": int(len(df_plot)),
        "c_legend_numbers": {r["sample"].split("_")[0]: [r["interactions_min"], r["interactions_mid"], r["interactions_max"],
                                                           r["pagerank_min"], r["pagerank_mid"], r["pagerank_max"]]
                             for r in legends.to_dict("records")},
    }, t0)


if __name__ == "__main__":
    main()
