#!/usr/bin/env python3
"""Fig. 6a, 6c-e (model) and Supplementary Fig. 10a-c - STORIES trajectory of tumor-adjacent /
tumor-bed stromal cells, CellRank fate probabilities, transcription-factor enrichment and gene
trends along the potential.

Source notebook : 20251112_BICRC_trajectory.ipynb (0-based cell index)
                  cells 4-6, 11, 13-14, 16, 18-22   cell selection, Isomap, model input
                  cells 25-27, 29-30, 32            STORIES model, potential
                  cells 36-39, 41-42, 44, 51        velocity, CellRank GPCCA, fate probabilities
                                                    (table fate_prob.tsv of Fig. 6c, 6d)
                  cells 75-76                       velocity on the Isomap embedding (Fig. 6a)
                  cells 83, 95-103, 113-114, 120,
                        153-154                     branches and TRRUST enrichment (Fig. 6e)
                  cell 106                          velocity coloured by branch (Supplementary Fig. 10a)
                  cells 116-117, 121-122            gene trends of the two branches
                                                    (Supplementary Fig. 10b, c)
Environment     : envs/stories-rsc-cuda126  (stories-jax 0.1.1, jax 0.4.26 + CUDA, optax 0.2.2,
                  cellrank 2.0.7, pygpcca 1.0.4, rapids-singlecell, scanpy 1.11.5)
Inputs (config) : xenium_caf_h5ad, xenium_tumor_h5ad, tumor_bed_pt22_csv, tumor_bed_pt24_csv,
                  trrust_tsv;  optional, for comparison with the published session:
                  fate_probability_tsv, stories_potential_csv
Outputs         : <out_dir>/fig6/rerun/fate_prob.tsv                 (one row per cell)
                  <out_dir>/fig6/rerun/potential_isomap.csv
                  <out_dir>/fig6/rerun/tf_enrich_{NR,pCR}_branch.tsv
                  <out_dir>/fig6/rerun/sfig10a_velocity_branch*.png
                  <out_dir>/fig6/rerun/sfig10bc_gene_trends_{NR,pCR}_branch.png
                  <out_dir>/fig6/rerun/sfig10bc_driver_genes.tsv      (gene names in plotted order)
                  <out_dir>/fig6/rerun/*.png
                  <out_dir>/summary/fig6_rerun.json

Cells: stromal cells of Pt-4, Pt-6, Pt-7 (NR) and Pt-22, Pt-24 (pCR) that lie within 10 um of a
tumor cell or inside the annotated tumor bed (Pt-22, Pt-24), without clusters c0, c10-c13, c15,
c16; pre-treatment (time 0) and resection (time 1).  Model input: the first 20 principal
components stored in the stromal object, divided by their maximum; coordinates of the samples
placed side by side and standardised per time point.

REPRODUCIBILITY.  This script re-runs the model.  The session that produced Fig. 6 was not
saved apart from fate_prob.tsv and the potential table, and the tables behind Fig. 6e were not
written by it.  Several steps depend on the hardware and on library internals (GPU training
with JAX, GPU Leiden clustering, GPCCA); the random key of the fit is the default of
stories.SpaceTime.fit (jax.random.PRNGKey(0)) and the Leiden clustering uses random_state=0.
On the workstation of the original analysis (RTX 4090, environment envs/stories-rsc-cuda126) a
re-run returned the potential and the fate probabilities of the published table and the 20
transcription factors of each branch of Fig. 6e in the published order, and two runs of this
script wrote identical fate and enrichment tables (VALIDATION.md).  On other hardware or
library versions the numbers can differ.  Figs. 6c and 6d are drawn by
fig6cd_fate_probability.py from the saved table by default, or from the table of a re-run with
--table.  Order of the cells: the notebook was executed non-linearly; the cells are applied
here in the order listed above.

SUPPLEMENTARY FIG. 10a-c: state of the cells.
a  Cell 106 as saved gives the categories of `branch` the order NR_branch, CR_branch; its
   stored output shows the NR branch in blue and the CR branch in orange.  The published
   panel shows the NR branch in orange and the CR branch in blue, which is the picture of the
   same cell when the categories are in alphabetical order (CR_branch, NR_branch).  Both
   pictures are written: sfig10a_velocity_branch.png (cell as saved; equal to the stored
   output) and sfig10a_velocity_branch_alphabetical.png (equal to the published panel).
b, c  The saved cells call stories.tools.select_driver_genes with n_stages = 7, n_genes = 5
   (cell 116) and 2, 10 (cell 117) for the NR branch and with 2, 10 (cell 121) and 4, 5
   (cell 122) for the pCR branch; none of these returns the genes of the published panels.
   n_stages = 6, n_genes = 5 returns the 30 genes of the published panel of each branch in the
   published order (the only one of the 84 combinations of n_stages 1-12 and n_genes 3, 4, 5,
   6, 10, 15, 30 that does) and is the default of --gene-trend-stages / --gene-trend-genes.
   Figure size and font sizes are those of cells 117 and 122.

Hardware: a CUDA GPU is used by JAX (model fit, about 12 min on an RTX 4090; 36-41 min and
16.5 GB of memory for the whole script) and by rapids-singlecell (Leiden).  JAX also runs on a
CPU (slow); `--leiden scanpy` replaces the GPU Leiden by scanpy's implementation, which does
not return the same clusters.

Differences from the notebook cells: the tumor object is read without its expression matrix
(tumor cells are used for their coordinates only and are removed before any expression-based
step); exploratory cells are omitted; figures are saved instead of shown; the checkpoint
directory is created under <out_dir>; the picture of cell 106 is drawn in both category
orders and the gene-trend parameters are options (see above).
"""
import argparse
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
import optax  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import stories  # noqa: E402
from scipy.stats import ranksums  # noqa: E402
from sklearn.manifold import Isomap  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402


def save(out, name):
    for num in plt.get_fignums():
        fig = plt.figure(num)
        suffix = "" if len(plt.get_fignums()) == 1 else f"_{num}"
        fig.savefig(os.path.join(out, f"{name}{suffix}.png"), dpi=200, bbox_inches="tight")
    plt.close("all")


def load():
    """Cell 4: stromal cells and tumor cells in one object (tumor cells without expression values)."""
    f_caf, f_tumor = config.path("xenium_caf_h5ad"), config.path("xenium_tumor_h5ad")
    adata_high_filtered_caf = ad.read_h5ad(f_caf)
    assert (C.var_names(f_tumor) == adata_high_filtered_caf.var_names.values).all()
    obs_t = C.read_obs(f_tumor)
    adata_high_filtered_tumor = ad.AnnData(
        X=sp.csr_matrix((len(obs_t), adata_high_filtered_caf.n_vars), dtype=np.float32),
        obs=obs_t, var=pd.DataFrame(index=adata_high_filtered_caf.var_names))
    for k in adata_high_filtered_caf.obsm.keys():
        adata_high_filtered_tumor.obsm[k] = C.read_obsm(f_tumor, k)
    adata_high_filtered_caf = ad.concat([adata_high_filtered_caf, adata_high_filtered_tumor]).copy()
    return adata_high_filtered_caf


def compute_velocity(
    adata,
    model,
    omics_key: str,
    key_added: str = "X_velo",
    save_transition: bool = True,
    transition_key: str = "T_fwd",
    backend: str = "threading",
) -> None:
    """Cell 38: -grad J for all cells and the CellRank transition matrix."""
    import jax

    potential_fn = lambda x: model.potential.apply(model.params, x)  # noqa: E731
    velo_fn = lambda x: -jax.vmap(jax.grad(potential_fn))(x)  # noqa: E731
    adata.obsm[key_added] = np.array(velo_fn(adata.obsm[omics_key]))

    if save_transition:
        import cellrank as cr

        vk = cr.kernels.VelocityKernel(
            adata,
            attr="obsm",
            xkey=omics_key,
            vkey=key_added,
        ).compute_transition_matrix(backend=backend)

        adata.obsp[transition_key] = vk.transition_matrix.copy()

        adata.uns[f"{transition_key}_params"] = {
            "kernel": "VelocityKernel",
            "attr": "obsm",
            "xkey": omics_key,
            "vkey": key_added,
            "backend": backend,
        }


def tf_enrich_table(adata, trrust_path, regression_key="regression"):
    """The statistics computed inside stories.tools.tf_enrich (which only draws the 20 smallest P < 0.05)."""
    df_tf = pd.read_csv(trrust_path, sep="\t", header=None)
    df_tf.columns = ["TF", "Target", "Mode", "References"]
    genes = adata.var_names
    df_tf = df_tf[df_tf["Target"].isin(genes)]
    scores = pd.Series(adata.var[f"{regression_key}_score"].values.astype(float), index=genes)
    rows = []
    for tf in df_tf["TF"].unique():
        is_target = genes.isin(set(df_tf.loc[df_tf["TF"] == tf, "Target"]))
        stat, p_value = ranksums(scores.values[is_target], scores.values[~is_target], alternative="greater")
        rows.append({"TF": tf.upper(), "n_targets": int(is_target.sum()), "stat": stat, "p_value": p_value})
    t = pd.DataFrame(rows).set_index("TF").sort_values("p_value")
    t["minus_log10_p"] = -np.log10(t["p_value"])
    sig = t["p_value"] < 0.05
    t["shown"] = sig & (sig.cumsum() <= 20)
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--leiden", choices=["rapids", "scanpy"], default="rapids",
                    help="Leiden implementation for the branch step (notebook: rapids-singlecell on the GPU)")
    ap.add_argument("--skip-tf", action="store_true", help="stop after the fate probabilities (no branches / TF enrichment)")
    ap.add_argument("--gene-trend-stages", type=int, default=6,
                    help="n_stages of stories.tools.select_driver_genes for Supplementary Fig. 10b, c")
    ap.add_argument("--gene-trend-genes", type=int, default=5,
                    help="n_genes of stories.tools.select_driver_genes for Supplementary Fig. 10b, c")
    args = ap.parse_args()
    t0 = time.time()
    out = config.out_dir("fig6", "rerun")
    summary = {"status": "re-run of the model; not the published session"}

    import jax
    summary["jax_devices"] = [str(d) for d in jax.devices()]

    adata_high_filtered_caf = load()

    # ---------------------------------------------------------------- cell 5
    adata = adata_high_filtered_caf.copy()
    adata.obs_names_make_unique()

    DIST_THRESHOLD = 10  # um

    adata.obs["CAF_adjacent_to_tumor"] = False

    for sample in adata.obs["Sample"].unique():
        sub = adata[adata.obs["Sample"] == sample]

        caf_idx = np.where(sub.obs["Cell_type_integrate"] == "CAF")[0]
        tumor_idx = np.where(sub.obs["Cell_type_integrate"] == "Tumor")[0]

        if len(caf_idx) == 0 or len(tumor_idx) == 0:
            continue

        coords = sub.obs[["imagecol", "imagerow"]].values
        caf_coords = coords[caf_idx]
        tumor_coords = coords[tumor_idx]

        nbrs = NearestNeighbors(n_neighbors=1).fit(tumor_coords)
        dist, _ = nbrs.kneighbors(caf_coords)

        is_adjacent = (dist[:, 0] <= DIST_THRESHOLD)

        global_caf_idx = adata.obs.index.get_indexer(sub.obs.iloc[caf_idx].index)
        adata.obs.iloc[global_caf_idx, adata.obs.columns.get_loc("CAF_adjacent_to_tumor")] = is_adjacent

    # ---------------------------------------------------------------- cell 6
    adata.obs["integrate_leiden"] = adata.obs["leiden"]

    adata = adata[~adata.obs["integrate_leiden"].isin([
        "CAF c10", "CAF c0",
        "CAF c11",
        "CAF c12", "CAF c13", "CAF c15", "CAF c16",
    ])]

    # ---------------------------------------------------------------- cell 11
    del adata_high_filtered_caf

    adata.obs.index = adata.obs.index.astype(str) + "_" + adata.obs["Sample"].astype(str)

    df = pd.read_csv(config.path("tumor_bed_pt22_csv"), comment="#")
    df["Cell ID"] = df["Cell ID"] + "_Pt-22_Resection"
    adata.obs.loc[adata.obs.index.isin(df["Cell ID"]), "Tumor_bed"] = True

    df = pd.read_csv(config.path("tumor_bed_pt24_csv"), comment="#")
    df["Cell ID"] = df["Cell ID"] + "_Pt-24_Resection"
    adata.obs.loc[adata.obs.index.isin(df["Cell ID"]), "Tumor_bed"] = True

    adata.obs["Tumor_bed"] = adata.obs["Tumor_bed"].fillna(False)

    adata = adata[(adata.obs["CAF_adjacent_to_tumor"]) | (adata.obs["Tumor_bed"])]
    adata = adata[adata.obs["Cell_type_integrate"] == "CAF"]

    # ---------------------------------------------------------------- cell 13
    adata = adata[adata.obs["Patient"].isin([
        "Pt-7", "Pt-6", "Pt-4",
        "Pt-22", "Pt-24"
    ])].copy()

    adata.obs["integrate_leiden"] = adata.obs["leiden"]

    adata.obs.loc[
        :, "CAF_anno"] = "Other CAF"

    adata.obs.loc[
        adata.obs["integrate_leiden"].isin(["CAF c0", "CAF c3", "CAF c4"]), "CAF_anno"] = "NR CAF"

    adata.obs.loc[
        adata.obs["integrate_leiden"].isin(["CAF c1"]), "CAF_anno"] = "CR CAF"

    adata = adata[~adata.obs["integrate_leiden"].isin([
        "CAF c10", "CAF c0",
        "CAF c11",
        "CAF c12", "CAF c13", "CAF c15", "CAF c16",
    ])]

    # ---------------------------------------------------------------- cell 14
    adata_iso = adata.copy()

    sc.pp.scale(adata_iso)
    sc.tl.pca(adata_iso, n_comps=50)

    X_pca = adata_iso.obsm["X_pca"]

    isomap = Isomap(
        n_neighbors=20,
        n_components=2
    )
    X_iso = isomap.fit_transform(X_pca)

    adata.obsm["X_isomap"] = X_iso
    del adata_iso

    # ---------------------------------------------------------------- cell 16
    sc.pl.scatter(
        adata,
        basis="isomap",
        color=["CAF_anno", "Timepoint", "POSTN", "integrate_leiden"],
        color_map="viridis",
        size=15,
        show=False,
    )
    save(out, "isomap_annotation")
    summary["n_cells_before_removing_JustAfter"] = int(adata.n_obs)

    # ---------------------------------------------------------------- cell 18
    adata = adata[adata.obs["Timepoint"] != "JustAfter"]

    # ---------------------------------------------------------------- cell 19
    adata.obsm["X_pca"] = adata.obsm["X_pca"][:, :20]
    adata.obsm["X_pca"] /= adata.obsm["X_pca"].max()

    # ---------------------------------------------------------------- cell 20
    adata.obs["time"] = adata.obs["Timepoint"].replace({
        "Pre": 0,
        "Resection": 1
    })

    # ---------------------------------------------------------------- cell 21
    samples = adata.obs["Sample"].unique().tolist()

    sample_ranges = {}
    for s in samples:
        df_s = adata[adata.obs["Sample"] == s]
        x = df_s.obs["imagecol"]
        y = df_s.obs["imagerow"]
        sample_ranges[s] = {
            "x_range": x.max() - x.min(),
            "y_range": y.max() - y.min(),
        }

    x_offset = 0
    y_offset = 0

    new_spatial = adata.obsm["spatial"].copy()
    new_imagecol = adata.obs["imagecol"].copy()
    new_imagerow = adata.obs["imagerow"].copy()

    OFFSET_MARGIN = 500

    for s in samples:
        mask = adata.obs["Sample"] == s

        x_min = new_imagecol[mask].min()
        y_min = new_imagerow[mask].min()

        dx = x_offset - x_min
        dy = y_offset - y_min

        new_imagecol[mask] += dx
        new_imagerow[mask] += dy

        new_spatial[mask, 0] += dx
        new_spatial[mask, 1] += dy

        x_offset += sample_ranges[s]["x_range"] + OFFSET_MARGIN

    adata.obs["imagecol"] = new_imagecol
    adata.obs["imagerow"] = new_imagerow
    adata.obsm["spatial"] = new_spatial

    # ---------------------------------------------------------------- cell 22
    timepoints = np.sort(np.unique(adata.obs["time"]))
    adata.obsm["spatial"] = adata.obsm["spatial"].astype(float)
    for t in timepoints:
        idx = adata.obs["time"] == t
        mu = np.mean(adata.obsm["spatial"][idx, :], axis=0)
        adata.obsm["spatial"][idx, :] -= mu
        std = np.std(adata.obsm["spatial"][idx, :], axis=0)
        adata.obsm["spatial"][idx, :] /= std

    # ---------------------------------------------------------------- cells 25-27
    model = stories.SpaceTime(quadratic_weight=1e-3)

    adata.obs["time"] = adata.obs["time"].astype(int)

    t_fit = time.time()
    scheduler = optax.cosine_decay_schedule(1e-2, 10_000)
    model.fit(
        adata=adata,
        time_key="time",
        omics_key="X_pca",
        space_key="spatial",
        optimizer=optax.adamw(scheduler),
        checkpoint_manager=os.path.join(out, "checkpoints_" + time.strftime("%Y%m%d_%H%M%S")),
    )
    summary["fit_time_s"] = round(time.time() - t_fit, 1)
    summary["fit_iterations"] = int(len(model.train_it) + len(model.val_it))

    # ---------------------------------------------------------------- cells 29-30, 32
    stories.tools.compute_potential(adata, model, "X_pca")

    sc.pl.embedding(
        adata,
        basis="X_isomap",
        color=["CAF_anno", "potential", "Timepoint", "POSTN", "leiden"],
        vmax="p98",
        show=False,
    )
    save(out, "isomap_potential")

    # ---------------------------------------------------------------- cells 36-39
    sc.pp.neighbors(
        adata,
        n_neighbors=30,
        n_pcs=None,
        use_rep="X_pca"
    )

    stories.tools.compute_velocity(adata, model, "X_pca")

    compute_velocity(
        adata,
        model,
        "X_pca",
        key_added="X_velo",
        save_transition=True,
        transition_key="T_fwd",
    )

    # ---------------------------------------------------------------- cells 41-42
    import cellrank as cr

    k = cr.kernels.PrecomputedKernel(adata.obsp["T_fwd"])
    g = cr.estimators.GPCCA(k)

    ct_key = "CAF_anno"
    n_states = adata.obs[ct_key].nunique()

    g.compute_schur(n_components=min(30, n_states + 10))
    g.compute_macrostates(n_states=n_states)

    M = g.macrostates_memberships

    memberships = pd.DataFrame(
        np.asarray(M.X),
        index=adata.obs_names,
        columns=[str(x) for x in M.names]
    )

    macro = memberships.idxmax(axis=1)
    anno = adata.obs[ct_key].astype(str).str.strip()

    tab = pd.crosstab(macro, anno)
    print(tab)

    # ---------------------------------------------------------------- cell 44
    nr_macro = str(tab["NR CAF"].idxmax())
    print("NR macrostate:", nr_macro)
    g.set_terminal_states(states=[nr_macro])
    g.compute_fate_probabilities()
    adata.obs["fate_prob_NR_CAF"] = np.asarray(g.fate_probabilities.X).ravel()

    cr_macro = str(tab["CR CAF"].idxmax())
    print("CR macrostate:", cr_macro)
    g.set_terminal_states(states=[cr_macro])
    g.compute_fate_probabilities()
    adata.obs["fate_prob_CR_CAF"] = np.asarray(g.fate_probabilities.X).ravel()

    # ---------------------------------------------------------------- cell 51 (and the table of cell 80)
    obs = adata.obs.copy()
    obs.to_csv(os.path.join(out, "fate_prob.tsv"), sep="\t")

    adata.obs["Timepoint_Response"] = adata.obs["Timepoint"].astype(str) + "_" + adata.obs["Response"].astype(str)
    adata.obs["Timepoint_Response"] = [i.replace("SD", "NR") for i in adata.obs["Timepoint_Response"]]
    df = pd.DataFrame({"potential": adata.obs["potential"].values})
    df[["iso_1", "iso_2"]] = adata.obsm["X_isomap"]
    df["Timepoint_Response"] = adata.obs["Timepoint_Response"].values
    df.to_csv(os.path.join(out, "potential_isomap.csv"))

    summary.update({
        "n_cells": int(adata.n_obs),
        "n_cells_per_timepoint_response": adata.obs["Timepoint_Response"].value_counts().to_dict(),
        "macrostates_by_annotation": {str(i): {str(c): int(v) for c, v in r.items()} for i, r in tab.iterrows()},
        "NR_macrostate": nr_macro, "CR_macrostate": cr_macro,
        "fate_prob_NR_CAF_range": [float(obs["fate_prob_NR_CAF"].min()), float(obs["fate_prob_NR_CAF"].max())],
        "fate_prob_CR_CAF_range": [float(obs["fate_prob_CR_CAF"].min()), float(obs["fate_prob_CR_CAF"].max())],
    })

    # comparison with the tables saved by the published session
    if config.exists("fate_probability_tsv"):
        ref = pd.read_table(config.path("fate_probability_tsv"), index_col=0)
        cmp = {"n_cells_published_table": int(len(ref)), "same_cells_same_order": bool(list(ref.index) == list(obs.index))}
        if cmp["same_cells_same_order"]:
            for c in ["potential", "fate_prob_NR_CAF", "fate_prob_CR_CAF"]:
                a, b = ref[c].astype(float).values, obs[c].astype(float).values
                cmp[f"{c}_max_abs_diff"] = float(np.abs(a - b).max())
                cmp[f"{c}_spearman"] = float(pd.Series(a).corr(pd.Series(b), method="spearman"))
        summary["comparison_with_published_fate_table"] = cmp
    if config.exists("stories_potential_csv"):
        ref = pd.read_csv(config.path("stories_potential_csv"), index_col=0)
        if len(ref) == len(df):
            summary["comparison_with_published_potential_table"] = {
                "isomap_max_abs_diff": float(np.abs(ref[["iso_1", "iso_2"]].values - df[["iso_1", "iso_2"]].values).max()),
                "potential_max_abs_diff": float(np.abs(ref["potential"].values - df["potential"].values).max()),
                "potential_pearson": float(np.corrcoef(ref["potential"].values, df["potential"].values)[0, 1]),
            }

    # ---------------------------------------------------------------- cell 76
    palette = {
        "Pre_NR":       (0.20, 0.70, 0.30),
        "Pre_CR":       (0.60, 0.30, 0.80),
        "Resection_NR": (0.90, 0.15, 0.15),
        "Resection_CR": (0.15, 0.35, 0.90),
    }

    stories.tools.plot_velocity(
        adata,
        "X_pca",
        basis="isomap",
        color="Timepoint_Response", alpha=0.2,
        palette=palette,
        s=50,
    )
    save(out, "isomap_velocity")
    C.write_summary("fig6_rerun", summary, t0)
    if args.skip_tf:
        return

    # ---------------------------------------------------------------- cell 83
    adata_stories = adata.copy()

    if not isinstance(adata_stories.X, np.ndarray):
        adata_stories.X = adata_stories.X.toarray()

    # ---------------------------------------------------------------- cell 95
    from cellrank.kernels import VelocityKernel, ConnectivityKernel
    from cellrank.estimators import GPCCA

    sc.pp.neighbors(adata_stories, use_rep="X_pca")

    vk = VelocityKernel(adata_stories, vkey="X_velo", xkey="X_pca", attr="obsm")
    ck = ConnectivityKernel(adata_stories)

    vk.compute_transition_matrix()
    ck.compute_transition_matrix()

    kernel = 0.8 * vk + 0.2 * ck
    g = GPCCA(kernel)

    # ---------------------------------------------------------------- cell 96
    if args.leiden == "rapids":
        import rapids_singlecell
        rapids_singlecell.get.anndata_to_GPU(adata_stories)
        rapids_singlecell.tl.leiden(adata_stories, random_state=0, resolution=1)
        rapids_singlecell.get.anndata_to_CPU(adata_stories)
    else:
        sc.tl.leiden(adata_stories, random_state=0, resolution=1)

    # ---------------------------------------------------------------- cell 97
    leiden_cat = adata_stories.obs["leiden"].astype("category")
    leiden_cat = leiden_cat.cat.remove_unused_categories()
    adata_stories.obs["leiden"] = leiden_cat

    if "leiden_colors" in adata_stories.uns:
        del adata_stories.uns["leiden_colors"]

    # ---------------------------------------------------------------- cell 98
    g.fit(cluster_key="leiden", n_states=[4, 12])
    g.predict_terminal_states()
    g.predict_initial_states()
    g.compute_fate_probabilities()

    # ---------------------------------------------------------------- cell 99
    fate_df = g.fate_probabilities.X
    fate_cols = g.fate_probabilities.names

    fate_probs = pd.DataFrame(fate_df, index=adata_stories.obs_names, columns=fate_cols)

    resp = adata_stories.obs["Response"]

    lin_means = fate_probs.groupby(resp).mean()
    print(lin_means)

    nr_lin = lin_means.loc["SD"].idxmax()
    cr_lin = lin_means.loc["CR"].idxmax()

    print("NR lineage:", nr_lin)
    print("CR lineage:", cr_lin)
    summary["branch_step"] = {"leiden": args.leiden, "n_leiden_clusters": int(adata_stories.obs["leiden"].nunique()),
                              "terminal_states": [str(c) for c in fate_cols], "NR_lineage": str(nr_lin), "CR_lineage": str(cr_lin)}
    if nr_lin == cr_lin:
        summary["branch_step"]["note"] = "the same lineage has the highest mean fate probability in both response groups; no branches"
        C.write_summary("fig6_rerun", summary, t0)
        return

    # ---------------------------------------------------------------- cells 100-103
    adata_stories.obs["branch"] = "other"
    adata_stories.obs.loc[fate_probs[nr_lin] > 0.5, "branch"] = "NR_branch"
    adata_stories.obs.loc[fate_probs[cr_lin] > 0.5, "branch"] = "CR_branch"

    adata_stories.obs["branch"] = adata_stories.obs["branch"].astype("category")
    adata_stories.obs["branch"] = adata_stories.obs["branch"].cat.set_categories(["NR_branch", "CR_branch", "other"])

    pt = -adata_stories.obs["potential"].copy()
    pt = (pt - pt.min()) / (pt.max() - pt.min())
    adata_stories.obs["stories_pt"] = pt

    summary["branch_step"]["n_cells_per_branch"] = adata_stories.obs["branch"].value_counts().to_dict()
    adata_stories = adata_stories[adata_stories.obs["branch"] != "other"]

    order = ["NR_branch", "CR_branch", ]
    adata_stories.obs["branch"] = pd.Categorical(
        adata_stories.obs["branch"],
        categories=order,
        ordered=True
    )

    # ---------------------------------------------------------------- cells 113-114, 120
    adata_stories_sd = adata_stories[adata_stories.obs["branch"] == "NR_branch"].copy()
    adata_stories_cr = adata_stories[adata_stories.obs["branch"] == "CR_branch"].copy()

    stories.tools.regress_genes(adata_stories_sd)
    stories.tools.regress_genes(adata_stories_cr)

    # ---------------------------------------------------------------- cells 153-154
    trrust = config.path("trrust_tsv")
    for name, a in [("NR", adata_stories_sd), ("pCR", adata_stories_cr)]:
        tab_tf = tf_enrich_table(a, trrust)
        tab_tf.to_csv(os.path.join(out, f"tf_enrich_{name}_branch.tsv"), sep="\t")
        stories.tools.tf_enrich(
            a, trrust_path=trrust,
        )
        save(out, f"tf_enrich_{name}_branch")
        summary["branch_step"][f"top20_TF_{name}_branch"] = tab_tf.index[tab_tf["shown"]].tolist()
    C.write_summary("fig6_rerun", summary, t0)

    # ---------------------------------------------------------------- cell 106 (Supplementary Fig. 10a)
    adata_sorted = adata_stories[adata_stories.obs["branch"].sort_values().index, :].copy()

    stories.tools.plot_velocity(
        adata_sorted,
        "X_pca",
        basis="isomap",
        color="branch",
        #palette=palette,
        s=50,
    )
    save(out, "sfig10a_velocity_branch")

    # the same cell with the categories of `branch` in alphabetical order (see the docstring)
    adata_sorted.obs["branch"] = pd.Categorical(adata_sorted.obs["branch"].astype(str))
    adata_sorted.uns.pop("branch_colors", None)
    adata_sorted = adata_sorted[adata_sorted.obs["branch"].sort_values().index, :].copy()

    stories.tools.plot_velocity(
        adata_sorted,
        "X_pca",
        basis="isomap",
        color="branch",
        #palette=palette,
        s=50,
    )
    save(out, "sfig10a_velocity_branch_alphabetical")

    # ---------------------------------------------------------------- cells 116-117, 121-122 (Supplementary Fig. 10b, c)
    rows = []
    for name, a in [("NR", adata_stories_sd), ("pCR", adata_stories_cr)]:
        sorted_genes_names = stories.tools.select_driver_genes(
            a,
            n_stages=args.gene_trend_stages,
            n_genes=args.gene_trend_genes
        )

        fig, axes = stories.tools.plot_gene_trends(
            a,
            sorted_genes_names,
            #title="NR patients"
        )

        # ===== Figure size =====
        fig.set_size_inches(7, 6)

        # ========= font sizes =============
        TITLE_SIZE = 20
        LABEL_SIZE = 16
        TICK_SIZE  = 12

        if isinstance(axes, np.ndarray):
            axes_iter = axes.ravel()
        else:
            axes_iter = [axes]

        for ax in axes_iter:
            ax.set_xlabel(ax.get_xlabel(), fontsize=LABEL_SIZE)
            ax.set_ylabel(ax.get_ylabel(), fontsize=LABEL_SIZE)
            ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE)

        plt.tight_layout()
        save(out, f"sfig10bc_gene_trends_{name}_branch")
        rows += [{"branch": name, "position": i + 1, "gene": gene} for i, gene in enumerate(sorted_genes_names)]
        summary["branch_step"][f"driver_genes_{name}_branch"] = list(sorted_genes_names)
    summary["branch_step"]["gene_trend_parameters"] = {"n_stages": args.gene_trend_stages, "n_genes": args.gene_trend_genes}
    pd.DataFrame(rows).to_csv(os.path.join(out, "sfig10bc_driver_genes.tsv"), sep="\t", index=False)

    C.write_summary("fig6_rerun", summary, t0)


if __name__ == "__main__":
    main()
