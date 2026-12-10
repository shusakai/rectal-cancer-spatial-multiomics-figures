#!/usr/bin/env python3
"""Fig. 5a (quantification) - fraction of 10-um grid squares labelled NR CAF within 30 um of
tumor and within 30 um of normal epithelium, resection samples of the eight NR patients.
The per-square tables written here are also the input of fig5e_volcano_nrcaf_vs_fibroblast.py
and of the maps of Fig. 5b / Supplementary Fig. 7.

Source notebook : 20250328_CAF_SKNY.ipynb, cells 2 (reproduce/skny_distance.py), 4-8, 27-28, 31
                  (0-based cell index)
Environment     : envs/skny  (Python 3.8; stlearn 0.4.12, opencv-python 4.10, networkx 3.1)
Inputs (config) : xenium_caf_h5ad, xenium_tumor_normal_h5ad
Outputs         : <out_dir>/fig5/grid/grid_obs_<patient>.tsv.gz    (one row per occupied square;
                                                                      config key fig5a_grid_obs_tsv)
                  <out_dir>/fig5/fig5a_grid_fractions.tsv           (one row per patient)
                  <out_dir>/fig5/fig5a_nr_caf_density.(png|pdf)
                  <out_dir>/summary/fig5a.json

Per patient: cells of the resection sample (stromal cells labelled by Leiden cluster, tumor and
normal epithelial cells) are binned into 10-um squares (stlearn.tl.cci.grid; a square takes the
most frequent label of its cells); distance of every square from the tumor contour and from the
normal-epithelium contour (calculate_distance); NR CAF = squares labelled CAF c0, CAF c3 or
CAF c4 (c0_Epi_CAF_boundary, c3_POSTN+_CAF, c4_MMP11+_CAF).
  tumor side  : squares with 0 < distance to tumor <= 3 and distance to normal > 3
  normal side : squares with 0 < distance to normal <= 3 and distance to tumor > 3
Value plotted = NR CAF squares / all squares of that side.  Test of the notebook cell:
scipy.stats.wilcoxon (paired, two-sided) between the two sides, n = 8 patients.

Difference from the notebook cells that does not change a value: the object handed to
stlearn.tl.cci.grid carries obs and coordinates with a one-column placeholder matrix instead of
the 5,001-gene expression matrix (labels and distances of the squares depend on coordinates
and cell labels only).  Run time is dominated by calculate_distance (pure Python pixel graph).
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
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import stlearn as st  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from skny_distance import calculate_distance  # noqa: E402

PATIENTS = ['Pt-1', 'Pt-2', 'Pt-3', 'Pt-4', 'Pt-5', 'Pt-6', 'Pt-7', 'Pt-8']


def load_cells() -> pd.DataFrame:
    """Cells 4-6: stromal cells (label = Leiden cluster) and tumor / normal epithelial cells."""
    cols = ["imagecol", "imagerow", "Patient", "Timepoint"]
    caf = C.read_obs(config.path("xenium_caf_h5ad"), cols + ["leiden"])
    tn = C.read_obs(config.path("xenium_tumor_normal_h5ad"), cols + ["Cell_type_integrate"])
    # cell 5
    caf["Cell_type"] = caf["leiden"]
    tn["Cell_type"] = tn["Cell_type_integrate"]
    cats = list(caf["leiden"].cat.categories) + list(tn["Cell_type_integrate"].cat.categories)
    # cell 6
    obs = pd.concat([caf[cols + ["Cell_type"]].astype({"Cell_type": str}), tn[cols + ["Cell_type"]].astype({"Cell_type": str})])
    obs["Cell_type"] = pd.Categorical(obs["Cell_type"], categories=cats)
    return obs


def grid_patient(obs_all: pd.DataFrame, patient: str, n_cpus: int):
    """Loop body of cell 27 for one patient; returns the grid and the two fractions."""
    o = obs_all[(obs_all["Patient"] == patient) & (obs_all["Timepoint"] == "Resection")].copy()
    adata_high_filtered_ = ad.AnnData(X=np.zeros((len(o), 1), dtype=np.float32), obs=o)
    adata_high_filtered_.obsm["spatial"] = o[["imagecol", "imagerow"]].values
    adata_high_filtered_.uns["spatial"] = adata_high_filtered_.obsm["spatial"]            # cell 8

    # Gridding at 10 um interval using stlearn
    N_COL = int((adata_high_filtered_.obs.imagecol.max() - adata_high_filtered_.obs.imagecol.min()) / 10)
    N_ROW = int((adata_high_filtered_.obs.imagerow.max() - adata_high_filtered_.obs.imagerow.min()) / 10)
    grid = st.tl.cci.grid(adata_high_filtered_, n_row=N_ROW, n_col=N_COL, n_cpus=n_cpus, verbose=False, use_label="Cell_type")

    if ("Tumor" in grid.obs["Cell_type"].unique()) & ("Normal" in grid.obs["Cell_type"].unique()):
        grid.obs = pd.merge(
            grid.obs, pd.get_dummies(grid.obs["Cell_type"], dtype=int).astype(float).replace(0, -1),
            right_index=True, left_index=True, how="left"
        )
        grid = calculate_distance(
            grid, use_label='Tumor',
        )

        df_region = pd.DataFrame(
            np.array(grid.shortest["euclidean"]).reshape(N_ROW, N_COL).T.reshape(N_ROW * N_COL),
            index=["grid_" + str(i+1) for i in range(N_ROW * N_COL)], columns=["euclidean_tumor"]
        )

        grid.obs = pd.merge(
            grid.obs, df_region,
            right_index=True, left_index=True, how="left"
        )
        grid = calculate_distance(
            grid, use_label='Normal',
        )

        df_region = pd.DataFrame(
            np.array(grid.shortest["euclidean"]).reshape(N_ROW, N_COL).T.reshape(N_ROW * N_COL),
            index=["grid_" + str(i+1) for i in range(N_ROW * N_COL)], columns=["euclidean_normal"]
        )

        grid.obs = pd.merge(
            grid.obs, df_region,
            right_index=True, left_index=True, how="left"
        )

        grid.obs.loc[
            grid.obs["Cell_type"].isin(["CAF c0", "CAF c3", "CAF c4"]), "CAF annotation"] = "SD CAF"

        grid.obs.loc[
            grid.obs["Cell_type"].isin(["CAF c1"]), "CAF annotation"] = "CR CAF"

        grid.obs["CAF annotation"] = grid.obs["CAF annotation"].fillna("Other")

        df_tumor = grid[(grid.obs["euclidean_tumor"] > 0) & (grid.obs["euclidean_tumor"] <= 3) & (grid.obs["euclidean_normal"] > 3)].obs
        df_normal = grid[(grid.obs["euclidean_normal"] > 0) & (grid.obs["euclidean_normal"] <= 3) & (grid.obs["euclidean_tumor"] > 3)].obs

        tumor = (df_tumor["CAF annotation"].value_counts() / len(df_tumor))["SD CAF"]
        normal = (df_normal["CAF annotation"].value_counts() / len(df_normal))["SD CAF"]
        n_tumor, n_normal = len(df_tumor), len(df_normal)

    else:
        grid.obs = pd.merge(
            grid.obs, pd.get_dummies(grid.obs["Cell_type"], dtype=int).astype(float).replace(0, -1),
            right_index=True, left_index=True, how="left"
        )
        grid = calculate_distance(
            grid, use_label='Tumor',
        )

        df_region = pd.DataFrame(
            np.array(grid.shortest["euclidean"]).reshape(N_ROW, N_COL).T.reshape(N_ROW * N_COL),
            index=["grid_" + str(i+1) for i in range(N_ROW * N_COL)], columns=["euclidean_tumor"]
        )

        grid.obs = pd.merge(
            grid.obs, df_region,
            right_index=True, left_index=True, how="left"
        )
        grid.obs.loc[
            grid.obs["Cell_type"].isin(["CAF c0", "CAF c3", "CAF c4"]), "CAF annotation"] = "SD CAF"

        grid.obs.loc[
            grid.obs["Cell_type"].isin(["CAF c1"]), "CAF annotation"] = "CR CAF"

        grid.obs["CAF annotation"] = grid.obs["CAF annotation"].fillna("Other")
        df_tumor = grid[(grid.obs["euclidean_tumor"] > 0) & (grid.obs["euclidean_tumor"] <= 3)].obs
        tumor = (df_tumor["CAF annotation"].value_counts() / len(df_tumor))["SD CAF"]
        normal = np.nan
        n_tumor, n_normal = len(df_tumor), 0

    info = {"Patient": patient, "n_cells": len(o), "N_COL": N_COL, "N_ROW": N_ROW, "n_squares_with_cells": grid.n_obs,
            "normal_n_squares_within_30um": n_normal, "normal_fraction": normal,
            "tumor_n_squares_within_30um": n_tumor, "tumor_fraction": tumor}
    return grid, info


def plot(df: pd.DataFrame, p_value: float):
    """Cell 31."""
    df_reset = df.reset_index()

    plt.figure(figsize=(4, 2.5))

    sns.violinplot(x="variable", y="value", hue="variable", data=pd.melt(df),
                   inner="quartile", palette=["#D6FFD0", "#F9B796"], legend=False, alpha=1)

    for i in range(len(df_reset)):
        plt.plot(["Normal", "Tumor"], [df_reset.loc[i, "Normal"], df_reset.loc[i, "Tumor"]],
                 marker="o", color="black",
                 alpha=0.7
                 )
    plt.text(0.5, max(pd.melt(df)["value"]) + 0.13, f"p = {p_value:.4f}",
             ha="center", fontsize=13, color="black")

    plt.xlabel("")
    plt.ylabel("Density (/10μm2)", fontsize=12)
    plt.title("SD CAF in peri-tumor/normal", fontsize=12)
    plt.xticks(fontsize=12)
    plt.tight_layout()
    return plt.gcf()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--patients", nargs="*", default=PATIENTS, help="subset of the NR patients (default: all eight)")
    ap.add_argument("--n-cpus", type=int, default=32, help="threads of stlearn.tl.cci.grid (notebook: 32)")
    ap.add_argument("--reuse", action="store_true", help="reuse per-square tables that already exist")
    args = ap.parse_args()
    t0 = time.time()
    out = config.out_dir("fig5")

    obs_all = load_cells()
    rows = []
    for patient in args.patients:                       # cell 27
        t1 = time.time()
        f = config.path("fig5a_grid_obs_tsv", must_exist=False, patient=patient)
        os.makedirs(os.path.dirname(f), exist_ok=True)
        fi = os.path.join(os.path.dirname(f), f"grid_info_{patient}.tsv")
        if args.reuse and os.path.exists(f) and os.path.exists(fi):
            rows.append(pd.read_table(fi).iloc[0].to_dict())
            continue
        grid, info = grid_patient(obs_all, patient, args.n_cpus)
        label_cols = [c for c in grid.obs.columns if c.startswith("CAF c")]      # one-hot columns of the stromal clusters
        grid.obs.drop(columns=label_cols).to_csv(f, sep="\t", index_label="grid")
        pd.DataFrame([info]).to_csv(fi, sep="\t", index=False)
        rows.append(info)
        print(f"[fig5a] {patient}: {info} | {time.time() - t1:.0f} s", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, "fig5a_grid_fractions.tsv"), sep="\t", index=False)
    if list(res["Patient"]) != PATIENTS:
        print("[fig5a] subset of patients: per-square tables written, no figure / test")
        return

    # cell 28
    df = pd.DataFrame(
        [res["normal_fraction"].tolist(), res["tumor_fraction"].tolist()],
        columns=PATIENTS,
        index=["Normal", "Tumor"]
    ).T

    # cell 31
    stat, p_value = wilcoxon(df["Normal"], df["Tumor"])
    fig = plot(df, p_value)
    C.savefig(out, "fig5a_nr_caf_density", fig)

    C.write_summary("fig5a", {
        "n_patients": int(len(df)),
        "test": "Wilcoxon signed-rank test, two-sided (scipy.stats.wilcoxon), normal side vs tumor side",
        "statistic": float(stat), "P": float(p_value),
        "n_squares_with_cells_total": int(res["n_squares_with_cells"].sum()),
        "median_fraction_tumor_side": float(df["Tumor"].median()),
        "median_fraction_normal_side": float(df["Normal"].median()),
    }, t0)


if __name__ == "__main__":
    main()
