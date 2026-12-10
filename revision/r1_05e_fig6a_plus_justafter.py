"""R1-5: the Fig. 6a dataset with the JustAfter biopsies added.

Fig. 6a was fitted on five patients — Pt-4, Pt-6, Pt-7 (NR) and Pt-22, Pt-24 (pCR)
— using CAFs within 10 um of a tumour cell (plus the annotated tumour bed for the
two pCR cases), with two timepoints (Pre -> Resection).  None of those five
patients has a JustAfter biopsy.

Here the same cell set is kept and the JustAfter biopsies are added as a third
timepoint, so the cohort-level trajectory is re-fitted with
Pre (0) -> JustAfter (1) -> Resection (2).  Two variants:

  fig6a_plus_JA        Fig. 6a cells + the JustAfter cells of Pt-3, Pt-5, Pt-11
                       (Pt-13 has no tumour-adjacent CAF at JustAfter)
  fig6a_plus_patients  Fig. 6a cells + all three timepoints of Pt-3, Pt-5, Pt-11,
                       Pt-13 — so the JustAfter timepoint is not carried by a
                       different set of patients than Pre and Resection

Everything else follows the published trajectory analysis (Fig. 6).

Run with the `stories-rsc-cuda126` environment.
"""

from __future__ import annotations

import os
import sys
import time as _time

import anndata as ad
import h5py
import numpy as np
import optax
import pandas as pd
import scanpy as sc
import stories
from sklearn.manifold import Isomap
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import RESULTS_DIR  # noqa: E402
import config  # noqa: E402

CAF_H5AD = config.path("xenium_caf_h5ad", must_exist=False)
TUMOR_H5AD = config.path("xenium_tumor_h5ad", must_exist=False)
TUMOR_BED = {"Pt-22": config.path("tumor_bed_pt22_csv", must_exist=False),
             "Pt-24": config.path("tumor_bed_pt24_csv", must_exist=False)}

FIG6A_PATIENTS = ["Pt-4", "Pt-6", "Pt-7", "Pt-22", "Pt-24"]
JA_PATIENTS = ["Pt-3", "Pt-5", "Pt-11", "Pt-13"]
RESPONSE = {"Pt-4": "NR", "Pt-6": "NR", "Pt-7": "NR", "Pt-22": "pCR",
            "Pt-24": "pCR", "Pt-3": "NR", "Pt-5": "NR", "Pt-11": "MPR",
            "Pt-13": "MPR"}
TIMEPOINTS = ["Pre", "JustAfter", "Resection"]

DROP_LEIDEN = ["CAF c10", "CAF c0", "CAF c11", "CAF c12", "CAF c13",
               "CAF c15", "CAF c16"]
NR_CAF_LEIDEN = ["CAF c0", "CAF c3", "CAF c4"]
PCR_CAF_LEIDEN = ["CAF c1"]

ADJACENCY_UM = 10.0
N_PCA_USED = 20
SEED = 0


def log(msg: str) -> None:
    print(f"[{_time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tumor_coords_by_sample() -> dict[str, np.ndarray]:
    with h5py.File(TUMOR_H5AD, "r") as f:
        samp = f["obs"]["Sample"]
        cats = [c.decode() for c in samp["categories"][:]]
        codes = samp["codes"][:]
        col = f["obs"]["imagecol"][:]
        row = f["obs"]["imagerow"][:]
    return {name: np.c_[col[codes == i], row[codes == i]]
            for i, name in enumerate(cats) if (codes == i).any()}


def build() -> ad.AnnData:
    log("loading CAF object")
    caf = sc.read_h5ad(CAF_H5AD)
    caf.obs_names = caf.obs_names.astype(str) + "_" + caf.obs["Sample"].astype(str)
    keep_pt = FIG6A_PATIENTS + JA_PATIENTS
    caf = caf[caf.obs["Patient"].astype(str).isin(keep_pt)].copy()
    log(f"{caf.shape}")

    tum = tumor_coords_by_sample()
    adj = np.zeros(caf.n_obs, dtype=bool)
    samples = caf.obs["Sample"].astype(str).to_numpy()
    xy = np.c_[caf.obs["imagecol"].to_numpy(), caf.obs["imagerow"].to_numpy()]
    for s in np.unique(samples):
        if s not in tum:
            continue
        m = samples == s
        d, _ = NearestNeighbors(n_neighbors=1).fit(tum[s]).kneighbors(xy[m])
        adj[m] = d.ravel() <= ADJACENCY_UM
    caf.obs["CAF_adjacent_to_tumor"] = adj

    bed = np.zeros(caf.n_obs, dtype=bool)
    for pt, path in TUMOR_BED.items():
        ids = pd.read_csv(path, comment="#")["Cell ID"] + f"_{pt}_Resection"
        bed |= np.asarray(caf.obs_names.isin(set(ids)))
    caf.obs["Tumor_bed"] = bed

    keep = (adj | bed) & ~caf.obs["leiden"].astype(str).isin(DROP_LEIDEN).to_numpy()
    caf = caf[keep].copy()

    lei = caf.obs["leiden"].astype(str).to_numpy()
    anno = np.array(["Other CAF"] * caf.n_obs, dtype=object)
    anno[np.isin(lei, NR_CAF_LEIDEN)] = "NR CAF"
    anno[np.isin(lei, PCR_CAF_LEIDEN)] = "pCR CAF"
    caf.obs["CAF_anno"] = pd.Categorical(anno)
    caf.obs["Response_grp"] = pd.Categorical(
        [RESPONSE[p] for p in caf.obs["Patient"].astype(str)])
    log(f"after Fig. 6a filtering: {caf.shape}")
    print(pd.crosstab(caf.obs["Sample"], caf.obs["Timepoint"]).to_string())
    return caf


def run(caf: ad.AnnData, variant: str):
    pat = caf.obs["Patient"].astype(str)
    tp = caf.obs["Timepoint"].astype(str)

    base = pat.isin(FIG6A_PATIENTS).to_numpy() & (tp != "JustAfter").to_numpy()
    if variant == "fig6a_plus_JA":
        extra = pat.isin(JA_PATIENTS).to_numpy() & (tp == "JustAfter").to_numpy()
    elif variant == "fig6a_plus_patients":
        extra = pat.isin(JA_PATIENTS).to_numpy()
    else:
        raise ValueError(variant)

    sub = caf[base | extra].copy()
    counts = sub.obs["Timepoint"].astype(str).value_counts()
    log(f"{variant}: {sub.n_obs:,} cells {counts.to_dict()}")
    print(pd.crosstab(sub.obs["Patient"], sub.obs["Timepoint"]).to_string())

    P = np.asarray(sub.obsm["X_pca"][:, :N_PCA_USED], dtype=float)
    P = P / P.max()
    sub.obsm["X_pca"] = P

    log("  Isomap")
    sub.obsm["X_isomap"] = Isomap(n_neighbors=20, n_components=2).fit_transform(P)

    xy = np.c_[sub.obs["imagecol"].to_numpy(float),
               sub.obs["imagerow"].to_numpy(float)]
    x_off = 0.0
    for s in sub.obs["Sample"].astype(str).unique():
        m = (sub.obs["Sample"].astype(str) == s).to_numpy()
        xy[m, 0] += x_off - xy[m, 0].min()
        xy[m, 1] -= xy[m, 1].min()
        x_off += xy[m, 0].max() + 500
    sub.obsm["spatial"] = xy

    sub.obs["time"] = sub.obs["Timepoint"].astype(str).map(
        {t: i for i, t in enumerate(TIMEPOINTS)}).astype(int)
    for t in np.unique(sub.obs["time"]):
        idx = (sub.obs["time"] == t).to_numpy()
        sub.obsm["spatial"][idx] -= sub.obsm["spatial"][idx].mean(0)
        sd = sub.obsm["spatial"][idx].std(0)
        sd[sd == 0] = 1.0
        sub.obsm["spatial"][idx] /= sd

    log(f"  fitting STORIES on 3 timepoints ({variant})")
    model = stories.SpaceTime(quadratic_weight=1e-3)
    scheduler = optax.cosine_decay_schedule(1e-2, 10_000)
    model.fit(adata=sub, time_key="time", omics_key="X_pca", space_key="spatial",
              optimizer=optax.adamw(scheduler),
              checkpoint_manager=os.path.join(RESULTS_DIR, f"ckpt_{variant}"))
    stories.tools.compute_potential(sub, model, "X_pca")

    c_pre = P[(sub.obs["time"] == 0).to_numpy()].mean(0)
    c_res = P[(sub.obs["time"] == 2).to_numpy()].mean(0)
    axis = c_res - c_pre
    L = float(np.linalg.norm(axis))
    u = axis / L
    delta = P - c_pre
    t_pos = delta @ u
    sub.obs["axis_position"] = t_pos / L
    sub.obs["axis_residual"] = np.linalg.norm(
        delta - np.outer(t_pos, u), axis=1) / L

    cells = sub.obs[["Patient", "Sample", "Timepoint", "Response_grp", "leiden",
                     "CAF_anno", "CAF_adjacent_to_tumor", "Tumor_bed", "time",
                     "potential", "axis_position", "axis_residual"]].copy()
    cells["variant"] = variant
    cells["isomap_1"] = sub.obsm["X_isomap"][:, 0]
    cells["isomap_2"] = sub.obsm["X_isomap"][:, 1]

    summary = cells.groupby(["Timepoint"], observed=True).agg(
        n=("potential", "size"),
        potential_mean=("potential", "mean"),
        axis_position=("axis_position", "mean"),
        axis_residual=("axis_residual", "mean"),
        frac_NR_CAF=("CAF_anno", lambda s: float((s == "NR CAF").mean())),
        frac_pCR_CAF=("CAF_anno", lambda s: float((s == "pCR CAF").mean())),
    ).reset_index()
    summary["variant"] = variant
    return cells, summary


def main() -> None:
    caf = build()
    all_cells, all_sum = [], []
    for variant in ("fig6a_plus_JA", "fig6a_plus_patients"):
        c, s = run(caf, variant)
        all_cells.append(c)
        all_sum.append(s)
    pd.concat(all_cells).to_csv(
        os.path.join(RESULTS_DIR, "fig6a_justafter_cells.csv"))
    summary = pd.concat(all_sum, ignore_index=True)
    summary.to_csv(os.path.join(RESULTS_DIR, "fig6a_justafter_summary.csv"),
                   index=False)
    pd.set_option("display.width", 240)
    print(summary.round(4).to_string(index=False))
    log("done")


if __name__ == "__main__":
    main()
