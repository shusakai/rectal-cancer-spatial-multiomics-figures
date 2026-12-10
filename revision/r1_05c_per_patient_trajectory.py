"""R1-5 (revised): per-patient CAF trajectory with Pre -> JustAfter -> Resection.

For each patient that has a JustAfter biopsy, a STORIES SpaceTime model is fitted
on that patient alone with the three timepoints supplied as the temporal ordering
(time = 0, 1, 2), exactly following the pipeline of the published trajectory
analysis (Fig. 6):

    X_pca  = stored integrated PCA, first 20 components, divided by its max
    spatial= per-sample offset, then centred and scaled within each timepoint
    model  = stories.SpaceTime(quadratic_weight=1e-3)
    fit    = optax.adamw(optax.cosine_decay_schedule(1e-2, 10_000))

Caveat recorded in the outputs: STORIES couples consecutive timepoints with
optimal transport, so supplying Pre -> JustAfter -> Resection *imposes* a monotone
ordering.  The fitted potential therefore cannot by itself test whether JustAfter
is intermediate.  Two model-free geometries are computed alongside it:

    axis_position     projection onto the Pre->Resection centroid axis
    W2 distances      squared-Wasserstein distance between timepoint distributions

Outputs (per patient and cell definition):
    perpatient_trajectory_cells.csv
    perpatient_trajectory_summary.csv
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

PATIENTS = ["Pt-3", "Pt-5", "Pt-11", "Pt-13"]
TIMEPOINTS = ["Pre", "JustAfter", "Resection"]

DROP_LEIDEN = ["CAF c10", "CAF c0", "CAF c11", "CAF c12", "CAF c13",
               "CAF c15", "CAF c16"]
NR_CAF_LEIDEN = ["CAF c0", "CAF c3", "CAF c4"]
PCR_CAF_LEIDEN = ["CAF c1"]

ADJACENCY_UM = 10.0
N_PCA_USED = 20
MAX_PER_TIMEPOINT = 4000   # keeps Isomap and the OT solver tractable
MIN_PER_TIMEPOINT = 5   # Pre biopsies can be very small once restricted to tumour-adjacent CAFs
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
    caf = caf[caf.obs["Patient"].astype(str).isin(PATIENTS)].copy()
    log(f"{caf.shape} for {PATIENTS}")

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

    caf = caf[~caf.obs["leiden"].astype(str).isin(DROP_LEIDEN)].copy()
    lei = caf.obs["leiden"].astype(str).to_numpy()
    anno = np.array(["Other CAF"] * caf.n_obs, dtype=object)
    anno[np.isin(lei, NR_CAF_LEIDEN)] = "NR CAF"
    anno[np.isin(lei, PCR_CAF_LEIDEN)] = "pCR CAF"
    caf.obs["CAF_anno"] = pd.Categorical(anno)
    log(f"after leiden filter: {caf.shape}")
    print(pd.crosstab(caf.obs["Sample"], caf.obs["CAF_adjacent_to_tumor"]).to_string())
    return caf


def w2(a: np.ndarray, b: np.ndarray) -> float:
    """Squared 2-Wasserstein distance between two Gaussian approximations."""
    ma, mb = a.mean(0), b.mean(0)
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    from scipy.linalg import sqrtm
    s = sqrtm(ca @ cb)
    if np.iscomplexobj(s):
        s = s.real
    return float(np.sum((ma - mb) ** 2) + np.trace(ca + cb - 2 * s))


def run_patient(caf: ad.AnnData, patient: str, definition: str):
    sub = caf[caf.obs["Patient"].astype(str) == patient]
    if definition == "tumour_adjacent":
        sub = sub[sub.obs["CAF_adjacent_to_tumor"].to_numpy()]
    sub = sub.copy()

    counts = sub.obs["Timepoint"].astype(str).value_counts()
    if not all(counts.get(t, 0) >= MIN_PER_TIMEPOINT for t in TIMEPOINTS):
        log(f"  {patient} / {definition}: insufficient cells {counts.to_dict()}")
        return None, None

    rng = np.random.default_rng(SEED)
    keep = []
    for t in TIMEPOINTS:
        idx = np.where(sub.obs["Timepoint"].astype(str) == t)[0]
        if len(idx) > MAX_PER_TIMEPOINT:
            idx = rng.choice(idx, MAX_PER_TIMEPOINT, replace=False)
        keep.append(idx)
    sub = sub[np.sort(np.concatenate(keep))].copy()
    log(f"  {patient} / {definition}: "
        f"{sub.obs['Timepoint'].astype(str).value_counts().to_dict()}")

    P = np.asarray(sub.obsm["X_pca"][:, :N_PCA_USED], dtype=float)
    P = P / P.max()
    sub.obsm["X_pca"] = P

    iso = Isomap(n_neighbors=20, n_components=2)
    sub.obsm["X_isomap"] = iso.fit_transform(P)

    # spatial: offset each sample, then centre and scale within each timepoint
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

    log(f"  fitting STORIES (3 timepoints) for {patient} / {definition}")
    model = stories.SpaceTime(quadratic_weight=1e-3)
    scheduler = optax.cosine_decay_schedule(1e-2, 10_000)
    model.fit(adata=sub, time_key="time", omics_key="X_pca", space_key="spatial",
              optimizer=optax.adamw(scheduler),
              checkpoint_manager=os.path.join(
                  RESULTS_DIR, f"ckpt_{patient}_{definition}"))
    stories.tools.compute_potential(sub, model, "X_pca")

    # model-free geometry in the same PCA space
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

    cells = sub.obs[["Patient", "Sample", "Timepoint", "leiden", "CAF_anno",
                     "CAF_adjacent_to_tumor", "time", "potential",
                     "axis_position", "axis_residual"]].copy()
    cells["definition"] = definition
    cells["isomap_1"] = sub.obsm["X_isomap"][:, 0]
    cells["isomap_2"] = sub.obsm["X_isomap"][:, 1]

    groups = {t: P[(sub.obs["Timepoint"].astype(str) == t).to_numpy()]
              for t in TIMEPOINTS}
    summary = []
    for t in TIMEPOINTS:
        g = cells[cells["Timepoint"].astype(str) == t]
        summary.append(dict(
            Patient=patient, definition=definition, Timepoint=t, n=len(g),
            potential_mean=float(g["potential"].mean()),
            potential_median=float(g["potential"].median()),
            axis_position=float(g["axis_position"].mean()),
            axis_residual=float(g["axis_residual"].mean()),
            frac_NR_CAF=float((g["CAF_anno"] == "NR CAF").mean()),
            frac_pCR_CAF=float((g["CAF_anno"] == "pCR CAF").mean()),
            W2_to_Pre=w2(groups[t], groups["Pre"]),
            W2_to_Resection=w2(groups[t], groups["Resection"]),
        ))
    return cells, pd.DataFrame(summary)


def main() -> None:
    caf = build()
    all_cells, all_summary = [], []
    for patient in PATIENTS:
        for definition in ("tumour_adjacent", "all_CAF"):
            c, s = run_patient(caf, patient, definition)
            if c is not None:
                all_cells.append(c)
                all_summary.append(s)
    pd.concat(all_cells).to_csv(
        os.path.join(RESULTS_DIR, "perpatient_trajectory_cells.csv"))
    summary = pd.concat(all_summary, ignore_index=True)
    summary.to_csv(
        os.path.join(RESULTS_DIR, "perpatient_trajectory_summary.csv"), index=False)
    pd.set_option("display.width", 240)
    print(summary.round(4).to_string(index=False))
    log("done")


if __name__ == "__main__":
    main()
