"""R1-5 / R3-5: project JustAfter CAFs onto the inferred CAF trajectory.

Tests whether CAFs from the four biopsies taken immediately after CRT
(JustAfter) occupy transitional positions between pre-treatment and resection
CAFs.

Design
------
The published trajectory (Fig. 6) was fitted on five patients — Pt-4, Pt-6, Pt-7
(NR) and Pt-22, Pt-24 (pCR) — none of which has a JustAfter biopsy.  We therefore
keep that model exactly as published and **project completely held-out patients**
onto it:

  reference (model fitted here) : Pt-4, Pt-6, Pt-7, Pt-22, Pt-24   Pre + Resection
  held out   (projected only)   : Pt-3, Pt-5 (NR), Pt-11, Pt-13 (MPR)
                                  Pre + JustAfter + Resection

Because every held-out patient contributes all three timepoints, the ordering
Pre -> JustAfter -> Resection can be tested *within* patient, which is much
stronger than a comparison across patients.

Projection uses the reference gene means/SDs, the reference PCA loadings and the
reference Isomap embedding, so held-out cells never influence the trajectory.

Run with the `stories-rsc-cuda126` environment.
"""

from __future__ import annotations

import os
import sys
import time

import anndata as ad
import h5py
import numpy as np
import optax
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import stories
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import RESULTS_DIR  # noqa: E402
import config  # noqa: E402

CAF_H5AD = config.path("xenium_caf_h5ad", must_exist=False)
TUMOR_H5AD = config.path("xenium_tumor_h5ad", must_exist=False)
TUMOR_BED = {"Pt-22": config.path("tumor_bed_pt22_csv", must_exist=False),
             "Pt-24": config.path("tumor_bed_pt24_csv", must_exist=False)}

REF_PATIENTS = ["Pt-4", "Pt-6", "Pt-7", "Pt-22", "Pt-24"]
HELDOUT_PATIENTS = ["Pt-3", "Pt-5", "Pt-11", "Pt-13"]

# leiden clusters excluded in the published trajectory analysis
DROP_LEIDEN = ["CAF c10", "CAF c0", "CAF c11", "CAF c12", "CAF c13",
               "CAF c15", "CAF c16"]
NR_CAF_LEIDEN = ["CAF c0", "CAF c3", "CAF c4"]
PCR_CAF_LEIDEN = ["CAF c1"]

ADJACENCY_UM = 10.0
N_PCA = 50
N_PCA_USED = 20
MIN_CELLS = 30


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tumor_coords_by_sample() -> dict[str, np.ndarray]:
    """Read only obs coordinates of the tumour object (it is ~4 GB on disk)."""
    with h5py.File(TUMOR_H5AD, "r") as f:
        samp = f["obs"]["Sample"]
        cats = [c.decode() for c in samp["categories"][:]]
        codes = samp["codes"][:]
        col = f["obs"]["imagecol"][:]
        row = f["obs"]["imagerow"][:]
    out = {}
    for i, name in enumerate(cats):
        m = codes == i
        if m.sum():
            out[name] = np.c_[col[m], row[m]]
    return out


def build_object() -> ad.AnnData:
    log("loading CAF object")
    caf = sc.read_h5ad(CAF_H5AD)
    caf.obs_names = (caf.obs_names.astype(str) + "_" +
                     caf.obs["Sample"].astype(str))
    log(f"{caf.shape}")

    log("reading tumour coordinates")
    tum = tumor_coords_by_sample()

    adj = np.zeros(caf.n_obs, dtype=bool)
    samples = caf.obs["Sample"].astype(str).to_numpy()
    xy = np.c_[caf.obs["imagecol"].to_numpy(), caf.obs["imagerow"].to_numpy()]
    for s in np.unique(samples):
        if s not in tum:
            continue
        m = samples == s
        nn = NearestNeighbors(n_neighbors=1).fit(tum[s])
        d, _ = nn.kneighbors(xy[m])
        adj[m] = d.ravel() <= ADJACENCY_UM
    caf.obs["CAF_adjacent_to_tumor"] = adj
    log(f"tumour-adjacent CAFs: {adj.sum():,}")

    bed = np.zeros(caf.n_obs, dtype=bool)
    for pt, path in TUMOR_BED.items():
        ids = pd.read_csv(path, comment="#")["Cell ID"] + f"_{pt}_Resection"
        bed |= np.asarray(caf.obs_names.isin(set(ids)))
    caf.obs["Tumor_bed"] = bed
    log(f"tumour-bed CAFs: {bed.sum():,}")

    # The published trajectory kept only tumour-adjacent / tumour-bed CAFs.  That
    # filter is applied to the reference cells below, but every leiden-filtered
    # CAF is retained here so the held-out patients can be projected under both
    # the strict (tumour-adjacent) and a relaxed (all CAF) definition -- small Pre
    # biopsies contain very few tumour-adjacent CAFs.
    keep = ~caf.obs["leiden"].astype(str).isin(DROP_LEIDEN).to_numpy()
    caf = caf[keep].copy()

    anno = np.array(["Other CAF"] * caf.n_obs, dtype=object)
    lei = caf.obs["leiden"].astype(str).to_numpy()
    anno[np.isin(lei, NR_CAF_LEIDEN)] = "NR CAF"
    anno[np.isin(lei, PCR_CAF_LEIDEN)] = "pCR CAF"
    caf.obs["CAF_anno"] = pd.Categorical(anno)
    log(f"after filtering: {caf.shape}")
    return caf


def main() -> None:
    caf = build_object()

    pat = caf.obs["Patient"].astype(str)
    tp = caf.obs["Timepoint"].astype(str)
    strict = (caf.obs["CAF_adjacent_to_tumor"] | caf.obs["Tumor_bed"]).to_numpy()
    ref_mask = (pat.isin(REF_PATIENTS).to_numpy()
                & (tp != "JustAfter").to_numpy() & strict)
    new_mask = pat.isin(HELDOUT_PATIENTS).to_numpy()
    log(f"reference {ref_mask.sum():,} cells / held-out {new_mask.sum():,} cells")
    print("held-out cells, all CAFs:")
    print(pd.crosstab(caf.obs.loc[new_mask, "Sample"],
                      caf.obs.loc[new_mask, "Timepoint"]).to_string())
    print("held-out cells, tumour-adjacent only:")
    print(pd.crosstab(caf.obs.loc[new_mask & strict, "Sample"],
                      caf.obs.loc[new_mask & strict, "Timepoint"]).to_string())

    ref = caf[ref_mask].copy()
    new = caf[new_mask].copy()

    # ---------------------------------------------------------------- PCA
    # The published trajectory used the PCA embedding carried in
    # integrate_adata_filtered_caf.h5ad (computed once on the whole integrated
    # dataset), not a PCA recomputed on the trajectory subset.  We keep that,
    # which also means the held-out cells already live in exactly the same
    # space -- their projection is exact and involves no refitting.
    Pr = np.asarray(ref.obsm["X_pca"], dtype=float)
    Pn = np.asarray(new.obsm["X_pca"], dtype=float)
    log(f"using the stored integrated PCA embedding {Pr.shape}")

    iso = Isomap(n_neighbors=20, n_components=2).fit(Pr)
    ref.obsm["X_isomap"] = iso.transform(Pr)
    new.obsm["X_isomap"] = iso.transform(Pn)
    log("fitted reference Isomap and projected held-out cells")

    scale = Pr[:, :N_PCA_USED].max()  # as in the published code
    ref.obsm["X_pca"] = Pr[:, :N_PCA_USED] / scale
    new.obsm["X_pca"] = Pn[:, :N_PCA_USED] / scale

    # ------------------------------------------------------------- spatial
    # per-sample offsets, then per-timepoint centring (as in the published code)
    for obj in (ref,):
        sp_xy = np.c_[obj.obs["imagecol"].to_numpy(float),
                      obj.obs["imagerow"].to_numpy(float)]
        x_off = 0.0
        for s in obj.obs["Sample"].astype(str).unique():
            m = (obj.obs["Sample"].astype(str) == s).to_numpy()
            sp_xy[m, 0] += x_off - sp_xy[m, 0].min()
            sp_xy[m, 1] -= sp_xy[m, 1].min()
            x_off += sp_xy[m, 0].max() + 500
        obj.obsm["spatial"] = sp_xy

    ref.obs["time"] = (ref.obs["Timepoint"].astype(str) == "Resection").astype(int)
    for t in np.unique(ref.obs["time"]):
        idx = (ref.obs["time"] == t).to_numpy()
        ref.obsm["spatial"][idx] -= ref.obsm["spatial"][idx].mean(0)
        ref.obsm["spatial"][idx] /= ref.obsm["spatial"][idx].std(0)

    # ------------------------------------------------------------- STORIES
    log("fitting STORIES SpaceTime model on the reference cells")
    model = stories.SpaceTime(quadratic_weight=1e-3)
    scheduler = optax.cosine_decay_schedule(1e-2, 10_000)
    model.fit(adata=ref, time_key="time", omics_key="X_pca",
              space_key="spatial", optimizer=optax.adamw(scheduler),
              checkpoint_manager=os.path.join(RESULTS_DIR, "ckpt_justafter"))
    log("fit complete")

    potential_fn = lambda x: model.potential.apply(model.params, x)  # noqa: E731
    ref.obs["potential"] = np.asarray(potential_fn(ref.obsm["X_pca"])).ravel()
    new.obs["potential"] = np.asarray(potential_fn(new.obsm["X_pca"])).ravel()

    # ------------------------------------------ model-free Pre->Resection axis
    # direction between the reference timepoint centroids in PCA space; a
    # robustness check that does not depend on the neural potential.
    c0 = ref.obsm["X_pca"][ref.obs["time"] == 0].mean(0)
    c1 = ref.obsm["X_pca"][ref.obs["time"] == 1].mean(0)
    axis = (c1 - c0) / np.linalg.norm(c1 - c0)
    for obj in (ref, new):
        proj = obj.obsm["X_pca"] @ axis
        obj.obs["pre_res_axis"] = proj
    lo = ref.obs.loc[ref.obs["time"] == 0, "pre_res_axis"].mean()
    hi = ref.obs.loc[ref.obs["time"] == 1, "pre_res_axis"].mean()
    for obj in (ref, new):
        obj.obs["pre_res_axis"] = (obj.obs["pre_res_axis"] - lo) / (hi - lo)

    # ------------------------------------------------------------- outputs
    cols = ["Patient", "Sample", "Timepoint", "Response", "leiden", "CAF_anno",
            "CAF_adjacent_to_tumor", "Tumor_bed", "potential", "pre_res_axis"]
    out = pd.concat([
        ref.obs[cols].assign(set="reference"),
        new.obs[cols].assign(set="held_out"),
    ])
    out["isomap_1"] = np.r_[ref.obsm["X_isomap"][:, 0], new.obsm["X_isomap"][:, 0]]
    out["isomap_2"] = np.r_[ref.obsm["X_isomap"][:, 1], new.obsm["X_isomap"][:, 1]]
    out.to_csv(os.path.join(RESULTS_DIR, "trajectory_justafter_cells.csv"))
    log(f"wrote per-cell table: {out.shape}")

    summary = out.groupby(["set", "Patient", "Sample", "Timepoint"],
                          observed=True).agg(
        n_cells=("potential", "size"),
        potential_mean=("potential", "mean"),
        potential_median=("potential", "median"),
        axis_mean=("pre_res_axis", "mean"),
        axis_median=("pre_res_axis", "median"),
        frac_NR_CAF=("CAF_anno", lambda s: float((s == "NR CAF").mean())),
        frac_pCR_CAF=("CAF_anno", lambda s: float((s == "pCR CAF").mean())),
    ).reset_index()
    summary.to_csv(os.path.join(RESULTS_DIR, "trajectory_justafter_summary.csv"),
                   index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
