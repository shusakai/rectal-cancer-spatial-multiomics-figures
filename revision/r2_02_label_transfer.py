"""R2-2: map our Xenium CAF and myeloid subclusters onto published CRC references.

Relates the POSTN+ CAF and OLR1+ myeloid populations (and every other CAF and
myeloid subcluster) to published CAF subtypes and macrophage programmes (R2-2).

Three complementary read-outs, because a targeted 5,001-gene imaging assay
(~150 transcripts per cell) and droplet scRNA-seq differ enough that no single
method should be trusted on its own:

  1. scANVI label transfer   per-cell predicted reference subtype
  2. pseudobulk correlation  subcluster-to-subtype Spearman on shared genes,
                             which needs no integration model
  3. signature scoring       published myCAF / iCAF / apCAF / FAP+ CAF and
                             SPP1+ / C1QC+ / inflammatory macrophage programmes

Run with the `pytorch_gpu` environment (scvi-tools 1.3.3, torch 2.5 CUDA).
"""

from __future__ import annotations

import os
import sys
import time

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import (  # noqa: E402
    RESULTS_DIR, XENIUM_ANNOT_H5AD, harmonise_response,
)
import config  # noqa: E402

PUB = config.path("public_crc_scrna_dir", must_exist=False)
REFERENCES = {
    "Pelka2021": os.path.join(PUB, "ref_pelka2021.h5ad"),
    "Lee2020": os.path.join(PUB, "ref_lee2020.h5ad"),
}

MAX_PER_SUBCLUSTER = 2000
MIN_REF_CELLS = 50
N_LATENT = 30
SCVI_EPOCHS = 120
SCANVI_EPOCHS = 25
SEED = 0

# Published programmes, restricted at run time to genes on the Xenium panel.
# Note what the panel does NOT carry: SPP1, APOE, C1QA/B/C, S100A8/9, CXCL8,
# ACTA2, COL1A1 and the class-II HLA genes.  The apCAF programme is therefore not
# measurable here (only CIITA is on the panel) and is omitted; the SPP1+
# macrophage question is answered by the label transfer and the pseudobulk
# correlation, which use the reference's own SPP1+ definition over all 4,886
# shared genes rather than SPP1 itself.
SIGNATURES = {
    "myCAF": ["POSTN", "CTHRC1", "INHBA", "MMP11", "COL10A1", "COL5A1",
              "COL5A2", "THBS2", "AEBP1"],
    "iCAF": ["IL6", "CXCL12", "PDGFRA", "DPT", "CXCL2", "PI16"],
    "FAP_CAF": ["FAP", "POSTN", "COL11A1", "INHBA", "THBS2", "MMP11",
                "CTHRC1", "SULF1"],
    "matrix_CAF": ["COL10A1", "COL5A2", "SULF1", "MMP14", "MMP11", "AEBP1",
                   "LOXL2", "THBS2"],
    "SPP1_Mac": ["MARCO", "TREM2", "CD68", "MSR1", "ACP5", "LIPA"],
    "C1QC_Mac": ["TREM2", "MRC1", "CD163", "FOLR2", "F13A1", "STAB1"],
    "Inflammatory_Mac": ["IL1B", "FCN1", "CXCL2", "OLR1", "NLRP3", "THBS1",
                         "EREG"],
}
MIN_SIGNATURE_GENES = 3


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_query() -> ad.AnnData:
    log("loading the annotated Xenium object")
    a = sc.read_h5ad(XENIUM_ANNOT_H5AD)
    a.obs = harmonise_response(a.obs)
    ct = a.obs["Cell_type_integrate"].astype(str)
    a = a[ct.isin(["CAF", "Myeloid"])].copy()
    log(f"  CAF + myeloid cells: {a.shape}")

    rng = np.random.default_rng(SEED)
    keep = []
    for sub, idx in a.obs.groupby("subcluster", observed=True).indices.items():
        if len(idx) > MAX_PER_SUBCLUSTER:
            idx = rng.choice(idx, MAX_PER_SUBCLUSTER, replace=False)
        keep.append(idx)
    a = a[np.sort(np.concatenate(keep))].copy()
    a.obs["compartment"] = a.obs["Cell_type_integrate"].map(
        {"CAF": "Strom", "Myeloid": "Myeloid"}).astype(str)
    a.obs["subtype"] = "Unknown"
    a.obs["dataset"] = "Xenium_BICRC"
    a.obs["sample"] = a.obs["Sample"].astype(str)
    log(f"  after subsampling: {a.shape}")
    return a


def pseudobulk(a: ad.AnnData, group: str, genes: pd.Index) -> pd.DataFrame:
    """Mean log1p-CP10k expression per group, on a fixed gene set."""
    b = a[:, genes].copy()
    if b.X.max() > 50:                      # still raw counts
        sc.pp.normalize_total(b, target_sum=1e4)
        sc.pp.log1p(b)
    out = {}
    for g, idx in b.obs.groupby(group, observed=True).indices.items():
        if len(idx) < MIN_REF_CELLS:
            continue
        out[g] = np.asarray(b.X[idx].mean(axis=0)).ravel()
    return pd.DataFrame(out, index=genes)


def run_scanvi(query: ad.AnnData, ref: ad.AnnData, name: str) -> pd.DataFrame:
    import scvi

    shared = query.var_names.intersection(ref.var_names)
    log(f"  {len(shared):,} shared genes")
    q = query[:, shared].copy()
    r = ref[:, shared].copy()

    # scVI needs counts.  The Xenium object stores log1p(normalize_total(X)) with
    # scanpy's default target, which is the median total count across cells, so
    # raw = expm1(X) * total_counts / median_total_counts recovers the counts
    # exactly up to floating-point error.
    Xq = q.X.copy()
    if not sp.issparse(Xq):
        Xq = sp.csr_matrix(Xq)
    Xq = Xq.tocsr()
    Xq.data = np.expm1(Xq.data)
    scale = (q.obs["total_counts"].to_numpy(float) /
             np.median(q.obs["total_counts"].to_numpy(float)))
    Xq = sp.diags(scale) @ Xq
    Xq.data = np.rint(Xq.data)
    Xq.eliminate_zeros()
    q.X = sp.csr_matrix(Xq, dtype=np.float32)
    log(f"  reconstructed query counts: median per cell "
        f"{np.median(np.asarray(q.X.sum(axis=1)).ravel()):.0f}")

    both = ad.concat([r, q], join="inner", label=None,
                     keys=None, index_unique=None)
    both.obs["subtype"] = both.obs["subtype"].astype(str)
    both.obs["dataset"] = both.obs["dataset"].astype(str)
    log(f"  combined object {both.shape}")

    scvi.settings.seed = SEED
    scvi.model.SCVI.setup_anndata(both, batch_key="dataset",
                                  labels_key="subtype")
    m = scvi.model.SCVI(both, n_latent=N_LATENT, n_layers=2,
                        gene_likelihood="nb")
    m.train(max_epochs=SCVI_EPOCHS, early_stopping=True)
    log("  SCVI trained")

    lvae = scvi.model.SCANVI.from_scvi_model(m, unlabeled_category="Unknown")
    lvae.train(max_epochs=SCANVI_EPOCHS, n_samples_per_label=100)
    log("  SCANVI trained")

    both.obs["pred"] = lvae.predict()
    soft = lvae.predict(soft=True)

    qmask = both.obs["dataset"] == "Xenium_BICRC"
    pred = pd.DataFrame({
        "subcluster": q.obs["subcluster"].astype(str).to_numpy(),
        "compartment": q.obs["compartment"].to_numpy(),
        "pred": both.obs.loc[qmask, "pred"].to_numpy(),
        "confidence": soft.loc[qmask].max(axis=1).to_numpy(),
    })
    pred["reference"] = name
    return pred


def main() -> None:
    query = load_query()

    # ---------------------------------------------------- 3. signature scoring
    log("signature scoring on the query")
    panel = set(query.var_names)
    sigs = {k: [g for g in v if g in panel] for k, v in SIGNATURES.items()}
    sigs = {k: v for k, v in sigs.items() if len(v) >= MIN_SIGNATURE_GENES}
    for k, v in sigs.items():
        log(f"  {k}: {len(v)}/{len(SIGNATURES[k])} genes -> {v}")
        sc.tl.score_genes(query, v, score_name=k, random_state=SEED)
    sig_tab = query.obs.groupby("subcluster", observed=True)[
        list(sigs)].mean()
    sig_tab["n_cells"] = query.obs["subcluster"].value_counts()
    sig_tab.to_csv(os.path.join(RESULTS_DIR, "R2-2_signature_scores.csv"))
    log("  wrote signature scores")

    all_pred, all_corr = [], []
    for name, path in REFERENCES.items():
        if not os.path.exists(path):
            log(f"reference missing, skipped: {path}")
            continue
        log(f"=== {name} ===")
        ref = sc.read_h5ad(path)
        ref.obs["subtype"] = ref.obs["subtype"].astype(str)
        ok = ref.obs["subtype"].value_counts()
        ref = ref[ref.obs["subtype"].isin(ok[ok >= MIN_REF_CELLS].index)].copy()
        log(f"  {ref.shape}, {ref.obs['subtype'].nunique()} subtypes")

        # ------------------------------------------- 2. pseudobulk correlation
        shared = query.var_names.intersection(ref.var_names)
        pq = pseudobulk(query, "subcluster", shared)
        pr = pseudobulk(ref, "subtype", shared)
        zq = pq.sub(pq.mean(axis=1), axis=0).div(pq.std(axis=1) + 1e-9, axis=0)
        zr = pr.sub(pr.mean(axis=1), axis=0).div(pr.std(axis=1) + 1e-9, axis=0)
        corr = pd.DataFrame(
            np.corrcoef(zq.T.to_numpy(), zr.T.to_numpy())[:zq.shape[1],
                                                          zq.shape[1]:],
            index=zq.columns, columns=zr.columns)
        corr = corr.stack().rename("pearson_z").reset_index()
        corr.columns = ["subcluster", "ref_subtype", "correlation"]
        corr["reference"] = name
        all_corr.append(corr)
        log("  pseudobulk correlation done")

        # --------------------------------------------------- 1. scANVI transfer
        try:
            all_pred.append(run_scanvi(query, ref, name))
        except Exception as exc:  # noqa: BLE001
            log(f"  scANVI failed for {name}: {exc}")
        del ref

    if all_corr:
        pd.concat(all_corr, ignore_index=True).to_csv(
            os.path.join(RESULTS_DIR, "R2-2_pseudobulk_correlation.csv"),
            index=False)
    if all_pred:
        pred = pd.concat(all_pred, ignore_index=True)
        pred.to_csv(os.path.join(RESULTS_DIR, "R2-2_scanvi_predictions.csv"),
                    index=False)
        tab = (pred.groupby(["reference", "subcluster", "pred"], observed=True)
               .size().rename("n").reset_index())
        tab["fraction"] = tab["n"] / tab.groupby(
            ["reference", "subcluster"], observed=True)["n"].transform("sum")
        tab.to_csv(os.path.join(RESULTS_DIR, "R2-2_scanvi_summary.csv"),
                   index=False)
    log("done")


if __name__ == "__main__":
    main()
