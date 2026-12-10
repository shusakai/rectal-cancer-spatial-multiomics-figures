"""R1-3 / R1-4: systematic comparison of candidate NR-CAF markers (Xenium).

For every gene in the 5,001-gene panel we compute, at the Resection timepoint:

  1. NR CAF vs pCR CAF                 -> log2FC, AUROC, detection rates
  2. NR CAF vs all other cells (NR pts) -> AUROC = cell-type specificity
  3. POSTN+ CAF vs all other cells      -> used to build a POSTN+ CAF signature
  4. fraction of the gene's total signal contributed by each major compartment
  5. per-patient CAF-restricted mean expression -> NR vs pCR patient-level AUC
     and per-patient consistency

Outputs
-------
xenium_marker_metrics.csv        one row per gene, all metrics above
xenium_compartment_fraction.csv  gene x compartment signal fraction (NR pts)
xenium_patient_caf_expression.csv per-patient mean expression within CAFs
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import (  # noqa: E402
    NR_CAF_SUBCLUSTERS, PCR_CAF_SUBCLUSTERS, RESULTS_DIR, XENIUM_ANNOT_H5AD,
    harmonise_response,
)

POSTN_CAF = "c3_POSTN+_CAF"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def auroc_all_genes(X: sp.csc_matrix, mask_a: np.ndarray,
                    mask_b: np.ndarray, block: int = 400) -> np.ndarray:
    """Rank-based AUROC of group A vs group B for every column of X."""
    rows = np.where(mask_a | mask_b)[0]
    lab = mask_a[rows]
    n1, n2 = int(lab.sum()), int((~lab).sum())
    sub = X[rows]
    out = np.empty(X.shape[1])
    for s in range(0, X.shape[1], block):
        e = min(s + block, X.shape[1])
        dense = np.asarray(sub[:, s:e].todense())
        for j in range(dense.shape[1]):
            r = rankdata(dense[:, j])
            out[s + j] = (r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n2)
    return out


def group_stats(X: sp.csc_matrix, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sub = X[np.where(mask)[0]]
    mean = np.asarray(sub.mean(axis=0)).ravel()
    frac = np.asarray((sub > 0).sum(axis=0)).ravel() / max(sub.shape[0], 1)
    return mean, frac


def main() -> None:
    log("loading annotated Xenium object (X is already log-normalised)")
    adata = sc.read_h5ad(XENIUM_ANNOT_H5AD)
    adata.obs = harmonise_response(adata.obs)
    log(f"{adata.shape}")

    obs = adata.obs
    sc_ = obs["subcluster"].astype(str)
    ct = obs["Cell_type_integrate"].astype(str)
    resection = (obs["Timepoint"].astype(str) == "Resection").to_numpy()
    is_nr = (obs["Response"].astype(str) == "NR").to_numpy()
    is_pcr = (obs["Response"].astype(str) == "pCR").to_numpy()

    is_nrcaf = sc_.isin(NR_CAF_SUBCLUSTERS).to_numpy()
    is_pcrcaf = sc_.isin(PCR_CAF_SUBCLUSTERS).to_numpy()
    is_postn = (sc_ == POSTN_CAF).to_numpy()

    X = adata.X.tocsc()
    genes = adata.var_names.to_numpy()
    log("converted to CSC")

    res = pd.DataFrame(index=pd.Index(genes, name="gene"))

    # ---------------------------------------------- 1. NR CAF vs pCR CAF
    a = resection & is_nr & is_nrcaf
    b = resection & is_pcr & is_pcrcaf
    log(f"NR CAF (n={a.sum():,}) vs pCR CAF (n={b.sum():,})")
    m_a, f_a = group_stats(X, a)
    m_b, f_b = group_stats(X, b)
    res["mean_NRCAF"] = m_a
    res["mean_pCRCAF"] = m_b
    res["frac_NRCAF"] = f_a
    res["frac_pCRCAF"] = f_b
    res["log2FC_NRCAF_vs_pCRCAF"] = np.log2((np.expm1(m_a) + 1e-3) /
                                            (np.expm1(m_b) + 1e-3))
    res["AUROC_NRCAF_vs_pCRCAF"] = auroc_all_genes(X, a, b)
    log("  done")

    # ------------------------------ 2. NR CAF vs everything else in NR patients
    a2 = resection & is_nr & is_nrcaf
    b2 = resection & is_nr & ~is_nrcaf
    log(f"NR CAF vs other cells in NR patients (n={b2.sum():,})")
    res["AUROC_NRCAF_vs_rest"] = auroc_all_genes(X, a2, b2)
    log("  done")

    # -------------------------- 3. POSTN+ CAF vs everything else (all patients)
    a3 = resection & is_postn
    b3 = resection & ~is_postn
    log(f"POSTN+ CAF (n={a3.sum():,}) vs rest (n={b3.sum():,})")
    m3, f3 = group_stats(X, a3)
    res["mean_POSTNCAF"] = m3
    res["frac_POSTNCAF"] = f3
    res["AUROC_POSTNCAF_vs_rest"] = auroc_all_genes(X, a3, b3)
    log("  done")

    # ------------------------------------- 4. compartment fraction of signal
    log("compartment signal fractions (NR patients, resection)")
    compartments = {
        "NR_CAF": resection & is_nr & is_nrcaf,
        "POSTN_CAF": resection & is_nr & is_postn,
        "other_CAF": resection & is_nr & (ct == "CAF").to_numpy() & ~is_nrcaf,
        "Tumor": resection & is_nr & (ct == "Tumor").to_numpy(),
        "Myeloid": resection & is_nr & (ct == "Myeloid").to_numpy(),
        "T_cell": resection & is_nr & (ct == "T cell").to_numpy(),
    }
    tot = np.asarray(X[np.where(resection & is_nr)[0]].sum(axis=0)).ravel()
    frac_tab = {}
    for name, mask in compartments.items():
        s = np.asarray(X[np.where(mask)[0]].sum(axis=0)).ravel()
        frac_tab[name] = s / np.maximum(tot, 1e-9)
        frac_tab[name + "_n_cells"] = np.full(len(genes), int(mask.sum()))
    comp = pd.DataFrame(frac_tab, index=pd.Index(genes, name="gene"))
    comp.to_csv(os.path.join(RESULTS_DIR, "xenium_compartment_fraction.csv"))

    # ---------------- 5. per-patient CAF-restricted mean expression (resection)
    log("per-patient CAF-restricted expression")
    is_caf = (ct == "CAF").to_numpy()
    rows = []
    for sample in obs.loc[resection, "Sample"].unique():
        m = (obs["Sample"] == sample).to_numpy() & resection
        for label, mask in (("all_CAF", m & is_caf),
                            ("NR_CAF", m & is_nrcaf),
                            ("POSTN_CAF", m & is_postn),
                            ("all_cells", m)):
            if mask.sum() < 30:
                continue
            mean = np.asarray(X[np.where(mask)[0]].mean(axis=0)).ravel()
            rows.append(pd.Series(mean, index=genes,
                                  name=(sample, label)))
    pat = pd.DataFrame(rows)
    pat.index = pd.MultiIndex.from_tuples(pat.index, names=["Sample", "subset"])
    pat.to_csv(os.path.join(RESULTS_DIR, "xenium_patient_caf_expression.csv"))

    res.to_csv(os.path.join(RESULTS_DIR, "xenium_marker_metrics.csv"))
    log("wrote result tables")


if __name__ == "__main__":
    main()
