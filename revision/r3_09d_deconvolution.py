"""R3-9 step D: separate CAF *state* from CAF *content* in the public cohorts.

In bulk tissue a signature score of a CAF state also reflects how much stroma
the sample contains.  Two readouts that are, by construction, insensitive to
how much stroma a biopsy contains:

  state ratio      z(POSTN_CAF_vs_CAF) - z(pCR_CAF_vs_CAF).  Both terms carry the
                   same stromal-content component, so the difference removes it.

  deconvolution    NNLS against Xenium-derived reference profiles, then the NR CAF
                   weight expressed as a fraction of the total CAF weight.

The reference is compact -- eleven biologically distinct columns, with the CAF
compartment collapsed to NR / pCR / other -- and restricted to marker genes,
the way a signature matrix is normally built.  Whether this can recover a
within-CAF fraction is not assumed: `r3_09e_deconv_benchmark.py` measures it on
simulated mixtures of held-out cells.

The reference is built from the unfiltered Xenium object because bulk tissue
contains B cells, endothelium and normal epithelium that the annotated
tumour-centred object drops, and leaving them out forces their signal onto
whichever column resembles them most.

Output: results/R3-9_deconvolution.csv, R3-9_state_tests.csv,
        R3-9_state_meta.csv, R3-9_state_survival.csv,
        R3-9_reference_profiles.csv, R3-9_signature_matrix.csv
"""

from __future__ import annotations

import os
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import stats
from scipy.optimize import nnls

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import (  # noqa: E402
    NR_CAF_SUBCLUSTERS, PCR_CAF_SUBCLUSTERS, RESULTS_DIR, XENIUM_ANNOT_H5AD,
    XENIUM_FULL_H5AD)
from r3_09c_score_and_test import (  # noqa: E402
    PARSED, cohort_strata, dersimonian_laird, response_test)

warnings.filterwarnings("ignore")

MAX_PER_LABEL = 5000
MARKERS_PER_COLUMN = 100
SEED = 0
REF_CSV = os.path.join(RESULTS_DIR, "R3-9_reference_profiles.csv")
SIGMAT_CSV = os.path.join(RESULTS_DIR, "R3-9_signature_matrix.csv")

# eleven columns that a bulk biopsy can plausibly be decomposed into; the CAF
# compartment is collapsed to the three groups the manuscript distinguishes
LINEAGE_GROUPS = {
    "Tumor": ["Tumor"],
    "Epithelial_normal": ["Epithelial"],
    "T_cell": ["T cell"],
    "B_cell": ["B cell"],
    "Myeloid": ["Myeloid"],
    "TIL": ["Tumor-infiltrating immune cell"],
    "Endothelial": ["Endothelial"],
    "Fibroblast_normal": ["Fibroblast"],
}
CAF_GROUPS = {
    "NR_CAF": NR_CAF_SUBCLUSTERS,
    "pCR_CAF": PCR_CAF_SUBCLUSTERS,
    # "other_CAF" is filled in with whatever CAF subcluster is left over
}
CAF_COLUMNS = ["NR_CAF", "pCR_CAF", "other_CAF"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- reference


def cell_key(obs: pd.DataFrame) -> pd.Index:
    """Join key for the two Xenium objects.

    They suffix the barcode differently ("_Pt-1_Pre" vs "_pt1_pre"), so the
    barcode is recombined with the Sample column instead of using obs_names.
    """
    bc = pd.Index(obs.index).str.split("_").str[0]
    return pd.Index(bc + "|" + obs["Sample"].astype(str).to_numpy())


def group_of(label: str) -> str:
    for g, members in LINEAGE_GROUPS.items():
        if label in members:
            return g
    for g, members in CAF_GROUPS.items():
        if label in members:
            return g
    if re.match(r"^c\d+_", label) or label == "CAF":
        return "other_CAF"
    return "drop"


def load_reference_cells() -> tuple[sc.AnnData, np.ndarray]:
    """Subsampled cells from the unfiltered object with collapsed group labels."""
    ann = sc.read_h5ad(XENIUM_ANNOT_H5AD, backed="r")
    caf = (ann.obs["Cell_type_integrate"].astype(str) == "CAF").to_numpy()
    caf_label = pd.Series(ann.obs["subcluster"].astype(str).to_numpy()[caf],
                          index=cell_key(ann.obs)[caf])

    full = sc.read_h5ad(XENIUM_FULL_H5AD, backed="r")
    label = pd.Series(full.obs["Cell_type_integrate"].astype(str).to_numpy(),
                      index=cell_key(full.obs))
    common = label.index.intersection(caf_label.index)
    label.loc[common] = caf_label.loc[common]
    grp = np.array([group_of(v) for v in label.to_numpy()])
    log(f"  {len(common):,} cells relabelled to a CAF subcluster; groups: " +
        ", ".join(f"{k}={v:,}" for k, v in
                  pd.Series(grp).value_counts().items()))

    rng = np.random.default_rng(SEED)
    pos = pd.Series(np.arange(full.n_obs), index=grp)
    keep, keys = [], []
    for lab, idx in pos.groupby(level=0):
        if lab == "drop":
            continue
        v = idx.to_numpy()
        sel = rng.choice(v, MAX_PER_LABEL, replace=False) \
            if len(v) > MAX_PER_LABEL else v
        keep.append(sel)
        keys.append(np.repeat(lab, len(sel)))
    order = np.argsort(np.concatenate(keep))
    idx = np.concatenate(keep)[order]
    lab = np.concatenate(keys)[order]
    log(f"  loading {len(idx):,} reference cells")
    m = full[idx].to_memory()
    x = m.X
    x = np.expm1(x.toarray() if hasattr(x, "toarray") else np.asarray(x))
    m = sc.AnnData(pd.DataFrame(x, columns=m.var_names))
    return m, lab


def profiles_from(x: pd.DataFrame, lab: np.ndarray) -> pd.DataFrame:
    ref = x.groupby(lab).mean().T
    return ref / ref.sum(axis=0) * 1e4


def marker_genes(ref: pd.DataFrame, n: int = MARKERS_PER_COLUMN) -> list[str]:
    """Union of the top-n genes by fold change over the next-highest column."""
    v = ref.to_numpy()
    order = np.sort(v, axis=1)
    second = order[:, -2]
    genes = set()
    for j, col in enumerate(ref.columns):
        fc = np.log2((v[:, j] + 0.1) / (second + 0.1))
        keep = ref.index[np.argsort(-fc)[:n]]
        genes.update(keep)
    return sorted(genes)


def build_reference() -> tuple[pd.DataFrame, pd.DataFrame]:
    if os.path.exists(REF_CSV) and os.path.exists(SIGMAT_CSV):
        log(f"reusing {REF_CSV}")
        return (pd.read_csv(REF_CSV, index_col=0),
                pd.read_csv(SIGMAT_CSV, index_col=0))
    log("building the reference")
    m, lab = load_reference_cells()
    ref = profiles_from(m.to_df(), lab)
    sig = ref.loc[marker_genes(ref)]
    ref.to_csv(REF_CSV)
    sig.to_csv(SIGMAT_CSV)
    log(f"wrote {REF_CSV} ({ref.shape[0]} genes x {ref.shape[1]} columns); "
        f"signature matrix {sig.shape[0]} genes, "
        f"condition number {np.linalg.cond(sig.to_numpy()):.1f}")
    return ref, sig


# ---------------------------------------------------------------- deconvolve


def deconvolve(bulk_log2: pd.DataFrame, sig: pd.DataFrame
               ) -> tuple[pd.DataFrame, int]:
    """CIBERSORT-style NNLS: globally standardise both sides, then solve."""
    genes = sig.index.intersection(bulk_log2.index)
    R = sig.loc[genes].to_numpy(float)
    Y = np.power(2.0, bulk_log2.loc[genes].to_numpy(float))
    R = (R - R.mean()) / R.std()
    w = np.zeros((bulk_log2.shape[1], R.shape[1]))
    for j in range(Y.shape[1]):
        y = Y[:, j]
        y = (y - y.mean()) / (y.std() or 1.0)
        w[j], _ = nnls(R, y)
    out = pd.DataFrame(w, index=bulk_log2.columns, columns=sig.columns)
    return out.div(out.sum(axis=1).replace(0, np.nan), axis=0), len(genes)


def caf_readouts(w: pd.DataFrame) -> pd.DataFrame:
    caf_tot = w[CAF_COLUMNS].sum(axis=1).replace(0, np.nan)
    d = pd.DataFrame({
        "caf_fraction": w[CAF_COLUMNS].sum(axis=1),
        "NR_CAF_of_CAF": w["NR_CAF"] / caf_tot,
        "pCR_CAF_of_CAF": w["pCR_CAF"] / caf_tot,
    })
    d["NR_over_pCR_CAF"] = np.log2((d["NR_CAF_of_CAF"] + 1e-3) /
                                   (d["pCR_CAF_of_CAF"] + 1e-3))
    return d


def main() -> None:
    ref, sig = build_reference()
    scores = pd.read_csv(os.path.join(RESULTS_DIR, "R3-9_scores.csv"))
    dec_rows, tests, surv_rows = [], [], []

    for f in sorted(os.listdir(PARSED)):
        if not f.endswith("_expr.parquet"):
            continue
        gse = f.split("_")[0]
        e = pd.read_parquet(os.path.join(PARSED, f))
        p = pd.read_csv(os.path.join(PARSED, f"{gse}_pheno.csv"), index_col=0)
        w, n_genes = deconvolve(e, sig)
        d = caf_readouts(w)
        d["gse"] = gse
        log(f"=== {gse}: {n_genes:,} shared marker genes | "
            f"CAF {d['caf_fraction'].mean():.1%} | "
            f"NR of CAF {d['NR_CAF_of_CAF'].mean():.1%} | "
            f"pCR of CAF {d['pCR_CAF_of_CAF'].mean():.1%}")
        d = d.join(w.add_prefix("w_"))

        s = scores[scores["gse"] == gse].set_index("gsm")
        for a, b, name in (("POSTN_CAF_vs_CAF", "pCR_CAF_vs_CAF",
                            "state_ratio_POSTN"),
                           ("NR_CAF_vs_CAF", "pCR_CAF_vs_CAF",
                            "state_ratio_NR")):
            d[name] = (stats.zscore(s[a].reindex(d.index), nan_policy="omit")
                       - stats.zscore(s[b].reindex(d.index), nan_policy="omit"))
        d["panCAF_score"] = s["panCAF"].reindex(d.index)
        dec_rows.append(d.reset_index().rename(columns={"index": "gsm"}))

        readouts = ["NR_CAF_of_CAF", "pCR_CAF_of_CAF", "NR_over_pCR_CAF",
                    "state_ratio_POSTN", "state_ratio_NR", "caf_fraction",
                    "panCAF_score"]
        for label, idx in cohort_strata(gse, p):
            resp = p.loc[idx, "responder"]
            if resp.notna().sum() < 8:
                continue
            for name in readouts:
                r = response_test(d.loc[idx, name], resp)
                if r:
                    tests.append(dict(cohort=label, gse=gse, readout=name, **r))

        from lifelines import CoxPHFitter
        from lifelines.statistics import logrank_test
        for ep, tcol, ecol in (("DFS", "dfs_months", "dfs_event"),
                               ("OS", "os_months", "os_event")):
            if tcol not in p.columns:
                continue
            idx = cohort_strata(gse, p)[0][1] if gse == "GSE87211" else d.index
            base = p.loc[idx, [tcol, ecol]].dropna()
            if len(base) < 20 or base[ecol].sum() < 5:
                continue
            for name in readouts:
                dd = base.join(d[name]).dropna()
                if dd[name].nunique() < 5:
                    continue
                dd[name] = stats.zscore(dd[name])
                cph = CoxPHFitter().fit(dd, tcol, ecol)
                hi = dd[name] > dd[name].median()
                lr = logrank_test(dd.loc[hi, tcol], dd.loc[~hi, tcol],
                                  dd.loc[hi, ecol], dd.loc[~hi, ecol])
                ci = cph.confidence_intervals_.loc[name]
                surv_rows.append(dict(
                    gse=gse, endpoint=ep, readout=name, n=len(dd),
                    n_events=int(dd[ecol].sum()),
                    hr_per_sd=float(np.exp(cph.params_[name])),
                    ci_lo=float(np.exp(ci.iloc[0])),
                    ci_hi=float(np.exp(ci.iloc[1])),
                    p_cox=float(cph.summary.loc[name, "p"]),
                    p_logrank=float(lr.p_value)))

    pd.concat(dec_rows, ignore_index=True).to_csv(
        os.path.join(RESULTS_DIR, "R3-9_deconvolution.csv"), index=False)
    t = pd.DataFrame(tests)
    t.to_csv(os.path.join(RESULTS_DIR, "R3-9_state_tests.csv"), index=False)
    meta = []
    for name, dd in t.groupby("readout"):
        dd = dd.dropna(subset=["g", "var_g"])
        if len(dd) >= 2:
            meta.append(dict(readout=name, **dersimonian_laird(
                dd["g"].to_numpy(), dd["var_g"].to_numpy())))
    meta = pd.DataFrame(meta).sort_values("p")
    meta.to_csv(os.path.join(RESULTS_DIR, "R3-9_state_meta.csv"), index=False)
    pd.DataFrame(surv_rows).to_csv(
        os.path.join(RESULTS_DIR, "R3-9_state_survival.csv"), index=False)

    log("\n--- state-resolved meta-analysis (non-responder minus responder) ---")
    for _, r in meta.iterrows():
        log(f"  {r['readout']:22s} g={r['g']:+.3f} "
            f"[{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]  P={r['p']:.4g}  "
            f"k={int(r['k'])}  I2={r['I2']:.0f}%")
    log("done")


if __name__ == "__main__":
    main()
