"""R3-9 step G: does the bulk pipeline detect the effect in our *own* data?

Positive control for steps C, D and F: the bulk pipeline is applied to the
Xenium cohort itself, where the cell-level composition is known.

Each of the 24 Xenium sections is collapsed into a pseudo-bulk profile and put
through exactly the same deconvolution and signature scoring as the public
arrays.  The true CAF composition of every section is known from the
annotation, so three things can be measured rather than assumed:

  recovery     estimated vs true NR-CAF-of-CAF across sections
  Pre -> Resection   whether the pipeline reproduces the treatment-induced shift
                     the manuscript reports from the cell-level data
  NR vs pCR    whether the pipeline reproduces the response difference

The reference is built from a random half of the cells and the pseudo-bulk from
the other half, so a section is never decomposed against its own cells.

Also included: GSE93375 pre- versus post-CRT as an unpaired comparison.  Its
samples carry no patient identifier, so the paired test in step F was not
possible, but it is the only public series with microdissected stroma.

Output: results/R3-9_selfcheck.csv, results/R3-9_selfcheck_tests.csv,
        results/R3-9_gse93375_prepost.csv
"""

from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import (  # noqa: E402
    RESULTS_DIR, XENIUM_ANNOT_H5AD, harmonise_response)
from r3_09c_score_and_test import (  # noqa: E402
    MIN_COVERAGE, PARSED, hedges_g, read_gmt)
from r3_09d_deconvolution import (  # noqa: E402
    CAF_COLUMNS, caf_readouts, deconvolve, group_of, load_reference_cells,
    marker_genes, profiles_from)

warnings.filterwarnings("ignore")

SEED = 2
GMT = os.path.join(RESULTS_DIR, "R3-9_signatures.gmt")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def score_signatures(bulk_log2: pd.DataFrame) -> pd.DataFrame:
    sigs = read_gmt(GMT)
    z = bulk_log2.sub(bulk_log2.mean(axis=1), axis=0).div(
        bulk_log2.std(axis=1).replace(0, np.nan), axis=0)
    out = {}
    for name, genes in sigs.items():
        present = [g for g in genes if g in z.index]
        if len(present) / len(genes) >= MIN_COVERAGE:
            out[name] = z.loc[present].mean(axis=0)
    out = pd.DataFrame(out)
    out["state_ratio_NR"] = (stats.zscore(out["NR_CAF_vs_CAF"])
                             - stats.zscore(out["pCR_CAF_vs_CAF"]))
    out["state_ratio_POSTN"] = (stats.zscore(out["POSTN_CAF_vs_CAF"])
                                - stats.zscore(out["pCR_CAF_vs_CAF"]))
    return out.rename(columns={"panCAF": "panCAF_score"})


def main() -> None:
    rng = np.random.default_rng(SEED)

    # ---- reference from a random half of the reference pool
    m, lab = load_reference_cells()
    x = m.to_df()
    half = rng.random(len(lab)) < 0.5
    ref = profiles_from(x[half], lab[half])
    sig = ref.loc[marker_genes(ref)]
    log(f"reference from {int(half.sum()):,} cells; {sig.shape[0]} marker genes")

    # ---- pseudo-bulk per section, from cells not used in the reference
    log("reading the annotated object for the pseudo-bulk")
    ad = sc.read_h5ad(XENIUM_ANNOT_H5AD)
    obs = harmonise_response(ad.obs)
    # subcluster names are only unique *within* a lineage -- "c1_Treg" and
    # "c1_PI16+_CAF" both match the CAF-subcluster pattern -- so the subcluster
    # is used only for cells the annotation calls CAF, exactly as the reference
    # was built
    lineage = obs["Cell_type_integrate"].astype(str).to_numpy()
    label = np.where(lineage == "CAF", obs["subcluster"].astype(str).to_numpy(),
                     lineage)
    grp = np.array([group_of(v) for v in label])
    log("  pseudo-bulk groups: " +
        ", ".join(f"{k}={v:,}" for k, v in pd.Series(grp).value_counts().items()))
    use = rng.random(ad.n_obs) < 0.5
    log(f"  {int(use.sum()):,} of {ad.n_obs:,} cells go into the pseudo-bulk")

    X = ad.X
    profiles, truth = {}, []
    for s in obs["Sample"].astype(str).unique():
        m_s = (obs["Sample"].astype(str) == s).to_numpy() & use
        if m_s.sum() < 500:
            continue
        sub = X[m_s]
        v = np.asarray(np.expm1(sub.toarray() if hasattr(sub, "toarray")
                                else sub).mean(axis=0)).ravel()
        profiles[s] = v
        g = grp[m_s]
        caf = np.isin(g, CAF_COLUMNS)
        truth.append(dict(
            Sample=s, n_cells=int(m_s.sum()),
            true_caf_fraction=float(caf.mean()),
            true_NR_CAF_of_CAF=float((g == "NR_CAF").sum() / max(caf.sum(), 1)),
            true_pCR_CAF_of_CAF=float((g == "pCR_CAF").sum() / max(caf.sum(), 1)),
            Timepoint=obs.loc[m_s, "Timepoint"].astype(str).iloc[0],
            Patient=obs.loc[m_s, "Patient"].astype(str).iloc[0],
            Response=str(obs.loc[m_s, "Response"].iloc[0])))
    truth = pd.DataFrame(truth).set_index("Sample")
    truth["true_NR_over_pCR_CAF"] = np.log2(
        (truth["true_NR_CAF_of_CAF"] + 1e-3) /
        (truth["true_pCR_CAF_of_CAF"] + 1e-3))
    bulk = pd.DataFrame(profiles, index=ad.var_names)
    bulk = np.log2(bulk + 1.0)
    log(f"pseudo-bulk {bulk.shape[1]} sections x {bulk.shape[0]} genes")

    w, n_used = deconvolve(bulk, sig)
    est = caf_readouts(w).join(score_signatures(bulk))
    out = truth.join(est)
    out.to_csv(os.path.join(RESULTS_DIR, "R3-9_selfcheck.csv"))
    log(f"deconvolved on {n_used} marker genes")

    rows = []
    for t, e in (("true_caf_fraction", "caf_fraction"),
                 ("true_caf_fraction", "panCAF_score"),
                 ("true_NR_CAF_of_CAF", "NR_CAF_of_CAF"),
                 ("true_NR_CAF_of_CAF", "state_ratio_NR"),
                 ("true_NR_CAF_of_CAF", "state_ratio_POSTN"),
                 ("true_NR_CAF_of_CAF", "POSTN_CAF"),
                 ("true_NR_over_pCR_CAF", "NR_over_pCR_CAF"),
                 ("true_pCR_CAF_of_CAF", "pCR_CAF_of_CAF")):
        d = out[[t, e]].dropna()
        r, p = stats.pearsonr(d[t], d[e])
        rows.append(dict(analysis="recovery", truth=t, estimate=e, n=len(d),
                         pearson_r=r, p=p,
                         spearman_rho=stats.spearmanr(d[t], d[e])[0]))
        log(f"  recovery {t:24s} -> {e:20s} r={r:+.3f}  P={p:.3g}")

    # ---- does the pipeline reproduce the manuscript's two comparisons?
    for name in ("true_NR_CAF_of_CAF", "NR_CAF_of_CAF", "state_ratio_NR",
                 "state_ratio_POSTN", "true_caf_fraction", "caf_fraction",
                 "panCAF_score"):
        pre = out.loc[out["Timepoint"] == "Pre", name].dropna()
        res = out.loc[out["Timepoint"] == "Resection", name].dropna()
        if len(pre) >= 3 and len(res) >= 3:
            u, p = stats.mannwhitneyu(res, pre, alternative="two-sided")
            rows.append(dict(analysis="Pre_vs_Resection", estimate=name,
                             n_pre=len(pre), n_post=len(res),
                             median_pre=float(pre.median()),
                             median_post=float(res.median()),
                             g=hedges_g(res.to_numpy(), pre.to_numpy()), p=p))
            log(f"  Pre->Resection {name:22s} {pre.median():+.3f} -> "
                f"{res.median():+.3f}  P={p:.3g}")
        nr = out.loc[out["Response"] == "NR", name].dropna()
        cr = out.loc[out["Response"] == "pCR", name].dropna()
        if len(nr) >= 3 and len(cr) >= 3:
            u, p = stats.mannwhitneyu(nr, cr, alternative="two-sided")
            rows.append(dict(analysis="NR_vs_pCR", estimate=name,
                             n_nonresponder=len(nr), n_responder=len(cr),
                             median_nonresponder=float(nr.median()),
                             median_responder=float(cr.median()),
                             auc=float(u / (len(nr) * len(cr))),
                             g=hedges_g(nr.to_numpy(), cr.to_numpy()), p=p))
            log(f"  NR vs pCR      {name:22s} AUC={u / (len(nr) * len(cr)):.3f}"
                f"  P={p:.3g}")
    # ---- the comparison the manuscript actually makes: the paired Pre ->
    # Resection change, split by response.  This is the form in which the
    # public GSE94104 cohort can be interrogated, so it is the like-for-like
    # test of whether that cohort reproduces our result.
    w_ = out[out["Timepoint"].isin(["Pre", "Resection"])]
    for name in ("true_NR_CAF_of_CAF", "NR_CAF_of_CAF", "NR_over_pCR_CAF",
                 "state_ratio_NR", "state_ratio_POSTN", "true_caf_fraction",
                 "caf_fraction", "panCAF_score"):
        piv = w_.pivot_table(index="Patient", columns="Timepoint",
                             values=name).dropna()
        if not {"Pre", "Resection"} <= set(piv.columns) or len(piv) < 6:
            continue
        delta = piv["Resection"] - piv["Pre"]
        resp = w_.groupby("Patient")["Response"].first().reindex(delta.index)
        rec = dict(analysis="paired_delta", estimate=name, n_pairs=len(delta),
                   median_delta=float(delta.median()),
                   p_change=float(stats.wilcoxon(delta).pvalue))
        nr, cr = delta[resp == "NR"], delta[resp == "pCR"]
        if len(nr) >= 3 and len(cr) >= 3:
            u, p = stats.mannwhitneyu(nr, cr, alternative="two-sided")
            rec.update(n_nonresponder=len(nr), n_responder=len(cr),
                       median_delta_nonresponder=float(nr.median()),
                       median_delta_responder=float(cr.median()),
                       auc=float(u / (len(nr) * len(cr))),
                       g=hedges_g(nr.to_numpy(), cr.to_numpy()), p=float(p))
            log(f"  paired Δ {name:22s} NR {nr.median():+.3f} vs pCR "
                f"{cr.median():+.3f}  AUC={rec['auc']:.3f}  P={p:.4g}")
        rows.append(rec)

    pd.DataFrame(rows).to_csv(
        os.path.join(RESULTS_DIR, "R3-9_selfcheck_tests.csv"), index=False)

    # ---- GSE93375, unpaired pre versus post (microdissected compartments)
    dec = pd.read_csv(os.path.join(RESULTS_DIR, "R3-9_deconvolution.csv"))
    dec = dec[dec["gse"] == "GSE93375"].set_index("gsm")
    p93 = pd.read_csv(os.path.join(PARSED, "GSE93375_pheno.csv"), index_col=0)
    dec = dec.join(p93[["title", "compartment", "tissue_type", "responder"]])
    dec["timepoint"] = np.where(
        dec["title"].str.lower().str.contains("post"), "post", "pre")
    rows = []
    for comp in ("stroma", "tumour"):
        d = dec[dec["compartment"] == comp]
        for name in ("NR_CAF_of_CAF", "pCR_CAF_of_CAF", "NR_over_pCR_CAF",
                     "state_ratio_NR", "caf_fraction", "panCAF_score"):
            a = d.loc[d["timepoint"] == "post", name].dropna()
            b = d.loc[d["timepoint"] == "pre", name].dropna()
            if len(a) >= 3 and len(b) >= 3:
                u, pv = stats.mannwhitneyu(a, b, alternative="two-sided")
                rows.append(dict(compartment=comp, readout=name,
                                 n_post=len(a), n_pre=len(b),
                                 median_pre=float(b.median()),
                                 median_post=float(a.median()),
                                 g=hedges_g(a.to_numpy(), b.to_numpy()),
                                 p=float(pv)))
    g93 = pd.DataFrame(rows)
    g93.to_csv(os.path.join(RESULTS_DIR, "R3-9_gse93375_prepost.csv"),
               index=False)
    log("\nGSE93375 post vs pre (unpaired, no patient IDs in GEO):")
    for _, r in g93.iterrows():
        log(f"  {r['compartment']:7s} {r['readout']:18s} "
            f"{r['median_pre']:+.3f} -> {r['median_post']:+.3f}  "
            f"g={r['g']:+.2f}  P={r['p']:.3g}")
    log("done")


if __name__ == "__main__":
    main()
