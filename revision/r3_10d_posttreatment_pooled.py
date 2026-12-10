"""R3-10 step D: everything the public record can say about post-CRT specimens.

This script pools every public post-CRT rectal resection with *any* usable
endpoint.  Response grade is not prognosis, but it is the endpoint the
post-treatment material carries, and it is the endpoint of Fig. 6: a CAF
compartment still held in the POSTN+ state in the resected specimen marks the
patients whose tumour did not regress.

Four cohorts contribute resection specimens with a regression grade:

  GSE94104   40  Illumina WG-DASL, Ryan TRG 1-3
  GSE93375   15  microdissected tumour and stroma, Mandard TRG
  GSE56699   14  Illumina WG-DASL, Mandard TRG and CR/PR/RES
  GSE190826  12  RNA-seq, pCR versus non-pCR

A stratum enters the test only with at least three patients per arm; the
others are parsed and reported but cannot carry an effect size.  Effects
are combined as Hedges' g (non-responder minus responder) under a
DerSimonian-Laird random-effects model, the same estimator used in R3-9, so the
two analyses are directly comparable -- R3-9 pooled *pre*-treatment biopsies,
and this asks whether post-treatment material behaves differently.

Output: results/R3-10_pooled_effects.csv    per-cohort effect sizes
        results/R3-10_pooled_meta.csv       random-effects summary
"""

from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import RESULTS_DIR  # noqa: E402
from r3_09c_score_and_test import (  # noqa: E402
    PARSED, dersimonian_laird, g_variance, hedges_g, read_gmt)
from r3_10c_posttreatment_survival import READOUTS, score_stratum  # noqa: E402

warnings.filterwarnings("ignore")

SIGMATRIX = os.path.join(RESULTS_DIR, "R3-9_signature_matrix.csv")
GMT = os.path.join(RESULTS_DIR, "R3-9_signatures.gmt")

# (gse, label, compartment filter) -- GSE93375 microdissects the two
# compartments, and they are separate measurements of the same question
STRATA = [
    ("GSE94104", "GSE94104", None),
    ("GSE93375", "GSE93375_stroma", "stroma"),
    ("GSE93375", "GSE93375_tumour", "tumour"),
    ("GSE56699", "GSE56699", None),
    ("GSE190826", "GSE190826", None),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def post_index(p: pd.DataFrame, compartment: str | None) -> pd.Index:
    if "timepoint" in p.columns:
        m = p["timepoint"].astype(str) == "post"
    else:
        m = p["tissue_type"].astype(str).str.contains("resect", case=False)
    if compartment is not None and "compartment" in p.columns:
        m &= p["compartment"].astype(str) == compartment
    return p.index[m]


def own_cohort_anchor() -> pd.DataFrame:
    """The identical cross-sectional test on our own resection specimens.

    The public pooled effect above is a *cross-section* of post-CRT resections,
    which is not the comparison Fig. 6 makes -- ours is a paired change from
    pre-treatment.  The same cross-sectional question is therefore asked of our
    own cohort, on the pseudo-bulk profiles built in R3-9 step G where the true
    composition is known, as the reference for reading the pooled estimate.
    """
    from scipy import stats
    path = os.path.join(RESULTS_DIR, "R3-9_selfcheck.csv")
    d = pd.read_csv(path)
    post = d[d["Timepoint"] == "Resection"].groupby(
        ["Patient", "Response"], as_index=False).mean(numeric_only=True)
    cols = ["true_caf_fraction", "true_NR_CAF_of_CAF", "caf_fraction",
            "NR_CAF_of_CAF", "NR_over_pCR_CAF", "state_ratio_NR",
            "state_ratio_POSTN", "panCAF_score", "POSTN_CAF"]
    out = []
    for contrast, mask in (("NR_vs_pCR", post["Response"] == "pCR"),
                           ("NR_vs_responder", post["Response"] != "NR")):
        a_idx = post["Response"] == "NR"
        for c in cols:
            if c not in post:
                continue
            a = post.loc[a_idx, c].dropna().to_numpy()
            b = post.loc[mask, c].dropna().to_numpy()
            if len(a) < 3 or len(b) < 3:
                continue
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            out.append(dict(contrast=contrast, readout=c,
                            n_nonresponder=len(a), n_responder=len(b),
                            g=hedges_g(a, b), auc=float(u / (len(a) * len(b))),
                            p=float(p)))
    o = pd.DataFrame(out)
    o.to_csv(os.path.join(RESULTS_DIR, "R3-10_own_cohort_crosssection.csv"),
             index=False)
    log("our own resection specimens, same cross-sectional test "
        "(non-responder vs responder):")
    for _, r in o[o.contrast == "NR_vs_responder"].iterrows():
        log(f"  {r['readout']:22s} g={r['g']:+.2f} AUC={r['auc']:.3f} "
            f"P={r['p']:.4f}")
    return o


def main() -> None:
    sig = pd.read_csv(SIGMATRIX, index_col=0)
    sigs = read_gmt(GMT)
    rows = []

    for gse, label, comp in STRATA:
        e = pd.read_parquet(os.path.join(PARSED, f"{gse}_expr.parquet"))
        p = pd.read_csv(os.path.join(PARSED, f"{gse}_pheno.csv"), index_col=0)
        idx = [i for i in post_index(p, comp) if i in e.columns]
        if len(idx) < 5:
            log(f"{label}: {len(idx)} post-treatment specimens -- skipped")
            continue
        d, n_genes = score_stratum(e[idx], sig, sigs)
        d["responder"] = pd.to_numeric(p.loc[idx, "responder"], errors="coerce")
        if "patient" in p.columns:
            d["patient"] = p.loc[idx, "patient"].astype(str)
        else:
            d["patient"] = d.index.astype(str)
        num = d.select_dtypes(include=[np.number])
        d = num.groupby(d["patient"]).mean()          # one row per patient

        nr = d[d["responder"] == 0]
        r = d[d["responder"] == 1]
        log(f"=== {label}: {len(idx)} specimens / {len(d)} patients "
            f"({len(nr)} non-responder, {len(r)} responder), "
            f"{n_genes:,} marker genes")
        for col in READOUTS:
            a, b = nr[col].dropna().to_numpy(), r[col].dropna().to_numpy()
            if len(a) < 3 or len(b) < 3:
                continue
            g = hedges_g(a, b)
            rows.append(dict(cohort=label, readout=col, n_nonresponder=len(a),
                             n_responder=len(b), g=g,
                             var=g_variance(g, len(a), len(b))))

    eff = pd.DataFrame(rows)
    eff.to_csv(os.path.join(RESULTS_DIR, "R3-10_pooled_effects.csv"),
               index=False)
    own_cohort_anchor()

    meta = []
    for col, sub in eff.groupby("readout"):
        if len(sub) < 2:
            continue
        m = dersimonian_laird(sub["g"].to_numpy(), sub["var"].to_numpy())
        m.update(readout=col,
                 n_total=int(sub[["n_nonresponder", "n_responder"]]
                             .to_numpy().sum()))
        meta.append(m)
    md = pd.DataFrame(meta).sort_values("p")
    md.to_csv(os.path.join(RESULTS_DIR, "R3-10_pooled_meta.csv"), index=False)

    log("random-effects meta-analysis, post-CRT resection specimens "
        "(non-responder minus responder):")
    for _, r in md.iterrows():
        log(f"  {r['readout']:18s} k={int(r['k'])} n={int(r['n_total']):3d} "
            f"g={r['g']:+.3f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] "
            f"P={r['p']:.4f}  I2={r['I2']:.0f}%")
    log("done")


if __name__ == "__main__":
    main()
