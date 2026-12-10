"""R3-9 step F: the pre- to post-CRT change, which is what the manuscript claims.

Steps C-E all tested pre-treatment biopsies, and that is the wrong material for
this hypothesis.  The manuscript does not claim that POSTN+ CAFs are abundant
before treatment; it claims they *expand during* chemoradiotherapy and that the
expansion is larger in non-responders (Fig. 6).  A pre-treatment biopsy cannot
show an expansion.

Two of the public series profiled the same patients before and after CRT:

  GSE94104  40 patients, pre-therapeutic biopsy and post-therapeutic resection,
            paired by the patient number in the sample title
  GSE93375  microdissected tumour and stroma before and after CRT, so the CAF
            compartment is enriched rather than inferred

Three tests, in the order the claim makes them:
  1  does the NR CAF readout rise from pre to post at all (Wilcoxon signed-rank)
  2  is the rise larger in non-responders (Mann-Whitney on the paired deltas)
  3  does the post-treatment level separate responders, where the
     pre-treatment level did not

Readouts are those benchmarked in step E: the deconvolved NR-CAF-of-CAF fraction
and the signature state ratio, plus total CAF content as the control that says
whether any change is just post-CRT fibrosis.

Output: results/R3-9_paired_deltas.csv, results/R3-9_paired_tests.csv
"""

from __future__ import annotations

import os
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import RESULTS_DIR  # noqa: E402
from r3_09c_score_and_test import PARSED, hedges_g  # noqa: E402

warnings.filterwarnings("ignore")

READOUTS = ["NR_CAF_of_CAF", "pCR_CAF_of_CAF", "NR_over_pCR_CAF",
            "state_ratio_NR", "state_ratio_POSTN", "caf_fraction",
            "panCAF_score"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def patient_id(gse: str, title: str) -> str | None:
    """Pull the patient identifier out of the free-text sample title."""
    if gse == "GSE94104":                       # "... biopsy_3B" / "..._3R"
        m = re.search(r"_(\d+)[BR]$", title.strip())
        return m.group(1) if m else None
    if gse == "GSE93375":                       # "pretreatment stroma 1412 2013"
        m = re.search(r"\b(\d{3,5})\b", title)
        return m.group(1) if m else None
    return None


def timepoint(gse: str, row: pd.Series) -> str:
    t = str(row["title"]).lower()
    if "post" in t or str(row.get("tissue_type", "")).lower() == "resection":
        return "post"
    return "pre"


def strict_response(gse: str, p: pd.DataFrame) -> pd.Series:
    """The extremes-only contrast, matching our NR-versus-pCR comparison.

    Our own effect is measured between non-responders and complete responders.
    GSE94104's default split puts near-complete (Ryan TRG1) and partial (TRG2)
    responders in the same group, which blunts the same contrast, so TRG2 is
    dropped here rather than merged.
    """
    if gse == "GSE94104":
        t = pd.to_numeric(p["tumour regression grade"], errors="coerce")
        return pd.Series(np.where(t == 1, 1.0, np.where(t == 3, 0.0, np.nan)),
                         index=p.index)
    if gse == "GSE93375":
        t = p["mandard's class"].astype(str).str.extract(r"(\d)")[0].astype(float)
        return pd.Series(np.where(t == 1, 1.0, np.where(t >= 4, 0.0, np.nan)),
                         index=p.index)
    return pd.Series(np.nan, index=p.index)


def paired_frame(gse: str, strata: str | None = None) -> pd.DataFrame:
    d = pd.read_csv(os.path.join(RESULTS_DIR, "R3-9_deconvolution.csv"))
    d = d[d["gse"] == gse].set_index("gsm")
    p = pd.read_csv(os.path.join(PARSED, f"{gse}_pheno.csv"), index_col=0)
    p = p.loc[p.index.intersection(d.index)]
    if strata is not None:
        p = p[p["compartment"] == strata]
    p["patient"] = [patient_id(gse, t) for t in p["title"]]
    p["timepoint"] = [timepoint(gse, r) for _, r in p.iterrows()]
    p["responder_strict"] = strict_response(gse, p)
    d = d.join(p[["patient", "timepoint", "responder", "responder_strict"]],
               how="right")
    d = d.dropna(subset=["patient"])
    n = d.groupby("patient")["timepoint"].nunique()
    d = d[d["patient"].isin(n[n == 2].index)]
    return d


def main() -> None:
    rows, tests = [], []
    cohorts = [("GSE94104", None), ("GSE93375", "stroma"),
               ("GSE93375", "tumour")]

    for gse, comp in cohorts:
        label = gse if comp is None else f"{gse}_{comp}"
        d = paired_frame(gse, comp)
        pats = sorted(d["patient"].unique())
        if len(pats) < 5:
            log(f"{label}: {len(pats)} paired patients -- skipped")
            continue
        log(f"=== {label}: {len(pats)} patients with both timepoints")

        wide = {}
        for name in READOUTS:
            piv = d.pivot_table(index="patient", columns="timepoint",
                                values=name, aggfunc="mean")
            if {"pre", "post"} <= set(piv.columns):
                wide[name] = piv["post"] - piv["pre"]
        delta = pd.DataFrame(wide)
        delta["responder"] = d.groupby("patient")["responder"].first().reindex(
            delta.index)
        delta["responder_strict"] = d.groupby(
            "patient")["responder_strict"].first().reindex(delta.index)
        delta["cohort"] = label
        rows.append(delta.reset_index())

        for name in READOUTS:
            if name not in delta:
                continue
            v = delta[name].dropna()
            if len(v) < 5:
                continue
            w = stats.wilcoxon(v)
            rec = dict(cohort=label, readout=name, n_pairs=len(v),
                       median_delta=float(v.median()),
                       mean_delta=float(v.mean()),
                       p_change=float(w.pvalue))
            for col, suffix in (("responder", ""), ("responder_strict", "_strict")):
                nr = delta.loc[delta[col] == 0, name].dropna()
                r = delta.loc[delta[col] == 1, name].dropna()
                if len(nr) < 3 or len(r) < 3:
                    continue
                u, pu = stats.mannwhitneyu(nr, r, alternative="two-sided")
                rec.update({
                    f"n_nonresponder{suffix}": len(nr),
                    f"n_responder{suffix}": len(r),
                    f"median_delta_nonresponder{suffix}": float(nr.median()),
                    f"median_delta_responder{suffix}": float(r.median()),
                    f"auc_delta{suffix}": float(u / (len(nr) * len(r))),
                    f"g_delta{suffix}": hedges_g(nr.to_numpy(), r.to_numpy()),
                    f"p_delta_by_response{suffix}": float(pu)})
            # post-treatment level, responders vs not
            post = d[d["timepoint"] == "post"]
            a = post.loc[post["responder"] == 0, name].dropna()
            b = post.loc[post["responder"] == 1, name].dropna()
            if len(a) >= 3 and len(b) >= 3:
                u, pu = stats.mannwhitneyu(a, b, alternative="two-sided")
                rec.update(post_auc=float(u / (len(a) * len(b))),
                           post_g=hedges_g(a.to_numpy(), b.to_numpy()),
                           post_p=float(pu))
            tests.append(rec)
            log(f"  {name:20s} Δ median {rec['median_delta']:+.4f} "
                f"P={rec['p_change']:.4g}"
                + (f" | Δ NR vs R P={rec['p_delta_by_response']:.3g}"
                   if "p_delta_by_response" in rec else "")
                + (f" | post NR vs R P={rec['post_p']:.3g}"
                   if "post_p" in rec else ""))

    pd.concat(rows, ignore_index=True).to_csv(
        os.path.join(RESULTS_DIR, "R3-9_paired_deltas.csv"), index=False)
    t = pd.DataFrame(tests)
    from statsmodels.stats.multitest import multipletests
    for col, out in (("p_change", "p_change_bh"),
                     ("p_delta_by_response", "p_delta_bh"),
                     ("post_p", "post_p_bh")):
        if col in t:
            m = t[col].notna()
            t.loc[m, out] = multipletests(t.loc[m, col], method="fdr_bh")[1]
    t.to_csv(os.path.join(RESULTS_DIR, "R3-9_paired_tests.csv"), index=False)
    log("done")


if __name__ == "__main__":
    main()
