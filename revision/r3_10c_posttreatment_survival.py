"""R3-10 step C: the NR CAF readout in post-CRT resections, against outcome.

Public-cohort counterpart of the analysis of Fig. 5i: in the specimen removed
*after* chemoradiotherapy, does a CAF compartment still held in the POSTN+ state
predict recurrence?

The two public cohorts with that material (steps A and B) are small, so three
things are reported together:

  the estimate     Cox on the patient-level readout, with its confidence
                   interval

  the detectable   the hazard ratio this many events could have found at 80%
  effect           power, from the Schoenfeld relation
                   events = (z(1-a/2) + z(1-b))^2 / log(HR)^2

  the contrast     the same readouts, in the same two cohorts, on the
                   pre-treatment biopsies

Readouts are the ones benchmarked in R3-9 step E and compared with known
ground truth on our own pseudo-bulk in step G: the deconvolved NR-CAF-of-CAF
fraction, its ratio to the pCR CAF fraction, the signature state ratio, and
total CAF content as the stromal-content control.

Output: results/R3-10_posttreatment_readouts.csv
        results/R3-10_survival.csv
        results/R3-10_power.csv
"""

from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import RESULTS_DIR  # noqa: E402
from r3_09c_score_and_test import MIN_COVERAGE, PARSED, read_gmt  # noqa: E402
from r3_09d_deconvolution import caf_readouts, deconvolve  # noqa: E402

warnings.filterwarnings("ignore")

COHORTS = ["GSE56699", "GSE190826"]
SIGMATRIX = os.path.join(RESULTS_DIR, "R3-9_signature_matrix.csv")
GMT = os.path.join(RESULTS_DIR, "R3-9_signatures.gmt")

READOUTS = ["NR_CAF_of_CAF", "NR_over_pCR_CAF", "state_ratio_NR",
            "state_ratio_POSTN", "pCR_CAF_of_CAF", "caf_fraction",
            "panCAF_score", "POSTN_CAF_score"]

ENDPOINTS = [("rfs", "rfs_months", "rfs_event"), ("os", "os_months",
                                                  "os_event")]
ALPHA, POWER = 0.05, 0.80


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def score_stratum(expr: pd.DataFrame, sig: pd.DataFrame,
                  sigs: dict) -> tuple[pd.DataFrame, int]:
    """Deconvolution and signature scores, standardised within the stratum.

    Standardising within pre- and post-treatment samples separately matters:
    post-CRT tissue is globally more fibrotic, so a z-score taken across both
    timepoints would encode the timepoint rather than the between-patient
    difference the survival model needs.
    """
    w, n_genes = deconvolve(expr, sig)
    d = caf_readouts(w)
    z = expr.sub(expr.mean(axis=1), axis=0).div(
        expr.std(axis=1).replace(0, np.nan), axis=0)
    sc = {}
    for name, genes in sigs.items():
        present = [g for g in genes if g in z.index]
        if len(present) / len(genes) >= MIN_COVERAGE:
            sc[name] = z.loc[present].mean(axis=0)
    sc = pd.DataFrame(sc)
    for out, a, b in (("state_ratio_POSTN", "POSTN_CAF_vs_CAF",
                       "pCR_CAF_vs_CAF"),
                      ("state_ratio_NR", "NR_CAF_vs_CAF", "pCR_CAF_vs_CAF")):
        if a in sc and b in sc:
            d[out] = stats.zscore(sc[a], nan_policy="omit") - \
                stats.zscore(sc[b], nan_policy="omit")
    for name, col in (("panCAF", "panCAF_score"),
                      ("POSTN_CAF", "POSTN_CAF_score")):
        if name in sc:
            d[col] = sc[name]
    return d, n_genes


def detectable_hr(events: int) -> float:
    """Smallest per-SD hazard ratio detectable at 80% power with this many
    events (Schoenfeld, continuous covariate, unit variance)."""
    if events < 1:
        return np.inf
    z = stats.norm.ppf(1 - ALPHA / 2) + stats.norm.ppf(POWER)
    return float(np.exp(z / np.sqrt(events)))


def fit(df: pd.DataFrame, col: str, tcol: str, ecol: str) -> dict | None:
    d = df[[col, tcol, ecol]].dropna()
    d = d[d[tcol] > 0]
    if len(d) < 5 or d[ecol].sum() < 1:
        return None
    x = d[col]
    sd = x.std()
    if not np.isfinite(sd) or sd == 0:
        return None
    d = d.assign(z=(x - x.mean()) / sd)
    rec = dict(n=len(d), events=int(d[ecol].sum()))
    try:
        cph = CoxPHFitter().fit(d[["z", tcol, ecol]], tcol, ecol)
        s = cph.summary.loc["z"]
        rec.update(HR=float(s["exp(coef)"]),
                   HR_lower=float(s["exp(coef) lower 95%"]),
                   HR_upper=float(s["exp(coef) upper 95%"]),
                   P_cox=float(s["p"]))
    except Exception:                                    # noqa: BLE001
        rec.update(HR=np.nan, HR_lower=np.nan, HR_upper=np.nan, P_cox=np.nan)
    hi = d["z"] > d["z"].median()
    if hi.sum() >= 2 and (~hi).sum() >= 2:
        lr = logrank_test(d.loc[hi, tcol], d.loc[~hi, tcol],
                          d.loc[hi, ecol], d.loc[~hi, ecol])
        rec["P_logrank"] = float(lr.p_value)
    rec["HR_detectable_80pct"] = detectable_hr(rec["events"])
    return rec


def main() -> None:
    sig = pd.read_csv(SIGMATRIX, index_col=0)
    sigs = read_gmt(GMT)
    all_read, surv, power = [], [], []

    for gse in COHORTS:
        e = pd.read_parquet(os.path.join(PARSED, f"{gse}_expr.parquet"))
        p = pd.read_csv(os.path.join(PARSED, f"{gse}_pheno.csv"), index_col=0)
        for tp in ("post", "pre"):
            idx = p.index[p["timepoint"] == tp]
            idx = [i for i in idx if i in e.columns]
            if len(idx) < 5:
                log(f"{gse} {tp}: {len(idx)} samples -- skipped")
                continue
            d, n_genes = score_stratum(e[idx], sig, sigs)
            d["gse"], d["timepoint"] = gse, tp
            d = d.join(p.loc[idx, [c for c in
                                   ("patient", "rfs_months", "rfs_event",
                                    "os_months", "os_event", "responder",
                                    "responder_strict")
                                   if c in p.columns]])
            log(f"=== {gse} {tp}: {len(idx)} samples, "
                f"{n_genes:,} shared marker genes | "
                f"CAF {d['caf_fraction'].mean():.1%} | "
                f"NR of CAF {d['NR_CAF_of_CAF'].mean():.1%}")
            all_read.append(d.reset_index().rename(columns={"index": "gsm"}))

            # one row per patient; repeat blocks of the same resection are
            # technical replicates, not independent observations
            num = d.select_dtypes(include=[np.number])
            pat = num.groupby(d["patient"]).mean()
            for name, tcol, ecol in ENDPOINTS:
                if tcol not in pat or ecol not in pat:
                    continue
                ev = int(pat[ecol].dropna().sum())
                power.append(dict(gse=gse, timepoint=tp, endpoint=name,
                                  n_patients=int(pat[tcol].notna().sum()),
                                  events=ev,
                                  HR_detectable_80pct=detectable_hr(ev)))
                for col in READOUTS:
                    if col not in pat:
                        continue
                    r = fit(pat, col, tcol, ecol)
                    if r is None:
                        continue
                    r.update(gse=gse, timepoint=tp, endpoint=name,
                             readout=col)
                    surv.append(r)
                    log(f"    {name:3s} {col:18s} n={r['n']:<3d} "
                        f"ev={r['events']:<2d} HR={r.get('HR', np.nan):.2f} "
                        f"[{r.get('HR_lower', np.nan):.2f}-"
                        f"{r.get('HR_upper', np.nan):.2f}] "
                        f"P={r.get('P_cox', np.nan):.3g}")

    pd.concat(all_read, ignore_index=True).to_csv(
        os.path.join(RESULTS_DIR, "R3-10_posttreatment_readouts.csv"),
        index=False)
    s = pd.DataFrame(surv)
    if len(s):
        from statsmodels.stats.multitest import multipletests
        for tp in s["timepoint"].unique():
            m = (s["timepoint"] == tp) & s["P_cox"].notna()
            if m.sum():
                s.loc[m, "P_cox_bh"] = multipletests(
                    s.loc[m, "P_cox"], method="fdr_bh")[1]
    s.to_csv(os.path.join(RESULTS_DIR, "R3-10_survival.csv"), index=False)
    pd.DataFrame(power).drop_duplicates().to_csv(
        os.path.join(RESULTS_DIR, "R3-10_power.csv"), index=False)
    log("done")


if __name__ == "__main__":
    main()
