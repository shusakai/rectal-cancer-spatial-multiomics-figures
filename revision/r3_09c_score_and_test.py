"""R3-9 step C: score the public LARC cohorts and test the signatures.

Design of the validation, stated up front because the controls matter more than
the primary test:

  primary    In pre-treatment biopsies of LARC patients who then received
             neoadjuvant chemoradiotherapy, is the POSTN+ CAF signature higher
             in non-responders?  Effect direction is fixed in advance:
             non-responder minus responder, so a positive Hedges' g supports the
             manuscript and a negative one contradicts it.

  control 1  panCAF.  A bulk biopsy with more stroma scores higher on any
             fibroblast signature.  If panCAF separates responders just as well,
             the result is stromal content, not the POSTN+ state.  This is also
             handled inside a logistic model that carries both scores.

  control 2  pCR_CAF (the PI16+ state).  The manuscript claims the two CAF
             states point in opposite directions; here that is a falsifiable
             prediction, not a restatement.

  control 3  size-matched random gene sets (1,000 per signature) give an
             empirical null for the meta-analytic effect, which a parametric
             p-value cannot supply when the genes are co-expressed.

Cohorts are combined with a DerSimonian-Laird random-effects meta-analysis on
Hedges' g rather than pooled, because the platforms, response definitions and
sampling differ and a fixed-effect estimate would understate that.

GSE93375 contributes its microdissected stromal and tumour compartments as
separate strata -- the stromal one is the closest bulk analogue of the claim.

Output: results/R3-9_scores.csv, R3-9_response_tests.csv, R3-9_meta.csv,
        R3-9_adjusted_logit.csv, R3-9_survival.csv, R3-9_permutation.csv
"""

from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import RESULTS_DIR  # noqa: E402
import config  # noqa: E402

warnings.filterwarnings("ignore")

PARSED = config.path("public_larc_parsed_dir", must_exist=False)
GMT = os.path.join(RESULTS_DIR, "R3-9_signatures.gmt")
MIN_COVERAGE = 0.5
N_PERM = 1000
SEED = 0

PRIMARY = "POSTN_CAF"
CONTROLS = ["panCAF", "pCR_CAF"]

# the candidate markers compared in R1-3, tested here as single genes for
# comparison with the multi-gene signature
SINGLE_GENES = ["POSTN", "MMP11", "WNT5A", "COL10A1", "COL5A1", "SULF1",
                "FAP", "PI16", "COL1A1", "ACTA2", "DCN", "LUM"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_gmt(path: str) -> dict[str, list[str]]:
    out = {}
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        if len(f) >= 3:
            out[f[0]] = [g for g in f[2:] if g]
    return out


# ---------------------------------------------------------------- scoring


def zscore_genes(e: pd.DataFrame) -> pd.DataFrame:
    m = e.mean(axis=1)
    s = e.std(axis=1).replace(0, np.nan)
    return e.sub(m, axis=0).div(s, axis=0)


def score_signature(z: pd.DataFrame, genes: list[str]) -> tuple[pd.Series, float]:
    present = [g for g in genes if g in z.index]
    cov = len(present) / len(genes)
    if cov < MIN_COVERAGE:
        return pd.Series(np.nan, index=z.columns), cov
    return z.loc[present].mean(axis=0), cov


# ---------------------------------------------------------------- statistics


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    """Standardised mean difference a - b, small-sample corrected."""
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1))
                 / max(na + nb - 2, 1))
    if sp == 0:
        return 0.0
    d = (a.mean() - b.mean()) / sp
    return d * (1 - 3 / (4 * (na + nb) - 9))


def g_variance(g: float, na: int, nb: int) -> float:
    return (na + nb) / (na * nb) + g ** 2 / (2 * (na + nb))


def dersimonian_laird(g: np.ndarray, v: np.ndarray) -> dict:
    w = 1 / v
    fixed = float((w * g).sum() / w.sum())
    q = float((w * (g - fixed) ** 2).sum())
    df = len(g) - 1
    c = float(w.sum() - (w ** 2).sum() / w.sum())
    tau2 = max(0.0, (q - df) / c) if c > 0 else 0.0
    wr = 1 / (v + tau2)
    est = float((wr * g).sum() / wr.sum())
    se = float(np.sqrt(1 / wr.sum()))
    z = est / se
    return dict(g=est, se=se, ci_lo=est - 1.96 * se, ci_hi=est + 1.96 * se,
                z=z, p=float(2 * stats.norm.sf(abs(z))), tau2=tau2, Q=q,
                Q_p=float(stats.chi2.sf(q, df)) if df > 0 else np.nan,
                I2=float(max(0.0, 100 * (q - df) / q)) if q > 0 else 0.0,
                k=len(g))


def response_test(score: pd.Series, resp: pd.Series) -> dict:
    """Non-responder vs responder; positive g / AUC>0.5 supports the claim."""
    nr = score[resp == 0].dropna().to_numpy()
    r = score[resp == 1].dropna().to_numpy()
    if len(nr) < 3 or len(r) < 3:
        return {}
    u, p = stats.mannwhitneyu(nr, r, alternative="two-sided")
    return dict(n_nonresponder=len(nr), n_responder=len(r),
                mean_nonresponder=float(nr.mean()), mean_responder=float(r.mean()),
                auc=float(u / (len(nr) * len(r))), g=hedges_g(nr, r),
                var_g=g_variance(hedges_g(nr, r), len(nr), len(r)), p=float(p))


# ---------------------------------------------------------------- cohorts


def cohort_strata(gse: str, p: pd.DataFrame) -> list[tuple[str, pd.Index]]:
    """Which samples of a series form a comparable pre-treatment stratum."""
    tt = p["tissue_type"].astype(str).str.lower()
    if gse == "GSE93375":
        pre = tt.str.contains("biopsy")
        return [(f"GSE93375_{c}", p.index[pre & (p["compartment"] == c)])
                for c in ("stroma", "tumour")]
    if gse == "GSE94104":
        return [("GSE94104", p.index[tt.str.contains("biopsy")])]
    if gse == "GSE87211":
        return [("GSE87211", p.index[tt == "tumour"])]
    return [(gse, p.index)]


def main() -> None:
    sigs = read_gmt(GMT)
    log(f"{len(sigs)} signatures: " +
        ", ".join(f"{k}({len(v)})" for k, v in sigs.items()))
    rng = np.random.default_rng(SEED)

    all_scores, tests, cov_rows, perm_scores = [], [], [], {}
    surv_rows, logit_rows, gene_rows = [], [], []

    for f in sorted(os.listdir(PARSED)):
        if not f.endswith("_expr.parquet"):
            continue
        gse = f.split("_")[0]
        e = pd.read_parquet(os.path.join(PARSED, f))
        p = pd.read_csv(os.path.join(PARSED, f"{gse}_pheno.csv"), index_col=0)
        z = zscore_genes(e)
        log(f"=== {gse}: {e.shape[0]:,} genes x {e.shape[1]} samples")

        sc = pd.DataFrame(index=z.columns)
        for name, genes in sigs.items():
            s, cov = score_signature(z, genes)
            sc[name] = s
            cov_rows.append(dict(gse=gse, signature=name, coverage=cov,
                                 n_genes=len(genes)))
            if cov < MIN_COVERAGE:
                log(f"  {name}: coverage {cov:.0%} -- dropped")

        # size-matched random sets, drawn once per cohort and reused for every
        # signature of that size so the null is identical across contrasts
        universe = z.index.to_numpy()
        perm_scores[gse] = {}
        for size in sorted({len(v) for v in sigs.values()}):
            m = np.stack([z.loc[rng.choice(universe, size, replace=False)]
                          .mean(axis=0).to_numpy() for _ in range(N_PERM)])
            perm_scores[gse][size] = pd.DataFrame(m.T, index=z.columns)

        sc = sc.join(p[[c for c in ("responder", "tissue_type", "compartment",
                                    "dfs_months", "dfs_event", "os_months",
                                    "os_event") if c in p.columns]])
        sc["gse"] = gse
        all_scores.append(sc.reset_index().rename(columns={"index": "gsm"}))

        # ---- response, per stratum
        for label, idx in cohort_strata(gse, p):
            resp = p.loc[idx, "responder"]
            if resp.notna().sum() < 8:
                continue
            for name in sigs:
                r = response_test(sc.loc[idx, name], resp)
                if r:
                    tests.append(dict(cohort=label, gse=gse, signature=name, **r))
            for g in SINGLE_GENES:
                if g not in z.index:
                    continue
                r = response_test(z.loc[g, idx], resp)
                if r:
                    gene_rows.append(dict(cohort=label, gse=gse, gene=g, **r))
            # random-set null for the same stratum
            for name in (PRIMARY, *CONTROLS):
                size = len(sigs[name])
                pm = perm_scores[gse][size].loc[idx]
                nr, rr = (resp == 0).to_numpy(), (resp == 1).to_numpy()
                gs = np.array([hedges_g(pm.iloc[:, j][nr].to_numpy(),
                                        pm.iloc[:, j][rr].to_numpy())
                               for j in range(pm.shape[1])])
                perm_scores.setdefault("_null", []).append(
                    pd.DataFrame(dict(cohort=label, signature=name, g=gs,
                                      var_g=g_variance(gs, int(nr.sum()),
                                                       int(rr.sum())))))

            # ---- adjusted logistic: signature + stromal content
            import statsmodels.api as sm
            d = sc.loc[idx].join(resp.rename("y"), rsuffix="_y").dropna(
                subset=["y", PRIMARY, "panCAF"])
            if len(d) >= 12 and d["y"].nunique() == 2:
                for name in (PRIMARY, "NR_CAF", "NR_CAF_noBoundary", "pCR_CAF"):
                    if name not in d or d[name].isna().all():
                        continue
                    X = pd.DataFrame({
                        name: stats.zscore(d[name]),
                        "panCAF": stats.zscore(d["panCAF"])})
                    if name == "panCAF":
                        continue
                    try:
                        m = sm.Logit(1 - d["y"].to_numpy(),      # model non-response
                                     sm.add_constant(X)).fit(disp=0)
                        logit_rows.append(dict(
                            cohort=label, signature=name,
                            or_signature=float(np.exp(m.params[name])),
                            p_signature=float(m.pvalues[name]),
                            or_panCAF=float(np.exp(m.params["panCAF"])),
                            p_panCAF=float(m.pvalues["panCAF"]), n=len(d)))
                    except Exception as exc:            # separation
                        logit_rows.append(dict(cohort=label, signature=name,
                                               n=len(d), error=str(exc)[:80]))

        # ---- survival
        from lifelines import CoxPHFitter
        for ep, tcol, ecol in (("DFS", "dfs_months", "dfs_event"),
                               ("OS", "os_months", "os_event")):
            if tcol not in sc.columns:
                continue
            idx = cohort_strata(gse, p)[0][1] if gse == "GSE87211" else sc.index
            d0 = sc.loc[idx, [tcol, ecol] + list(sigs)].dropna(subset=[tcol, ecol])
            if len(d0) < 20 or d0[ecol].sum() < 5:
                continue
            for name in sigs:
                d = d0[[tcol, ecol, name]].dropna()
                if d[name].nunique() < 5:
                    continue
                d = d.assign(**{name: stats.zscore(d[name])})
                cph = CoxPHFitter().fit(d, tcol, ecol)
                hr = float(np.exp(cph.params_[name]))
                pv = float(cph.summary.loc[name, "p"])
                # median split for the log-rank companion
                from lifelines.statistics import logrank_test
                hi = d[name] > d[name].median()
                lr = logrank_test(d.loc[hi, tcol], d.loc[~hi, tcol],
                                  d.loc[hi, ecol], d.loc[~hi, ecol])
                surv_rows.append(dict(
                    gse=gse, endpoint=ep, signature=name, n=len(d),
                    n_events=int(d[ecol].sum()), hr_per_sd=hr,
                    ci_lo=float(np.exp(cph.confidence_intervals_.iloc[
                        list(cph.params_.index).index(name), 0])),
                    ci_hi=float(np.exp(cph.confidence_intervals_.iloc[
                        list(cph.params_.index).index(name), 1])),
                    p_cox=pv, p_logrank=float(lr.p_value)))

    # ---------------------------------------------------------------- outputs
    scores = pd.concat(all_scores, ignore_index=True)
    scores.to_csv(os.path.join(RESULTS_DIR, "R3-9_scores.csv"), index=False)
    pd.DataFrame(cov_rows).to_csv(
        os.path.join(RESULTS_DIR, "R3-9_coverage.csv"), index=False)

    t = pd.DataFrame(tests)
    t["p_bh"] = np.nan
    for name, d in t.groupby("signature"):
        from statsmodels.stats.multitest import multipletests
        t.loc[d.index, "p_bh"] = multipletests(d["p"], method="fdr_bh")[1]
    t.to_csv(os.path.join(RESULTS_DIR, "R3-9_response_tests.csv"), index=False)

    meta = []
    for name, d in t.groupby("signature"):
        d = d.dropna(subset=["g", "var_g"])
        if len(d) >= 2:
            meta.append(dict(signature=name, cohorts=", ".join(d["cohort"]),
                             **dersimonian_laird(d["g"].to_numpy(),
                                                 d["var_g"].to_numpy())))
    meta = pd.DataFrame(meta).sort_values("p")

    # empirical null for the meta-estimate
    null = pd.concat(perm_scores["_null"], ignore_index=True)
    emp = []
    for name, d in null.groupby("signature"):
        obs = float(meta.loc[meta["signature"] == name, "g"].iloc[0])
        w = d.pivot_table(index=d.groupby(["cohort", "signature"]).cumcount(),
                          columns="cohort", values="g")
        vv = d.pivot_table(index=d.groupby(["cohort", "signature"]).cumcount(),
                           columns="cohort", values="var_g")
        gs = np.array([dersimonian_laird(w.iloc[i].to_numpy(),
                                         vv.iloc[i].to_numpy())["g"]
                       for i in range(len(w))])
        emp.append(dict(signature=name, observed_g=obs,
                        null_mean=float(gs.mean()), null_sd=float(gs.std()),
                        p_empirical=float((np.abs(gs) >= abs(obs)).mean()),
                        n_perm=len(gs)))
    pd.DataFrame(emp).to_csv(
        os.path.join(RESULTS_DIR, "R3-9_permutation.csv"), index=False)
    meta.to_csv(os.path.join(RESULTS_DIR, "R3-9_meta.csv"), index=False)

    gt = pd.DataFrame(gene_rows)
    gene_meta = []
    for name, d in gt.groupby("gene"):
        d = d.dropna(subset=["g", "var_g"])
        if len(d) >= 2:
            gene_meta.append(dict(gene=name, **dersimonian_laird(
                d["g"].to_numpy(), d["var_g"].to_numpy())))
    gt.to_csv(os.path.join(RESULTS_DIR, "R3-9_gene_tests.csv"), index=False)
    pd.DataFrame(gene_meta).sort_values("p").to_csv(
        os.path.join(RESULTS_DIR, "R3-9_gene_meta.csv"), index=False)

    pd.DataFrame(logit_rows).to_csv(
        os.path.join(RESULTS_DIR, "R3-9_adjusted_logit.csv"), index=False)
    pd.DataFrame(surv_rows).to_csv(
        os.path.join(RESULTS_DIR, "R3-9_survival.csv"), index=False)

    log("\n--- meta-analysis (non-responder minus responder) ---")
    for _, r in meta.iterrows():
        log(f"  {r['signature']:26s} g={r['g']:+.3f} "
            f"[{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]  P={r['p']:.4g}  "
            f"k={int(r['k'])}  I2={r['I2']:.0f}%")
    log("done")


if __name__ == "__main__":
    main()
