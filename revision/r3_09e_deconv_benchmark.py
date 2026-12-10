"""R3-9 step E: can a bulk transcriptome measure a CAF *state* fraction at all?

Benchmark of the readouts of steps C and D on synthetic bulk samples of known
composition: it measures directly how well a bulk profile can report a CAF
state fraction.

Held-out Xenium cells (disjoint from the ones that built the reference) are mixed
into synthetic bulk samples with known composition.  The NR-CAF-of-CAF fraction
is drawn over the full range observed in the real cohort, and total stromal
content is drawn independently, so the simulation can tell apart "sees stroma"
from "sees CAF state".  Each mixture is then degraded the way an array degrades
a sample -- restricted to the genes shared with the public platforms, put on a
log2 scale, and given multiplicative noise -- and pushed through exactly the
deconvolution and signature scoring used on the real data.

What comes out is the correlation between the true and the estimated fraction.

Output: results/R3-9_benchmark.csv        per-mixture truth and estimates
        results/R3-9_benchmark_summary.csv correlations and errors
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
from r3_09c_score_and_test import MIN_COVERAGE, PARSED, read_gmt  # noqa: E402
from r3_09d_deconvolution import (  # noqa: E402
    CAF_COLUMNS, MAX_PER_LABEL, caf_readouts, deconvolve, load_reference_cells,
    marker_genes, profiles_from)

warnings.filterwarnings("ignore")

N_MIXTURES = 300
CELLS_PER_MIXTURE = 4000
NOISE_CV = 0.15
SEED = 1
GMT = os.path.join(RESULTS_DIR, "R3-9_signatures.gmt")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def array_genes() -> pd.Index:
    """Genes measured by every public platform used in the validation."""
    common = None
    for f in sorted(os.listdir(PARSED)):
        if not f.endswith("_expr.parquet"):
            continue
        g = pd.read_parquet(os.path.join(PARSED, f),
                            columns=[]).index
        common = g if common is None else common.intersection(g)
    return common


def main() -> None:
    rng = np.random.default_rng(SEED)
    m, lab = load_reference_cells()
    x = m.to_df()
    log(f"reference pool {x.shape[0]:,} cells x {x.shape[1]} genes")

    # split the pool: half builds the reference, half builds the mixtures
    half = rng.random(len(lab)) < 0.5
    ref = profiles_from(x[half], lab[half])
    sig = ref.loc[marker_genes(ref)]
    log(f"reference from {half.sum():,} cells; signature matrix "
        f"{sig.shape[0]} genes, condition number "
        f"{np.linalg.cond(sig.to_numpy()):.1f}")

    pool_x = x[~half].to_numpy()
    pool_lab = lab[~half]
    groups = sorted(set(pool_lab))
    idx_by_group = {g: np.flatnonzero(pool_lab == g) for g in groups}
    non_caf = [g for g in groups if g not in CAF_COLUMNS]

    keep = array_genes().intersection(x.columns)
    log(f"{len(keep)} genes shared with every public platform "
        f"(of {x.shape[1]} on the panel)")

    truth, mixes = [], []
    for i in range(N_MIXTURES):
        # stromal content and CAF-state composition drawn independently
        caf_frac = rng.uniform(0.05, 0.60)
        nr_of_caf = rng.uniform(0.02, 0.80)
        pcr_of_caf = rng.uniform(0.02, min(0.60, 1.0 - nr_of_caf))
        other_of_caf = 1.0 - nr_of_caf - pcr_of_caf
        w_non = rng.dirichlet(np.ones(len(non_caf))) * (1 - caf_frac)
        props = dict(zip(non_caf, w_non))
        props["NR_CAF"] = caf_frac * nr_of_caf
        props["pCR_CAF"] = caf_frac * pcr_of_caf
        props["other_CAF"] = caf_frac * other_of_caf

        pick = []
        for g, pr in props.items():
            n = int(round(pr * CELLS_PER_MIXTURE))
            if n > 0 and len(idx_by_group.get(g, [])) > 0:
                pick.append(rng.choice(idx_by_group[g], n, replace=True))
        pick = np.concatenate(pick)
        prof = pool_x[pick].mean(axis=0)
        prof = prof * rng.lognormal(0, NOISE_CV, size=prof.shape)
        mixes.append(prof)
        truth.append(dict(mixture=i, caf_fraction=caf_frac,
                          NR_CAF_of_CAF=nr_of_caf, pCR_CAF_of_CAF=pcr_of_caf,
                          NR_over_pCR_CAF=np.log2((nr_of_caf + 1e-3) /
                                                  (pcr_of_caf + 1e-3))))
    truth = pd.DataFrame(truth).set_index("mixture")
    bulk = pd.DataFrame(np.vstack(mixes).T, index=x.columns,
                        columns=truth.index)
    bulk = np.log2(bulk.loc[keep] + 1.0)
    log(f"simulated {bulk.shape[1]} mixtures on {bulk.shape[0]} genes")

    w, n_used = deconvolve(bulk, sig)
    est = caf_readouts(w)
    log(f"deconvolved on {n_used} marker genes")

    # the signature-score readouts, computed exactly as on the real cohorts
    sigs = read_gmt(GMT)
    z = bulk.sub(bulk.mean(axis=1), axis=0).div(
        bulk.std(axis=1).replace(0, np.nan), axis=0)
    sc_ = {}
    for name, genes in sigs.items():
        present = [g for g in genes if g in z.index]
        if len(present) / len(genes) >= MIN_COVERAGE:
            sc_[name] = z.loc[present].mean(axis=0)
    sc_ = pd.DataFrame(sc_)
    est["state_ratio_POSTN"] = (stats.zscore(sc_["POSTN_CAF_vs_CAF"])
                                - stats.zscore(sc_["pCR_CAF_vs_CAF"]))
    est["state_ratio_NR"] = (stats.zscore(sc_["NR_CAF_vs_CAF"])
                             - stats.zscore(sc_["pCR_CAF_vs_CAF"]))
    est["panCAF_score"] = sc_["panCAF"]
    est["POSTN_CAF_score"] = sc_["POSTN_CAF"]

    out = truth.add_prefix("true_").join(est.add_prefix("est_"))
    out.to_csv(os.path.join(RESULTS_DIR, "R3-9_benchmark.csv"))

    rows = []
    pairs = [
        ("caf_fraction", "est_caf_fraction"),
        ("caf_fraction", "est_panCAF_score"),
        ("NR_CAF_of_CAF", "est_NR_CAF_of_CAF"),
        ("NR_CAF_of_CAF", "est_state_ratio_NR"),
        ("NR_CAF_of_CAF", "est_state_ratio_POSTN"),
        ("NR_CAF_of_CAF", "est_POSTN_CAF_score"),
        ("pCR_CAF_of_CAF", "est_pCR_CAF_of_CAF"),
        ("NR_over_pCR_CAF", "est_NR_over_pCR_CAF"),
        ("NR_over_pCR_CAF", "est_state_ratio_NR"),
    ]
    for t, e in pairs:
        a, b = out[f"true_{t}"], out[e]
        ok = a.notna() & b.notna()
        r, p = stats.pearsonr(a[ok], b[ok])
        rho, _ = stats.spearmanr(a[ok], b[ok])
        # partial correlation given true stromal content, so a readout cannot
        # score by tracking how much stroma the mixture happens to contain
        if t != "caf_fraction":
            c = out["true_caf_fraction"][ok]
            ra = a[ok] - np.polyval(np.polyfit(c, a[ok], 1), c)
            rb = b[ok] - np.polyval(np.polyfit(c, b[ok], 1), c)
            pr = stats.pearsonr(ra, rb)[0]
        else:
            pr = np.nan
        rows.append(dict(truth=t, estimate=e, pearson_r=r, spearman_rho=rho,
                         p=p, partial_r_given_caf_fraction=pr, n=int(ok.sum())))
        log(f"  {t:16s} vs {e:24s} r={r:+.3f}  rho={rho:+.3f}  "
            f"partial r={pr:+.3f}")
    pd.DataFrame(rows).to_csv(
        os.path.join(RESULTS_DIR, "R3-9_benchmark_summary.csv"), index=False)
    log("done")


if __name__ == "__main__":
    main()
