"""R3-10 step B: assemble the post-treatment cohorts the inventory turned up.

Step A screened 168 GEO series and 12,339 samples.  Six carried post-treatment
material with a non-missing survival field; reading each one shows what the
regex could not:

  GSE65622    serum proteins, not tissue transcriptomes            -- excluded
  GSE159216   liver metastases, not post-CRT rectal primaries      -- excluded
  GSE46517    melanoma; matched on the word "recurrence"           -- excluded
  GSE40492    "post" matched the field name "DFS in months from
              surgery date"; every sample is a pretherapeutic
              biopsy                                              -- excluded
  GSE56699    58 pretreatment biopsies + 14 post-CRT surgical
              specimens, with recurrence and death                -- included
  GSE190826   105 pre-CRT biopsies + 12 post-CRT surgical
              specimens, with disease-free survival               -- included

Only the last two hold the material this analysis needs, and the screen
undercounted GSE56699 because it codes the timepoint as PB/SS rather than in
words.  The adjudication is written out alongside the parsed data so the
exclusions are on the record rather than implicit.

GSE56699 is an Illumina WG-DASL array and reuses the step-B parser from R3-9.
GSE190826 is RNA-seq deposited as per-sample featureCounts tables, so it is
assembled here into a TPM matrix -- length-normalised, because the deconvolution
reference is a mean expression profile and a counts matrix would score long
genes as abundant.

Output: <public_larc_parsed_dir>/{GSE56699,GSE190826}_{expr.parquet,pheno.csv}
        results/R3-10_cohort_adjudication.csv
"""

from __future__ import annotations

import glob
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import RESULTS_DIR  # noqa: E402
from r3_09b_parse_geo import PARSED, collapse, parse_series, platform_map  # noqa: E402
import config  # noqa: E402

warnings.filterwarnings("ignore")

RAW = os.path.join(config.path("public_larc_dir", must_exist=False), "raw")
COUNTS_DIR = os.path.join(RAW, "gse190826")
PROBEMAP = config.path("xena_probemap_tsv", must_exist=False)

ADJUDICATION = [
    ("GSE65622", 288, "excluded", "serum protein profiling, not tissue mRNA"),
    ("GSE159216", 283, "excluded",
     "resected colorectal liver metastases, not post-CRT rectal primaries"),
    ("GSE46517", 121, "excluded",
     "melanoma; matched the screen on the word 'recurrence'"),
    ("GSE40492", 113, "excluded",
     "all samples pretherapeutic biopsies; 'surgery' came from the survival "
     "field name (German Rectal Cancer Trials)"),
    ("GSE56699", 72, "included",
     "58 pretreatment biopsies + 14 post-CRT surgical specimens, "
     "recurrence and death annotated"),
    ("GSE190826", 117, "included",
     "105 pre-CRT biopsies + 12 post-CRT surgical specimens, "
     "disease-free survival annotated"),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.extract(r"(-?\d+\.?\d*)")[0],
                         errors="coerce")


# ------------------------------------------------------------------ GSE56699

def parse_gse56699() -> tuple[pd.DataFrame, pd.DataFrame]:
    expr, p = parse_series("GSE56699")
    pmap = platform_map("GPL14951")
    expr = collapse(expr, pmap)

    # sample type: PB = pretreatment biopsy, SS = surgical specimen
    p["timepoint"] = np.where(p["sample type"].str.upper().str.strip() == "SS",
                              "post", "pre")
    p["tissue_type"] = np.where(p["timepoint"] == "post", "resection", "biopsy")
    p["patient"] = p["patient code"].astype(str).str.strip()

    # `df` shortens when a recurrence occurs and `dsf` does not, so `df` is the
    # disease-free interval and `dsf` the follow-up time for death
    p["rfs_months"] = _num(p["df"])
    p["rfs_event"] = _num(p["recurrence"])
    p["os_months"] = _num(p["dsf"])
    p["os_event"] = _num(p["death"])

    mandard = _num(p["mandard"])
    p["responder"] = np.where(mandard <= 2, 1.0,
                              np.where(mandard >= 3, 0.0, np.nan))
    cls = p["response 3 classes"].astype(str).str.upper().str.strip()
    p["responder_strict"] = np.where(cls == "CR", 1.0,
                                     np.where(cls == "RES", 0.0, np.nan))
    return expr, p


# ----------------------------------------------------------------- GSE190826

def ensembl_to_symbol() -> pd.Series:
    pm = pd.read_table(PROBEMAP)
    pm["ens"] = pm["id"].astype(str).str.split(".").str[0]
    return pm.drop_duplicates("ens").set_index("ens")["gene"]


def parse_gse190826() -> tuple[pd.DataFrame, pd.DataFrame]:
    files = sorted(glob.glob(os.path.join(COUNTS_DIR, "*.counts.txt.gz")))
    if not files:
        raise FileNotFoundError(f"no featureCounts files under {COUNTS_DIR}")
    counts, lengths = {}, None
    for f in files:
        gsm = os.path.basename(f).split("_")[0]
        d = pd.read_table(f, index_col=0)
        if lengths is None:
            lengths = d["Length"].astype(float)
        counts[gsm] = d.iloc[:, -1].astype(float)
    c = pd.DataFrame(counts)
    log(f"  GSE190826: {c.shape[1]} samples x {c.shape[0]:,} genes")

    # TPM: divide by gene length first, then normalise per sample
    rate = c.div(lengths.reindex(c.index) / 1000.0, axis=0)
    tpm = rate.div(rate.sum(axis=0), axis=1) * 1e6
    sym = ensembl_to_symbol().reindex(c.index.astype(str))
    tpm = tpm[sym.notna().to_numpy()]
    tpm.index = pd.Index(sym.dropna().to_numpy(), name="gene")
    tpm = np.log2(tpm + 1.0)
    v = tpm.var(axis=1).fillna(-np.inf).to_numpy()
    tpm = tpm.iloc[np.argsort(-v, kind="stable")]
    tpm = tpm[~tpm.index.duplicated(keep="first")].sort_index()

    p = _gse190826_meta().reindex(tpm.columns)
    return tpm, p


def _gse190826_meta() -> pd.DataFrame:
    """Sample annotation straight from the GEO SOFT record."""
    import re
    import urllib.request
    cache = os.path.join(RAW, "GSE190826_gsm.txt")
    if not os.path.exists(cache):
        url = ("https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?"
               "acc=GSE190826&targ=gsm&form=text&view=brief")
        with urllib.request.urlopen(url, timeout=180) as r:
            open(cache, "w").write(r.read().decode("utf-8", "ignore"))
    rows = []
    for s in open(cache, errors="ignore").read().split("^SAMPLE = ")[1:]:
        d = {"gsm": s.split("\n")[0].strip()}
        d["title"] = re.search(r"!Sample_title = ([^\n]+)", s).group(1).strip()
        for m in re.findall(r"!Sample_characteristics_ch1 = ([^\n]+)", s):
            if ":" in m:
                k, v = m.split(":", 1)
                d[k.strip().lower()] = v.strip()
        rows.append(d)
    p = pd.DataFrame(rows).set_index("gsm")
    p["timepoint"] = np.where(
        p["time"].str.contains("post", case=False), "post", "pre")
    p["tissue_type"] = np.where(p["timepoint"] == "post", "resection", "biopsy")
    p["patient"] = p["title"].str.extract(r"(\d+)$")[0]
    p["rfs_months"] = _num(p["disease free survival time (months)"])
    p["rfs_event"] = _num(p["disease free survival event"])
    p["responder"] = np.where(
        p["treatment response pcr vs. non-pcr"].str.lower() == "pcr", 1.0, 0.0)
    p["responder_strict"] = p["responder"]
    return p


def main() -> None:
    os.makedirs(PARSED, exist_ok=True)
    adj = pd.DataFrame(ADJUDICATION, columns=["gse", "n_samples", "verdict",
                                              "reason"])
    adj.to_csv(os.path.join(RESULTS_DIR, "R3-10_cohort_adjudication.csv"),
               index=False)
    log("adjudication of the six screening hits written")

    for gse, fn in (("GSE56699", parse_gse56699),
                    ("GSE190826", parse_gse190826)):
        log(f"=== {gse}")
        expr, p = fn()
        expr = expr.loc[:, [c for c in expr.columns if c in set(p.index)]]
        p = p.loc[expr.columns]
        expr.to_parquet(os.path.join(PARSED, f"{gse}_expr.parquet"))
        p.to_csv(os.path.join(PARSED, f"{gse}_pheno.csv"))

        post = p[p["timepoint"] == "post"]
        ev = post["rfs_event"].dropna()
        log(f"  {expr.shape[0]:,} genes x {expr.shape[1]} samples")
        log(f"  post-treatment samples {len(post)} "
            f"({post['patient'].nunique()} patients), "
            f"recurrence follow-up on {len(ev)}, events {int(ev.sum())}")
        if "os_event" in post:
            oe = post["os_event"].dropna()
            log(f"  death follow-up on {len(oe)}, events {int(oe.sum())}")
    log("done")


if __name__ == "__main__":
    main()
