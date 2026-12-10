"""R3-9 step B: turn the downloaded GEO series matrices into gene-level tables.

Each series matrix is probe-level and carries its phenotype only as free-text
`!Sample_characteristics_ch1` lines, so both halves need parsing:

  expression  probe -> gene symbol via the platform annotation, then the
              *maximum-variance* probe per symbol (the usual choice for arrays:
              averaging probes dilutes a real signal with dead probes)
  phenotype   every `key: value` characteristic becomes a column, then a
              per-series rule maps it onto the two variables the validation
              needs -- a binary responder flag and, where available, survival

Response harmonisation, decided per series from its own documentation:
  GSE35452   Responder / Non-responder as given
  GSE119409  sensitivity sensitive / resistant ("unknown" dropped)
  GSE145037  response to the crt: response / non-response
  GSE150082  response Good / Poor
  GSE133057  AJCC tumour regression score 0-1 = responder, 2-3 = non-responder
  GSE93375   Mandard TRG1-2 = responder, TRG3-5 = non-responder
  GSE94104   TRG (Dworak-style, 1 = good) 1-2 responder, 3-4 non-responder;
             biopsies and resections kept apart
  GSE87211   no per-patient regression grade; used for recurrence / survival only

Input:  <public_larc_dir>/<GSE>_series_matrix.txt.gz and
        <public_larc_dir>/platforms/<GPL> annotation files (downloaded from GEO)
Output: <public_larc_parsed_dir>/<GSE>_expr.parquet
        <public_larc_parsed_dir>/<GSE>_pheno.csv
"""

from __future__ import annotations

import glob
import gzip
import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import RESULTS_DIR  # noqa: E402
import config  # noqa: E402

RAW = config.path("public_larc_dir", must_exist=False)
PARSED = config.path("public_larc_parsed_dir", must_exist=False)
PLAT = os.path.join(RAW, "platforms")

SERIES_PLATFORM = {
    "GSE35452": "GPL570", "GSE119409": "GPL570", "GSE133057": "GPL6102",
    "GSE145037": "GPL28140", "GSE150082": "GPL13497", "GSE87211": "GPL13497",
    "GSE93375": "GPL15207", "GSE94104": "GPL14951",
}

SYMBOL_KEYS = ["gene symbol", "gene_symbol", "symbol", "ilmn_gene",
               "gene symbol 1", "genesymbol", "orf"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- platform


def _open(path: str):
    return gzip.open(path, "rt", errors="replace") if path.endswith(".gz") \
        else open(path, errors="replace")


def platform_map(gpl: str) -> pd.Series:
    """probe id -> gene symbol, from whichever annotation file we have."""
    cands = [os.path.join(PLAT, f"{gpl}.annot.gz"),
             os.path.join(PLAT, f"{gpl}_family.soft.gz"),
             os.path.join(PLAT, f"{gpl}_self.txt")]
    path = next(p for p in cands if os.path.exists(p))
    header, rows = None, []
    with _open(path) as fh:
        in_table = False
        for line in fh:
            if line.startswith("!platform_table_begin"):
                in_table = True
                continue
            if line.startswith("!platform_table_end"):
                break
            if not in_table:
                continue
            parts = line.rstrip("\n").split("\t")
            if header is None:
                header = [p.strip().lower() for p in parts]
                sym_i = next((header.index(k) for k in SYMBOL_KEYS
                              if k in header), None)
                if sym_i is None:
                    raise ValueError(f"{gpl}: no gene-symbol column in {header}")
                continue
            if len(parts) > sym_i:
                rows.append((parts[0], parts[sym_i]))
    m = pd.Series({p: s for p, s in rows})
    m = m[m.astype(str).str.len() > 0]
    # curated GEO annotations pack multiple symbols into one field
    m = m.astype(str).str.split("///").str[0].str.strip()
    m = m[(m != "") & (m.str.lower() != "nan")]
    log(f"  {gpl}: {len(m):,} probes with a symbol ({os.path.basename(path)})")
    return m


# ---------------------------------------------------------------- series


def parse_series(gse: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = os.path.join(RAW, f"{gse}_series_matrix.txt.gz")
    gsm, chars, titles = [], [], []
    with gzip.open(path, "rt", errors="replace") as fh:
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                break
            f = line.rstrip("\n").split("\t")
            key = f[0]
            vals = [v.strip('"') for v in f[1:]]
            if key == "!Sample_geo_accession":
                gsm = vals
            elif key == "!Sample_title":
                titles = vals
            elif key == "!Sample_characteristics_ch1":
                chars.append(vals)

    pheno = pd.DataFrame(index=pd.Index(gsm, name="gsm"))
    pheno["title"] = titles if len(titles) == len(gsm) else ""
    for row in chars:
        if len(row) != len(gsm):
            continue
        keys = [v.split(":", 1)[0].strip().lower() if ":" in v else ""
                for v in row]
        key = pd.Series(keys).value_counts().idxmax()
        if not key:
            continue
        col, i = key, 2
        while col in pheno.columns:
            col, i = f"{key}_{i}", i + 1
        pheno[col] = [v.split(":", 1)[1].strip() if ":" in v else np.nan
                      for v in row]

    expr = pd.read_table(path, comment="!", index_col=0, low_memory=False)
    expr = expr.loc[:, [c for c in expr.columns if c in set(gsm)]]
    expr = expr.apply(pd.to_numeric, errors="coerce")
    expr = expr.dropna(how="all")
    return expr, pheno


def collapse(expr: pd.DataFrame, pmap: pd.Series) -> pd.DataFrame:
    idx = expr.index.astype(str)
    sym = pmap.reindex(idx)
    keep = sym.notna().to_numpy()
    e = expr[keep].copy()
    e.index = pd.Index(sym[keep].to_numpy(), name="gene")
    if np.nanmax(e.to_numpy()) > 100:          # linear intensities
        e = np.log2(e.clip(lower=1))
        log("    log2-transformed (values exceeded 100)")
    # one probe per symbol: the most variable one, kept by stable sort so the
    # choice is reproducible when several probes tie
    v = e.var(axis=1).fillna(-np.inf).to_numpy()
    e = e.iloc[np.argsort(-v, kind="stable")]
    e = e[~e.index.duplicated(keep="first")]
    return e.sort_index()


# ---------------------------------------------------------------- response


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.extract(r"(-?\d+\.?\d*)")[0],
                         errors="coerce")


def harmonise(gse: str, p: pd.DataFrame) -> pd.DataFrame:
    p = p.copy()
    p["responder"] = np.nan
    p["tissue_type"] = "biopsy"

    def setr(mask_r, mask_nr):
        p.loc[mask_r, "responder"] = 1.0
        p.loc[mask_nr, "responder"] = 0.0

    low = {c: p[c].astype(str).str.lower() for c in p.columns}

    if gse == "GSE35452":
        c = low["response to preoperative chemoradiotherapy"]
        setr(c.str.startswith("responder"), c.str.startswith("non-responder"))
    elif gse == "GSE119409":
        c = low["sensitivity"]
        setr(c == "sensitive", c == "resistant")
    elif gse == "GSE145037":
        c = low["response to the crt"]
        setr(c == "response", c == "non-response")
    elif gse == "GSE150082":
        c = low["response"]
        setr(c == "good", c == "poor")
    elif gse == "GSE133057":
        s = _num(p["ajcc score"])
        setr(s <= 1, s >= 2)
        p["os_months"] = _num(p["overall survival (in days)"]) / 30.44
        p["os_event"] = _num(p["dead (1)/alive(0)"])
    elif gse == "GSE93375":
        s = _num(p["mandard's class"])
        setr(s <= 2, s >= 3)
        t = low["title"]
        p["compartment"] = np.where(t.str.contains("strom"), "stroma",
                                    np.where(t.str.contains("tum"), "tumour",
                                             "unknown"))
        p["tissue_type"] = np.where(t.str.contains("post|surg|resect"),
                                    "resection", "biopsy")
    elif gse == "GSE94104":
        s = _num(p["tumour regression grade"])
        setr(s <= 2, s >= 3)
        p["tissue_type"] = low["tissue type"]
    elif gse == "GSE87211":
        p["tissue_type"] = np.where(
            low["tissue"].str.contains("mucosa"), "mucosa", "tumour")
        # every patient in this series received preoperative RCT and the
        # profiled tumour is the pre-treatment biopsy (ypT0 cases still have
        # tumour expression data), so the surgical ypTN stage is a response
        # readout: pCR = ypT0 ypN0, everything else residual disease
        ypt, ypn = (_num(p["depth of invasion after rct"]),
                    _num(p["lymph node metastasis after rct"]))
        setr((ypt == 0) & (ypn == 0), (ypt > 0) | (ypn > 0))
        p["dfs_months"] = _num(p["disease free time (month)"])
        p["dfs_event"] = _num(p["cancer recurrance after surgery"])
        p["os_months"] = _num(p["survival time (month)"])
        p["os_event"] = _num(p["death due to tumor"])
        # a handful of negative disease-free times are data errors -> drop
        p.loc[p["dfs_months"] < 0, ["dfs_months", "dfs_event"]] = np.nan
    return p


def main() -> None:
    os.makedirs(PARSED, exist_ok=True)
    pmaps: dict[str, pd.Series] = {}
    summary = []
    for gse, gpl in SERIES_PLATFORM.items():
        if not os.path.exists(os.path.join(RAW, f"{gse}_series_matrix.txt.gz")):
            log(f"{gse}: series matrix missing, skipped")
            continue
        log(f"=== {gse} ({gpl})")
        if gpl not in pmaps:
            pmaps[gpl] = platform_map(gpl)
        expr, pheno = parse_series(gse)
        log(f"  probes {expr.shape[0]:,} x samples {expr.shape[1]}")
        e = collapse(expr, pmaps[gpl])
        p = harmonise(gse, pheno).loc[e.columns]
        e.to_parquet(os.path.join(PARSED, f"{gse}_expr.parquet"))
        p.to_csv(os.path.join(PARSED, f"{gse}_pheno.csv"))
        n_r = int((p["responder"] == 1).sum())
        n_nr = int((p["responder"] == 0).sum())
        log(f"  genes {e.shape[0]:,} | responder {n_r} / non-responder {n_nr}"
            f" | survival {'yes' if 'os_months' in p or 'dfs_months' in p else 'no'}")
        summary.append(dict(gse=gse, platform=gpl, n_samples=e.shape[1],
                            n_genes=e.shape[0], n_responder=n_r,
                            n_nonresponder=n_nr,
                            has_dfs=int("dfs_months" in p.columns),
                            has_os=int("os_months" in p.columns)))
    pd.DataFrame(summary).to_csv(
        os.path.join(RESULTS_DIR, "R3-9_datasets.csv"),
        index=False)
    log("done")


if __name__ == "__main__":
    main()
