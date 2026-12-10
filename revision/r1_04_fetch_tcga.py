"""Fetch TCGA colorectal (PanCancer Atlas) expression + survival from cBioPortal.

Used for R1-4 / R3-9: a multi-gene POSTN+ CAF signature compared with POSTN
alone in bulk data.

Writes results/tcga_coadread_expression.csv and tcga_coadread_clinical.csv.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import RESULTS_DIR  # noqa: E402

API = "https://www.cbioportal.org/api"
STUDY = "coadread_tcga_pan_can_atlas_2018"
PROFILE = f"{STUDY}_rna_seq_v2_mrna"
SAMPLE_LIST = f"{STUDY}_rna_seq_v2_mrna"

# genes: POSTN+ CAF signature, plus pan-CAF and pCR-CAF references
EXTRA = ["POSTN", "PDPN", "ACTA2", "DCN", "LUM", "COL1A1", "PDGFRA", "PDGFRB",
         "PI16", "SFRP1", "CXCL12", "WNT5A", "EPCAM", "PTPRC", "VIM"]


def post(path: str, payload) -> list:
    req = urllib.request.Request(
        f"{API}{path}", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST")
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def get(path: str) -> list:
    with urllib.request.urlopen(f"{API}{path}", timeout=300) as r:
        return json.load(r)


def main() -> None:
    sig_path = os.path.join(RESULTS_DIR, "postn_caf_signature.txt")
    signature = [g.strip() for g in open(sig_path) if g.strip()]
    genes = sorted(set(signature) | set(EXTRA))
    print(f"{len(genes)} genes requested")

    info = post("/genes/fetch?geneIdType=HUGO_GENE_SYMBOL", genes)
    sym2id = {g["hugoGeneSymbol"]: g["entrezGeneId"] for g in info}
    missing = set(genes) - set(sym2id)
    if missing:
        print("not found in cBioPortal:", sorted(missing))

    data = post(
        f"/molecular-profiles/{PROFILE}/molecular-data/fetch?projection=SUMMARY",
        {"entrezGeneIds": list(sym2id.values()), "sampleListId": SAMPLE_LIST})
    print(f"{len(data):,} expression values")

    id2sym = {v: k for k, v in sym2id.items()}
    expr = pd.DataFrame([
        {"sampleId": d["sampleId"], "patientId": d["patientId"],
         "gene": id2sym[d["entrezGeneId"]], "value": d["value"]}
        for d in data if d.get("value") is not None])
    expr = expr.pivot_table(index=["patientId", "sampleId"], columns="gene",
                            values="value")
    expr.to_csv(os.path.join(RESULTS_DIR, "tcga_coadread_expression.csv"))
    print("expression matrix:", expr.shape)

    clin = get(f"/studies/{STUDY}/clinical-data?clinicalDataType=PATIENT"
               "&projection=SUMMARY&pageSize=100000")
    cdf = pd.DataFrame(clin).pivot_table(
        index="patientId", columns="clinicalAttributeId", values="value",
        aggfunc="first")
    keep = [c for c in ["OS_MONTHS", "OS_STATUS", "DFS_MONTHS", "DFS_STATUS",
                        "PFS_MONTHS", "PFS_STATUS", "AJCC_PATHOLOGIC_TUMOR_STAGE",
                        "SEX", "AGE", "CANCER_TYPE_ACRONYM",
                        "SUBTYPE", "RADIATION_THERAPY"] if c in cdf.columns]
    cdf = cdf[keep]
    cdf.to_csv(os.path.join(RESULTS_DIR, "tcga_coadread_clinical.csv"))
    print("clinical:", cdf.shape, "columns:", keep)


if __name__ == "__main__":
    main()
