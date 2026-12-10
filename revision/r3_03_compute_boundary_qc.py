"""R3-3: are the boundary populations segmentation artefacts?

The epithelial-CAF and CAF-myeloid "boundary" clusters express mixed markers,
which can arise from segmentation error, transcript diffusion or cell overlap.
This script quantifies that directly: for every subcluster it
reports lineage marker scores, the fraction of cells that are double-positive for
two lineages, and the transcript/gene counts (doublets and merged segments carry
more transcripts than single cells).

Output: xenium_boundary_qc.csv
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
import scanpy as sc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import (  # noqa: E402
    RESULTS_DIR, XENIUM_ANNOT_H5AD, harmonise_response,
)

# Marker sets restricted to genes present on this 5,001-gene panel.  Note that
# the panel does not carry COL1A1/COL1A2/DCN/LUM/ACTA2/VIM/PTPRC/KRT8/CD3D, so
# the canonical lineage markers below are the available substitutes.
LINEAGE = {
    "epithelial": ["EPCAM", "CDH1", "CLDN7", "KRT20", "CDX2"],
    "fibroblast": ["PDGFRA", "PDGFRB", "FAP", "THY1", "PDPN", "COL5A1",
                   "COL5A2", "FBLN2", "CDH11"],
    "myeloid": ["CD68", "CD14", "ITGAM", "CSF1R", "MRC1", "MSR1", "CD163",
                "ITGAX", "CYBB"],
    "tcell": ["CD3E", "CD2", "CD8A", "CD28", "LCK", "ZAP70", "CD247", "ITK",
              "CD5", "CD6"],
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    log("loading annotated Xenium object")
    adata = sc.read_h5ad(XENIUM_ANNOT_H5AD)
    adata.obs = harmonise_response(adata.obs)
    log(f"{adata.shape}")

    present = {k: [g for g in v if g in adata.var_names] for k, v in LINEAGE.items()}
    for k, v in present.items():
        log(f"  {k}: {v}")

    for k, genes in present.items():
        sc.tl.score_genes(adata, genes, score_name=f"score_{k}", random_state=0)

    obs = adata.obs
    # thresholds from the unambiguous populations of each lineage
    ct = obs["Cell_type_integrate"].astype(str)
    thr = {
        "epithelial": obs.loc[ct == "Tumor", "score_epithelial"].quantile(0.5),
        "fibroblast": obs.loc[ct == "CAF", "score_fibroblast"].quantile(0.5),
        "myeloid": obs.loc[ct == "Myeloid", "score_myeloid"].quantile(0.5),
        "tcell": obs.loc[ct == "T cell", "score_tcell"].quantile(0.5),
    }
    log(f"lineage thresholds (median of the pure population): "
        f"{ {k: round(float(v), 3) for k, v in thr.items()} }")

    pos = pd.DataFrame({k: obs[f"score_{k}"] > v for k, v in thr.items()},
                       index=obs.index)
    obs["n_lineages_positive"] = pos.sum(axis=1)
    obs["epi_and_fib"] = pos["epithelial"] & pos["fibroblast"]
    obs["fib_and_mye"] = pos["fibroblast"] & pos["myeloid"]

    agg = obs.groupby("subcluster", observed=True).agg(
        n_cells=("total_counts", "size"),
        total_counts=("total_counts", "mean"),
        n_genes=("n_genes_by_counts", "mean"),
        score_epithelial=("score_epithelial", "mean"),
        score_fibroblast=("score_fibroblast", "mean"),
        score_myeloid=("score_myeloid", "mean"),
        score_tcell=("score_tcell", "mean"),
        frac_multi_lineage=("n_lineages_positive", lambda s: float((s >= 2).mean())),
        frac_epi_and_fib=("epi_and_fib", "mean"),
        frac_fib_and_mye=("fib_and_mye", "mean"),
    )
    agg["is_boundary"] = agg.index.str.contains("boundary")
    agg = agg.sort_values("frac_multi_lineage", ascending=False)
    out = os.path.join(RESULTS_DIR, "xenium_boundary_qc.csv")
    agg.to_csv(out)
    pd.set_option("display.width", 240)
    print(agg.round(3).to_string())
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
