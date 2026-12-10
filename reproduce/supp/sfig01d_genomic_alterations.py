#!/usr/bin/env python3
"""Supplementary Fig. 1d - UMAP of the tumor cells coloured by the KRAS, PIK3CA and mismatch-
repair (IHC) status of the patient.

Source notebook : 20250214_BICRC_integrate.ipynb, section "concordance to the genomic
                  alteration", cells 107-113 (0-based cell index); tumor object of cell 66
Environment     : envs/deep  (scanpy 1.10.4, pandas 2.2.3)
Inputs (config) : xenium_tumor_h5ad (obs and obsm['X_umap'])
                  exome_txt  per-patient table with the columns ID (Pt-1 ... Pt-24), RAS,
                             PIK3CA and "MMR (IHC)"; "-" = not determined
Outputs         : <out_dir>/supp/sfig01/sfig01d_genomic_alterations.png
                  <out_dir>/summary/sfig01d.json   (categories shown, number of cells)
Run time        : 10 s, peak memory 1.1 GB (measured)

The per-patient values are read from the table and merged into obs by patient (cell 108);
nothing is typed into the code.  "-" becomes missing (cell 111) and is drawn by scanpy as
"NA" in light grey; the categories are set from the values that occur (cell 112).

State of the cells.  Cells 111-112 ran after a plotting cell (execution counts 53 -> 61 -> 68;
cell 111's stored warning shows categorical columns): scanpy converts string columns of obs
to categoricals at the first plotting call after the merge, so the three columns are
categorical with alphabetically ordered categories when cells 111-112 run.  The script
reproduces this with adata.strings_to_categoricals() between cells 110 and 111.  Cell 113 is
the published panel (all time points); cells 114 and 115 are the resection-only and
pre-treatment-only versions.  Figure style of that session: cell 77
(sc.set_figure_params(scanpy=True, fontsize=12); the stored figure is 1248 x 320 px = 80 dpi).

The panel titles of the published figure (KRAS, PIK3CA, MMR (IHC)) were set in the figure
file; the cell prints the column names (RAS, PIK3CA_, MMR (IHC)).

Only obs and the embedding are read (cell 66 calls ad.read_h5ad).
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _supp_common as S  # noqa: E402
from _supp_common import C, config  # noqa: E402

C.use_agg()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402


def main():
    t0 = time.time()
    outdir = config.out_dir("supp", "sfig01")

    # cell 66
    adata_high_filtered_tumor = S.umap_adata(config.path("xenium_tumor_h5ad"), ["Patient", "Timepoint"])

    # cell 107
    df_kras = pd.read_table(config.path("exome_txt"))

    # cell 108
    adata_high_filtered_tumor.obs = pd.merge(
        adata_high_filtered_tumor.obs,
        df_kras,
        left_on="Patient", right_on="ID", how="left"
    )

    # cell 110
    adata_high_filtered_tumor.obs["PIK3CA_"] = adata_high_filtered_tumor.obs["PIK3CA"]

    # state of the session before cells 111-112 (see the docstring)
    adata_high_filtered_tumor.strings_to_categoricals()

    # cell 111
    adata_high_filtered_tumor.obs["PIK3CA_"] = adata_high_filtered_tumor.obs["PIK3CA_"].replace("-", np.nan)
    adata_high_filtered_tumor.obs["RAS"] = adata_high_filtered_tumor.obs["RAS"].replace("-", np.nan)
    adata_high_filtered_tumor.obs["MMR (IHC)"] = adata_high_filtered_tumor.obs["MMR (IHC)"].replace("-", np.nan)

    # cell 112
    adata_high_filtered_tumor.obs["PIK3CA_"] = pd.Categorical(
        adata_high_filtered_tumor.obs["PIK3CA_"],
        categories=adata_high_filtered_tumor.obs["PIK3CA_"].unique().dropna()
    )
    adata_high_filtered_tumor.obs["RAS"] = pd.Categorical(
        adata_high_filtered_tumor.obs["RAS"],
        categories=adata_high_filtered_tumor.obs["RAS"].unique().dropna()
    )
    adata_high_filtered_tumor.obs["MMR (IHC)"] = pd.Categorical(
        adata_high_filtered_tumor.obs["MMR (IHC)"],
        categories=adata_high_filtered_tumor.obs["MMR (IHC)"].unique().dropna()
    )

    # cell 113
    sc.set_figure_params(scanpy=True, fontsize=12)
    fig = sc.pl.umap(
        adata_high_filtered_tumor,
        color=["RAS", "PIK3CA_", 'MMR (IHC)', ],
        palette=sc.pl.palettes.default_20, wspace=0.3,
        size=1, alpha=1,
        return_fig=True,
    )
    C.savefig(outdir, "sfig01d_genomic_alterations", fig, dpi=300, formats=("png",))

    obs = adata_high_filtered_tumor.obs
    S.write_summary("sfig01d", {
        "n_cells": int(adata_high_filtered_tumor.n_obs),
        "n_patients": int(obs["Patient"].nunique()),
        "categories": {c: list(obs[c].cat.categories) for c in ["RAS", "PIK3CA_", "MMR (IHC)"]},
    }, t0)


if __name__ == "__main__":
    main()
