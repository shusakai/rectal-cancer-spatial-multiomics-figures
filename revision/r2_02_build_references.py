"""R2-2: build public CRC scRNA-seq reference objects for label transfer.

The references are used to relate the Xenium CAF and myeloid subclusters to
published CAF subtypes and macrophage programmes (R2-2).

References
----------
Pelka et al. 2021 Cell (GSE178341)   fine-grained CAF subtypes
    cS26 Myofibro, cS27 CXCL14+ CAF, cS28 GREM1+ CAF, cS29 MMP3+ CAF,
    cS30/31 CAF Fibro-like, cS21-25 Fibro subsets
Lee et al. 2020 Nat Genet (GSE132465 SMC, GSE144735 KUL3)
    Myofibroblasts, Stromal 1/2/3, and the SPP1+ / Pro-inflammatory macrophage
    split

Only the stromal and myeloid compartments are retained, and only genes present on
the 5,001-gene Xenium panel, which is what the query data can contribute.

Outputs (in the directory of config key `public_crc_scrna_dir`):
    ref_pelka2021.h5ad, ref_lee2020.h5ad
"""

from __future__ import annotations

import gzip
import os
import sys
import time

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import XENIUM_ANNOT_H5AD  # noqa: E402
import config  # noqa: E402

PUB = config.path("public_crc_scrna_dir", must_exist=False)
PELKA_H5 = os.path.join(PUB, "GSE178341_crc10x_full_c295v4_submit.h5")
PELKA_CLUSTER = os.path.join(
    PUB, "GSE178341_crc10x_full_c295v4_submit_cluster.csv.gz")
LEE = [
    ("SMC", os.path.join(PUB, "GSE132465_GEO_processed_CRC_10X_cell_annotation.txt.gz"),
     os.path.join(PUB, "GSE132465_GEO_processed_CRC_10X_raw_UMI_count_matrix.txt.gz")),
    ("KUL3", os.path.join(PUB, "GSE144735_processed_KUL3_CRC_10X_annotation.txt.gz"),
     os.path.join(PUB, "GSE144735_processed_KUL3_CRC_10X_raw_UMI_count_matrix.txt.gz")),
]

KEEP_COMPARTMENTS_PELKA = {"Strom", "Myeloid"}
KEEP_CELLTYPES_LEE = {"Stromal cells", "Myeloids"}
BLOCK = 20000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def panel_genes() -> pd.Index:
    with h5py.File(XENIUM_ANNOT_H5AD, "r") as f:
        return pd.Index([x.decode() for x in f["var"]["_index"][:]])


def build_pelka(panel: pd.Index) -> ad.AnnData:
    log("reading Pelka cluster annotation")
    cl = pd.read_csv(PELKA_CLUSTER)
    cl = cl.set_index(cl.columns[0])
    keep_cells = cl.index[cl["clTopLevel"].isin(KEEP_COMPARTMENTS_PELKA)]
    log(f"  {len(keep_cells):,} stromal/myeloid cells of {len(cl):,}")

    with h5py.File(PELKA_H5, "r") as f:
        m = f["matrix"]
        barcodes = np.array([b.decode() for b in m["barcodes"][:]])
        gene_names = np.array([b.decode() for b in m["features"]["name"][:]])
        indptr = m["indptr"][:]
        n_genes = int(m["shape"][0])

        gene_keep = np.where(pd.Index(gene_names).isin(panel))[0]
        gene_map = -np.ones(n_genes, dtype=np.int64)
        gene_map[gene_keep] = np.arange(len(gene_keep))
        log(f"  {len(gene_keep):,} of {len(panel):,} panel genes present")

        cell_keep = np.where(pd.Index(barcodes).isin(set(keep_cells)))[0]
        log(f"  reading {len(cell_keep):,} cells in blocks of {BLOCK}")

        rows, cols, vals = [], [], []
        pos_of = {c: i for i, c in enumerate(cell_keep)}
        for start in range(0, len(cell_keep), BLOCK):
            block = cell_keep[start:start + BLOCK]
            lo, hi = indptr[block[0]], indptr[block[-1] + 1]
            data = m["data"][lo:hi]
            idx = m["indices"][lo:hi]
            for c in block:
                a, b = indptr[c] - lo, indptr[c + 1] - lo
                gi = idx[a:b]
                sel = gene_map[gi] >= 0
                if not sel.any():
                    continue
                rows.append(np.full(int(sel.sum()), pos_of[c], dtype=np.int32))
                cols.append(gene_map[gi[sel]].astype(np.int32))
                vals.append(data[a:b][sel].astype(np.float32))
            log(f"    {min(start + BLOCK, len(cell_keep)):,}/{len(cell_keep):,}")

        X = sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(len(cell_keep), len(gene_keep)))

    obs = cl.loc[barcodes[cell_keep]].copy()
    obs["dataset"] = "Pelka2021"
    obs["compartment"] = obs["clTopLevel"].astype(str)
    obs["subtype"] = obs["cl295v11SubFull"].astype(str)
    # the first column (sampleID) became the index; batchID identifies the run
    obs["sample"] = obs["batchID"].astype(str)
    out = ad.AnnData(X=X, obs=obs,
                     var=pd.DataFrame(index=pd.Index(gene_names[gene_keep])))
    out.var_names_make_unique()
    log(f"  Pelka reference: {out.shape}")
    return out


def build_lee(panel: pd.Index) -> ad.AnnData:
    parts = []
    for name, anno_path, mat_path in LEE:
        log(f"reading Lee {name} annotation")
        anno = pd.read_table(anno_path, index_col=0)
        keep = anno.index[anno["Cell_type"].isin(KEEP_CELLTYPES_LEE)]
        log(f"  {len(keep):,} stromal/myeloid cells of {len(anno):,}")

        with gzip.open(mat_path, "rt") as fh:
            header = fh.readline().rstrip("\n").split("\t")
        cells = header[1:]
        usecols = [header[0]] + [c for c in cells if c in set(keep)]
        log(f"  parsing matrix with {len(usecols) - 1:,} columns")
        # dtype must exclude the gene-name index column
        df = pd.read_table(mat_path, usecols=usecols, index_col=0,
                           dtype={c: np.float32 for c in usecols[1:]})
        df = df.loc[df.index.isin(panel)]
        log(f"  {df.shape[0]:,} panel genes x {df.shape[1]:,} cells")

        a = ad.AnnData(X=sp.csr_matrix(df.to_numpy().T),
                       obs=anno.loc[df.columns].copy(),
                       var=pd.DataFrame(index=df.index))
        a.obs["dataset"] = f"Lee2020_{name}"
        a.obs["compartment"] = a.obs["Cell_type"].map(
            {"Stromal cells": "Strom", "Myeloids": "Myeloid"})
        a.obs["subtype"] = a.obs["Cell_subtype"].astype(str)
        a.obs["sample"] = a.obs["Sample"].astype(str)
        parts.append(a)
        del df

    out = ad.concat(parts, join="outer", fill_value=0)
    out.obs_names_make_unique()
    log(f"  Lee reference: {out.shape}")
    return out


def main() -> None:
    panel = panel_genes()
    log(f"Xenium panel: {len(panel):,} genes")

    lee_path = os.path.join(PUB, "ref_lee2020.h5ad")
    if os.path.exists(lee_path):
        log(f"reusing existing {lee_path}")
    else:
        lee = build_lee(panel)
        lee.write(lee_path)
        print(lee.obs.groupby(["compartment", "subtype"], observed=True)
              .size().to_string())
        del lee

    pelka = build_pelka(panel)
    pelka.write(os.path.join(PUB, "ref_pelka2021.h5ad"))
    print(pelka.obs.groupby(["compartment", "subtype"], observed=True)
          .size().to_string())
    log("done")


if __name__ == "__main__":
    main()
