"""R3-6 phase D: per-cell PhenoCycler marker intensities for every Xenium cell.

Reads each marker channel of the qptiff at the same working grid used for
registration, samples it at the mapped position of every Xenium cell (mean over a
small disc, so a residual misalignment of a few micrometres is tolerated), and
joins the result to the Xenium subcluster annotation.

Output: results/phenocycler_cell_intensities.parquet
        results/phenocycler_subcluster_summary.csv
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import scanpy as sc
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import (  # noqa: E402
    RESULTS_DIR, XENIUM_ANNOT_H5AD, harmonise_response,
)
import config  # noqa: E402

REG = config.path("registration_dir", must_exist=False)
WORK_UM = 2.0
DISC_UM = 6.0            # averaging disc diameter at the working resolution

MARKERS = ["DAPI", "SMA", "Collagen I", "Podoplanin", "IDO1",
           "Mac2/Galectin-3", "Vimentin", "CD68", "CD14", "CD163",
           "Pan-Cytokeratin", "EpCAM", "CD31", "CD3e", "CD45"]

# which Xenium samples can come from a given PhenoCycler region
def samples_for(region: str) -> list[str]:
    if region.endswith("_Pre_JustAfter"):
        pt = region.split("_")[0]
        return [f"{pt}_Pre", f"{pt}_JustAfter"]
    return [region]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    log("reading Xenium annotation")
    adata = sc.read_h5ad(XENIUM_ANNOT_H5AD, backed="r")
    obs = harmonise_response(adata.obs)
    adata.file.close()
    anno = obs[["Sample", "Patient", "Timepoint", "Response", "subcluster",
                "Cell_type_integrate"]].copy()
    anno.index = anno.index.astype(str)
    log(f"  {len(anno):,} annotated cells")

    frames = []
    for sdir in sorted(glob.glob(os.path.join(REG, "0*"))):
        slide = os.path.basename(sdir)
        meta = json.load(open(os.path.join(sdir, "meta.json")))
        cell_files = sorted(glob.glob(os.path.join(sdir, "cells_*.parquet")))
        if not cell_files:
            continue
        log(f"=== slide {slide}: {len(cell_files)} regions")

        cells = []
        for f in cell_files:
            region = os.path.basename(f)[6:-8]
            d = pd.read_parquet(f)
            d["region"] = region
            cells.append(d)
        cells = pd.concat(cells, ignore_index=True)
        log(f"  {len(cells):,} cells mapped")

        lvl = meta["pheno_level"]
        lvl_um = meta["pheno_level_um"]
        H, W = meta["pheno_dapi_shape"]
        chans = meta["channels"]
        scale = lvl_um / WORK_UM
        ksize = max(int(round(DISC_UM / WORK_UM)) | 1, 3)

        xi = np.clip(np.rint(cells["pheno_x_work"].to_numpy()).astype(int), 0, W - 1)
        yi = np.clip(np.rint(cells["pheno_y_work"].to_numpy()).astype(int), 0, H - 1)

        tf = tifffile.TiffFile(meta["qptiff"])
        series = tf.series[0]
        for marker in MARKERS:
            if marker not in chans:
                log(f"  {marker}: not on this panel")
                continue
            ci = chans.index(marker)
            a = series.levels[lvl].asarray(key=ci)
            a = cv2.resize(a.astype(np.float32), (W, H),
                           interpolation=cv2.INTER_AREA)
            a = cv2.blur(a, (ksize, ksize))
            cells[marker] = a[yi, xi]
            del a
            log(f"  {marker}: sampled")
        tf.close()

        # join the Xenium annotation
        keys = []
        for region, sub in cells.groupby("region", observed=True):
            cand = samples_for(region)
            idx = pd.Index(sub["cell_id"].astype(str))
            hit = pd.Series(index=sub.index, dtype=object)
            for s in cand:
                probe = pd.Index(idx + "_" + s)
                found = probe.isin(anno.index)
                hit[sub.index[found & hit.isna().to_numpy()]] = s
            keys.append(hit)
        cells["Sample"] = pd.concat(keys).reindex(cells.index)
        cells = cells[cells["Sample"].notna()].copy()
        cells["anno_key"] = cells["cell_id"].astype(str) + "_" + cells["Sample"]
        j = anno.reindex(cells["anno_key"])
        for c in ["Patient", "Timepoint", "Response", "subcluster",
                  "Cell_type_integrate"]:
            cells[c] = j[c].to_numpy()
        cells["slide"] = slide
        log(f"  {len(cells):,} cells joined to the annotation")
        frames.append(cells)

    out = pd.concat(frames, ignore_index=True)
    keep = [c for c in out.columns if c not in ("anno_key",)]
    out[keep].to_parquet(
        os.path.join(RESULTS_DIR, "phenocycler_cell_intensities.parquet"),
        index=False)
    log(f"wrote per-cell table: {out.shape}")

    present = [m for m in MARKERS if m in out.columns]
    summ = (out.groupby(["Sample", "subcluster"], observed=True)[present]
            .mean().reset_index())
    n = (out.groupby(["Sample", "subcluster"], observed=True)
         .size().rename("n_cells").reset_index())
    summ = summ.merge(n, on=["Sample", "subcluster"])
    summ.to_csv(os.path.join(RESULTS_DIR,
                             "phenocycler_subcluster_summary.csv"), index=False)
    log(f"wrote subcluster summary: {summ.shape}")


if __name__ == "__main__":
    main()
