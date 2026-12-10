"""R3-6: correct the residual rigid offset left by the whole-section registration.

The section-level VALIS registration is computed at 2 um/px, which leaves a
sub-pixel to ~1.5-pixel bias -- about 3 um -- in the mapped cell positions.  A
diagnostic on one ROI showed this bias is a pure translation: the optimal shift
was identical for tumour, CAF, myeloid and T cells, so it is not a cell-type or
segmentation effect.  Re-running VALIS on the ROI alone did *not* fix it (the
smaller field gives the feature matcher less context and it drifted further).

The fix estimated here is the translation itself: for every section, the shift
that maximises PhenoCycler DAPI sampled at the Xenium cell centroids, searched at
sub-pixel resolution on the 1 um/px pyramid level with bilinear interpolation and
thousands of cells per section.

Output: <slide>/shift.json and updated cells_<region>.parquet
        (pheno_x_work / pheno_y_work corrected; *_uncorrected kept)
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
import tifffile
import zarr
from scipy.ndimage import map_coordinates

# path registry at the repository root (config.py / paths.example.yml)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

REG = config.path("registration_dir", must_exist=False)
WORK_UM = 2.0
SEARCH_UM = 8.0
COARSE_STEP = 1.0
FINE_STEP = 0.125
MAX_CELLS = 20000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sample(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    """Bilinear mean of `img` at float positions.

    `scipy.ndimage.map_coordinates` is used rather than `cv2.remap`, which caps
    the map size at SHRT_MAX and cannot take tens of thousands of points.
    """
    return float(map_coordinates(img, np.vstack([y, x]), order=1,
                                 mode="nearest").mean())


def best_shift(img: np.ndarray, x: np.ndarray, y: np.ndarray,
               um_per_px: float) -> tuple[float, float, float, float]:
    def score(dx: float, dy: float) -> float:
        return sample(img, x + dx / um_per_px, y + dy / um_per_px)

    base = score(0.0, 0.0)
    best = (base, 0.0, 0.0)
    for step, span, centre in ((COARSE_STEP, SEARCH_UM, (0.0, 0.0)),
                               (FINE_STEP, COARSE_STEP, None)):
        c = centre if centre is not None else (best[1], best[2])
        rng = np.arange(-span, span + 1e-9, step)
        for dy in rng:
            for dx in rng:
                v = score(c[0] + dx, c[1] + dy)
                if v > best[0]:
                    best = (v, c[0] + dx, c[1] + dy)
    return best[1], best[2], base, best[0]


def main() -> None:
    rng = np.random.default_rng(0)
    for sdir in sorted(glob.glob(os.path.join(REG, "0*"))):
        slide = os.path.basename(sdir)
        meta = json.load(open(os.path.join(sdir, "meta.json")))
        lvl, lvl_um = meta["pheno_level"], meta["pheno_level_um"]
        log(f"=== slide {slide}: reading DAPI at level {lvl} "
            f"({lvl_um:.3f} µm/px)")
        with tifffile.TiffFile(meta["qptiff"]) as tf:
            z = zarr.open(tf.series[0].aszarr(level=lvl), mode="r")
            dapi = np.asarray(z[meta["channels"].index("DAPI")]).astype(np.float32)

        shifts = {}
        for f in sorted(glob.glob(os.path.join(sdir, "cells_*.parquet"))):
            region = os.path.basename(f)[6:-8]
            d = pd.read_parquet(f)
            if "pheno_x_work_uncorrected" in d.columns:      # already corrected
                d["pheno_x_work"] = d["pheno_x_work_uncorrected"]
                d["pheno_y_work"] = d["pheno_y_work_uncorrected"]
            k = WORK_UM / lvl_um
            idx = (rng.choice(len(d), MAX_CELLS, replace=False)
                   if len(d) > MAX_CELLS else np.arange(len(d)))
            x = d["pheno_x_work"].to_numpy()[idx] * k
            y = d["pheno_y_work"].to_numpy()[idx] * k
            dx, dy, s0, s1 = best_shift(dapi, x, y, lvl_um)
            shifts[region] = dict(dx_um=dx, dy_um=dy, score_before=s0,
                                  score_after=s1,
                                  gain_pct=100 * (s1 / max(s0, 1e-9) - 1),
                                  n_cells_used=int(len(idx)))
            log(f"  {region:22s} shift ({dx:+.2f}, {dy:+.2f}) µm  "
                f"DAPI {s0:.0f} -> {s1:.0f}  (+{shifts[region]['gain_pct']:.1f}%)")

            d["pheno_x_work_uncorrected"] = d["pheno_x_work"]
            d["pheno_y_work_uncorrected"] = d["pheno_y_work"]
            d["pheno_x_work"] = d["pheno_x_work"] + dx / WORK_UM
            d["pheno_y_work"] = d["pheno_y_work"] + dy / WORK_UM
            d.to_parquet(f, index=False)

        json.dump(shifts, open(os.path.join(sdir, "shift.json"), "w"), indent=2)
        del dapi
    log("done — re-run r3_06d_quantify.py to resample the markers")


if __name__ == "__main__":
    main()
