"""R3-6 phase C: VALIS refinement and mapping of Xenium cells into PhenoCycler space.

For every section, the crop located in phase B is refined with VALIS (rigid +
non-rigid) against the Xenium DAPI image, and every Xenium cell centroid is then
mapped into PhenoCycler pixel coordinates so that phase D can read marker
intensities at those positions.

Coordinate chain
----------------
    Xenium cell (um)
      -> Xenium work image px            (/ 2 um per px)
      -> rotated Xenium work image px    (rotation found in phase B)
      -> PhenoCycler crop px             (VALIS warp_xy_from_to)
      -> PhenoCycler work image px       (+ crop origin)
      -> PhenoCycler level-0 px          (x 2 / 0.5058)

Output: <registration_dir>/<slide>/cells_<region>.parquet
        columns cell_id, x_um, y_um, pheno_x_work, pheno_y_work, in_bounds
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import time

import cv2
import numpy as np
import pandas as pd
import tifffile

# path registry at the repository root (config.py / paths.example.yml)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

REG = config.path("registration_dir", must_exist=False)
VALIS_WORK = os.path.join(REG, "_valis")
WORK_UM = 2.0
PHENO_L0_UM = 0.5058
MICRON_PER_XENIUM_PX = 0.2125


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rotate_keep(img: np.ndarray, angle: float):
    """Rotate about the image centre, expanding the canvas; returns (img, M)."""
    h, w = img.shape[:2]
    c = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(c, angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - c[0]
    M[1, 2] += nh / 2 - c[1]
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR), M


def register_region(slide: str, region: str, meta: dict, loc: dict,
                    force: bool = False) -> str | None:
    sdir = os.path.join(REG, slide)
    out_f = os.path.join(sdir, f"cells_{region}.parquet")
    if os.path.exists(out_f) and not force:
        log(f"  {region}: already done")
        return out_f

    from valis import registration

    info = meta["regions"][region]
    xen = tifffile.imread(info["xen_tif"])
    xen_rot, M = rotate_keep(xen, loc["angle"])

    ph = tifffile.imread(os.path.join(sdir, "pheno_dapi.tif"))
    x0, y0, x1, y1 = loc["box_work_xyxy"]
    crop = ph[y0:y1, x0:x1]
    del ph

    work = os.path.join(VALIS_WORK, f"{slide}__{region}")
    src = os.path.join(work, "src")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(src, exist_ok=True)
    tifffile.imwrite(os.path.join(src, "A_xenium.tiff"), xen_rot)
    tifffile.imwrite(os.path.join(src, "B_phenocycler.tiff"), crop)

    log(f"  {region}: VALIS on xenium {xen_rot.shape} vs pheno crop {crop.shape}")
    registrar = registration.Valis(
        src, os.path.join(work, "out"),
        reference_img_f="A_xenium.tiff", align_to_reference=True,
        imgs_ordered=True, crop="reference")
    registrar.register()

    xen_slide = registrar.get_slide("A_xenium.tiff")
    ph_slide = registrar.get_slide("B_phenocycler.tiff")

    # ---- QC: warp the PhenoCycler crop into Xenium space and score the overlap
    ph_warped = ph_slide.warp_img(crop.astype(np.uint8))
    h = min(ph_warped.shape[0], xen_rot.shape[0])
    w = min(ph_warped.shape[1], xen_rot.shape[1])
    a1 = xen_rot[:h, :w].astype(np.float32)
    a2 = ph_warped[:h, :w].astype(np.float32)
    m1, m2 = a1 > np.percentile(a1, 60), a2 > np.percentile(a2, 60)
    dice = 2 * (m1 & m2).sum() / max(m1.sum() + m2.sum(), 1)
    r = float(np.corrcoef(a1.ravel(), a2.ravel())[0, 1])
    log(f"  {region}: QC dice={dice:.3f} pearson={r:.3f}")

    qc = np.zeros((h, w, 3), dtype=np.uint8)
    qc[..., 0] = cv2.normalize(a1, None, 0, 255, cv2.NORM_MINMAX)
    qc[..., 1] = cv2.normalize(a2, None, 0, 255, cv2.NORM_MINMAX)
    step = max(1, max(h, w) // 1200)
    cv2.imwrite(os.path.join(sdir, f"qc_valis_{region}.jpg"),
                cv2.cvtColor(qc[::step, ::step], cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 88])

    # ---- Xenium cell centroids
    cells = pd.read_parquet(os.path.join(info["xenium_dir"], "cells.parquet"),
                            columns=["cell_id", "x_centroid", "y_centroid"])
    xy_px = cells[["x_centroid", "y_centroid"]].to_numpy(float) / WORK_UM
    ones = np.ones((len(xy_px), 1))
    xy_rot = (np.c_[xy_px, ones] @ M.T)          # apply the phase-B rotation

    warped = xen_slide.warp_xy_from_to(xy_rot, ph_slide)
    out = pd.DataFrame({
        "cell_id": cells["cell_id"].to_numpy(),
        "x_um": cells["x_centroid"].to_numpy(),
        "y_um": cells["y_centroid"].to_numpy(),
        "pheno_x_work": warped[:, 0] + x0,
        "pheno_y_work": warped[:, 1] + y0,
    })
    out["in_bounds"] = ((warped[:, 0] >= 0) & (warped[:, 0] < crop.shape[1]) &
                        (warped[:, 1] >= 0) & (warped[:, 1] < crop.shape[0]))
    out.attrs = {}
    out["qc_dice"] = dice
    out["qc_pearson"] = r
    out.to_parquet(out_f, index=False)
    log(f"  {region}: {len(out):,} cells, {100 * out['in_bounds'].mean():.1f}% "
        f"inside the PhenoCycler crop -> {out_f}")

    shutil.rmtree(work, ignore_errors=True)
    return out_f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slides", nargs="*", default=None)
    ap.add_argument("--regions", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    os.makedirs(VALIS_WORK, exist_ok=True)
    n = 0
    for sdir in sorted(glob.glob(os.path.join(REG, "0*"))):
        slide = os.path.basename(sdir)
        if a.slides and slide not in a.slides:
            continue
        meta = json.load(open(os.path.join(sdir, "meta.json")))
        loc = json.load(open(os.path.join(sdir, "locate.json")))
        log(f"=== slide {slide}")
        for region, r in loc.items():
            if a.regions and region not in a.regions:
                continue
            try:
                register_region(slide, region, meta, r, force=a.force)
            except Exception as exc:  # noqa: BLE001
                log(f"  {region}: FAILED {type(exc).__name__}: {exc}")
            n += 1
            if a.limit and n >= a.limit:
                log("limit reached")
                _shutdown()
                return
    _shutdown()
    log("done")


def _shutdown() -> None:
    try:
        from valis import registration
        registration.kill_jvm()
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    main()
