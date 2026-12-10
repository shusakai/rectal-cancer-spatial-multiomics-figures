"""R3-6: high-resolution VALIS refinement of a single ROI.

The whole-section registration (phase C) runs at 2 um/px, which leaves a residual
local error of a few micrometres.  For a figure panel that is shown at cell scale
this is visible.  Here the ROI alone is re-registered at 0.5 um/px, i.e. four
times finer, and the improvement is measured rather than assumed.

Quality metric: PhenoCycler DAPI intensity sampled at the Xenium cell centroids.
If the two modalities are aligned, centroids fall on nuclei and this value is
high; a misalignment shifts them into the surrounding tissue and lowers it.  The
metric is reported before and after refinement, together with a random-shift null
that shows what chance alignment would give.

Run with the `deep` environment and CUDA_VISIBLE_DEVICES="" (the VALIS deep
feature detector fails on GPU tensors).

Output: results/R3-6_roi_refined_<sample>_<x>_<y>.csv  (refined coordinates)
        figures/R3-6_roi_refine_qc_<sample>.jpg
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import cv2
import matplotlib
import numpy as np
import pandas as pd
import tifffile
import zarr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import FIGURES_DIR, RESULTS_DIR  # noqa: E402
import config  # noqa: E402

REG = config.path("registration_dir", must_exist=False)
WORK_UM = 2.0
PHENO_L0_UM = 0.5058
XENIUM_PX_UM = 0.2125
FINE_UM = 0.5           # working resolution of the refinement
MARGIN_UM = 80.0
VALIS_WORK = os.path.join(REG, "_valis_roi")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stretch(a: np.ndarray) -> np.ndarray:
    p1, p2 = np.percentile(a, [1, 99.5])
    return np.clip((a.astype(np.float32) - p1) / max(p2 - p1, 1e-6), 0, 1)


def local_affine(s: pd.DataFrame) -> np.ndarray:
    src = np.c_[s["x_um"].to_numpy(float), s["y_um"].to_numpy(float),
                np.ones(len(s))]
    dst = np.c_[s["pheno_x_work"].to_numpy(float),
                s["pheno_y_work"].to_numpy(float)]
    A, *_ = np.linalg.lstsq(src, dst, rcond=None)
    return A


def dapi_at(points_work: np.ndarray, dapi_work: np.ndarray) -> float:
    """Mean PhenoCycler DAPI at a set of work-grid positions."""
    H, W = dapi_work.shape
    xi = np.clip(np.rint(points_work[:, 0]).astype(int), 0, W - 1)
    yi = np.clip(np.rint(points_work[:, 1]).astype(int), 0, H - 1)
    return float(dapi_work[yi, xi].mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roi", nargs=4, required=True,
                    metavar=("SAMPLE", "X", "Y", "SIZE"))
    a = ap.parse_args()
    sample, cx, cy, size = a.roi[0], float(a.roi[1]), float(a.roi[2]), float(a.roi[3])
    h = size / 2 + MARGIN_UM

    cells = pd.read_parquet(
        os.path.join(RESULTS_DIR, "phenocycler_cell_intensities.parquet"),
        columns=["cell_id", "slide", "region", "Sample", "x_um", "y_um",
                 "pheno_x_work", "pheno_y_work"])
    s = cells[cells["Sample"] == sample]
    slide, region = s["slide"].iloc[0], s["region"].iloc[0]
    s = s[(s["x_um"] >= cx - h) & (s["x_um"] <= cx + h) &
          (s["y_um"] >= cy - h) & (s["y_um"] <= cy + h)].copy()
    log(f"{sample}: {len(s):,} cells in the ROI (+{MARGIN_UM:.0f} µm margin)")

    meta = json.load(open(os.path.join(REG, slide, "meta.json")))
    A = local_affine(s)

    # ---------------- Xenium DAPI crop at FINE_UM
    xdir = meta["regions"][region]["xenium_dir"]
    focus = os.path.join(xdir, "morphology_focus", "morphology_focus_0000.ome.tif")
    xr0, xr1 = (cx - h) / XENIUM_PX_UM, (cx + h) / XENIUM_PX_UM
    yr0, yr1 = (cy - h) / XENIUM_PX_UM, (cy + h) / XENIUM_PX_UM
    with tifffile.TiffFile(focus) as tf:
        z = zarr.open(tf.series[0].aszarr(), mode="r")
        arr = z[0] if z.ndim == 3 else z
        xen = np.asarray(arr[int(yr0):int(yr1), int(xr0):int(xr1)]).astype(np.float32)
    fs = int(round((2 * h) / FINE_UM))
    xen = cv2.resize(xen, (fs, fs), interpolation=cv2.INTER_AREA)
    xen_u8 = (stretch(xen) * 255).astype(np.uint8)
    log(f"  Xenium crop {xen_u8.shape} at {FINE_UM} µm/px")

    # ---------------- PhenoCycler DAPI crop covering the same tissue
    corners = np.array([[cx - h, cy - h, 1], [cx + h, cy - h, 1],
                        [cx - h, cy + h, 1], [cx + h, cy + h, 1]]) @ A
    wx0, wx1 = corners[:, 0].min(), corners[:, 0].max()
    wy0, wy1 = corners[:, 1].min(), corners[:, 1].max()
    scale_l0 = WORK_UM / PHENO_L0_UM
    with tifffile.TiffFile(meta["qptiff"]) as tf:
        z = zarr.open(tf.series[0].aszarr(level=0), mode="r")
        ph = np.asarray(z[meta["channels"].index("DAPI"),
                          int(wy0 * scale_l0):int(np.ceil(wy1 * scale_l0)),
                          int(wx0 * scale_l0):int(np.ceil(wx1 * scale_l0))]
                        ).astype(np.float32)
    ph_h = int(round((wy1 - wy0) * WORK_UM / FINE_UM))
    ph_w = int(round((wx1 - wx0) * WORK_UM / FINE_UM))
    ph = cv2.resize(ph, (ph_w, ph_h), interpolation=cv2.INTER_AREA)
    ph_u8 = (stretch(ph) * 255).astype(np.uint8)
    log(f"  PhenoCycler crop {ph_u8.shape} at {FINE_UM} µm/px")

    # ---------------- VALIS on the pair
    work = os.path.join(VALIS_WORK, f"{sample}_{int(cx)}_{int(cy)}")
    src = os.path.join(work, "src")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(src, exist_ok=True)
    tifffile.imwrite(os.path.join(src, "A_xenium.tiff"), xen_u8)
    tifffile.imwrite(os.path.join(src, "B_phenocycler.tiff"), ph_u8)

    from valis import registration
    registrar = registration.Valis(src, os.path.join(work, "out"),
                                   reference_img_f="A_xenium.tiff",
                                   align_to_reference=True, imgs_ordered=True,
                                   crop="reference")
    registrar.register()
    xs_, ps_ = (registrar.get_slide("A_xenium.tiff"),
                registrar.get_slide("B_phenocycler.tiff"))

    # cell centroids: Xenium um -> fine px -> warped -> PhenoCycler work px
    xy_fine = np.c_[(s["x_um"] - (cx - h)) / FINE_UM,
                    (s["y_um"] - (cy - h)) / FINE_UM]
    warped = xs_.warp_xy_from_to(xy_fine, ps_)
    refined = np.c_[wx0 + warped[:, 0] * FINE_UM / WORK_UM,
                    wy0 + warped[:, 1] * FINE_UM / WORK_UM]

    # ---------------- did it improve?  DAPI at the cell centroids
    dapi_work = tifffile.imread(os.path.join(REG, slide, "pheno_dapi.tif"))
    before = np.c_[s["pheno_x_work"], s["pheno_y_work"]]
    rng = np.random.default_rng(0)
    shift = rng.normal(0, 5.0 / WORK_UM, before.shape)      # 5 um random shift
    m_before = dapi_at(before, dapi_work)
    m_after = dapi_at(refined, dapi_work)
    m_null = dapi_at(before + shift, dapi_work)
    disp = np.linalg.norm(refined - before, axis=1) * WORK_UM
    log(f"  DAPI at centroids: whole-section {m_before:.1f}, "
        f"ROI-refined {m_after:.1f}, 5 µm random shift {m_null:.1f}")
    log(f"  displacement introduced by the refinement: "
        f"median {np.median(disp):.2f} µm, 90th pct {np.percentile(disp, 90):.2f} µm")

    out = s[["cell_id", "x_um", "y_um"]].copy()
    out["pheno_x_work_before"] = s["pheno_x_work"].to_numpy()
    out["pheno_y_work_before"] = s["pheno_y_work"].to_numpy()
    out["pheno_x_work"] = refined[:, 0]
    out["pheno_y_work"] = refined[:, 1]
    out["displacement_um"] = disp
    f = os.path.join(RESULTS_DIR,
                     f"R3-6_roi_refined_{sample}_{int(cx)}_{int(cy)}.csv")
    out.to_csv(f, index=False)
    log(f"wrote {f}")

    # ---------------- QC figure
    ph_warp = ps_.warp_img(ph_u8)
    hh = min(ph_warp.shape[0], xen_u8.shape[0])
    ww = min(ph_warp.shape[1], xen_u8.shape[1])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
    ov = np.zeros((hh, ww, 3), np.uint8)
    ov[..., 0] = xen_u8[:hh, :ww]
    ov[..., 1] = ph_warp[:hh, :ww]
    axes[0].imshow(ov)
    axes[0].set_title("ROI refinement: Xenium (red) + PhenoCycler (green)",
                      fontsize=11)
    axes[1].bar(["whole-section", "ROI-refined", "5 µm shift"],
                [m_before, m_after, m_null],
                color=["0.6", "#d62728", "0.85"])
    axes[1].set_ylabel("PhenoCycler DAPI at Xenium centroids")
    axes[1].set_title("alignment metric", fontsize=11)
    axes[2].hist(disp, bins=50, color="#d62728")
    axes[2].set_xlabel("displacement from the whole-section fit (µm)")
    axes[2].set_title("how much the refinement moved cells", fontsize=11)
    for ax in axes[:1]:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    o = os.path.join(FIGURES_DIR, f"R3-6_roi_refine_qc_{sample}.jpg")
    fig.savefig(o, dpi=140, bbox_inches="tight")
    plt.close(fig)
    log(f"wrote {o}")

    registration.kill_jvm()
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
