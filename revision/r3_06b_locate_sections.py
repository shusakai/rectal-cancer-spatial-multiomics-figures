"""R3-6 phase B: locate each Xenium section within the PhenoCycler whole slide.

Each PhenoCycler whole-slide image contains the eight sections of one Xenium
slide, so before VALIS can refine the alignment the corresponding region has to
be found.  Both images are already at 2 um/px, so the search is over rotation and
translation only.

Method: tissue masks are matched by normalised cross-correlation at 16 um/px over
a rotation grid, the best angle is refined on a finer grid, and the resulting
crop box (with margin) is written for the VALIS step.

Output: <registration_dir>/<slide>/locate.json and a QC montage per slide.
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time

import cv2
import matplotlib
import numpy as np
import tifffile

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# path registry at the repository root (config.py / paths.example.yml)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

REG = config.path("registration_dir", must_exist=False)
WORK_UM = 2.0
COARSE_UM = 16.0            # search resolution
COARSE_ANGLES = np.arange(0, 360, 5.0)
FINE_STEP = 1.0
MARGIN_UM = 300.0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tissue_mask(img: np.ndarray) -> np.ndarray:
    """Binary tissue mask, smoothed, as float32 in [0, 1]."""
    v = img.astype(np.float32)
    thr = max(np.percentile(v[v > 0], 25) if (v > 0).any() else 1, 1)
    m = (v > thr).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 1.5)
    return m


def downscale(img: np.ndarray, factor: float) -> np.ndarray:
    h = max(int(round(img.shape[0] / factor)), 1)
    w = max(int(round(img.shape[1] / factor)), 1)
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def rotate_keep(img: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape
    c = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(c, angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - c[0]
    M[1, 2] += nh / 2 - c[1]
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR), M


def best_match(slide_m: np.ndarray, sec_m: np.ndarray,
               angles: np.ndarray, min_tissue_ratio: float = 0.5
               ) -> tuple[float, float, int, int]:
    """Best (score, angle, x, y) of the section mask within the slide mask.

    Normalised cross-correlation returns exactly 1.0 for a uniform background
    patch, so candidate positions whose slide crop contains much less tissue than
    the template are rejected before taking the maximum.
    """
    integral = cv2.integral(slide_m.astype(np.float64))
    best = (-2.0, 0.0, 0, 0)
    for a in angles:
        rot, _ = rotate_keep(sec_m, a)
        # crop to the tissue bounding box so the template is mostly signal
        ys, xs = np.where(rot > 0.05)
        if len(ys) < 20:
            continue
        rot = rot[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        th, tw = rot.shape
        if th >= slide_m.shape[0] or tw >= slide_m.shape[1]:
            continue
        res = cv2.matchTemplate(slide_m, rot, cv2.TM_CCOEFF_NORMED)

        # tissue content of every candidate window, via the integral image
        win = (integral[th:th + res.shape[0], tw:tw + res.shape[1]]
               - integral[0:res.shape[0], tw:tw + res.shape[1]]
               - integral[th:th + res.shape[0], 0:res.shape[1]]
               + integral[0:res.shape[0], 0:res.shape[1]])
        res[win < min_tissue_ratio * float(rot.sum())] = -1.0

        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx > best[0]:
            best = (float(mx), float(a), int(loc[0]), int(loc[1]))
    return best


def main() -> None:
    for sdir in sorted(glob.glob(os.path.join(REG, "*"))):
        meta_f = os.path.join(sdir, "meta.json")
        if not os.path.isfile(meta_f):
            continue
        slide = os.path.basename(sdir)
        meta = json.load(open(meta_f))
        ph = tifffile.imread(os.path.join(sdir, "pheno_dapi.tif"))
        f = COARSE_UM / WORK_UM
        ph_small = tissue_mask(downscale(ph, f))
        log(f"=== slide {slide}: slide mask {ph_small.shape}")

        results = {}
        for xf in sorted(glob.glob(os.path.join(sdir, "xen_*.tif"))):
            region = os.path.basename(xf)[4:-4]
            xen = tifffile.imread(xf)
            xs = tissue_mask(downscale(xen, f))
            score, angle, x, y = best_match(ph_small, xs, COARSE_ANGLES)
            fine = np.arange(angle - 4, angle + 4 + 1e-9, FINE_STEP)
            score, angle, x, y = best_match(ph_small, xs, fine)

            rot, _ = rotate_keep(xs, angle)
            ys_, xs_ = np.where(rot > 0.05)
            th, tw = (ys_.max() - ys_.min() + 1, xs_.max() - xs_.min() + 1)
            margin = int(round(MARGIN_UM / COARSE_UM))
            box_small = [max(x - margin, 0), max(y - margin, 0),
                         min(x + tw + margin, ph_small.shape[1]),
                         min(y + th + margin, ph_small.shape[0])]
            box_work = [int(round(v * f)) for v in box_small]
            results[region] = dict(score=score, angle=angle,
                                   box_work_xyxy=box_work,
                                   xen_shape=list(xen.shape))
            log(f"  {region:22s} score={score:.3f} angle={angle:6.1f} "
                f"box={box_work}")

        json.dump(results, open(os.path.join(sdir, "locate.json"), "w"),
                  indent=2)

        # QC montage
        n = len(results)
        fig, axes = plt.subplots(2, max(n, 1), figsize=(3.0 * max(n, 1), 6.4))
        axes = np.atleast_2d(axes)
        ph_disp = downscale(ph, f)
        for i, (region, r) in enumerate(results.items()):
            b = [int(v / f) for v in r["box_work_xyxy"]]
            crop = ph_disp[b[1]:b[3], b[0]:b[2]]
            axes[0, i].imshow(crop, cmap="gray")
            axes[0, i].set_title(f"PhenoCycler\n{region}\nr={r['score']:.2f}",
                                 fontsize=7)
            xen = tifffile.imread(os.path.join(sdir, f"xen_{region}.tif"))
            rot, _ = rotate_keep(downscale(xen, f), r["angle"])
            axes[1, i].imshow(rot, cmap="gray")
            axes[1, i].set_title(f"Xenium rot {r['angle']:.0f}°", fontsize=7)
            for k in (0, 1):
                axes[k, i].axis("off")
        fig.suptitle(f"slide {slide}: coarse localisation", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(sdir, "qc_locate.jpg"), dpi=120,
                    bbox_inches="tight")
        plt.close(fig)
        log(f"  wrote {sdir}/qc_locate.jpg")
    log("done")


if __name__ == "__main__":
    main()
