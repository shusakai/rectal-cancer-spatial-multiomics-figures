"""R3-6 QC: spatial plots to verify the PhenoCycler <-> Xenium registration.

Three kinds of figure:

  1. contact sheet of the DAPI overlays for all 32 sections
     (red = Xenium DAPI, green = warped PhenoCycler DAPI)
  2. per-section marker plots: Xenium cell centroids of a given lineage drawn on
     top of the PhenoCycler channel that should stain that lineage
     (tumour on pan-cytokeratin, CAF on aSMA, T cells on CD3e)
  3. a high-magnification inset of the same, at single-cell scale

If the registration is correct the coloured dots must sit on the bright areas of
the corresponding protein channel.

Output: figures/R3-6_qc_*.png / .jpg
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import cv2
import matplotlib
import numpy as np
import pandas as pd
import tifffile

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import FIGURES_DIR, RESULTS_DIR  # noqa: E402
import config  # noqa: E402

REG = config.path("registration_dir", must_exist=False)
WORK_UM = 2.0

# lineage -> PhenoCycler channel that should mark it
CHECKS = [("Tumor", "Pan-Cytokeratin", "#ff3b30"),
          ("CAF", "SMA", "#00d0ff"),
          ("T cell", "CD3e", "#ffd60a")]
ZOOM_UM = 600.0
MAX_DOTS = 8000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stretch(a: np.ndarray, lo: float = 1, hi: float = 99.5) -> np.ndarray:
    v = a.astype(np.float32)
    p1, p2 = np.percentile(v, [lo, hi])
    return np.clip((v - p1) / max(p2 - p1, 1e-6), 0, 1)


def contact_sheet(cells: pd.DataFrame) -> None:
    files = sorted(glob.glob(os.path.join(REG, "*", "qc_valis_*.jpg")))
    if not files:
        return
    n = len(files)
    cols = 8
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.4 * cols, 2.6 * rows))
    axes = np.atleast_2d(axes).ravel()
    qc = (cells.groupby(["slide", "region"], observed=True)["qc_dice"]
          .first().to_dict())
    for ax, f in zip(axes, files):
        slide = os.path.basename(os.path.dirname(f))
        region = os.path.basename(f)[9:-4]
        im = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        ax.imshow(im)
        d = qc.get((slide, region), np.nan)
        ax.set_title(f"{region}\ndice={d:.2f}", fontsize=7)
        ax.axis("off")
    for ax in axes[len(files):]:
        ax.axis("off")
    fig.suptitle("PhenoCycler ↔ Xenium DAPI overlay for all sections\n"
                 "red = Xenium, green = warped PhenoCycler "
                 "(yellow = agreement)", fontsize=13, y=1.005)
    fig.tight_layout()
    out = os.path.join(FIGURES_DIR, "R3-6_qc_overlay_contactsheet.jpg")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    log(f"wrote {out}")


def section_plot(slide: str, region: str, cells: pd.DataFrame) -> None:
    sdir = os.path.join(REG, slide)
    meta = json.load(open(os.path.join(sdir, "meta.json")))
    loc = json.load(open(os.path.join(sdir, "locate.json")))[region]
    x0, y0, x1, y1 = loc["box_work_xyxy"]
    H, W = meta["pheno_dapi_shape"]
    lvl, chans = meta["pheno_level"], meta["channels"]

    sub = cells[(cells["slide"] == slide) & (cells["region"] == region)]
    if not len(sub):
        return

    imgs = {}
    with tifffile.TiffFile(meta["qptiff"]) as tf:
        series = tf.series[0]
        for name in ["DAPI"] + [c for _, c, _ in CHECKS]:
            if name not in chans:
                continue
            a = series.levels[lvl].asarray(key=chans.index(name))
            a = cv2.resize(a.astype(np.float32), (W, H),
                           interpolation=cv2.INTER_AREA)[y0:y1, x0:x1]
            imgs[name] = stretch(a)
            del a

    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, len(CHECKS) + 1,
                             figsize=(5.0 * (len(CHECKS) + 1), 10.5))

    # ---- overview row
    ax = axes[0, 0]
    ax.imshow(imgs["DAPI"], cmap="gray")
    for ct, _, col in CHECKS:
        s = sub[sub["Cell_type_integrate"].astype(str) == ct]
        if len(s) > MAX_DOTS:
            s = s.iloc[rng.choice(len(s), MAX_DOTS, replace=False)]
        ax.scatter(s["pheno_x_work"] - x0, s["pheno_y_work"] - y0, s=0.4,
                   c=col, alpha=0.5, linewidths=0, label=ct)
    ax.set_title("PhenoCycler DAPI + Xenium cells", fontsize=11)
    leg = ax.legend(markerscale=14, fontsize=9, loc="lower right",
                    framealpha=0.6)
    for t in leg.get_texts():
        t.set_color("white")
    leg.get_frame().set_facecolor("black")

    for j, (ct, ch, col) in enumerate(CHECKS, start=1):
        ax = axes[0, j]
        if ch not in imgs:
            ax.axis("off")
            continue
        ax.imshow(imgs[ch], cmap="gray", vmax=0.8)
        s = sub[sub["Cell_type_integrate"].astype(str) == ct]
        if len(s) > MAX_DOTS:
            s = s.iloc[rng.choice(len(s), MAX_DOTS, replace=False)]
        ax.scatter(s["pheno_x_work"] - x0, s["pheno_y_work"] - y0, s=0.4,
                   c=col, alpha=0.45, linewidths=0)
        ax.set_title(f"{ch} + Xenium {ct} cells", fontsize=11)

    # ---- zoom row, centred on the densest tumour area
    zp = int(round(ZOOM_UM / WORK_UM))
    tum = sub[sub["Cell_type_integrate"].astype(str) == "Tumor"]
    if len(tum) > 100:
        cx = int(np.median(tum["pheno_x_work"]) - x0)
        cy = int(np.median(tum["pheno_y_work"]) - y0)
    else:
        cy, cx = imgs["DAPI"].shape[0] // 2, imgs["DAPI"].shape[1] // 2
    zx0 = int(np.clip(cx - zp // 2, 0, max(imgs["DAPI"].shape[1] - zp, 0)))
    zy0 = int(np.clip(cy - zp // 2, 0, max(imgs["DAPI"].shape[0] - zp, 0)))
    axes[0, 0].add_patch(Rectangle((zx0, zy0), zp, zp, fill=False,
                                   edgecolor="white", lw=1.5))

    for j, name in enumerate(["DAPI"] + [c for _, c, _ in CHECKS]):
        ax = axes[1, j]
        if name not in imgs:
            ax.axis("off")
            continue
        ax.imshow(imgs[name][zy0:zy0 + zp, zx0:zx0 + zp], cmap="gray",
                  vmax=0.9 if name == "DAPI" else 0.8)
        for ct, ch, col in CHECKS:
            if name != "DAPI" and ch != name:
                continue
            s = sub[sub["Cell_type_integrate"].astype(str) == ct]
            xx = s["pheno_x_work"] - x0 - zx0
            yy = s["pheno_y_work"] - y0 - zy0
            m = (xx >= 0) & (xx < zp) & (yy >= 0) & (yy < zp)
            ax.scatter(xx[m], yy[m], s=9, facecolors="none", edgecolors=col,
                       linewidths=0.6, alpha=0.9)
        ax.set_title(f"zoom {int(ZOOM_UM)} µm — {name}", fontsize=11)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    dice = float(sub["qc_dice"].iloc[0])
    fig.suptitle(f"{slide} / {region}   (registration dice = {dice:.2f})",
                 fontsize=14, y=1.005)
    fig.tight_layout()
    out = os.path.join(FIGURES_DIR, f"R3-6_qc_spatial_{region}.jpg")
    fig.savefig(out, dpi=115, bbox_inches="tight")
    plt.close(fig)
    log(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", nargs="*",
                    default=["Pt-1_Resection", "Pt-4_Resection",
                             "Pt-7_Resection", "Pt-13_Resection"])
    ap.add_argument("--contact-only", action="store_true")
    a = ap.parse_args()

    cells = pd.read_parquet(
        os.path.join(RESULTS_DIR, "phenocycler_cell_intensities.parquet"),
        columns=["slide", "region", "pheno_x_work", "pheno_y_work",
                 "Cell_type_integrate", "qc_dice"])
    contact_sheet(cells)
    if a.contact_only:
        return
    lut = cells.groupby("region", observed=True)["slide"].first().to_dict()
    for region in a.regions:
        if region in lut:
            section_plot(lut[region], region, cells)
        else:
            log(f"{region}: not found")
    log("done")


if __name__ == "__main__":
    main()
