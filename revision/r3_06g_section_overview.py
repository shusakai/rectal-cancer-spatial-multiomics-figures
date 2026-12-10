"""R3-6 helper: whole-section map in the Fig. 4d colour scheme, with a coordinate
grid, plus a contact sheet of every 600 um tile that contains tumour and NR CAF.

Used to pin down the exact ROI of a published panel: read the coordinates off the
grid, then pass them to `r3_06f_fig4d_roi.py --roi SAMPLE X Y SIZE`.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import (  # noqa: E402
    FIGURES_DIR, NR_CAF_SUBCLUSTERS, NR_MYELOID_SUBCLUSTERS, RESULTS_DIR,
)

COL = {"Tumor": "#9b8ec4", "NR CAF": "#f2e600", "NR Myeloid": "#37d13a",
       "other": "#303030"}
TILE_UM = 600.0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load(sample: str) -> pd.DataFrame:
    d = pd.read_parquet(
        os.path.join(RESULTS_DIR, "phenocycler_cell_intensities.parquet"),
        columns=["Sample", "x_um", "y_um", "subcluster", "Cell_type_integrate"])
    d = d[d["Sample"] == sample].copy()
    sub = d["subcluster"].astype(str)
    g = pd.Series("other", index=d.index)
    g[d["Cell_type_integrate"].astype(str) == "Tumor"] = "Tumor"
    g[sub.isin(NR_CAF_SUBCLUSTERS)] = "NR CAF"
    g[sub.isin(NR_MYELOID_SUBCLUSTERS)] = "NR Myeloid"
    d["g"] = g
    return d


def overview(d: pd.DataFrame, sample: str, grid_um: float = 500.0) -> None:
    x0, x1 = d["x_um"].min(), d["x_um"].max()
    y0, y1 = d["y_um"].min(), d["y_um"].max()
    w, h = x1 - x0, y1 - y0
    fig, ax = plt.subplots(figsize=(w / 260, h / 260))
    ax.set_facecolor("black")
    for g in ["other", "Tumor", "NR Myeloid", "NR CAF"]:
        t = d[d["g"] == g]
        ax.scatter(t["x_um"], t["y_um"], s=0.7 if g == "other" else 1.6,
                   c=COL[g], linewidths=0, label=g if g != "other" else None)
    for gx in np.arange(np.ceil(x0 / grid_um) * grid_um, x1, grid_um):
        ax.axvline(gx, color="white", lw=0.35, alpha=0.35)
        ax.text(gx, y0, f"{gx:.0f}", color="white", fontsize=6, ha="center",
                va="bottom")
    for gy in np.arange(np.ceil(y0 / grid_um) * grid_um, y1, grid_um):
        ax.axhline(gy, color="white", lw=0.35, alpha=0.35)
        ax.text(x0, gy, f"{gy:.0f}", color="white", fontsize=6, ha="left",
                va="center")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)          # Xenium y increases downwards
    ax.set_aspect("equal")
    leg = ax.legend(markerscale=8, fontsize=11, loc="upper right",
                    framealpha=0.5)
    for t_ in leg.get_texts():
        t_.set_color("white")
    leg.get_frame().set_facecolor("black")
    ax.set_title(f"{sample} — tumour (purple), NR CAF (yellow), "
                 f"NR myeloid (green); grid every {grid_um:.0f} µm", fontsize=13)
    out = os.path.join(FIGURES_DIR, f"R3-6_overview_{sample}.jpg")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="black")
    plt.close(fig)
    log(f"wrote {out}  (x {x0:.0f}–{x1:.0f}, y {y0:.0f}–{y1:.0f} µm)")


def tiles(d: pd.DataFrame, sample: str, cols: int = 10) -> None:
    x0, y0 = d["x_um"].min(), d["y_um"].min()
    gx = ((d["x_um"] - x0) // TILE_UM).astype(int)
    gy = ((d["y_um"] - y0) // TILE_UM).astype(int)
    d = d.assign(gx=gx, gy=gy)
    agg = d.groupby(["gx", "gy"]).agg(
        n=("g", "size"),
        n_tum=("g", lambda v: (v == "Tumor").sum()),
        n_caf=("g", lambda v: (v == "NR CAF").sum()),
        n_mye=("g", lambda v: (v == "NR Myeloid").sum())).reset_index()
    agg = agg[(agg["n_tum"] >= 100) & (agg["n_caf"] >= 40)]
    agg = agg.sort_values(["gy", "gx"])
    log(f"{len(agg)} tiles with tumour and NR CAF")
    agg["cx"] = x0 + (agg["gx"] + 0.5) * TILE_UM
    agg["cy"] = y0 + (agg["gy"] + 0.5) * TILE_UM
    agg.to_csv(os.path.join(RESULTS_DIR, f"R3-6_tiles_{sample}.csv"),
               index=False)

    n = len(agg)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.3 * cols, 2.5 * rows))
    axes = np.atleast_2d(axes).ravel()
    for ax, (_, r) in zip(axes, agg.iterrows()):
        t = d[(d["gx"] == r["gx"]) & (d["gy"] == r["gy"])]
        ax.set_facecolor("black")
        for g in ["other", "Tumor", "NR Myeloid", "NR CAF"]:
            q = t[t["g"] == g]
            ax.scatter(q["x_um"], q["y_um"], s=2.2 if g != "other" else 1.0,
                       c=COL[g], linewidths=0)
        ax.set_xlim(x0 + r["gx"] * TILE_UM, x0 + (r["gx"] + 1) * TILE_UM)
        ax.set_ylim(y0 + (r["gy"] + 1) * TILE_UM, y0 + r["gy"] * TILE_UM)
        ax.set_aspect("equal")
        ax.set_title(f"({r['cx']:.0f}, {r['cy']:.0f})", fontsize=6)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(f"{sample}: all {TILE_UM:.0f} µm tiles containing tumour and "
                 f"NR CAF (titles are the tile centre in µm)", fontsize=13,
                 y=1.002)
    fig.tight_layout()
    out = os.path.join(FIGURES_DIR, f"R3-6_tiles_{sample}.jpg")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    log(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="Pt-1_Resection")
    ap.add_argument("--grid", type=float, default=500.0)
    a = ap.parse_args()
    d = load(a.sample)
    log(f"{a.sample}: {len(d):,} cells")
    print(d["g"].value_counts().to_string())
    overview(d, a.sample, a.grid)
    tiles(d, a.sample)


if __name__ == "__main__":
    main()
