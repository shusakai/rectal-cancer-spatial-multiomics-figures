"""R3-6: reproduce the Fig. 4d layout at a chosen ROI, using the VALIS registration.

Fig. 4d shows, for one field of view: the Xenium cell types (tumour purple,
NR CAF yellow, NR myeloid green), the matched PhenoCycler channels
(DAPI / EPCAM / aSMA / CD68 / PDPN) on the same section, and a magnified inset.
The ROI of the published panel is not recorded in any script (the figure was made
in Xenium Explorer and QuPath), so this script can either

  * `--candidates` : render a contact sheet of candidate ROIs -- the fields with
    the densest NR CAF rim around a tumour nest -- for every NR resection, or
  * `--roi SAMPLE X Y SIZE` : render the full Fig. 4d layout at a given ROI,
    with X, Y, SIZE in Xenium micrometres.

Output: figures/R3-6_fig4d_*.jpg
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import matplotlib
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
import tifffile

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import (  # noqa: E402
    FIGURES_DIR, NR_CAF_SUBCLUSTERS, NR_MYELOID_SUBCLUSTERS, RESULTS_DIR,
    XENIUM_ANNOT_H5AD, harmonise_response,
)
import config  # noqa: E402

REG = config.path("registration_dir", must_exist=False)
WORK_UM = 2.0
ROI_UM = 600.0
ZOOM_UM = 160.0
ROT180 = False   # set by --rot180; flips images and cell coordinates together

# Fig. 4d colours
COL = {"Tumor": "#9b8ec4", "NR CAF": "#f2e600", "NR Myeloid": "#37d13a"}
# PhenoCycler composite: channel -> RGB weight
COMPOSITE = {"DAPI": (0.15, 0.25, 1.00), "EpCAM": (0.85, 0.35, 1.00),
             "SMA": (1.00, 0.95, 0.10), "CD68": (0.20, 1.00, 0.35),
             "Podoplanin": (0.20, 0.95, 1.00)}


def orient(img: np.ndarray) -> np.ndarray:
    """Rotate an image 180 deg when ROT180 is set."""
    return np.rot90(img, 2) if ROT180 else img


def orient_xy(x, y, w: int, h: int):
    """Rotate cell coordinates 180 deg to match `orient`."""
    return (w - x, h - y) if ROT180 else (x, y)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_cells() -> pd.DataFrame:
    d = pd.read_parquet(
        os.path.join(RESULTS_DIR, "phenocycler_cell_intensities.parquet"),
        columns=["cell_id", "slide", "region", "Sample", "x_um", "y_um", "pheno_x_work",
                 "pheno_y_work", "subcluster", "Cell_type_integrate"])
    sub = d["subcluster"].astype(str)
    g = pd.Series("other", index=d.index)
    g[d["Cell_type_integrate"].astype(str) == "Tumor"] = "Tumor"
    g[sub.isin(NR_CAF_SUBCLUSTERS)] = "NR CAF"
    g[sub.isin(NR_MYELOID_SUBCLUSTERS)] = "NR Myeloid"
    d["fig4d_group"] = g
    return d


def pheno_composite(slide: str, box_work: tuple[int, int, int, int]) -> np.ndarray:
    """RGB composite of the Fig. 4d channels over a PhenoCycler work-grid box."""
    meta = json.load(open(os.path.join(REG, slide, "meta.json")))
    H, W = meta["pheno_dapi_shape"]
    lvl, chans = meta["pheno_level"], meta["channels"]
    x0, y0, x1, y1 = box_work
    sx, sy = meta["level_shapes"][lvl][2] / W, meta["level_shapes"][lvl][1] / H
    rgb = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.float32)
    with tifffile.TiffFile(meta["qptiff"]) as tf:
        store = tf.series[0].levels[lvl].aszarr()
        import zarr
        z = zarr.open(store, mode="r")
        for name, w in COMPOSITE.items():
            if name not in chans:
                continue
            a = np.asarray(z[chans.index(name),
                             int(y0 * sy):int(np.ceil(y1 * sy)),
                             int(x0 * sx):int(np.ceil(x1 * sx))]).astype(np.float32)
            a = cv2.resize(a, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
            p1, p2 = np.percentile(a, [30, 99.5])
            a = np.clip((a - p1) / max(p2 - p1, 1e-6), 0, 1)
            for k in range(3):
                rgb[..., k] += a * w[k]
    return np.clip(rgb, 0, 1)


# Fig. 4e: individual channels, each shown as DAPI (blue) + the marker
FIG4E = [("SMA", "#ffe600"), ("Collagen I", "#ffffff"),
         ("Mac2/Galectin-3", "#7fffd4"), ("Vimentin", "#ff2d2d"),
         ("Podoplanin", "#31e3ff"), ("CD68", "#39d94a"),
         ("CD14", "#ff9c1a"), ("IDO1", "#ff2fa0")]


def hex2rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def render_fig4e(cells: pd.DataFrame, sample: str, cx: float, cy: float,
                 size: float) -> None:
    """Same ROI as Fig. 4d, one panel per marker (Fig. 4e layout)."""
    s = cells[cells["Sample"] == sample]
    slide = s["slide"].iloc[0]
    h = size / 2
    m = ((s["x_um"] >= cx - h) & (s["x_um"] <= cx + h) &
         (s["y_um"] >= cy - h) & (s["y_um"] <= cy + h))
    s = s[m]
    bx0, bx1 = int(np.floor(s["pheno_x_work"].min())), int(np.ceil(s["pheno_x_work"].max()))
    by0, by1 = int(np.floor(s["pheno_y_work"].min())), int(np.ceil(s["pheno_y_work"].max()))

    meta = json.load(open(os.path.join(REG, slide, "meta.json")))
    H, W = meta["pheno_dapi_shape"]
    lvl, chans = meta["pheno_level"], meta["channels"]
    sx, sy = meta["level_shapes"][lvl][2] / W, meta["level_shapes"][lvl][1] / H

    import zarr
    planes = {}
    with tifffile.TiffFile(meta["qptiff"]) as tf:
        z = zarr.open(tf.series[0].levels[lvl].aszarr(), mode="r")
        for name in ["DAPI"] + [n for n, _ in FIG4E]:
            if name not in chans:
                continue
            a = np.asarray(z[chans.index(name),
                             int(by0 * sy):int(np.ceil(by1 * sy)),
                             int(bx0 * sx):int(np.ceil(bx1 * sx))]).astype(np.float32)
            a = cv2.resize(a, (bx1 - bx0, by1 - by0), interpolation=cv2.INTER_AREA)
            p1, p2 = np.percentile(a, [30, 99.5])
            planes[name] = orient(np.clip((a - p1) / max(p2 - p1, 1e-6), 0, 1))

    dapi = planes.get("DAPI", np.zeros((by1 - by0, bx1 - bx0), np.float32))
    avail = [(n, c) for n, c in FIG4E if n in planes]
    cols = int(np.ceil(len(avail) / 2))
    fig, axes = plt.subplots(2, cols, figsize=(4.0 * cols, 8.4))
    axes = np.atleast_2d(axes).ravel()
    for ax, (name, col) in zip(axes, avail):
        rgb = np.zeros(dapi.shape + (3,), np.float32)
        rgb[..., 2] += dapi * 0.85
        rgb[..., 0] += dapi * 0.10
        r, g, b = hex2rgb(col)
        rgb[..., 0] += planes[name] * r
        rgb[..., 1] += planes[name] * g
        rgb[..., 2] += planes[name] * b
        ax.imshow(np.clip(rgb, 0, 1))
        ax.set_title(name, fontsize=13, loc="left", color="black")
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[len(avail):]:
        ax.axis("off")
    fig.suptitle(f"{sample}  ROI centre ({cx:.0f}, {cy:.0f}) µm, {size:.0f} µm "
                 f"field — PhenoCycler channels on DAPI (blue)", fontsize=14)
    fig.tight_layout()
    out = os.path.join(FIGURES_DIR, f"R3-6_fig4e_{sample}.jpg")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"wrote {out}")


def local_affine(s: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Least-squares affine from Xenium micrometres to PhenoCycler work pixels.

    The VALIS warp is smooth, so within a single field an affine fitted to the
    already-mapped cell centroids reproduces it to well below one cell diameter;
    the RMS residual is returned so this can be checked.
    """
    src = np.c_[s["x_um"].to_numpy(float), s["y_um"].to_numpy(float),
                np.ones(len(s))]
    dst = np.c_[s["pheno_x_work"].to_numpy(float),
                s["pheno_y_work"].to_numpy(float)]
    A, *_ = np.linalg.lstsq(src, dst, rcond=None)
    resid = np.linalg.norm(src @ A - dst, axis=1)
    return A, float(np.sqrt((resid ** 2).mean()) * WORK_UM)


def roi_polygons(sample: str, cells_roi: pd.DataFrame, A: np.ndarray,
                 bx0: int, by0: int, Wc: int, Hc: int):
    """Cell outlines of the ROI, warped into the PhenoCycler frame."""
    slide = cells_roi["slide"].iloc[0]
    region = cells_roi["region"].iloc[0]
    meta = json.load(open(os.path.join(REG, slide, "meta.json")))
    bfile = os.path.join(meta["regions"][region]["xenium_dir"],
                         "cell_boundaries.parquet")
    b = pd.read_parquet(bfile, columns=["cell_id", "vertex_x", "vertex_y"])
    keep = set(cells_roi["cell_id"].astype(str))
    b = b[b["cell_id"].astype(str).isin(keep)]

    xy = np.c_[b["vertex_x"].to_numpy(float), b["vertex_y"].to_numpy(float),
               np.ones(len(b))] @ A
    px, py = orient_xy(xy[:, 0] - bx0, xy[:, 1] - by0, Wc, Hc)
    b = b.assign(px=px, py=py)

    grp = dict(zip(cells_roi["cell_id"].astype(str),
                   cells_roi["fig4d_group"]))
    polys, colors = [], []
    for cid, g in b.groupby("cell_id", sort=False):
        polys.append(g[["px", "py"]].to_numpy())
        colors.append(COL.get(grp.get(str(cid), "other"), "#3a3a3a"))
    return polys, colors


def render_roi(cells: pd.DataFrame, sample: str, cx: float, cy: float,
               size: float, tag: str = "") -> None:
    s = cells[cells["Sample"] == sample]
    if not len(s):
        log(f"{sample}: no cells")
        return
    slide = s["slide"].iloc[0]
    h = size / 2
    m = ((s["x_um"] >= cx - h) & (s["x_um"] <= cx + h) &
         (s["y_um"] >= cy - h) & (s["y_um"] <= cy + h))
    s = s[m]
    if len(s) < 50:
        log(f"{sample}: only {len(s)} cells in the ROI")
        return

    A, rms = local_affine(s)
    log(f"  local affine RMS residual = {rms:.2f} µm "
        f"(cell diameter is ~10 µm)")

    bx0 = int(np.floor(s["pheno_x_work"].min()))
    bx1 = int(np.ceil(s["pheno_x_work"].max()))
    by0 = int(np.floor(s["pheno_y_work"].min()))
    by1 = int(np.ceil(s["pheno_y_work"].max()))
    rgb = orient(pheno_composite(slide, (bx0, by0, bx1, by1)))
    Wc, Hc = bx1 - bx0, by1 - by0

    polys, colors = roi_polygons(sample, s, A, bx0, by0, Wc, Hc)
    log(f"  {len(polys):,} cell polygons")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.4))

    ax = axes[0]
    ax.set_facecolor("black")
    ax.add_collection(PolyCollection(polys, facecolors=colors,
                                     edgecolors=colors, linewidths=0.25))
    handles = [plt.Line2D([], [], marker="s", ls="", ms=9, color=COL[g],
                          label=g) for g in ["Tumor", "NR CAF", "NR Myeloid"]]
    leg = ax.legend(handles=handles, fontsize=10, loc="upper right",
                    framealpha=0.4)
    for t_ in leg.get_texts():
        t_.set_color("white")
    leg.get_frame().set_facecolor("black")
    ax.set_title("Xenium (cell polygons)", fontsize=13, loc="left")

    ax = axes[1]
    ax.imshow(rgb)
    ax.set_title("PhenoCycler   DAPI / EPCAM / αSMA / CD68 / PDPN",
                 fontsize=13, loc="left")

    ax = axes[2]
    ax.imshow(rgb)
    # a dark halo under the outlines, so they read against both the bright
    # EPCAM/aSMA signal and the black background
    ax.add_collection(PolyCollection(polys, facecolors="none",
                                     edgecolors="black", linewidths=2.4,
                                     alpha=0.55))
    ax.add_collection(PolyCollection(polys, facecolors="none",
                                     edgecolors=colors, linewidths=1.3,
                                     alpha=1.0))
    ax.set_title("Merge", fontsize=13, loc="left")

    for ax in axes:
        ax.set_xlim(0, Wc)
        ax.set_ylim(Hc, 0)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{sample}  ROI ({cx - h:.0f}–{cx + h:.0f}, "
                 f"{cy - h:.0f}–{cy + h:.0f}) µm", fontsize=13)
    fig.tight_layout()
    out = os.path.join(FIGURES_DIR, f"R3-6_fig4d_{sample}{tag}.jpg")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log(f"wrote {out}")


MARKERS_ROI = ["SMA", "Collagen I", "Podoplanin", "Mac2/Galectin-3",
               "Vimentin", "CD68", "CD14", "IDO1", "EpCAM",
               "Pan-Cytokeratin"]


def quantify_roi(sample: str, cx: float, cy: float, size: float) -> None:
    """Per-cell PhenoCycler intensities inside one ROI: maps, distributions, table."""
    from scipy import stats as sstats

    cols = ["Sample", "x_um", "y_um", "pheno_x_work", "pheno_y_work",
            "subcluster", "Cell_type_integrate"] + MARKERS_ROI
    d = pd.read_parquet(
        os.path.join(RESULTS_DIR, "phenocycler_cell_intensities.parquet"),
        columns=cols)
    d = d[d["Sample"] == sample]
    h = size / 2
    d = d[(d["x_um"] >= cx - h) & (d["x_um"] <= cx + h) &
          (d["y_um"] >= cy - h) & (d["y_um"] <= cy + h)].copy()
    # Split by lineage rather than lumping everything into one "other" bin, so
    # each population is compared against its own compartment.
    sub = d["subcluster"].astype(str)
    ct = d["Cell_type_integrate"].astype(str)
    g = pd.Series("other", index=d.index)
    g[ct == "Tumor"] = "Tumor"
    g[ct == "CAF"] = "other CAF"
    g[ct == "Myeloid"] = "other myeloid"
    g[ct == "T cell"] = "T cell"
    g[sub.isin(NR_CAF_SUBCLUSTERS)] = "NR CAF"
    g[sub == "c1_PI16+_CAF"] = "pCR CAF"
    g[sub.isin(NR_MYELOID_SUBCLUSTERS)] = "NR myeloid"
    d["group"] = g
    log(f"quantify: {len(d):,} cells in the ROI")
    print(d["group"].value_counts().to_string())

    bx0, bx1 = int(np.floor(d["pheno_x_work"].min())), int(np.ceil(d["pheno_x_work"].max()))
    by0, by1 = int(np.floor(d["pheno_y_work"].min())), int(np.ceil(d["pheno_y_work"].max()))
    Wc, Hc = bx1 - bx0, by1 - by0
    px, py = orient_xy(d["pheno_x_work"] - bx0, d["pheno_y_work"] - by0, Wc, Hc)
    d["px"], d["py"] = px, py

    d.drop(columns=["pheno_x_work", "pheno_y_work"]).to_csv(
        os.path.join(RESULTS_DIR,
                     f"R3-6_roi_cells_{sample}_{int(cx)}_{int(cy)}.csv"),
        index=False)

    GORDER = ["Tumor", "NR CAF", "other CAF", "pCR CAF", "NR myeloid",
              "other myeloid", "T cell", "other"]
    counts = d["group"].value_counts()
    order = [o for o in GORDER if counts.get(o, 0) >= 15]
    pal = {"Tumor": "#9b8ec4", "NR CAF": "#f2e600", "other CAF": "#b8912a",
           "pCR CAF": "#1f77b4", "NR myeloid": "#37d13a",
           "other myeloid": "#146b1a", "T cell": "#e377c2",
           "other": "#808080"}
    labels = [f"{o}\n(n={counts[o]})" for o in order]

    show = [m for m in ["SMA", "Collagen I", "Podoplanin", "Mac2/Galectin-3",
                        "CD68", "IDO1"] if m in d.columns]

    # ---- spatial maps coloured by per-cell intensity
    fig, axes = plt.subplots(2, len(show), figsize=(3.5 * len(show), 7.6))
    axes = np.atleast_2d(axes)
    for j, m in enumerate(show):
        v = d[m].to_numpy(float)
        vmax = np.percentile(v, 98)
        ax = axes[0, j]
        ax.set_facecolor("black")
        sc_ = ax.scatter(d["px"], d["py"], c=v, s=4, cmap="inferno",
                         vmin=np.percentile(v, 2), vmax=vmax, linewidths=0)
        ax.set_xlim(0, Wc)
        ax.set_ylim(Hc, 0)
        ax.set_aspect("equal")
        ax.set_title(m, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(sc_, ax=ax, fraction=0.045)

        ax = axes[1, j]
        sns.boxplot(data=d[d["group"].isin(order)], x="group", y=m, order=order,
                    hue="group", hue_order=order, palette=pal, legend=False,
                    fliersize=0, width=.7, ax=ax)
        ax.set_xlabel("")
        ax.set_ylabel("intensity" if j == 0 else "")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    fig.suptitle(f"{sample}  ROI ({cx - h:.0f}–{cx + h:.0f}, "
                 f"{cy - h:.0f}–{cy + h:.0f}) µm — per-cell PhenoCycler "
                 f"intensity", fontsize=14, y=1.01)
    sns.despine(fig)
    fig.tight_layout()
    out = os.path.join(FIGURES_DIR, f"R3-6_roi_quant_{sample}.jpg")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"wrote {out}")

    # ---- summary table and pairwise tests (cells within one field)
    summ = d.groupby("group", observed=True)[MARKERS_ROI].mean().round(1)
    summ["n_cells"] = d["group"].value_counts()
    summ.to_csv(os.path.join(
        RESULTS_DIR, f"R3-6_roi_summary_{sample}_{int(cx)}_{int(cy)}.csv"))
    print(summ.to_string())

    rows = []
    for m in MARKERS_ROI:
        for a, b in [("NR CAF", "other CAF"), ("NR CAF", "pCR CAF"),
                     ("NR myeloid", "other myeloid"),
                     ("NR CAF", "Tumor"), ("Tumor", "T cell")]:
            if a not in order or b not in order:
                continue
            va, vb = d.loc[d["group"] == a, m], d.loc[d["group"] == b, m]
            if len(va) < 10 or len(vb) < 10:
                continue
            rows.append(dict(marker=m, comparison=f"{a} vs {b}",
                             n_a=len(va), n_b=len(vb),
                             mean_a=va.mean(), mean_b=vb.mean(),
                             P_MWU=sstats.mannwhitneyu(va, vb).pvalue))
    st = pd.DataFrame(rows)
    st.to_csv(os.path.join(
        RESULTS_DIR, f"R3-6_roi_tests_{sample}_{int(cx)}_{int(cy)}.csv"),
        index=False)
    log("NOTE: cells within one field are not independent; these P values are "
        "descriptive. Patient-level statistics are in R3-6_caf_stats.csv.")


def candidate_rois(cells: pd.DataFrame, per_sample: int = 3) -> pd.DataFrame:
    """Fields with a tumour nest surrounded by the densest NR CAF rim."""
    rows = []
    for sample, s in cells.groupby("Sample", observed=True):
        if not sample.endswith("Resection"):
            continue
        pt = int(sample.split("_")[0].split("-")[1])
        if pt > 8:
            continue                      # NR patients only
        step = ROI_UM
        xb = np.arange(s["x_um"].min(), s["x_um"].max(), step)
        yb = np.arange(s["y_um"].min(), s["y_um"].max(), step)
        gx = np.digitize(s["x_um"], xb) - 1
        gy = np.digitize(s["y_um"], yb) - 1
        key = gy * len(xb) + gx
        df = pd.DataFrame({"key": key, "g": s["fig4d_group"].to_numpy(),
                           "x": s["x_um"].to_numpy(), "y": s["y_um"].to_numpy()})
        agg = df.groupby("key").agg(
            n=("g", "size"), cx=("x", "mean"), cy=("y", "mean"),
            n_tum=("g", lambda v: (v == "Tumor").sum()),
            n_caf=("g", lambda v: (v == "NR CAF").sum()),
            n_mye=("g", lambda v: (v == "NR Myeloid").sum()))
        agg = agg[(agg["n_tum"] > 150) & (agg["n_caf"] > 80)]
        if not len(agg):
            continue
        agg["score"] = agg["n_caf"] * np.minimum(agg["n_tum"], 1500) ** 0.5
        agg = agg.sort_values("score", ascending=False).head(per_sample)
        for i, (_, r) in enumerate(agg.iterrows()):
            rows.append(dict(Sample=sample, rank=i + 1, cx=r["cx"], cy=r["cy"],
                             n_tumor=int(r["n_tum"]), n_nrcaf=int(r["n_caf"]),
                             n_nrmye=int(r["n_mye"])))
    return pd.DataFrame(rows)


def contact_sheet(cells: pd.DataFrame, cand: pd.DataFrame) -> None:
    n = len(cand)
    cols = 6
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 3.3 * rows))
    axes = np.atleast_2d(axes).ravel()
    for ax, (_, r) in zip(axes, cand.iterrows()):
        s = cells[cells["Sample"] == r["Sample"]]
        h = ROI_UM / 2
        m = ((s["x_um"] >= r["cx"] - h) & (s["x_um"] <= r["cx"] + h) &
             (s["y_um"] >= r["cy"] - h) & (s["y_um"] <= r["cy"] + h))
        s = s[m]
        ax.set_facecolor("black")
        for g in ["other", "Tumor", "NR Myeloid", "NR CAF"]:
            t = s[s["fig4d_group"] == g]
            ax.scatter(t["x_um"], -t["y_um"], s=2.5 if g != "other" else 1.2,
                       c=COL.get(g, "#383838"), linewidths=0)
        ax.set_xlim(r["cx"] - h, r["cx"] + h)
        ax.set_ylim(-r["cy"] - h, -r["cy"] + h)
        ax.set_aspect("equal")
        ax.set_title(f"{r['Sample']} #{r['rank']}\n({r['cx']:.0f}, {r['cy']:.0f})",
                     fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Candidate Fig. 4d ROIs — tumour (purple), NR CAF (yellow), "
                 "NR myeloid (green); 600 µm fields", fontsize=13, y=1.003)
    fig.tight_layout()
    out = os.path.join(FIGURES_DIR, "R3-6_fig4d_candidates.jpg")
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    log(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", action="store_true")
    ap.add_argument("--roi", nargs=4, metavar=("SAMPLE", "X", "Y", "SIZE"))
    ap.add_argument("--fig4e", action="store_true",
                    help="also render the Fig. 4e per-channel panel")
    ap.add_argument("--quantify", action="store_true",
                    help="per-cell marker quantification inside the ROI")
    ap.add_argument("--rot180", action="store_true",
                    help="rotate every panel (and the cells) by 180 degrees")
    a = ap.parse_args()

    global ROT180
    ROT180 = a.rot180
    cells = load_cells()
    if a.roi:
        render_roi(cells, a.roi[0], float(a.roi[1]), float(a.roi[2]),
                   float(a.roi[3]))
        if a.fig4e:
            render_fig4e(cells, a.roi[0], float(a.roi[1]), float(a.roi[2]),
                         float(a.roi[3]))
        if a.quantify:
            quantify_roi(a.roi[0], float(a.roi[1]), float(a.roi[2]),
                         float(a.roi[3]))
        return
    cand = candidate_rois(cells)
    cand.to_csv(os.path.join(RESULTS_DIR, "R3-6_fig4d_candidates.csv"),
                index=False)
    print(cand.to_string(index=False))
    contact_sheet(cells, cand)
    for _, r in cand[cand["rank"] == 1].iterrows():
        render_roi(cells, r["Sample"], r["cx"], r["cy"], ROI_UM,
                   tag=f"_top{r['rank']}")


if __name__ == "__main__":
    main()
