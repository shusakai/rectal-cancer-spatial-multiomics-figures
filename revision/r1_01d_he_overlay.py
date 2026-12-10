"""R1-1d: marker expression overlaid on the H&E image.

Section A2 showed marker localisation on the bin grid alone.  This puts it back
on the histology, which is what makes the claim legible: the H&E shows the
residual tumour glands directly, so the reader can see for themselves that the
NR CAF markers sit in the stroma around them rather than having to trust a
colour-coded tumour mask.

Two sections only, one representative of each response extreme:

  Pt-4_Resection    NR
  Pt-24_Resection   pCR

Coordinates come from Space Ranger's own `tissue_positions.parquet` joined on
the bin barcode, then scaled to the hires image with `tissue_hires_scalef`.
Going through the barcode rather than `obsm['spatial']` avoids any assumption
about whether the integrated object's coordinates were re-offset when the 52
sections were merged.

Expression is neighbourhood-smoothed (mean of the 40 nearest bins), because at
16 um these markers are detected in only a few per cent of bins and a raw
overlay is unreadable regardless of whether a pattern is there.  Two versions
are written: `<gene>_smooth` averages over stromal bins only, as in
`r1_01c_marker_spatial.py`, and `<gene>_smooth_all` averages over every bin.
The overlay figure uses the latter, so tumour nests are shown as measured and
low rather than left blank.  Raw values are exported alongside.

Output: results/R1-1d_he_<Sample>.csv        per-bin image coords + expression
        results/R1-1d_he_<Sample>.png        the hires H&E, copied
        results/R1-1d_he_scalefactors.csv    what was used to place the bins
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _visium_common import RESULTS_DIR, VISIUM_H5AD, response_of  # noqa: E402
import config  # noqa: E402

warnings.filterwarnings("ignore")

SPACERANGER_ROOT = config.path("visiumhd_spaceranger_dir", must_exist=False)

# Sample -> Space Ranger output directory.  Directory naming is inconsistent
# across runs (A_/D_ prefixes, "Re" vs "Resection"), so each is given
# explicitly (path registry) and then verified by barcode overlap.
SAMPLE_DIR = {
    "Pt-4_Resection":
        os.path.relpath(config.path("visiumhd_spaceranger_pt4_resection_dir",
                                    must_exist=False), SPACERANGER_ROOT),
    "Pt-24_Resection":
        os.path.relpath(config.path("visiumhd_spaceranger_pt24_resection_dir",
                                    must_exist=False), SPACERANGER_ROOT),
}

MARKERS = ["POSTN", "MMP11", "WNT5A", "COL10A1", "SULF1", "PI16"]
K_SMOOTH = 40


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def is_png(path: str) -> bool:
    """True only for a real PNG; WSL symlink stubs start with 'IntxLNK'."""
    if not os.path.exists(path):
        return False
    with open(path, "rb") as fh:
        return fh.read(8) == b"\x89PNG\r\n\x1a\n"


def bin_dir(sample: str) -> str:
    return os.path.join(SPACERANGER_ROOT, SAMPLE_DIR[sample],
                        "binned_outputs", "square_016um", "spatial")


def smooth_within_stroma(xy: np.ndarray, values: np.ndarray,
                         k: int = K_SMOOTH) -> np.ndarray:
    k = min(k, len(xy))
    nn = NearestNeighbors(n_neighbors=k).fit(xy)
    _, idx = nn.kneighbors(xy)
    return values[idx].mean(axis=1)


def main() -> None:
    log(f"loading {VISIUM_H5AD}")
    adata = sc.read_h5ad(VISIUM_H5AD)
    adata.var_names_make_unique()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    log(f"loaded and normalised {adata.shape}")

    present = [g for g in MARKERS if g in adata.var_names]
    if len(present) < len(MARKERS):
        log(f"absent from the panel: {set(MARKERS) - set(present)}")

    sf_rows = []
    for sample in SAMPLE_DIR:
        sdir = bin_dir(sample)
        pos = pd.read_parquet(os.path.join(sdir, "tissue_positions.parquet"))
        sf = json.load(open(os.path.join(sdir, "scalefactors_json.json")))
        scalef = float(sf["tissue_hires_scalef"])

        m = (adata.obs["Sample"] == sample).to_numpy()
        sub = adata[m]
        # obs_names are "<Sample>_<barcode>"; Space Ranger keys on the barcode
        bc = pd.Index(sub.obs_names).str.replace(f"{sample}_", "", regex=False)
        pos = pos.set_index("barcode")
        hit = bc.isin(pos.index)
        log(f"{sample}: {hit.sum():,}/{len(bc):,} bins matched to "
            f"tissue_positions ({100 * hit.mean():.1f}%)")
        if hit.mean() < 0.95:
            raise RuntimeError(f"{sample}: barcode join failed -- wrong "
                               f"Space Ranger directory?")

        p = pos.loc[bc]
        d = pd.DataFrame({
            "barcode": bc,
            # hires image pixels: x = column, y = row
            "img_x": p["pxl_col_in_fullres"].to_numpy() * scalef,
            "img_y": p["pxl_row_in_fullres"].to_numpy() * scalef,
            "strict_group": sub.obs["strict_group"].astype(str).to_numpy(),
        }, index=sub.obs_names)

        X = np.asarray(sub[:, present].X.todense())
        for j, g in enumerate(present):
            d[g] = X[:, j]

        is_stroma = (d["strict_group"] == "Non-epithelial").to_numpy()
        s_xy = d.loc[is_stroma, ["img_x", "img_y"]].to_numpy()
        all_xy = d[["img_x", "img_y"]].to_numpy()
        for j, g in enumerate(present):
            # stroma-only smoothing, used where the analysis needs the stromal
            # compartment isolated from tumour expression
            d.loc[is_stroma, f"{g}_smooth"] = smooth_within_stroma(
                s_xy, X[is_stroma, j])
            # whole-tissue smoothing, used for the H&E overlay: restricting the
            # display to stroma leaves the tumour nests blank, which reads as
            # "not measured" rather than "measured and low"
            d[f"{g}_smooth_all"] = smooth_within_stroma(all_xy, X[:, j])

        d["Sample"] = sample
        d["Response"] = response_of(str(sub.obs["Patient"].iloc[0]))
        d.to_csv(os.path.join(RESULTS_DIR, f"R1-1d_he_{sample}.csv"))

        # The copy of the image inside binned_outputs/ is a symlink, which on
        # this DrvFs mount is stored as an "IntxLNK" stub rather than followed.
        # The real PNG lives in the run's top-level spatial/ directory; the
        # scale factor from the 16 um folder applies to it unchanged, since the
        # stub points at exactly this file.
        candidates = [
            os.path.join(SPACERANGER_ROOT, SAMPLE_DIR[sample], "spatial",
                         "tissue_hires_image.png"),
            os.path.join(sdir, "tissue_hires_image.png"),
        ]
        src = next((c for c in candidates if is_png(c)), None)
        if src is None:
            raise RuntimeError(f"{sample}: no readable hires PNG in "
                               f"{candidates}")
        dst = os.path.join(RESULTS_DIR, f"R1-1d_he_{sample}.png")
        shutil.copyfile(src, dst)
        log(f"  H&E from {os.path.relpath(src, SPACERANGER_ROOT)}")

        sf_rows.append(dict(Sample=sample, Response=d["Response"].iloc[0],
                            spaceranger_dir=SAMPLE_DIR[sample],
                            tissue_hires_scalef=scalef,
                            microns_per_pixel=sf.get("microns_per_pixel"),
                            n_bins=len(d), n_stroma=int(is_stroma.sum()),
                            n_tumour=int((d["strict_group"] ==
                                          "Epi-Tumor").sum())))
        log(f"  wrote per-bin table and H&E ({d.shape[0]:,} bins, "
            f"stroma {int(is_stroma.sum()):,})")

    pd.DataFrame(sf_rows).to_csv(
        os.path.join(RESULTS_DIR, "R1-1d_he_scalefactors.csv"), index=False)
    log("done")


if __name__ == "__main__":
    main()
