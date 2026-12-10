"""R3-6 phase A: extract matched-resolution DAPI images for PhenoCycler <-> Xenium.

R3-6 is the quantitative protein validation of the markers the Results
interpret (aSMA, collagen I, PDPN, IDO1).  The PhenoCycler runs were acquired on
serial sections of the same slides as the Xenium runs, so each PhenoCycler
whole-slide image contains the 8 sections of one Xenium slide:

    slide 1  Pt-1..Pt-4   (NR)      slide 3  Pt-9 ..Pt-12 (MPR)
    slide 2  Pt-5..Pt-8   (NR)      slide 4  Pt-13..Pt-16 (MPR)

The serial numbers of the four slides and the four images are entries of the path registry
(xenium_slide1_serial ... xenium_slide4_serial, phenocycler_qptiff_slide1 ... slide4).  The
serial number of a slide is part of the names of its Xenium output bundles and names the
sub-directory of the slide in the registration directory.

Note: no PhenoCycler run exists for the pCR patients (Pt-17..Pt-24), so protein
comparisons between CAF states are made across cell subclusters within the NR and
MPR slides rather than between response groups.

Resolutions: PhenoCycler level 0 = 0.506 um/px (20x, binning 2); Xenium
morphology_lowres = 0.85 um/px (a 4x downsample of the 0.2125 um/px focus image).
Both are resampled to a common 2 um/px working resolution for registration.

Output: <registration_dir>/<slide>/{pheno_dapi.tif, xen_<region>.tif} + meta.json
"""

from __future__ import annotations

import json
import os
import re
import sys
import time

import numpy as np
import tifffile
from skimage.transform import resize

# path registry at the repository root (config.py / paths.example.yml)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

# slide serial number -> PhenoCycler image
PHENO = {
    config.raw(f"xenium_slide{i}_serial"):
        config.path(f"phenocycler_qptiff_slide{i}", must_exist=False)
    for i in (1, 2, 3, 4)
}
XENIUM_ROOTS = [config.path("xenium_runs_nr_dir", must_exist=False),
                config.path("xenium_runs_mpr_dir", must_exist=False)]
OUT = config.path("registration_dir", must_exist=False)

TARGET_UM = 2.0
PHENO_L0_UM = 0.5058
XEN_LOWRES_UM = 0.85
XENIUM_PIXEL_UM = 0.2125
STRIP = 4096


def _downsample_focus(path: str, src_um: float, dst_um: float) -> np.ndarray:
    """DAPI channel of a Xenium focus image, downsampled to dst_um per pixel.

    The full channel is ~1.5 GB, which reads in a few seconds, so it is simply
    read once and resized rather than streamed.
    """
    with tifffile.TiffFile(path) as tf:
        a = tf.pages[0].asarray()
    f = dst_um / src_um
    out_hw = (int(round(a.shape[0] / f)), int(round(a.shape[1] / f)))
    out = resize(a, out_hw, order=1, preserve_range=True, anti_aliasing=True)
    del a
    return out.astype(np.float32)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_regions(slide: str) -> dict[str, str]:
    out = {}
    for root in XENIUM_ROOTS:
        if not os.path.isdir(root):
            continue
        for d in sorted(os.listdir(root)):
            m = re.match(rf"output-XETG\d+__{slide}__(.+?)__\d{{8}}__", d)
            if m:
                out[m.group(1)] = os.path.join(root, d)
    return out


def to_uint8(a: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(a[a > 0], [1, 99.5]) if (a > 0).any() else (0, 1)
    a = np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)
    return (a * 255).astype(np.uint8)


def channel_names(tf: tifffile.TiffFile, n: int) -> list[str]:
    names = []
    for i in range(n):
        d = tf.pages[i].description
        m = re.search(r"<Biomarker>(.*?)</Biomarker>", d)
        names.append(m.group(1) if m else f"ch{i}")
    return names


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    for slide, qptiff in PHENO.items():
        sdir = os.path.join(OUT, slide)
        os.makedirs(sdir, exist_ok=True)
        meta = {"slide": slide, "qptiff": qptiff, "target_um": TARGET_UM,
                "pheno_l0_um": PHENO_L0_UM}

        log(f"=== slide {slide}")
        tf = tifffile.TiffFile(qptiff)
        series = tf.series[0]
        n_ch = series.shape[0]
        meta["n_channels"] = int(n_ch)
        meta["channels"] = channel_names(tf, n_ch)
        meta["level_shapes"] = [list(l.shape) for l in series.levels]

        # pick the pyramid level closest to (but not coarser than) the target
        um_per_level = [PHENO_L0_UM * (series.levels[0].shape[1] / l.shape[1])
                        for l in series.levels]
        lvl = max(i for i, u in enumerate(um_per_level) if u <= TARGET_UM + 1e-6)
        meta["pheno_level"] = int(lvl)
        meta["pheno_level_um"] = float(um_per_level[lvl])
        log(f"  using level {lvl} ({um_per_level[lvl]:.3f} um/px), "
            f"{series.levels[lvl].shape}")

        dapi = series.levels[lvl].asarray(key=0)
        scale = um_per_level[lvl] / TARGET_UM
        new_hw = (int(round(dapi.shape[0] * scale)),
                  int(round(dapi.shape[1] * scale)))
        dapi = resize(dapi, new_hw, order=1, preserve_range=True,
                      anti_aliasing=True)
        img = to_uint8(dapi)
        tifffile.imwrite(os.path.join(sdir, "pheno_dapi.tif"), img)
        meta["pheno_dapi_shape"] = list(img.shape)
        log(f"  wrote pheno_dapi.tif {img.shape}")
        del dapi, img
        tf.close()

        regions = find_regions(slide)
        meta["regions"] = {}
        for region, path in regions.items():
            low = os.path.join(path, "morphology_lowres.tif")
            focus = os.path.join(path, "morphology_focus",
                                 "morphology_focus_0000.ome.tif")
            if os.path.exists(low):
                a = tifffile.imread(low)
                src_um = XEN_LOWRES_UM
            elif os.path.exists(focus):
                # only Pt-1 has a pre-made low-resolution image; for the rest the
                # DAPI channel of the focus image is read and block-averaged
                a = _downsample_focus(focus, XENIUM_PIXEL_UM, TARGET_UM)
                src_um = TARGET_UM
            else:
                log(f"  {region}: no morphology image, skipped")
                continue
            s = src_um / TARGET_UM
            if abs(s - 1.0) > 1e-6:
                a = resize(a, (int(round(a.shape[0] * s)),
                               int(round(a.shape[1] * s))),
                           order=1, preserve_range=True, anti_aliasing=True)
            im = to_uint8(a)
            f = os.path.join(sdir, f"xen_{region}.tif")
            tifffile.imwrite(f, im)
            meta["regions"][region] = {
                "xenium_dir": path, "xen_tif": f,
                "xen_shape": list(im.shape),
                "xen_lowres_um": XEN_LOWRES_UM,
                "xenium_pixel_um": 0.2125,
            }
            log(f"  {region}: {im.shape}")

        with open(os.path.join(sdir, "meta.json"), "w") as fh:
            json.dump(meta, fh, indent=2)
    log("done")


if __name__ == "__main__":
    main()
