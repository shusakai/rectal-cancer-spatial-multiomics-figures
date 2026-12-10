#!/usr/bin/env python3
"""Supplementary Fig. 7 - maps of the 10-um grid squares classified as tumor, normal epithelium,
NR CAF and fibroblast in six NR resections (Pt-4, Pt-3, Pt-1, Pt-8, Pt-6, Pt-5).

Source notebook : 20250328_CAF_SKNY.ipynb, section "Visualization", cells 59-73
                  (0-based cell index); the grids come from cells 27 / 33 of the same notebook
                  (= Fig. 5a, reproduce/fig5/)
Environment     : envs/skny  (squidpy 1.2.3, scanpy 1.9.8, matplotlib 3.7.5)
Inputs (config) : fig5a_grid_obs_tsv {patient}   per-square table written by
                      reproduce/fig5/fig5a_grid_density.py (run that script first):
                      tab-separated, first column = grid id, columns used here
                      imagecol, imagerow   centre of the square (um)
                      Cell_type            majority label of the square
                                           ('Tumor', 'Normal', 'CAF c0' ... 'CAF c16')
                      euclidean_tumor      distance from the tumor contour (squares; <= 0 inside)
                      euclidean_normal     distance from the normal-epithelium contour
Outputs         : <out_dir>/supp/sfig07/sfig07_map_<patient>.png   (--scale x 100 dpi, default 400)
                  <out_dir>/supp/sfig07/sfig07_squares_per_class.tsv
                  <out_dir>/summary/sfig07.json
Run time        : 12 s, peak memory 0.4 GB (measured)

Label of a square (column "CAF_annotation_"):
    cell 34 / 59   "Fibroblast": CAF squares with 0 < distance to normal epithelium <= 3 and
                   distance to tumor > 3;  then "SD CAF" (= NR CAF): squares whose majority
                   label is stromal subcluster c0, c3 or c4
    cell 60        "Normal" / "Tumor": squares inside the normal-epithelium / tumor contour
    cells 61-67    categories Tumor, Normal, SD CAF, Fibroblast; squares without a label are
                   dropped; squares are sorted by label
    cell 73        sq.pl.spatial_scatter(..., shape=None, color=[...], wspace=0.4, palette=...)

State of the cells.  The notebook was saved after the cells had been re-run with other
labels and colours: cell 73 as saved draws Pt-7 with the column "CAF_annotation" (label
"NR CAF") and the colours black / gray / #F9B796 / #D6FFD0.  The published maps carry the title
"CAF_annotation_", the legend entry "SD CAF" (relabelled "NR CAF" in the figure) and the
colours black / gray / red / blue; that state is drawn here.  In the published maps the
squares whose majority label is Tumor or Normal carry that label before the rules above are
applied (first two assignments in `labelled`); these two assignments are not in the saved
cells and were established by comparing the output with the six published pictures
(correlation after down-sampling 0.998-0.999 with them, 0.69-0.96 without).  The NR CAF and
fibroblast squares are the same with and without them.

Only the per-square table is read (the cells hold the grids as one AnnData, `grid_res`).
--patients selects other NR patients.  The map of Fig. 5b (Pt-7, the state of cell 73 as
saved) is drawn by reproduce/fig5/fig5b_spatial_map.py.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _supp_common as S  # noqa: E402
from _supp_common import C, config  # noqa: E402

C.use_agg()
import anndata as ad  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import squidpy as sq  # noqa: E402

PATIENTS = ["Pt-4", "Pt-3", "Pt-1", "Pt-8", "Pt-6", "Pt-5"]      # reading order of the figure
COLORS = ["black", "gray", "red", "blue"]
CATS = ["Tumor", "Normal", "SD CAF", "Fibroblast"]
BASE_DPI = 100                                                   # figure dpi of the notebook output


def labelled(patient):
    o = pd.read_csv(config.path("fig5a_grid_obs_tsv", patient=patient), sep="\t", index_col=0)
    o["Cell_type"] = o["Cell_type"].astype(str)
    o["Patient"] = patient
    lab = pd.Series(np.nan, index=o.index, dtype=object)
    lab[o["Cell_type"] == "Normal"] = "Normal"
    lab[o["Cell_type"] == "Tumor"] = "Tumor"

    # cells 34 / 59
    lab[
        (o["Cell_type"].str.contains("CAF")) & (o["euclidean_normal"] <= 3) & (o["euclidean_normal"] > 0) & (o["euclidean_tumor"] > 3)
    ] = "Fibroblast"

    lab[
        o["Cell_type"].isin(["CAF c0", "CAF c3", "CAF c4"])] = "SD CAF"

    # cell 60
    lab[
        (o["euclidean_normal"] <= 0)
    ] = "Normal"

    lab[
        (o["euclidean_tumor"] <= 0)
    ] = "Tumor"

    # cell 61
    o["CAF_annotation_"] = pd.Categorical(
        lab,
        categories=CATS
    )
    # cells 63 / 67
    o = o[~o["CAF_annotation_"].isna()]
    # cell 65
    o = o.loc[o["CAF_annotation_"].sort_values().index]

    grid_res_normal = ad.AnnData(X=np.zeros((len(o), 1), dtype=np.float32), obs=o)
    grid_res_normal.obsm["spatial"] = o[["imagecol", "imagerow"]].values
    return grid_res_normal


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--patients", nargs="+", default=PATIENTS)
    ap.add_argument("--scale", type=float, default=4, help="output dpi = scale x 100 (notebook output: 100 dpi)")
    args = ap.parse_args()

    t0 = time.time()
    outdir = config.out_dir("supp", "sfig07")
    plt.rcParams["figure.dpi"] = BASE_DPI

    rows = []
    for patient in args.patients:
        grid_res_normal = labelled(patient)
        # cell 73
        sq.pl.spatial_scatter(
            grid_res_normal,
            shape=None,
            color=[
                "CAF_annotation_",
            ],
            wspace=0.4, palette=matplotlib.colors.ListedColormap(COLORS),
        )
        plt.savefig(os.path.join(outdir, f"sfig07_map_{patient}.png"), dpi=BASE_DPI * args.scale, bbox_inches="tight")
        plt.close("all")
        counts = grid_res_normal.obs["CAF_annotation_"].value_counts()
        rows.append({"Patient": patient, **{k: int(counts[k]) for k in CATS}})
        print(f"[sfig07] {patient}: {len(grid_res_normal)} squares", flush=True)

    tab = pd.DataFrame(rows).rename(columns={"SD CAF": "NR CAF"})
    tab.to_csv(os.path.join(outdir, "sfig07_squares_per_class.tsv"), sep="\t", index=False)
    S.write_summary("sfig07", {
        "patients": list(tab["Patient"]),
        "classes": ["Tumor", "Normal", "NR CAF", "Fibroblast"],
        "n_squares_total": {c: int(tab[c].sum()) for c in ["Tumor", "Normal", "NR CAF", "Fibroblast"]},
    }, t0)


if __name__ == "__main__":
    main()
