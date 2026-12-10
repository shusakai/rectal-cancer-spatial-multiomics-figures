#!/usr/bin/env python3
"""Fig. 5b - map of the 10-um grid squares classified as tumor, normal epithelium, NR CAF and
fibroblast in the resection sample of one NR patient (Pt-7).

Source notebook : 20250328_CAF_SKNY.ipynb, cells 34, 60-67, 69-70, 72-73 (0-based cell index);
                  the grids come from cell 33 of the same notebook (reproduce/fig5/fig5a_grid_density.py)
Environment     : envs/skny  (squidpy 1.2.3, matplotlib 3.7.5)
Inputs (config) : fig5a_grid_obs_tsv {patient}   per-square table written by
                      fig5a_grid_density.py (run that script first); columns used here
                      imagecol, imagerow   centre of the square (um)
                      Cell_type            majority label of the square
                                           ('Tumor', 'Normal', 'CAF c0' ... 'CAF c16')
                      euclidean_tumor      distance from the tumor contour (squares; <= 0 inside)
                      euclidean_normal     distance from the normal-epithelium contour
Outputs         : <out_dir>/fig5/fig5b_spatial_map_<patient>.png
                  <out_dir>/fig5/fig5b_squares_per_class.tsv
                  <out_dir>/summary/fig5b.json

Label of a square:
    cell 34        "Fibroblast": CAF squares with 0 < distance to normal epithelium <= 3 and
                   distance to tumor > 3;  "SD CAF": squares whose majority label is stromal
                   subcluster c0, c3 or c4
    cell 60        "Normal" / "Tumor": squares inside the normal-epithelium / tumor contour
    cells 61-67    categories Tumor, Normal, SD CAF, Fibroblast; squares without a label are
                   dropped; squares are sorted by label
    cells 69-72    copy of the column in which "SD CAF" is named "NR CAF"
    cell 73        sq.pl.spatial_scatter for Pt-7 with the colours black, gray, #F9B796, #D6FFD0

The picture written for Pt-7 at the dpi of the notebook (100) has the size of the output
stored in the notebook for cell 73 and the same content (VALIDATION.md).  The published panel
is this picture rotated by 90 degrees, with the legend placed beside it during figure assembly.

Differences from the cells: only the per-square table of the patient is read (the cells hold
the grids of all patients as one AnnData, `grid_res`; cell 64, which appends the patient to the
index of that object, is therefore not needed).  --patients draws other NR patients with the
same code; the maps of Supplementary Fig. 7 are drawn by reproduce/supp/sfig07_nrcaf_fibroblast_maps.py.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402
import config  # noqa: E402

C.use_agg()
import anndata as ad  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import squidpy as sq  # noqa: E402

BASE_DPI = 100          # figure dpi of the notebook output


def labelled(patient):
    obs = pd.read_csv(config.path("fig5a_grid_obs_tsv", patient=patient), sep="\t", index_col=0)
    obs["Cell_type"] = obs["Cell_type"].astype(str)
    obs["Patient"] = patient
    grid_res = ad.AnnData(X=np.zeros((len(obs), 1), dtype=np.float32), obs=obs)
    grid_res.obsm["spatial"] = obs[["imagecol", "imagerow"]].values

    # cell 34
    grid_res.obs.loc[
        (grid_res.obs["Cell_type"].str.contains("CAF")) & (grid_res.obs["euclidean_normal"] <= 3) & (grid_res.obs["euclidean_normal"] > 0) & (grid_res.obs["euclidean_tumor"] > 3), "CAF_annotation_"
    ] = "Fibroblast"

    grid_res.obs.loc[
        grid_res.obs["Cell_type"].isin(["CAF c0", "CAF c3", "CAF c4"]), "CAF_annotation_"] = "SD CAF"

    # cell 60
    grid_res.obs.loc[
        (grid_res.obs["euclidean_normal"] <= 0), "CAF_annotation_"
    ] = "Normal"

    grid_res.obs.loc[
        (grid_res.obs["euclidean_tumor"] <= 0), "CAF_annotation_"
    ] = "Tumor"

    # cell 61
    grid_res.obs["CAF_annotation_"] = pd.Categorical(
        grid_res.obs["CAF_annotation_"],
        categories=['Tumor', 'Normal', 'SD CAF', 'Fibroblast']
    )

    # cell 62
    grid_res_normal = grid_res

    # cell 63
    grid_res_normal = grid_res_normal[grid_res_normal.obs.index.isin(grid_res_normal.obs["CAF_annotation_"].dropna().index)]

    # cell 65
    grid_res_normal = grid_res_normal[grid_res_normal.obs["CAF_annotation_"].sort_values().index, :]

    # cell 67
    grid_res_normal = grid_res_normal[~grid_res_normal.obs["CAF_annotation_"].isna()]

    # cell 69
    grid_res_normal.obs["CAF_annotation"] = grid_res_normal.obs["CAF_annotation_"].astype(str)

    # cell 70
    grid_res_normal.obs.loc[grid_res_normal.obs["CAF_annotation"] == "SD CAF", "CAF_annotation"] = "NR CAF"

    # cell 72
    grid_res_normal.obs["CAF_annotation"] = pd.Categorical(
        grid_res_normal.obs["CAF_annotation"],
        categories=['Tumor', 'Normal', 'NR CAF', 'Fibroblast']
    )
    return grid_res_normal


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--patients", nargs="+", default=["Pt-7"], help="NR patients to draw (published panel: Pt-7)")
    ap.add_argument("--scale", type=float, default=3, help="output dpi = scale x 100 (notebook output: 100 dpi)")
    args = ap.parse_args()

    t0 = time.time()
    out = config.out_dir("fig5")
    plt.rcParams["figure.dpi"] = BASE_DPI

    rows = []
    for patient in args.patients:
        grid_res_normal = labelled(patient)
        # cell 73
        sq.pl.spatial_scatter(
            grid_res_normal[(grid_res_normal.obs["Patient"] == patient)],
            library_id="spatial",
                shape=None,# size=0.05, #alpha=1,
            color=[
                "CAF_annotation",
            ],
            wspace=0.4, palette=matplotlib.colors.ListedColormap(["black", "gray", "#F9B796", "#D6FFD0"]),
            #save=f"neighbor_SD_CAF_{i}.png"
        )
        plt.savefig(os.path.join(out, f"fig5b_spatial_map_{patient}.png"), dpi=BASE_DPI * args.scale, bbox_inches="tight")
        plt.close("all")
        counts = grid_res_normal.obs["CAF_annotation"].value_counts()
        rows.append({"Patient": patient, **{k: int(counts[k]) for k in ['Tumor', 'Normal', 'NR CAF', 'Fibroblast']}})
        print(f"[fig5b] {patient}: {grid_res_normal.n_obs} squares", flush=True)

    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(out, "fig5b_squares_per_class.tsv"), sep="\t", index=False)
    C.write_summary("fig5b", {
        "panel": "Fig. 5b",
        "patients": list(tab["Patient"]),
        "classes": ['Tumor', 'Normal', 'NR CAF', 'Fibroblast'],
        "n_squares_drawn": int(tab[['Tumor', 'Normal', 'NR CAF', 'Fibroblast']].to_numpy().sum()),
        "output_dpi": BASE_DPI * args.scale,
    }, t0)


if __name__ == "__main__":
    main()
