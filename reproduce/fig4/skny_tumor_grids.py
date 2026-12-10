#!/usr/bin/env python3
"""10-um grids with the distance of every square from the tumor contour, one file per resection
sample of the NR patients.  Input of Fig. 4c (fig4c_neighborhood_heatmap.py) and of
Supplementary Fig. 5b-d (supp/sfig05ab_nr_populations.py, supp/sfig05cd_ligand_receptor.py).

Source notebook : 20250311_BICRC_SKNY_tumor_extraction.ipynb, cells 4 (reproduce/skny_distance.py)
                  and 7-10 (0-based cell index)
Environment     : envs/skny  (Python 3.8; stlearn 0.4.12, opencv-python 4.10, networkx 3.1)
Inputs (config) : xenium_annotated_h5ad
Outputs         : skny_tumor_grid_h5ad {sample}   (BICRC_SKNY_tumor_<sample>.h5ad)

Per sample: cells are binned into 10-um squares (stlearn.tl.cci.grid; a square takes the most
frequent subcluster label of its cells; tumor cells carry the label "Tumor"); the tumor region
is contoured and the distance of every square from the contour is computed (calculate_distance;
unit = squares of 10 um, negative inside the tumor region) and stored as obs["euclidean"].

Two modes
  default            the squares carry labels, cell counts, coordinates and distances; the
                     expression matrix handed to stlearn is a one-column placeholder.  This is
                     all that Fig. 4c and Supplementary Fig. 5b read.  About 1 min per sample,
                     2 GB.
  --with-expression  as in the notebook cell: the expression of a square is the sum over its
                     cells (5,001 genes).  stlearn builds a dense squares x genes array (9-13 GB
                     per sample) in addition to the cells, so about 32 GB of memory are needed.
                     Required for Supplementary Fig. 5c, d.  This mode was not run when the
                     release was validated (supp/sfig05cd_ligand_receptor.py was run on the
                     grid files of the original analysis).

Existing output files are never overwritten unless --overwrite is given.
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
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import stlearn as st  # noqa: E402

from skny_distance import calculate_distance  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--with-expression", action="store_true", help="sum the expression per square, as in the notebook (about 32 GB RAM)")
    ap.add_argument("--samples", nargs="*", help="subset of samples (default: all NR resection samples)")
    ap.add_argument("--n-cpus", type=int, default=32, help="threads of stlearn.tl.cci.grid (notebook: 32)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    f_in = config.path("xenium_annotated_h5ad")

    # cells 7-9
    if args.with_expression:
        adata = ad.read_h5ad(f_in)
        adata = adata[(adata.obs["Response"] == "SD") & (adata.obs["Timepoint"] == "Resection")]
        adata.uns["spatial"] = adata.obsm["spatial"]
    else:
        obs = C.read_obs(f_in, ["imagecol", "imagerow", "Sample", "Response", "Timepoint", "subcluster"])
        keep = ((obs["Response"] == "SD") & (obs["Timepoint"] == "Resection")).values
        spatial = C.read_obsm(f_in, "spatial")[keep]
        obs = obs[keep]
        adata = ad.AnnData(X=np.zeros((len(obs), 1), dtype=np.float32), obs=obs)
        adata.obsm["spatial"] = spatial
        adata.uns["spatial"] = adata.obsm["spatial"]

    n_done = 0
    for i in adata.obs["Sample"].unique():                                        # cell 10
        if args.samples and i not in args.samples:
            continue
        f_out = config.path("skny_tumor_grid_h5ad", must_exist=False, sample=i)
        if os.path.exists(f_out) and not args.overwrite:
            print(f"[skny_tumor_grids] {i}: {f_out} exists - skipped (use --overwrite to replace it)", flush=True)
            continue
        t1 = time.time()
        adata_sample = adata[adata.obs["Sample"] == i]
        # Gridding at 10 um interval using stlearn
        N_COL = int((adata_sample.obs.imagecol.max() - adata_sample.obs.imagecol.min()) / 10)
        N_ROW = int((adata_sample.obs.imagerow.max() - adata_sample.obs.imagerow.min()) / 10)
        grid = st.tl.cci.grid(adata_sample, n_row=N_ROW, n_col=N_COL, n_cpus=args.n_cpus, verbose=False, use_label="subcluster",)

        grid.obs = pd.merge(
            grid.obs, pd.get_dummies(grid.obs["subcluster"], dtype=int).astype(float).replace(0, -1),
            right_index=True, left_index=True, how="left"
        )

        grid = calculate_distance(
            grid, use_label='Tumor',
        )

        df_region = pd.DataFrame(
            np.array(grid.shortest["euclidean"]).reshape(N_ROW, N_COL).T.reshape(N_ROW * N_COL),
            index=["grid_" + str(i+1) for i in range(N_ROW * N_COL)], columns=["euclidean"]
        )

        grid.obs = pd.merge(
            grid.obs, df_region,
            right_index=True, left_index=True, how="left"
        )
        os.makedirs(os.path.dirname(f_out), exist_ok=True)
        grid.write_h5ad(f_out)
        n_done += 1
        print(f"[skny_tumor_grids] {i}: {adata_sample.n_obs} cells, {N_COL} x {N_ROW} squares, "
              f"{grid.n_obs} with cells -> {f_out} | {time.time() - t1:.0f} s", flush=True)

    print(f"[skny_tumor_grids] {n_done} file(s) written, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
