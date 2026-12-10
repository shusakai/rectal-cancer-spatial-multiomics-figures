#!/usr/bin/env python3
"""Fig. 7e (analysis) - stLearn ligand-receptor interaction analysis between NR CAFs and
adjacent tumor cells, one run per NR patient.

Source notebook : 20250311_BICRC_SKNY_tumor_extraction.ipynb, cell 163 (0-based cell index);
                  input object written by cell 146 of the same notebook
Environment     : envs/skny  (Python 3.8; stlearn 0.4.12)
Inputs (config) : caf_tumor_integrate_h5ad   cells of the NR resection samples labelled
                                             "NR CAF", "pCR CAF", "Neighbor", "Not_neighbor"
                                             (tumor cells adjacent / not adjacent to NR CAFs,
                                             see fig7bd_tumor_adjacent_to_nrcaf.py) and the
                                             "Fibroblast" grid squares of Fig. 5e
                  lr_significant_spots_txt   only with --pairs-of-saved-tables
Outputs         : <out_dir>/fig7/rerun/lr_significant_spots.tsv   (pairs x patients)
                  <out_dir>/fig7/rerun/lr_pvalue.tsv
                  <out_dir>/fig7/rerun/lr_summary_<patient>.tsv

Per patient: cells are binned into a 50 x 50 grid (stlearn.tl.cci.grid with the cell labels as
spot composition); st.tl.cci.run (LR scores with random-pair background), st.tl.cci.adj_pvals
(per spot, fdr_bh, 0.05), st.tl.cci.run_cci (cell-type pairs among the significant spots).
Reported per LR pair: the number of significant spots with NR CAF as sender and "Neighbor"
tumor cells as receiver, and the P value of that cell-type pair.

STATUS - NOT VALIDATED.  The two tables behind the published panel were written by an earlier
state of this cell.  The cell as saved in the notebook (reproduced below) tests another list of
pairs and uses n_perms=1; the list of pairs and the number of permutations of the run that
produced the published tables are not recorded.  The analysis draws random pairs and
permutations without a seed, so two runs do not give identical numbers.  A test run of the
cell as saved (one patient) did not return the values of the saved tables (VALIDATION.md).  The published panel is
drawn from the saved tables by fig7e_ligand_receptor_heatmap.py.  `--pairs-of-saved-tables`
tests the 34 pairs of the saved tables instead of the list of the cell; `--n-perms` sets the
number of permutations of st.tl.cci.run_cci.  The network plot of the cell (st.pl.ccinet_plot)
is not drawn.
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
import pandas as pd  # noqa: E402
import stlearn as st  # noqa: E402

LRS = [
    "SHH_PTCH1", "IHH_PTCH1",
    "TGFB1_TGFBR1", "TGFB1_TGFBR2",
    "TGFB2_TGFBR1", "TGFB2_TGFBR2",
    "TGFB3_TGFBR1", "TGFB3_TGFBR2",
    "TNF_TNFRSF1A", "TNF_TNFRSF1B",
    "IL6_IL6R", "IL6_IL6ST",
    "IL2_IL2RA", "IL2_IL2RB", "IL2_IL2RG",
    "DLL1_NOTCH1", "DLL1_NOTCH2", "DLL1_NOTCH3", "DLL1_NOTCH4",
    "DLL4_NOTCH1", "DLL4_NOTCH2", "DLL4_NOTCH3", "DLL4_NOTCH4",
    "JAG1_NOTCH1", "JAG1_NOTCH2", "JAG1_NOTCH3", "JAG1_NOTCH4",
    "WNT1_FZD1", "WNT1_FZD3", "WNT1_LRP5", "WNT1_LRP6",
    "WNT5A_FZD1", "WNT5A_FZD3", "WNT5A_LRP5", "WNT5A_LRP6",
    "FASLG_FAS", "TNFSF10_TNFRSF10A", "TNFSF10_TNFRSF10B",
    "VEGFA_KDR",
    "IFNG_IFNGR1", "IFNG_IFNGR2",
    "IFNA1_IFNAR1", "IFNA1_IFNAR2",
    "IFNB1_IFNAR1", "IFNB1_IFNAR2"
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--patients", nargs="*", help="subset of patients (default: all)")
    ap.add_argument("--pairs-of-saved-tables", action="store_true", help="test the pairs listed in lr_significant_spots_txt")
    ap.add_argument("--n-perms", type=int, default=1, help="permutations of st.tl.cci.run_cci (cell as saved: 1)")
    ap.add_argument("--n-cpus", type=int, default=32)
    args = ap.parse_args()
    t0 = time.time()
    out = config.out_dir("fig7", "rerun")

    adata = ad.read_h5ad(config.path("caf_tumor_integrate_h5ad"))
    lrs_in = LRS
    if args.pairs_of_saved_tables:
        lrs_in = pd.read_table(config.path("lr_significant_spots_txt"), index_col=0).index.tolist()

    df_res = pd.DataFrame()
    df_prop_res = pd.DataFrame()
    df_p_res = pd.DataFrame()

    for sample in adata.obs["Patient"].unique():
        if args.patients and sample not in args.patients:
            continue
        adata_sample = adata[adata.obs["Patient"] == sample]

        adata_sample.uns["spatial"] = adata_sample.obsm["spatial"]

        n_ = 50
        # Gridding.
        grid = st.tl.cci.grid(adata_sample, n_row=n_, n_col=n_, use_label='CAF_annotation_')
        print(grid.shape)

        lrs = list(lrs_in)

        # Running the analysis #
        st.tl.cci.run(grid, lrs,
                      min_spots=20,
                      distance=100,
                      n_pairs=100,
                      n_cpus=args.n_cpus,
                      )

        lr_info = grid.uns['lr_summary']
        lr_info.to_csv(os.path.join(out, f"lr_summary_{sample}.tsv"), sep="\t")

        st.tl.cci.adj_pvals(grid, correct_axis='spot',
                            pval_adj_cutoff=0.05, adj_method='fdr_bh')

        st.tl.cci.run_cci(grid, 'CAF_annotation_',
                          min_spots=2,
                          spot_mixtures=True,
                          cell_prop_cutoff=0.1,
                          sig_spots=True,
                          n_perms=args.n_perms,
                          n_cpus=args.n_cpus,
                          )

        sig_lrs_ls = []
        sig_lrs_prop_ls = []
        sig_lrs_p_ls = []

        for lr in grid.uns["per_lr_cci_CAF_annotation_"].keys():
            sig_lrs_ls += [grid.uns["per_lr_cci_CAF_annotation_"][lr].loc["NR CAF", "Neighbor"]]
            sig_lrs_prop_ls += [
                grid.uns["per_lr_cci_CAF_annotation_"][lr].loc["NR CAF", "Neighbor"] / grid.uns["per_lr_cci_CAF_annotation_"][lr].sum().sum()
            ]
            sig_lrs_p_ls += [grid.uns["per_lr_cci_pvals_CAF_annotation_"][lr].loc["NR CAF", "Neighbor"]]

        df = pd.DataFrame(
            sig_lrs_ls,
            grid.uns["per_lr_cci_CAF_annotation_"].keys(),
            [sample]
        )
        df_prop = pd.DataFrame(
            sig_lrs_prop_ls,
            grid.uns["per_lr_cci_CAF_annotation_"].keys(),
            [sample]
        )
        df_p = pd.DataFrame(
            sig_lrs_p_ls,
            grid.uns["per_lr_cci_pvals_CAF_annotation_"].keys(),
            [sample]
        )
        df_res = pd.concat([df_res, df], axis=1)
        df_prop_res = pd.concat([df_prop_res, df_prop], axis=1)
        df_p_res = pd.concat([df_p_res, df_p], axis=1)
        print(f"[fig7e stlearn] {sample}: {grid.n_obs} spots, {len(df)} pairs tested | {time.time() - t0:.0f} s", flush=True)

    # cell 166
    df_res.to_csv(os.path.join(out, "lr_significant_spots.tsv"), sep="\t")
    df_p_res.to_csv(os.path.join(out, "lr_pvalue.tsv"), sep="\t")
    print(f"[fig7e stlearn] tables written to {out} | {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
