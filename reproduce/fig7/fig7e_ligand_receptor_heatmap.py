#!/usr/bin/env python3
"""Fig. 7e - heatmap of the ligand-receptor interactions from NR CAFs to adjacent tumor cells,
per NR patient.

Source notebook : 20250311_BICRC_SKNY_tumor_extraction.ipynb, cells 166-170, 174-176
                  (0-based cell index)
Environment     : envs/deep  (statsmodels 0.14.6, seaborn 0.13.2)
Inputs (config) : lr_significant_spots_txt   all_lr_each_patients.txt   (pairs x patients)
                  lr_pvalue_txt              all_lr_each_p_patients.txt (pairs x patients)
                  both written by the notebook from the stLearn analysis
                  (fig7e_stlearn_ligand_receptor.py)
Outputs         : <out_dir>/fig7/fig7e_values.tsv
                  <out_dir>/fig7/fig7e_ligand_receptor_heatmap.(png|pdf)
                  <out_dir>/summary/fig7e.json

Values: number of grid spots with a significant interaction between an NR CAF sender and an
adjacent tumor-cell receiver (colour) and the permutation P value of that cell-type pair.
P values of the whole pair x patient matrix are adjusted together (statsmodels multipletests,
method='fdr_bh'; cell 170); a star marks adjusted P < 0.05.

The cell that drew the published heatmap is not part of the saved notebook (cells 173-176 draw
seaborn heatmaps of the same table without stars).  The drawing below follows those cells and
adds what the published panel shows: the 29 pairs of the panel in its order, colour scale 0-300
and the stars.  The published panel does not show five pairs of the saved tables
(TGFB1/2/3_TGFBR2, DLL1_NOTCH2, JAG1_NOTCH1).
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402
import config  # noqa: E402

C.use_agg()
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

# pairs of the published panel, left to right, with their pathway group
LR_SHOWN = [("TGF-β", ["TGFB1_TGFBR1", "TGFB2_TGFBR1", "TGFB3_TGFBR1"]),
            ("Notch", ["DLL1_NOTCH1", "DLL1_NOTCH3", "JAG1_NOTCH2", "JAG1_NOTCH3"]),
            ("Wnt", ["WNT1_FZD1", "WNT1_FZD3", "WNT1_LRP5"]),
            ("ncWnt", ["WNT5A_FZD1", "WNT5A_FZD3", "WNT5A_LRP5"]),
            ("IL6", ["IL6_IL6R", "IL6_IL6ST", "LIF_IL6ST", "OSM_IL6ST"]),
            ("VEGF", ["VEGFB_KDR", "VEGFB_NRP1", "VEGFA_KDR", "VEGFA_NRP1"]),
            ("Hedgehog", ["SHH_PTCH1", "IHH_PTCH1", "SHH_SMO", "IHH_SMO"]),
            ("TNF-α", ["TNF_TNFRSF1A", "TNF_TNFRSF1B", "TNFSF10_TNFRSF10A", "TNFSF10_TNFRSF10B"])]


def main():
    t0 = time.time()
    out = config.out_dir("fig7")

    # cell 167
    df_res = pd.read_table(config.path("lr_significant_spots_txt"), index_col=0)
    df_p_res = pd.read_table(config.path("lr_pvalue_txt"), index_col=0)

    # cell 169
    df_res = df_res.loc[:, sorted(df_res.columns)]
    df_p_res = df_p_res.loc[:, sorted(df_p_res.columns)]

    # cell 170
    p_values_flat = df_p_res.values.flatten()

    _, q_values_flat, _, _ = multipletests(p_values_flat, method='fdr_bh')

    df_q_res = pd.DataFrame(q_values_flat.reshape(df_p_res.shape),
                            index=df_p_res.index,
                            columns=df_p_res.columns)

    lr_ls = [lr for _, pairs in LR_SHOWN for lr in pairs]
    group_of = {lr: grp for grp, pairs in LR_SHOWN for lr in pairs}
    stars = (df_q_res.loc[lr_ls] < 0.05).replace({True: "*", False: ""})

    # cells 174-176, with the colour scale and the stars of the published panel
    fig, ax = plt.subplots(figsize=(10, 2))
    sns.heatmap(df_res.loc[lr_ls, sorted(df_res.columns)].T, ax=ax, cmap="Reds", vmin=0, vmax=300,
                annot=stars.T, fmt="", annot_kws={"color": "black"})
    x = 0
    for grp, pairs in LR_SHOWN:
        ax.text(x + len(pairs) / 2, -0.3, grp, ha="center", va="bottom", fontsize=9)
        x += len(pairs)
        ax.axvline(x, color="white", lw=2)
    C.savefig(out, "fig7e_ligand_receptor_heatmap", fig)

    rows = []
    for lr in lr_ls:
        for pt in df_res.columns:
            rows.append({"pathway_group": group_of[lr], "ligand_receptor": lr, "patient": pt,
                         "n_significant_spots": int(df_res.loc[lr, pt]), "P": float(df_p_res.loc[lr, pt]),
                         "adjusted_P": float(df_q_res.loc[lr, pt]), "star": bool(df_q_res.loc[lr, pt] < 0.05)})
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(out, "fig7e_values.tsv"), sep="\t", index=False)

    C.write_summary("fig7e", {
        "source": "tables saved by the notebook; the stLearn analysis was not re-run",
        "test": "stLearn cell-cell interaction permutation test (NR CAF -> adjacent tumor cells), per patient; "
                "Benjamini-Hochberg adjustment over the flattened pair x patient matrix",
        "n_pairs_in_tables": int(df_res.shape[0]), "n_patients": int(df_res.shape[1]),
        "n_pairs_displayed": int(len(lr_ls)),
        "n_cells_displayed": int(len(tab)),
        "n_stars_displayed": int(tab["star"].sum()),
        "n_displayed_cells_with_unadjusted_P_below_0.05": int((tab["P"] < 0.05).sum()),
        "max_n_significant_spots_displayed": int(tab["n_significant_spots"].max()),
    }, t0)


if __name__ == "__main__":
    main()
