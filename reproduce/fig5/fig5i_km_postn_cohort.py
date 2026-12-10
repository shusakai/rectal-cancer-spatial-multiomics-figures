#!/usr/bin/env python3
"""Fig. 5i - Kaplan-Meier curve of relapse-free survival by total POSTN expression per
resection section (24 patients).

Source notebook : 20250214_BICRC_integrate.ipynb, cells 384, 418-419, 421, 424
                  (0-based cell index; cell 421 was last run with another gene of the list in
                  cell 418 - the gene is a parameter here, default POSTN as in the figure)
Environment     : envs/deep  (lifelines 0.30.0, scikit-learn 1.6.1)
Inputs (config) : xenium_annotated_h5ad, clinical_metadata_txt
Outputs         : <out_dir>/fig5/fig5i_km_<gene>.(png|pdf)
                  <out_dir>/fig5/fig5i_patient_table_<gene>.tsv   (patient level; keep private)
                  <out_dir>/summary/fig5i.json                    (cutoff, n per group, log-rank P)

Steps of the notebook: sum of the log-normalised expression of the gene over all cells
(tumor, stromal, T and myeloid cells of the annotated object) of the resection sample of each
patient; relapse-free survival in months = round(days from start of chemoradiotherapy / 30);
cutoff = threshold that maximises Youden's index on the ROC curve of relapse vs expression
(sklearn.metrics.roc_curve); 'high' = expression > cutoff; log-rank test (lifelines).

The clinical table is a tab-separated file with one row per patient and the columns
'ID' (Pt-1 ... Pt-24), 'CRT start', 'DFS', 'Final observation' (dates), 'DFS_event' and
'Survial' (0/1; column name as in the original table).  It is not distributed.

Difference from the notebook cell that does not change a value: the expression of the one
gene is read from the file in chunks instead of converting the whole matrix to a data frame.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402
import config  # noqa: E402

C.use_agg()
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lifelines import KaplanMeierFitter  # noqa: E402
from lifelines.plotting import add_at_risk_counts  # noqa: E402
from lifelines.statistics import logrank_test  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gene", default="POSTN")
    args = ap.parse_args()
    t0 = time.time()
    out = config.out_dir("fig5")
    src = config.path("xenium_annotated_h5ad")

    # cells 384, 418-419: obs joined with the expression of the gene; resection samples
    df_metadata = C.read_obs(src, ["Patient", "Timepoint"])
    assert df_metadata.index.is_unique
    df_metadata[args.gene] = C.read_gene_columns(src, [args.gene])[args.gene].values      # float32, as adata.to_df()
    df_metadata = df_metadata[df_metadata["Timepoint"] == "Resection"]
    df_metadata_ = df_metadata[df_metadata["Timepoint"] == "Resection"].copy()

    # cell 421
    df_metadata = df_metadata_.rename(columns={args.gene: "subcluster"}).copy()

    df = pd.read_table(config.path("clinical_metadata_txt"))
    df["CRT start"] = pd.to_datetime(df["CRT start"])
    df["Final observation"] = pd.to_datetime(df["Final observation"])
    df["DFS"] = pd.to_datetime(df["DFS"])
    df["OS_month"] = ((df["Final observation"] - df["CRT start"]).dt.days / 30).round().astype(int)
    df["DFS_month"] = ((df["DFS"] - df["CRT start"]).dt.days / 30).round().astype(int)
    df["OS_event"] = df["Survial"]
    df = df[["ID", "DFS_month", "DFS_event", "OS_month", "OS_event"]]
    df = pd.merge(
        df, df_metadata[["Patient", "subcluster"]].groupby("Patient").sum()[["subcluster"]],
        left_on="ID", right_index=True, how="left"
    )

    fpr, tpr, thresholds = roc_curve(df['DFS_event'], df['subcluster'])

    youden_index = tpr - fpr
    optimal_idx = np.argmax(youden_index)
    optimal_threshold = thresholds[optimal_idx]

    print(f"Optimal threshold by Youden Index: {optimal_threshold}")

    df['subcluster_group'] = np.where(df['subcluster'] > optimal_threshold, 'high', 'low')

    # cell 424
    fig, axes = plt.subplots(figsize=(6, 5.5))

    kmf_high = KaplanMeierFitter()
    kmf_low = KaplanMeierFitter()

    mask_high = df['subcluster_group'] == 'high'
    mask_low = df['subcluster_group'] == 'low'

    kmf_high.fit(df.loc[mask_high, 'DFS_month'], event_observed=df.loc[mask_high, 'DFS_event'], label='high')
    kmf_low.fit(df.loc[mask_low, 'DFS_month'], event_observed=df.loc[mask_low, 'DFS_event'], label='low')

    ax1 = axes
    kmf_high.plot(ax=ax1, color='#DA9264')
    kmf_low.plot(ax=ax1, color='#68A4C7')

    legend = ax1.legend()
    legend.get_frame().set_linewidth(0)

    ax1.set_title('Relapse free survival')
    ax1.set_xlabel('Months')
    ax1.set_ylabel('Survival Probability')
    ax1.grid(False)

    add_at_risk_counts(kmf_high, kmf_low, ax=ax1)

    for ax in ax1.get_figure().axes:
        ax.grid(False)

    logrank_p_dfs = logrank_test(
        df.loc[mask_high, 'DFS_month'],
        df.loc[mask_low, 'DFS_month'],
        event_observed_A=df.loc[mask_high, 'DFS_event'],
        event_observed_B=df.loc[mask_low, 'DFS_event']
    ).p_value
    ax1.text(0.6, 0.1, f'p={logrank_p_dfs:.4f}', transform=ax1.transAxes, fontsize=15)

    plt.tight_layout()
    C.savefig(out, f"fig5i_km_{args.gene}", fig)

    df.rename(columns={"subcluster": f"{args.gene}_sum_resection"}).to_csv(
        os.path.join(out, f"fig5i_patient_table_{args.gene}.tsv"), sep="\t", index=False)

    C.write_summary("fig5i" if args.gene == "POSTN" else f"fig5i_{args.gene}", {
        "gene": args.gene,
        "n_patients": int(len(df)),
        "youden_cutoff": float(optimal_threshold),
        "n_high": int(mask_high.sum()), "n_low": int(mask_low.sum()),
        "events_high": int(df.loc[mask_high, "DFS_event"].sum()), "events_low": int(df.loc[mask_low, "DFS_event"].sum()),
        "logrank_P": float(logrank_p_dfs),
    }, t0)


if __name__ == "__main__":
    main()
