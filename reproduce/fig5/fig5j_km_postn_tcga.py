#!/usr/bin/env python3
"""Fig. 5j - Kaplan-Meier curve of overall survival in the TCGA colorectal cancer cohort
stratified by POSTN expression.

Source notebook : 20250214_BICRC_integrate.ipynb, cells 399-401 (0-based cell index)
Environment     : envs/deep  (pandas 2.2.3, lifelines 0.30.0, scikit-learn 1.6.1)
Inputs (config) : tcga_colon_postn_txt, tcga_rectum_postn_txt
                  (Human Protein Atlas, POSTN, pathology section, TCGA colon and rectum
                  adenocarcinoma: tab-separated tables with the columns Sample, Description,
                  TPM; see README, section "Data")
Outputs         : <out_dir>/fig5/fig5j_km_tcga_postn.(png|pdf)
                  <out_dir>/fig5/fig5j_sample_table.tsv
                  <out_dir>/summary/fig5j.json   (cutoff, n per group, log-rank P)

The data preparation is cell 399 with one correction: the colon and rectum tables are
concatenated with ignore_index=True.  The survival status and time are parsed from the last two
fields of 'Description' into a second data frame, which is joined to the table on the row
labels; without ignore_index the 88 rectal samples kept the row labels 0-87 and were joined to
the survival records of the first 88 colon samples.  With the correction every sample is
analysed with its own record; this is the analysis of the published panel (corrected in the
second revision of the manuscript).  Months = (days / 30) through the timedelta conversion of
the cell.  Cutoff = threshold that maximises Youden's index on the ROC curve of death vs TPM;
'high' = TPM > cutoff; log-rank test (cell 400); plot styling of cell 401.
"""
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
    t0 = time.time()
    out = config.out_dir("fig5")

    # ------------------------------------------------------------------ cell 399
    df_colon = pd.read_table(config.path("tcga_colon_postn_txt"))
    df_rect = pd.read_table(config.path("tcga_rectum_postn_txt"))
    df = pd.concat([df_colon, df_rect], ignore_index=True)   # correction: see the header

    df_des = pd.DataFrame(
        [i.split(", ")[-2:] for i in df["Description"]],
        columns=["OS_event", "OS_day"]
    )
    df = pd.merge(
        df, df_des,
        right_index=True, left_index=True, how="left"
    )

    df["OS_day"] = [int(i.split(" ")[0]) if i is not None else np.nan for i in df["OS_day"]]
    df["OS_day"] = pd.to_timedelta(df["OS_day"])
    df["OS_day"][0] - df["OS_day"][0]
    df["OS_month"] = (df["OS_day"] / 30).round().astype(int)
    df["OS_event"] = df["OS_event"].replace({
        "alive": 0,
        "dead": 1
    })
    df = df.rename(columns={"TPM": "subcluster"})

    # ------------------------------------------------------------------ cell 400
    fpr, tpr, thresholds = roc_curve(df['OS_event'], df['subcluster'])

    youden_index = tpr - fpr
    optimal_idx = np.argmax(youden_index)
    optimal_threshold = thresholds[optimal_idx]

    print(f"Optimal threshold by Youden Index: {optimal_threshold}")

    df['subcluster_group'] = np.where(df['subcluster'] > optimal_threshold, 'high', 'low')

    mask_high = df['subcluster_group'] == 'high'
    mask_low = df['subcluster_group'] == 'low'

    logrank_p_os = logrank_test(df.loc[mask_high, 'OS_month'], df.loc[mask_low, 'OS_month'], event_observed_A=df.loc[mask_high, 'OS_event'], event_observed_B=df.loc[mask_low, 'OS_event']).p_value

    # ------------------------------------------------------------------ cell 401
    fig, axes = plt.subplots(figsize=(6, 5.5))

    kmf_high = KaplanMeierFitter()
    kmf_low = KaplanMeierFitter()

    kmf_high.fit(df.loc[mask_high, 'OS_month'], event_observed=df.loc[mask_high, 'OS_event'], label='high')
    kmf_low.fit(df.loc[mask_low, 'OS_month'], event_observed=df.loc[mask_low, 'OS_event'], label='low')

    ax1 = axes
    kmf_high.plot(ax=ax1, color='#DA9264')
    kmf_low.plot(ax=ax1, color='#68A4C7')

    legend = ax1.legend()
    legend.get_frame().set_linewidth(0)

    ax1.set_title('TCGA colorectal cancer')
    ax1.set_xlabel('Months')
    ax1.set_ylabel('Survival Probability')
    ax1.grid(False)

    add_at_risk_counts(kmf_high, kmf_low, ax=ax1)

    for ax in ax1.get_figure().axes:
        ax.grid(False)

    logrank_p_dfs = logrank_test(
        df.loc[mask_high, 'OS_month'],
        df.loc[mask_low, 'OS_month'],
        event_observed_A=df.loc[mask_high, 'OS_event'],
        event_observed_B=df.loc[mask_low, 'OS_event']
    ).p_value
    ax1.text(0.6, 0.1, f'p={logrank_p_dfs:.4f}', transform=ax1.transAxes, fontsize=15)

    plt.tight_layout()
    C.savefig(out, "fig5j_km_tcga_postn", fig)

    df.rename(columns={"subcluster": "TPM"}).to_csv(os.path.join(out, "fig5j_sample_table.tsv"), sep="\t", index=False)

    C.write_summary("fig5j", {
        "n_samples": int(len(df)), "n_colon": int(len(df_colon)), "n_rectum": int(len(df_rect)),
        "youden_cutoff_TPM": float(optimal_threshold),
        "n_high": int(mask_high.sum()), "n_low": int(mask_low.sum()),
        "events_high": int(df.loc[mask_high, "OS_event"].sum()), "events_low": int(df.loc[mask_low, "OS_event"].sum()),
        "logrank_P": float(logrank_p_os),
    }, t0)


if __name__ == "__main__":
    main()
