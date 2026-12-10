#!/usr/bin/env python3
"""Fig. 4a - number of cells of each subcluster adjacent to tumor cells in the resection
samples of the eight NR patients.

Source notebook : 20250214_BICRC_integrate.ipynb, cells 222-223, 226, 229-233, 238
                  (0-based cell index)
Environment     : envs/deep  (squidpy 1.6.2, seaborn 0.13.2)
Inputs (config) : xenium_annotated_h5ad
Outputs         : <out_dir>/fig4/fig4a_tumor_adjacent_counts.tsv   (subclusters x Pt-1..Pt-8)
                  <out_dir>/fig4/fig4a_tumor_adjacency.(png|pdf)
                  <out_dir>/summary/fig4a.json

Per sample: Delaunay graph of the cell centroids (squidpy.gr.spatial_neighbors, generic
coordinates) and the cluster-by-cluster edge counts returned by squidpy.gr.nhood_enrichment
('count'); the row 'Tumor' of that matrix is plotted.

Differences from the notebook cell, none of which changes a plotted value:
  * obs and obsm['spatial'] are read without the expression matrix (the graph and the counts
    use labels and coordinates only);
  * cell 226 loops over all 52 samples and cell 229 then keeps the NR resection samples; here
    the loop runs over those eight samples unless --all-samples is given;
  * cell 227 (t tests on every cluster pair, not used in a figure) is omitted.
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
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import squidpy as sq  # noqa: E402


def neighbor_counts(all_samples: bool = False) -> pd.DataFrame:
    """Cells 222-223 and 226: one row per sample, one column per ordered pair of subclusters."""
    src = config.path("xenium_annotated_h5ad")
    adata_high_filtered_concat = C.obs_only_adata(src, ["Sample", "Timepoint", "Response", "leiden"])

    # cell 223
    adata_high_filtered_concat.obs["subcluster"] = adata_high_filtered_concat.obs["leiden"]
    adata_high_filtered_concat.obs["subcluster"] = adata_high_filtered_concat.obs["subcluster"].astype(str)
    adata_high_filtered_concat.obs.loc[
        adata_high_filtered_concat.obs["subcluster"].str.contains("Tumor"), "subcluster"
    ] = "Tumor"
    adata_high_filtered_concat.obs["subcluster"] = pd.Categorical(adata_high_filtered_concat.obs["subcluster"])

    samples = adata_high_filtered_concat.obs["Sample"].unique()
    if not all_samples:
        obs = adata_high_filtered_concat.obs
        samples = obs.loc[(obs["Response"] == "SD") & (obs["Timepoint"] == "Resection"), "Sample"].unique()

    # cell 226
    df_neighbor = pd.DataFrame()
    for sample_name in samples:
        t1 = time.time()
        adata_emt = adata_high_filtered_concat[adata_high_filtered_concat.obs["Sample"] == sample_name].copy()

        order_ls = adata_high_filtered_concat.obs["subcluster"].unique().categories
        adata_emt.obs["subcluster"] = pd.Categorical(
            adata_emt.obs["subcluster"],
            categories=order_ls
        )

        sq.gr.spatial_neighbors(
            adata_emt, coord_type="generic", delaunay=True,
        )

        sq.gr.nhood_enrichment(adata_emt, cluster_key="subcluster", show_progress_bar=False)

        df = pd.DataFrame(
            adata_emt.uns["subcluster_nhood_enrichment"]["count"],
            columns=order_ls,
            index=order_ls
        )

        df = df.stack().reset_index(name='Count')
        df.index = df["level_0"] + "_" + df["level_1"]
        df = df[["Count"]]
        df = df.T

        df["Patient"] = sample_name.split("_")[0]
        df["Timepoint"] = sample_name.split("_")[-1]
        df["Response"] = "SD" if int(sample_name.split("_")[0].split("-")[-1]) <= 8 else "CR" if int(sample_name.split("_")[0].split("-")[-1]) >= 17 else "MPR"
        df_neighbor = pd.concat([df_neighbor, df])
        print(f"[fig4a] {sample_name}: {adata_emt.n_obs:,} cells, {time.time() - t1:.0f} s", flush=True)
    return df_neighbor


def tumor_adjacent_table(df_neighbor: pd.DataFrame) -> pd.DataFrame:
    """Cells 229-233: subclusters x NR patients, sorted as in the notebook."""
    # cell 229
    df_neighbor_tumor = df_neighbor[(df_neighbor["Response"] == "SD") & (df_neighbor["Timepoint"] == "Resection")]
    df_neighbor_tumor.index = df_neighbor_tumor["Patient"]
    df_neighbor_tumor = df_neighbor_tumor.loc[:, df_neighbor_tumor.columns.str.contains("Tumor_")]
    df_neighbor_tumor = df_neighbor_tumor.drop("Tumor_Tumor", axis=1)
    df = df_neighbor_tumor.T

    # cell 230
    df.index = ["_".join(i.split("_")[1:]) for i in df.index]

    # cell 231
    df["median"] = df.iloc[:, 1:].median(axis=1)
    df = df.sort_values(by="median", ascending=False).drop("median", axis=1)

    # cell 233
    original_index = df.index
    stripped_index = original_index.to_series().str.replace(r'^c\d+_', '', regex=True)
    duplicates = stripped_index[stripped_index.duplicated(keep=False)]
    new_index = [
        orig if stripped in duplicates.values else stripped
        for orig, stripped in zip(original_index, stripped_index)
    ]
    df.index = new_index
    return df


def plot(df: pd.DataFrame):
    """Cell 238."""
    df_melted = df.reset_index().melt(id_vars=["index"], var_name="PatientID", value_name="Expression")

    fig, ax = plt.subplots(figsize=(15, 5))
    sns.set(style="ticks")

    sns.violinplot(data=df_melted, x="index", y="Expression", inner=None, color="lightgray")
    for cell in df.index:
        sns.violinplot(
            data=df_melted.groupby("index").get_group(cell), x="index", y="Expression", inner=None, color="lightgray", linewidth=0
        )

    for patient_id, group in df_melted.groupby("PatientID"):
        plt.plot(
            group["index"], group["Expression"], marker='o', label=patient_id,
            markersize=1, linewidth=1.3, alpha=1
        )

    ticks = [1000, 5000, 10000, 15000, 20000, 25000]
    plt.yticks(ticks, labels=[str(t) for t in ticks], fontsize=12)

    plt.xticks(rotation=90, fontsize=12)
    plt.xlabel("")
    plt.ylim(-500, 35000)
    plt.ylabel("Cell number", fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title="Patient")
    plt.grid(True, which='both', axis='both', linestyle='--', linewidth=0.8, color="lightgray")
    ax.set_xlim(-0.7, len(df.index) - 0.5)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=12)

    plt.tight_layout()

    sns.despine(left=True, bottom=False)

    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--all-samples", action="store_true", help="run the graph step on all 52 samples as in cell 226")
    args = ap.parse_args()
    t0 = time.time()
    out = config.out_dir("fig4")

    df_neighbor = neighbor_counts(args.all_samples)
    df = tumor_adjacent_table(df_neighbor)
    df.to_csv(os.path.join(out, "fig4a_tumor_adjacent_counts.tsv"), sep="\t", index_label="Subcluster")

    fig = plot(df)
    C.savefig(out, "fig4a_tumor_adjacency", fig)

    C.write_summary("fig4a", {
        "n_subclusters": int(df.shape[0]),
        "n_patients": int(df.shape[1]),
        "max_count": int(df.values.max()),
        "x_axis_order_first6": list(df.index[:6]),
        "ordering_statistic": "median of columns 2-8 of the NR table (df.iloc[:, 1:].median(axis=1)), descending",
    }, t0)


if __name__ == "__main__":
    main()
