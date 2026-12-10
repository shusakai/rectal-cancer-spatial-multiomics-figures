"""R3-6: the same quantification restricted to the single Fig. 4d ROI.

The cohort-level analysis pools 32 sections and tests populations by pairing
across sections.  This runs the identical comparisons inside **one 500 x 500 um
field** -- the Pt-1_Resection ROI shown in `figures/R3-6_fig4d_Pt-1_Resection.jpg`
-- where the alignment can be judged by eye, cell by cell, against the
PhenoCycler channels.

Why it is worth doing separately: the cohort analysis is only as good as the
registration, and the reader has to take the registration on trust.  In this ROI
they do not: the same figure shows the Xenium cell polygons sitting on the
protein signal.  If the cohort result is real it should reappear here, in a
field where alignment is visually verifiable.

What necessarily changes with one field:

  * the test is **per cell**, not per section.  Pairing across sections is what
    removes staining-intensity differences between slides; inside one section
    there is nothing to pair, so a rank test on individual cells is used with
    the rank-biserial correlation as the effect size.
  * cells are not independent -- neighbouring cells share local staining and
    tissue context -- so the P values here are anti-conservative and are read as
    descriptive support for the cohort result, not as an independent test.

The ROI bounds are those of the figure: x 2500-3000 um, y 1700-2200 um in
Xenium coordinates.

Output: results/R3-6_roi_lineage.csv      lineage markers by compartment
        results/R3-6_roi_caf_stats.csv    NR CAF vs other CAF
        results/R3-6_roi_myeloid_stats.csv NR myeloid vs other myeloid
        results/R3-6_roi_cells.csv        the cells used, for the figure
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import (  # noqa: E402
    NR_CAF_SUBCLUSTERS, NR_MYELOID_SUBCLUSTERS, RESULTS_DIR)

SAMPLE = "Pt-1_Resection"
ROI = dict(x0=2500.0, x1=3000.0, y0=1700.0, y1=2200.0)

CAF_MARKERS = ["SMA", "Collagen I", "Podoplanin", "Mac2/Galectin-3", "Vimentin"]
MYE_MARKERS = ["CD68", "CD14", "IDO1"]
LINEAGE = {"SMA": "CAF", "Collagen I": "CAF", "Podoplanin": "CAF",
           "CD68": "Myeloid", "CD14": "Myeloid", "CD3e": "T cell",
           "CD45": "T cell", "Pan-Cytokeratin": "Tumor", "EpCAM": "Tumor"}


def rank_biserial(a: np.ndarray, b: np.ndarray) -> float:
    """Effect size for Mann-Whitney: +1 means every a exceeds every b."""
    u = stats.mannwhitneyu(a, b, alternative="two-sided").statistic
    return float(2 * u / (len(a) * len(b)) - 1)


def compare(d: pd.DataFrame, col: str, a_lab: str, b_lab: str,
            markers: list[str]) -> pd.DataFrame:
    rows = []
    for m in markers:
        a = d.loc[d[col] == a_lab, m].dropna().to_numpy()
        b = d.loc[d[col] == b_lab, m].dropna().to_numpy()
        if len(a) < 10 or len(b) < 10:
            continue
        p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
        rows.append(dict(marker=m, comparison=f"{a_lab} vs {b_lab}",
                         n_a=len(a), n_b=len(b),
                         mean_a=a.mean(), mean_b=b.mean(),
                         median_a=float(np.median(a)),
                         median_b=float(np.median(b)),
                         log2FC=np.log2((a.mean() + 1) / (b.mean() + 1)),
                         rank_biserial=rank_biserial(a, b), P=float(p)))
    return pd.DataFrame(rows)


def main() -> None:
    d = pd.read_parquet(os.path.join(RESULTS_DIR,
                                     "phenocycler_cell_intensities.parquet"))
    roi = d[(d["Sample"] == SAMPLE)
            & d["x_um"].between(ROI["x0"], ROI["x1"])
            & d["y_um"].between(ROI["y0"], ROI["y1"])].copy()
    lin = roi["Cell_type_integrate"].astype(str)
    sub = roi["subcluster"].astype(str)
    print(f"{SAMPLE} ROI x {ROI['x0']:.0f}-{ROI['x1']:.0f}, "
          f"y {ROI['y0']:.0f}-{ROI['y1']:.0f} um: {len(roi):,} cells")
    print(lin.value_counts().to_string())

    # ---------------------------------------------------- lineage validation
    spec = roi.groupby(lin, observed=True)[list(LINEAGE)].mean()
    rows = []
    for m, exp in LINEAGE.items():
        s = spec[m]
        rows.append(dict(marker=m, expected=exp, observed_top=s.idxmax(),
                         correct=bool(s.idxmax() == exp),
                         fold_vs_others=float(s[exp] / s.drop(exp).mean())))
    val = pd.DataFrame(rows)
    spec.to_csv(os.path.join(RESULTS_DIR, "R3-6_roi_compartment_means.csv"))
    val.to_csv(os.path.join(RESULTS_DIR, "R3-6_roi_lineage.csv"), index=False)
    print(f"\nlineage markers highest in the expected compartment: "
          f"{int(val.correct.sum())}/{len(val)}")
    print(val.round(2).to_string(index=False))

    # ------------------------------------------------------------- CAF states
    # three groups: the two CAF states, plus the remaining microenvironment.
    # Tumour cells are excluded from the third group -- they dominate the field
    # and several of these channels are bright in tumour, which swamps the
    # stromal comparison the panel is about.
    roi["caf_group"] = np.where(
        lin == "Tumor", None,
        np.where(lin != "CAF", "Other TME cell",
                 np.where(sub.isin(NR_CAF_SUBCLUSTERS), "NR CAF",
                          "other CAF")))
    caf = pd.concat([
        compare(roi, "caf_group", "NR CAF", "other CAF", CAF_MARKERS),
        compare(roi, "caf_group", "NR CAF", "Other TME cell", CAF_MARKERS),
        compare(roi, "caf_group", "other CAF", "Other TME cell", CAF_MARKERS),
    ], ignore_index=True)
    from statsmodels.stats.multitest import multipletests
    caf["q_BH"] = multipletests(caf["P"], method="fdr_bh")[1]
    caf.to_csv(os.path.join(RESULTS_DIR, "R3-6_roi_caf_stats.csv"), index=False)
    print("\nCAF states within the ROI (per-cell Mann-Whitney):")
    print(caf.round(4).to_string(index=False))

    # --------------------------------------------------------- myeloid states
    roi["mye_group"] = np.where(
        lin == "Tumor", None,
        np.where(lin != "Myeloid", "Other TME cell",
                 np.where(sub.isin(NR_MYELOID_SUBCLUSTERS), "NR myeloid",
                          "other myeloid")))
    mye = pd.concat([
        compare(roi, "mye_group", "NR myeloid", "other myeloid", MYE_MARKERS),
        compare(roi, "mye_group", "NR myeloid", "Other TME cell", MYE_MARKERS),
        compare(roi, "mye_group", "other myeloid", "Other TME cell",
                MYE_MARKERS),
    ], ignore_index=True)
    mye["q_BH"] = multipletests(mye["P"], method="fdr_bh")[1]
    mye.to_csv(os.path.join(RESULTS_DIR, "R3-6_roi_myeloid_stats.csv"),
               index=False)
    print("\nMyeloid states within the ROI:")
    print(mye.round(4).to_string(index=False))

    keep = (["cell_id", "x_um", "y_um", "subcluster", "Cell_type_integrate",
             "caf_group", "mye_group"]
            + sorted(set(CAF_MARKERS + MYE_MARKERS + list(LINEAGE))))
    roi[keep].to_csv(os.path.join(RESULTS_DIR, "R3-6_roi_cells.csv"),
                     index=False)
    print("\nwrote results/R3-6_roi_*.csv")


if __name__ == "__main__":
    main()
