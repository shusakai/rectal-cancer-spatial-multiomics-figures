"""R3-9 step A: derive transferable transcriptional signatures from the Xenium data.

R3-9 is the validation in independent LARC cohorts treated with neoadjuvant
chemoradiotherapy.  It goes through public bulk transcriptomes, and that
requires turning each cell state into a gene signature that a bulk array can
score.

Signatures are one-vs-rest Wilcoxon marker sets computed on the annotated Xenium
object (already log-normalised).  Cells are subsampled per subcluster so that a
large cluster cannot dominate the ranking, and the background is the whole
remaining cohort rather than a matched set, because in bulk tissue the "rest" is
also everything else.

Two contrasts are produced for each CAF state:
  <state>            one-vs-rest across all cells  -- what bulk actually sees
  <state>_vs_CAF     the same state against the other CAFs only -- specific to
                     the CAF programme, and the control that shows a positive
                     result is not simply "more stroma"
`panCAF` is the stroma-content control.

Caveat: the 5,001-gene Xenium panel omits several
canonical fibroblast genes (COL1A1, DCN, LUM, ACTA2), so these signatures are
panel-restricted by construction.

Output: results/R3-9_signatures.csv, results/R3-9_signatures.gmt
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
import scanpy as sc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import (  # noqa: E402
    NR_CAF_NO_BOUNDARY, NR_CAF_SUBCLUSTERS, PCR_CAF_SUBCLUSTERS, RESULTS_DIR,
    XENIUM_ANNOT_H5AD)

MAX_PER_SUBCLUSTER = 15000
TOP_N = 50
MIN_LOG2FC = 0.5
MAX_PADJ = 0.01
SEED = 0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def subsample(adata: sc.AnnData) -> sc.AnnData:
    rng = np.random.default_rng(SEED)
    keep = []
    for _, idx in pd.Series(np.arange(adata.n_obs),
                            index=adata.obs["subcluster"].to_numpy()).groupby(level=0):
        v = idx.to_numpy()
        keep.append(rng.choice(v, MAX_PER_SUBCLUSTER, replace=False)
                    if len(v) > MAX_PER_SUBCLUSTER else v)
    keep = np.sort(np.concatenate(keep))
    log(f"subsampled {adata.n_obs:,} -> {len(keep):,} cells "
        f"(max {MAX_PER_SUBCLUSTER:,} per subcluster)")
    return adata[keep].copy()


def one_vs_rest(adata: sc.AnnData, members: list[str], name: str,
                restrict: np.ndarray | None = None) -> pd.DataFrame:
    """Wilcoxon markers of `members` against everything else in `restrict`."""
    a = adata if restrict is None else adata[restrict].copy()
    grp = np.where(a.obs["subcluster"].isin(members), name, "rest")
    if (grp == name).sum() < 50 or (grp == "rest").sum() < 50:
        raise ValueError(f"{name}: too few cells")
    a.obs["_grp"] = pd.Categorical(grp, categories=[name, "rest"])
    sc.tl.rank_genes_groups(a, "_grp", groups=[name], reference="rest",
                            method="wilcoxon", tie_correct=False)
    d = sc.get.rank_genes_groups_df(a, group=name)
    d["signature"] = name
    d["n_in"] = int((grp == name).sum())
    d["n_out"] = int((grp == "rest").sum())
    return d


def main() -> None:
    log(f"reading {XENIUM_ANNOT_H5AD}")
    adata = sc.read_h5ad(XENIUM_ANNOT_H5AD)
    adata.obs["subcluster"] = adata.obs["subcluster"].astype(str)
    adata = subsample(adata)

    caf_like = np.array([
        s for s in adata.obs["subcluster"].unique()
        if s in set(NR_CAF_SUBCLUSTERS) | set(PCR_CAF_SUBCLUSTERS)
        or (adata.obs.loc[adata.obs["subcluster"] == s,
                          "Cell_type_integrate"].iloc[0] == "CAF")])
    log(f"CAF compartment: {len(caf_like)} subclusters, "
        f"{int(adata.obs['subcluster'].isin(caf_like).sum()):,} cells "
        f"(subsampled)")
    is_caf = adata.obs["subcluster"].isin(caf_like).to_numpy()

    definitions = [
        ("POSTN_CAF", ["c3_POSTN+_CAF"], None),
        ("NR_CAF", NR_CAF_SUBCLUSTERS, None),
        ("NR_CAF_noBoundary", NR_CAF_NO_BOUNDARY, None),
        ("pCR_CAF", PCR_CAF_SUBCLUSTERS, None),
        ("panCAF", list(caf_like), None),
        ("POSTN_CAF_vs_CAF", ["c3_POSTN+_CAF"], is_caf),
        ("NR_CAF_vs_CAF", NR_CAF_SUBCLUSTERS, is_caf),
        ("NR_CAF_noBoundary_vs_CAF", NR_CAF_NO_BOUNDARY, is_caf),
        ("pCR_CAF_vs_CAF", PCR_CAF_SUBCLUSTERS, is_caf),
    ]

    frames = []
    for name, members, restrict in definitions:
        log(f"DE: {name}  ({', '.join(members) if len(members) < 5 else f'{len(members)} subclusters'})")
        frames.append(one_vs_rest(adata, members, name, restrict))
    de = pd.concat(frames, ignore_index=True)
    de.to_csv(os.path.join(RESULTS_DIR, "R3-9_de_full.csv"), index=False)

    sel = de[(de["logfoldchanges"] >= MIN_LOG2FC) &
             (de["pvals_adj"] <= MAX_PADJ)].copy()
    sel = (sel.sort_values(["signature", "scores"], ascending=[True, False])
              .groupby("signature", sort=False).head(TOP_N))
    sel.to_csv(os.path.join(RESULTS_DIR, "R3-9_signatures.csv"), index=False)

    gmt = os.path.join(RESULTS_DIR, "R3-9_signatures.gmt")
    with open(gmt, "w") as fh:
        for name, d in sel.groupby("signature", sort=False):
            fh.write("\t".join([name, "Xenium_BICRC"] + d["names"].tolist()) + "\n")
            log(f"  {name:26s} {len(d):3d} genes | "
                f"{', '.join(d['names'].head(8))}")
    log(f"wrote {gmt}")


if __name__ == "__main__":
    main()
