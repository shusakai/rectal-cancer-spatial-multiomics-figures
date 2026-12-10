"""R1-5 follow-up: is JustAfter *on* the Pre->Resection axis at all?

The projection in `r1_05_compute_justafter_trajectory.py` places each cell along
the Pre->Resection direction.  A cell can have an intermediate projection while
lying far off that line, so here we additionally compute the **orthogonal
residual**: the component of a cell's position that the Pre->Resection axis does
not explain.  A state that is genuinely transitional should be close to the line;
an acute injury state distinct from both endpoints will be far from it.

Adds `axis_residual` to trajectory_justafter_cells.csv.
"""

from __future__ import annotations

import os
import sys

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import RESULTS_DIR  # noqa: E402
import config  # noqa: E402

CAF_H5AD = config.path("xenium_caf_h5ad", must_exist=False)
N_PCA_USED = 20
CELLS_CSV = os.path.join(RESULTS_DIR, "trajectory_justafter_cells.csv")


def main() -> None:
    cells = pd.read_csv(CELLS_CSV, index_col=0)
    print(f"{len(cells):,} cells in the trajectory table")

    with h5py.File(CAF_H5AD, "r") as f:
        names = np.array([x.decode() for x in f["obs"]["_index"][:]])
        samp = f["obs"]["Sample"]
        cats = [c.decode() for c in samp["categories"][:]]
        codes = samp["codes"][:]
        full_names = np.char.add(np.char.add(names, "_"),
                                 np.array(cats, dtype=object)[codes].astype(str))
        pos = pd.Index(full_names).get_indexer(cells.index)
        assert (pos >= 0).all(), "some trajectory cells not found in the h5ad"
        order = np.argsort(pos)
        X = f["obsm"]["X_pca"][:, :N_PCA_USED]
        P = np.empty((len(pos), N_PCA_USED), dtype=np.float64)
        P[order] = X[np.sort(pos)]

    ref = cells["set"] == "reference"
    c0 = P[(ref & (cells["Timepoint"] == "Pre")).to_numpy()].mean(0)
    c1 = P[(ref & (cells["Timepoint"] == "Resection")).to_numpy()].mean(0)
    axis = c1 - c0
    L = np.linalg.norm(axis)
    u = axis / L

    delta = P - c0
    t = delta @ u                       # position along the axis, in PCA units
    resid = np.linalg.norm(delta - np.outer(t, u), axis=1)

    cells["axis_position"] = t / L      # 0 = Pre centroid, 1 = Resection centroid
    cells["axis_residual"] = resid / L  # distance off the line, same units

    cells.to_csv(CELLS_CSV)
    pd.set_option("display.width", 220)

    # Per-cell residuals are dominated by within-sample scatter in 20 dimensions,
    # so the informative statistic is the residual of each *sample centroid*.
    rows = []
    for (st, patient, tpt), g in cells.groupby(["set", "Patient", "Timepoint"],
                                               observed=True):
        idx = cells.index.get_indexer(g.index)
        cen = P[idx].mean(0)
        dl = cen - c0
        tt = float(dl @ u)
        rows.append(dict(set=st, Patient=patient, Timepoint=tpt, n=len(g),
                         centroid_position=tt / L,
                         centroid_residual=float(
                             np.linalg.norm(dl - tt * u)) / L,
                         potential=float(g["potential"].mean()),
                         frac_NR_CAF=float((g["CAF_anno"] == "NR CAF").mean())))
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(RESULTS_DIR, "trajectory_axis_residual.csv"),
                   index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
