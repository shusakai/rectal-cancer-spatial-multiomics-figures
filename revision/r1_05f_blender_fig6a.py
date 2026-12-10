"""Blender renders for the Fig. 6a dataset with the JustAfter biopsies added.

Reuses the rendering routine of `r1_05d_blender_render.py`, so the style matches
the Blender script used for Fig. 6 exactly.

Run with the `bpy` environment:
    python r1_05f_blender_fig6a.py
"""

from __future__ import annotations

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r1_05d_blender_render import (  # noqa: E402
    FIGURES_DIR, RESULTS_DIR, enable_gpu, render_config,
)

CELLS_CSV = os.path.join(RESULTS_DIR, "fig6a_justafter_cells.csv")


def main() -> None:
    cells = pd.read_csv(CELLS_CSV, index_col=0)
    print(f"loaded {len(cells):,} cells")
    print(f"Cycles device: {enable_gpu()}")

    for variant, df in cells.groupby("variant", observed=True):
        print(f"{variant}: {len(df):,} cells "
              f"({df['Timepoint'].value_counts().to_dict()})", flush=True)
        for basis in ("isomap", "axis"):
            print(f"  basis = {basis}", flush=True)
            render_config(df, "fig6a", variant, basis=basis)
    # rename outputs so they are not confused with the per-patient renders
    for f in os.listdir(FIGURES_DIR):
        if f.startswith("R1-5d_trajectory_fig6a_"):
            os.replace(os.path.join(FIGURES_DIR, f),
                       os.path.join(FIGURES_DIR,
                                    f.replace("R1-5d_trajectory_fig6a_",
                                              "R1-5e_trajectory_")))
    print("done")


if __name__ == "__main__":
    main()
