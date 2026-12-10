"""R3-6: collect the registration accuracy actually achieved, per section.

The notebook reported only the Dice overlap of the DAPI tissue masks, which is a
coarse measure -- it says whether the right tissue was matched, not whether a
given cell lands on the right pixels.  For a per-cell readout the relevant
metric is the one `r3_06i_shift_correction.py` optimises: **PhenoCycler DAPI
intensity sampled at the Xenium cell centroids**.  If the two modalities are
aligned, centroids fall on nuclei and this is high; a misalignment pushes them
into the surrounding tissue and lowers it.

That script estimated, for every section, the residual rigid translation left by
the whole-section registration and wrote it to `<slide>/shift.json` together
with the metric before and after.  This script gathers those numbers into one
table so the notebook can report them.

Worth stating plainly, because it is easy to assume otherwise: the corrected
coordinates (`pheno_x_work`) are the ones `r3_06d_quantify.py` samples, so the
quantitative analysis and the cell-scale ROI figure
(`figures/R3-6_fig4d_*.jpg`) rest on exactly the same registration.

Output: results/R3-6_shift_correction.csv
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import RESULTS_DIR  # noqa: E402
import config  # noqa: E402

REG = config.path("registration_dir", must_exist=False)


def main() -> None:
    rows = []
    for f in sorted(glob.glob(os.path.join(REG, "*", "shift.json"))):
        slide = os.path.basename(os.path.dirname(f))
        for region, v in json.load(open(f)).items():
            rows.append(dict(slide=slide, region=region, **v))
    if not rows:
        raise FileNotFoundError(f"no shift.json under {REG}")

    d = pd.DataFrame(rows)
    d["shift_um"] = np.hypot(d["dx_um"], d["dy_um"])
    d = d.sort_values("gain_pct", ascending=False)
    d.to_csv(os.path.join(RESULTS_DIR, "R3-6_shift_correction.csv"),
             index=False)

    print(f"{len(d)} sections")
    print(f"residual shift corrected: median {d.shift_um.median():.2f} um "
          f"(range {d.shift_um.min():.2f}-{d.shift_um.max():.2f})")
    print(f"DAPI at centroid, gain:   median {d.gain_pct.median():.1f}% "
          f"(range {d.gain_pct.min():.1f}-{d.gain_pct.max():.1f})")


if __name__ == "__main__":
    main()
