"""Per-sample subcluster abundance tables from the annotated Xenium object.

Outputs
-------
xenium_subcluster_counts.csv     raw cell counts   (Sample x subcluster, long)
xenium_subcluster_abundance.csv  counts + density (cells/mm2) + proportion,
                                 merged with clinical covariates.

Density uses the same per-section cell area used for Fig. 3c of the submitted
manuscript (`cell_area.txt`, um^2); it is reported here as cells/mm^2.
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
    NR_CAF_NO_BOUNDARY, NR_CAF_SUBCLUSTERS, NR_MYELOID_SUBCLUSTERS,
    PCR_CAF_SUBCLUSTERS, RESULTS_DIR, XENIUM_ANNOT_H5AD, harmonise_response,
    load_clinical, load_sample_meta,
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    log("reading obs from annotated Xenium object")
    # only obs is needed -> read in backed mode to avoid loading the matrix
    adata = sc.read_h5ad(XENIUM_ANNOT_H5AD, backed="r")
    obs = harmonise_response(adata.obs)
    adata.file.close()
    log(f"{len(obs):,} annotated cells, {obs['Sample'].nunique()} samples")

    counts = pd.crosstab(obs["Sample"], obs["subcluster"])
    counts.to_csv(os.path.join(RESULTS_DIR, "xenium_subcluster_counts.csv"))

    # composite populations used in the manuscript + sensitivity variants
    composites = {
        "NR_CAF": NR_CAF_SUBCLUSTERS,
        "NR_CAF_noBoundary": NR_CAF_NO_BOUNDARY,
        "NR_Myeloid": NR_MYELOID_SUBCLUSTERS,
        "pCR_CAF": PCR_CAF_SUBCLUSTERS,
    }
    for name, members in composites.items():
        present = [m for m in members if m in counts.columns]
        missing = set(members) - set(present)
        if missing:
            log(f"WARNING: {name} missing subclusters {sorted(missing)}")
        counts[name] = counts[present].sum(axis=1)

    meta = load_sample_meta().reindex(counts.index)
    clinical = load_clinical()

    long = counts.stack().rename("n_cells").reset_index()
    long.columns = ["Sample", "population", "n_cells"]
    long["Patient"] = [s.split("_")[0] for s in long["Sample"]]
    long["Timepoint"] = [s.split("_")[-1] for s in long["Sample"]]
    long["cell_area_um2"] = meta["cell_area"].reindex(long["Sample"]).to_numpy()
    long["cell_count_total"] = meta["cell_count"].reindex(long["Sample"]).to_numpy()
    long["density_per_mm2"] = long["n_cells"] / (long["cell_area_um2"] / 1e6)
    long["proportion"] = long["n_cells"] / long["cell_count_total"]

    resp = obs.groupby("Sample", observed=True)["Response"].first()
    long["Response"] = resp.reindex(long["Sample"]).to_numpy()

    for col in ["Age", "Gender", "TNM_stage", "T_stage", "N_stage", "Relapse",
                "MMR", "RAS_status", "T4", "N_positive", "Male", "dMMR",
                "RAS_mut", "Relapse_event", "DFS_month", "DFS_event",
                "OS_month", "OS_event", "has_JustAfter"]:
        long[col] = clinical[col].reindex(long["Patient"]).to_numpy()

    out = os.path.join(RESULTS_DIR, "xenium_subcluster_abundance.csv")
    long.to_csv(out, index=False)
    log(f"wrote {out}  ({len(long):,} rows, "
        f"{long['population'].nunique()} populations)")


if __name__ == "__main__":
    main()
