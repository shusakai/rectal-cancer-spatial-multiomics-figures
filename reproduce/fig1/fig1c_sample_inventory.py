#!/usr/bin/env python3
"""Fig. 1c - samples profiled with Xenium per patient (the Xenium row of the panel).

Source          : no notebook.  Fig. 1c is a summary matrix that was assembled by hand; this
                  script derives the part that follows from the integrated Xenium object.
Environment     : envs/deep
Inputs (config) : xenium_full_h5ad   (obs: Patient, Timepoint, Response, Relapse, Sample,
                                     Cell_type_integrate)
Outputs         : <out_dir>/fig1/fig1c_xenium_inventory.tsv   one row per patient: response
                                     group, time points profiled, cells per time point
                  <out_dir>/summary/fig1c.json

Cells labelled "Tumor-infiltrating immune cell" are removed first, as in cell 5 of
20250214_BICRC_integrate.ipynb (the cell set of Fig. 2).  A light symbol of the panel stands for
Pre + Resection, a dark symbol for Pre + JustAfter + Resection.  The rows of the panel on age, sex and relapse come from the
clinical table (controlled access), and the rows on the second Xenium run, Visium HD,
PhenoCycler, H&E and whole-exome sequencing from the sample inventory of the study; they are
not derived here.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402
import config  # noqa: E402

import pandas as pd  # noqa: E402


def main():
    t0 = time.time()
    out = config.out_dir("fig1")
    obs = C.read_obs(config.path("xenium_full_h5ad"),
                     cols=["Patient", "Timepoint", "Response", "Relapse", "Sample", "Cell_type_integrate"], with_index=False)
    obs = obs[obs["Cell_type_integrate"] != "Tumor-infiltrating immune cell"].copy()

    cells = pd.crosstab(obs["Patient"].astype(str), obs["Timepoint"].astype(str)).reindex(
        index=C.ALL_PATIENTS, columns=C.TIMEPOINTS, fill_value=0)
    response = obs.groupby(obs["Patient"].astype(str))["Response"].agg(lambda s: s.astype(str).unique().tolist())
    relapse = obs.groupby(obs["Patient"].astype(str))["Relapse"].agg(lambda s: s.astype(str).unique().tolist())
    assert all(len(v) == 1 for v in response) and all(len(v) == 1 for v in relapse)

    rows = []
    for p in C.ALL_PATIENTS:
        tps = [t for t in C.TIMEPOINTS if cells.loc[p, t] > 0]
        rows.append({"Patient": p, "Response group": C.RESPONSE_LABEL[response[p][0]],
                     "Xenium: timepoints profiled": "+".join(tps),
                     **{f"Xenium: cells {t}": int(cells.loc[p, t]) for t in C.TIMEPOINTS}})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "fig1c_xenium_inventory.tsv"), sep="\t", index=False)

    three = df.loc[df["Xenium: timepoints profiled"] == "Pre+JustAfter+Resection", "Patient"].tolist()
    C.write_summary("fig1c", {
        "n_cells": int(len(obs)),
        "n_patients": int(obs["Patient"].nunique()),
        "n_samples": int(obs["Sample"].nunique()),
        "n_patient_timepoint_combinations": int((cells.values > 0).sum()),
        "patients_per_response_group": df["Response group"].value_counts().to_dict(),
        "samples_per_timepoint": {t: int((cells[t] > 0).sum()) for t in C.TIMEPOINTS},
        "patients_with_three_timepoints": three,
        "n_patients_with_relapse_per_response_group": {
            C.RESPONSE_LABEL[k]: int(v) for k, v in
            pd.Series({p: response[p][0] for p in C.ALL_PATIENTS if relapse[p][0] == "PD"}).value_counts().items()},
    }, t0)


if __name__ == "__main__":
    main()
