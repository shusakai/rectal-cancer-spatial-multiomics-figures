"""R1-4: candidate prognostic read-outs of POSTN and POSTN+ CAFs (Xenium).

Builds, per patient and from the resection specimens, the read-outs compared in
R1-4: total POSTN expression, CAF-restricted POSTN expression, POSTN+ CAF
abundance and spatially localised POSTN+ CAF density.

Conventions follow the published figures so the new read-outs are directly
comparable with Fig. 5i:
  * `*_sum`   : sum of the log-normalised value over the cells of the section
                (the statistic used for Fig. 5i)
  * `*_count` : number of cells of the population in the section
                (the statistic used for the NR CAF Kaplan-Meier analysis)
  * `*_mean`  : per-cell mean
  * `*_density`: cells per mm^2, using the same section cell area as Fig. 3c

Output
------
xenium_prognostic_predictors.csv   one row per patient
postn_caf_signature.txt            the POSTN+ CAF gene signature used
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import (  # noqa: E402
    NR_CAF_SUBCLUSTERS, RESULTS_DIR, XENIUM_ANNOT_H5AD, harmonise_response,
    load_clinical, load_sample_meta, spatial_xy,
)

POSTN_CAF = "c3_POSTN+_CAF"
SIGNATURE_SIZE = 25
TUMOR_ADJACENT_UM = 30.0  # same radius as the SKNY zones used in the manuscript


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    metrics = pd.read_csv(os.path.join(RESULTS_DIR, "xenium_marker_metrics.csv"),
                          index_col="gene")
    signature = metrics.sort_values(
        "AUROC_POSTNCAF_vs_rest", ascending=False).head(SIGNATURE_SIZE).index.tolist()
    with open(os.path.join(RESULTS_DIR, "postn_caf_signature.txt"), "w") as fh:
        fh.write("\n".join(signature) + "\n")
    log(f"POSTN+ CAF signature ({len(signature)} genes): {signature}")

    log("loading annotated Xenium object")
    adata = sc.read_h5ad(XENIUM_ANNOT_H5AD)
    adata.obs = harmonise_response(adata.obs)
    obs = adata.obs
    log(f"{adata.shape}")

    sc.tl.score_genes(adata, signature, score_name="POSTNCAF_sig", random_state=0)

    sc_ = obs["subcluster"].astype(str)
    ct = obs["Cell_type_integrate"].astype(str)
    is_caf = (ct == "CAF").to_numpy()
    is_tumor = (ct == "Tumor").to_numpy()
    is_postn_caf = (sc_ == POSTN_CAF).to_numpy()
    is_nr_caf = sc_.isin(NR_CAF_SUBCLUSTERS).to_numpy()

    postn = np.asarray(adata[:, "POSTN"].X.todense()).ravel()
    sig = adata.obs["POSTNCAF_sig"].to_numpy()

    meta = load_sample_meta()
    clinical = load_clinical()

    rows = []
    for sample in sorted(obs.loc[obs["Timepoint"].astype(str) == "Resection",
                                 "Sample"].unique()):
        m = (obs["Sample"] == sample).to_numpy()
        idx = np.where(m)[0]
        sub_obs = obs.iloc[idx]
        patient = str(sub_obs["Patient"].iloc[0])
        xy = spatial_xy(sub_obs)
        area_mm2 = float(meta.loc[sample, "cell_area"]) / 1e6

        caf = is_caf[idx]
        pcaf = is_postn_caf[idx]
        nrcaf = is_nr_caf[idx]
        tum = is_tumor[idx]
        p = postn[idx]
        s = sig[idx]

        # spatially localised: POSTN+ CAFs within 30 um of a residual tumour cell
        if tum.sum() >= 50 and pcaf.sum() > 0:
            nn = NearestNeighbors(n_neighbors=1).fit(xy[tum])
            d, _ = nn.kneighbors(xy[pcaf])
            n_adj = int((d.ravel() <= TUMOR_ADJACENT_UM).sum())
        else:
            n_adj = 0

        rec = dict(
            Patient=patient, Sample=sample, n_cells=len(idx), area_mm2=area_mm2,
            # --- total POSTN expression (the Fig. 5i statistic and its variants)
            POSTN_total_sum=float(p.sum()),
            POSTN_total_mean=float(p.mean()),
            # --- CAF-restricted POSTN expression
            POSTN_CAF_sum=float(p[caf].sum()),
            POSTN_CAF_mean=float(p[caf].mean()) if caf.sum() else np.nan,
            # --- POSTN+ CAF abundance
            POSTNCAF_count=int(pcaf.sum()),
            POSTNCAF_density=float(pcaf.sum() / area_mm2),
            POSTNCAF_proportion=float(pcaf.sum() / len(idx)),
            # --- spatially localised POSTN+ CAF abundance
            POSTNCAF_tumoradj_count=n_adj,
            POSTNCAF_tumoradj_density=float(n_adj / area_mm2),
            POSTNCAF_tumoradj_fraction=float(n_adj / max(int(pcaf.sum()), 1)),
            # --- POSTN+ CAF transcriptional signature
            POSTNCAF_sig_sum=float(s.sum()),
            POSTNCAF_sig_mean=float(s.mean()),
            POSTNCAF_sig_CAF_mean=float(s[caf].mean()) if caf.sum() else np.nan,
            # --- reference: the NR CAF composite used in the manuscript
            NRCAF_count=int(nrcaf.sum()),
            NRCAF_density=float(nrcaf.sum() / area_mm2),
        )
        rows.append(rec)
        log(f"{sample}: {len(idx):,} cells, POSTN+ CAF {int(pcaf.sum()):,} "
            f"({n_adj:,} within {TUMOR_ADJACENT_UM:.0f} um of tumour)")

    df = pd.DataFrame(rows).set_index("Patient")
    df = df.join(clinical[["Response", "DFS_month", "DFS_event",
                           "OS_month", "OS_event", "T4", "N_positive",
                           "Male", "Age", "dMMR", "RAS_mut"]])
    out = os.path.join(RESULTS_DIR, "xenium_prognostic_predictors.csv")
    df.to_csv(out)
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
