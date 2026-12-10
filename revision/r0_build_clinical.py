"""Build the patient-level clinical table used by every revision analysis.

Merges Table 1 of the manuscript with the source metadata file (config key
`clinical_metadata_txt`; controlled access) which carries the treatment and
follow-up dates needed for DFS / OS.  The table written here is patient-level
data: it goes to the output directory and is never part of the repository.
"""

from __future__ import annotations

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _xenium_common import RESULTS_DIR  # noqa: E402
import config  # noqa: E402

SRC = config.path("clinical_metadata_txt", must_exist=False)
RESPONSE_MAP = {"SD": "NR", "MPR": "MPR", "CR": "pCR"}


def main() -> None:
    m = pd.read_table(SRC)
    m = m.rename(columns={"ID": "Patient", "TMN": "TNM_stage",
                          "MMR (IHC)": "MMR", "Survial": "OS_event",
                          "Just after ~2 weeks": "JustAfter"})
    m["Response"] = m["Response"].map(RESPONSE_MAP)
    for c in ["CRT start", "Ope", "DFS", "Final observation"]:
        m[c] = pd.to_datetime(m[c])

    m["DFS_month"] = (m["DFS"] - m["CRT start"]).dt.days / 30.4375
    m["OS_month"] = (m["Final observation"] - m["CRT start"]).dt.days / 30.4375
    m["DFS_event"] = m["DFS_event"].astype(int)
    m["OS_event"] = m["OS_event"].astype(int)

    m["Age"] = m["Age, Gender"].str[:-1].astype(int)
    m["Gender"] = m["Age, Gender"].str[-1].map({"M": "Male", "F": "Female"})
    m["Male"] = (m["Gender"] == "Male").astype(int)

    m["T_stage"] = m["TNM_stage"].str.extract(r"(T\d)")
    m["N_stage"] = m["TNM_stage"].str.extract(r"(N\d)")
    m["M_stage"] = m["TNM_stage"].str.extract(r"(M\d)")
    m["T4"] = (m["T_stage"] == "T4").astype(int)
    m["N_positive"] = (m["N_stage"] != "N0").astype(int)

    m["MMR"] = m["MMR"].replace("-", pd.NA)
    m["dMMR"] = m["MMR"].map({"pMMR": 0, "dMMR": 1})

    ras = m["RAS"].astype(str).str.strip()
    m["RAS_status"] = pd.NA
    m.loc[ras == "WT", "RAS_status"] = "WT"
    m.loc[~ras.isin(["WT", "-", "nan", "- (DNA low)"]), "RAS_status"] = "MUT"
    m["RAS_mut"] = m["RAS_status"].map({"WT": 0, "MUT": 1})

    m["has_JustAfter"] = m["JustAfter"].fillna("").astype(str).str.contains(r"\+")
    m["Relapse_event"] = m["DFS_event"]

    cols = ["Patient", "Response", "Age", "Gender", "Male", "TNM_stage",
            "T_stage", "N_stage", "M_stage", "T4", "N_positive", "MMR", "dMMR",
            "RAS", "RAS_status", "RAS_mut", "Relapse", "Relapse site",
            "Relapse_event", "DFS_month", "DFS_event", "OS_month", "OS_event",
            "has_JustAfter"]
    out = m[cols].copy()
    out.to_csv(os.path.join(RESULTS_DIR, "clinical_full.csv"), index=False)
    print(out.to_string(index=False))
    print("\nJustAfter patients:",
          out.loc[out["has_JustAfter"], "Patient"].tolist())
    print("events: DFS", int(out["DFS_event"].sum()),
          "/ OS", int(out["OS_event"].sum()), "of", len(out))


if __name__ == "__main__":
    main()
