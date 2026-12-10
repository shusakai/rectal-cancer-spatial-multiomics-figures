"""Build the signature gene-set table (Supplementary Data 1 of the current
manuscript; "Supplementary Table 3" in the first revision) as an .xlsx.

The table backs the comparison with published CAF and macrophage programmes
(R2-2; Supplementary Fig. 3). It lists the gene set used for each programme,
its source, and the per-subcluster mean scores that the heatmap shows.

Sheet 1  Signature gene sets   one row per programme
Sheet 2  Genes (long format)   one row per programme-gene pair, for filtering
Sheet 3  Mean signature scores the numbers printed in Supplementary Fig. 3
Sheet 4  Notes                 what the Xenium panel does not carry

Run:  python make_supp_table3.py
Output: <out_dir>/revision/results/Supplementary_Table_3.xlsx
"""

from __future__ import annotations

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r2_02_label_transfer import SIGNATURES  # noqa: E402
from _xenium_common import RESULTS_DIR  # noqa: E402

OUT = os.path.join(RESULTS_DIR, "Supplementary_Table_3.xlsx")

LABEL = {
    "myCAF": "myCAF (myofibroblastic CAF)",
    "iCAF": "iCAF (inflammatory CAF)",
    "FAP_CAF": "FAP⁺ CAF (CAF-S1)",
    "matrix_CAF": "Matrix-remodeling CAF (ECM-myCAF)",
    "SPP1_Mac": "SPP1⁺ macrophage",
    "C1QC_Mac": "C1QC⁺ macrophage",
    "Inflammatory_Mac": "Inflammatory macrophage",
}
CATEGORY = {k: ("CAF" if "CAF" in k else "Macrophage") for k in SIGNATURES}
REFS = {
    "myCAF": ("34, 35", "Öhlund et al., J Exp Med 2017; "
                        "Elyada et al., Cancer Discov 2019"),
    "iCAF": ("34, 35", "Öhlund et al., J Exp Med 2017; "
                       "Elyada et al., Cancer Discov 2019"),
    "FAP_CAF": ("36, 37", "Costa et al., Cancer Cell 2018; "
                          "Kieffer et al., Cancer Discov 2020"),
    "matrix_CAF": ("37, 38", "Kieffer et al., Cancer Discov 2020; "
                             "Cords et al., Nat Commun 2023"),
    "SPP1_Mac": ("39", "Zhang et al., Cell 2020"),
    "C1QC_Mac": ("39", "Zhang et al., Cell 2020"),
    "Inflammatory_Mac": ("39", "Zhang et al., Cell 2020"),
}

NOTES = [
    ("Scoring",
     "Signature scores were calculated per cell with sc.tl.score_genes in "
     "Scanpy (expression-matched control gene sets) and averaged within each "
     "subcluster."),
    ("Panel restriction",
     "Gene sets were restricted to genes present in the Xenium 5K panel. "
     "Every gene listed here is on the panel, so no gene was dropped from "
     "the sets as listed."),
    ("Genes absent from the panel",
     "SPP1, APOE, C1QA, C1QB, C1QC, S100A8, S100A9, CXCL8, ACTA2, COL1A1 and "
     "the class-II HLA genes are not on the Xenium panel."),
    ("SPP1⁺ macrophage programme",
     "SPP1 itself is not on the panel, so this score reflects the "
     "co-expressed scavenger-receptor and lipid-handling genes of the "
     "programme rather than SPP1 expression. Whether OLR1⁺ myeloid cells "
     "correspond to SPP1⁺ macrophages was therefore also assessed by label "
     "transfer and pseudobulk correlation against the reference datasets' own "
     "SPP1⁺ definitions, over all 4,886 shared genes."),
    ("apCAF programme",
     "Not evaluated: the class-II HLA genes that define it are not on the "
     "panel (only CIITA is present)."),
    ("Colour scale in Supplementary Fig. 3",
     "Colours are z-scores computed across subclusters within each "
     "programme; the printed numbers are the unstandardized mean scores "
     "given in the 'Mean signature scores' sheet."),
]


def main() -> None:
    rows = []
    for prog, genes in SIGNATURES.items():
        num, cite = REFS[prog]
        rows.append({
            "Programme": LABEL[prog],
            "Key in analysis": prog,
            "Category": CATEGORY[prog],
            "n genes": len(genes),
            "Genes": ", ".join(genes),
            "Reference no. in manuscript": num,
            "Source": cite,
        })
    table = pd.DataFrame(rows)

    long = pd.DataFrame(
        [{"Programme": LABEL[p], "Key in analysis": p,
          "Category": CATEGORY[p], "Gene": g, "On Xenium panel": "Yes"}
         for p, genes in SIGNATURES.items() for g in genes])

    scores = pd.read_csv(
        os.path.join(RESULTS_DIR, "R2-2_signature_scores.csv"), index_col=0)
    scores = scores.rename(columns=LABEL).rename_axis("Subcluster")
    scores = scores.rename(columns={"n_cells": "n cells scored"}).round(3)

    notes = pd.DataFrame(NOTES, columns=["Item", "Note"])

    with pd.ExcelWriter(OUT, engine="openpyxl") as xl:
        table.to_excel(xl, sheet_name="Signature gene sets", index=False)
        long.to_excel(xl, sheet_name="Genes (long)", index=False)
        scores.to_excel(xl, sheet_name="Mean signature scores")
        notes.to_excel(xl, sheet_name="Notes", index=False)

        widths = {
            "Signature gene sets": [34, 18, 12, 9, 78, 14, 62],
            "Genes (long)": [34, 18, 12, 14, 16],
            "Mean signature scores": [24] + [16] * 7 + [14],
            "Notes": [30, 100],
        }
        for name, ws in xl.sheets.items():
            ws.freeze_panes = "A2"
            for col, w in zip(ws.columns, widths[name]):
                ws.column_dimensions[col[0].column_letter].width = w
            for cell in ws[1]:
                cell.font = cell.font.copy(bold=True)
            if name == "Notes":
                from openpyxl.styles import Alignment
                for row in ws.iter_rows(min_row=2, min_col=2, max_col=2):
                    row[0].alignment = Alignment(wrap_text=True, vertical="top")

    print(f"wrote {OUT}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
