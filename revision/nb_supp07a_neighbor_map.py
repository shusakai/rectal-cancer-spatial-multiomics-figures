# %% [markdown]
# # Spatial map of tumour cells adjacent to NR CAFs (neighbour map)
#
# Draws, for all NR resection specimens, the tumour cells classified as Neighbor or
# Not_neighbor of NR CAFs together with the NR CAFs.
#
# The neighbour definition is the one of the tumour-neighbour analysis
# (`reproduce/fig7/fig7bd_tumor_adjacent_to_nrcaf.py`): a spatial neighbour graph is built
# from the Delaunay triangulation of all cells; a cell with `subcluster == "Tumor"`
# that shares an edge with an NR CAF (`c3_POSTN+_CAF`, `c4_MMP11+_CAF`,
# `c0_Epi_CAF_boundary`) is a Neighbor, every other tumour cell is Not_neighbor. No
# distance cut-off is applied (the behaviour of squidpy with `delaunay=True`).
#
# Legend: Neighbor / Not_neighbor / NR CAF. All other cells are drawn in light grey
# to show the tissue outline and are not in the legend.
#
# Input: the annotated Xenium object (config key `xenium_annotated_h5ad`; only
# `obs` is read).

# %%
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib.lines import Line2D
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix

sys.path.insert(0, os.path.abspath("."))
from _xenium_common import (
    FIGURES_DIR, NR_CAF_SUBCLUSTERS, RESULTS_DIR, XENIUM_ANNOT_H5AD,
    harmonise_response, spatial_xy)

plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["pdf.fonttype"] = 42

TUMOR_SUBCLUSTER = "Tumor"

# %% [markdown]
# ## 1. Specimens
#
# All NR resection specimens.

# %%
adata = sc.read_h5ad(XENIUM_ANNOT_H5AD, backed="r")
obs = harmonise_response(adata.obs)
adata.file.close()

nr = obs[(obs["Timepoint"].astype(str) == "Resection")
         & (obs["Response"].astype(str) == "NR")].copy()
SAMPLES = sorted(nr["Sample"].unique(),
                 key=lambda s: int(s.split("_")[0].split("-")[1]))
print(f"{len(SAMPLES)} NR resections: {', '.join(SAMPLES)}")
print("\nThe earlier version of the panel showed 7 specimens (Pt-7 missing):")
print("  Pt-1, Pt-2, Pt-3, Pt-4, Pt-5, Pt-6, Pt-8")

# %% [markdown]
# ## 2. Neighbour assignment
#
# The edges of the Delaunay triangulation are used as the neighbour relation. This
# is the graph built by `sq.gr.spatial_neighbors(coord_type="generic",
# delaunay=True)`; the edges are taken directly from scipy. Writes
# `Supp7a_neighbor_counts.csv`.


# %%
def delaunay_edges(xy: np.ndarray) -> np.ndarray:
    """Undirected edge list of the Delaunay graph, as a (2, n_edges) array."""
    tri = Delaunay(xy).simplices
    e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]])
    e = np.sort(e, axis=1)
    return np.unique(e, axis=0).T


def classify(sub: pd.DataFrame) -> pd.Series:
    """Neighbor / Not_neighbor / NR CAF / Other for one section."""
    xy = spatial_xy(sub)
    sc_ = sub["subcluster"].astype(str)
    is_caf = sc_.isin(NR_CAF_SUBCLUSTERS).to_numpy()
    is_tumor = (sc_ == TUMOR_SUBCLUSTER).to_numpy()

    i, j = delaunay_edges(xy)
    n = len(sub)
    adj = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    adj = (adj + adj.T).tocsr()
    touches_caf = np.asarray(adj @ is_caf.astype(float)).ravel() > 0

    out = np.full(n, "Other", dtype=object)
    out[is_tumor] = "Not_neighbor"
    out[is_tumor & touches_caf] = "Neighbor"
    out[is_caf] = "NR CAF"
    return pd.Series(out, index=sub.index, name="group")


groups, rows = {}, []
for s in SAMPLES:
    sub = nr[nr["Sample"] == s]
    g = classify(sub)
    groups[s] = g
    n_t = int((g != "Other").sum() - (g == "NR CAF").sum())
    rows.append(dict(Sample=s, n_cells=len(sub),
                     n_NR_CAF=int((g == "NR CAF").sum()),
                     n_tumor=n_t, n_neighbor=int((g == "Neighbor").sum()),
                     pct_neighbor=100 * (g == "Neighbor").sum() / max(n_t, 1)))
    print(f"{s}: {rows[-1]['n_neighbor']:,} / {n_t:,} tumour cells "
          f"({rows[-1]['pct_neighbor']:.1f}%) neighbour an NR CAF")

stats = pd.DataFrame(rows)
stats.to_csv(os.path.join(RESULTS_DIR, "Supp7a_neighbor_counts.csv"),
             index=False)
print()
print(stats.round(1).to_string(index=False))

# %% [markdown]
# ## 3. Figure
#
# | layer | colour | point size | drawing order |
# |---|---|---|---|
# | other cells (not in the legend) | light grey `#E9E9E9` | smallest | 1 |
# | Not_neighbor (tumour) | light purple `#C9C2E0` | small | 2 |
# | NR CAF | blue `#2C7FB8` | medium | 3 |
# | Neighbor (tumour) | red `#E3191C` | large | 4 (front) |
#
# Point sizes are scaled to the number of cells of each specimen. Because Neighbor
# cells are drawn larger, the title of each panel gives the fraction of tumour cells
# that are Neighbor. Writes `Supp7a_NR_CAF_neighbor_map`.

# %%
COL = {"Other": "#E9E9E9", "Not_neighbor": "#C9C2E0",
       "NR CAF": "#2C7FB8", "Neighbor": "#E3191C"}
SIZE_MUL = {"Other": 1.0, "Not_neighbor": 1.5, "NR CAF": 2.4, "Neighbor": 3.5}
ORDER = ["Other", "Not_neighbor", "NR CAF", "Neighbor"]

fig, axes = plt.subplots(2, 4, figsize=(19, 9.6))
for ax, s in zip(axes.ravel(), SAMPLES):
    sub = nr[nr["Sample"] == s]
    xy = spatial_xy(sub)
    g = groups[s].to_numpy()
    base = 60_000 / len(sub)          # keep the ink roughly constant
    for lab in ORDER:
        m = g == lab
        ax.scatter(xy[m, 0], xy[m, 1], s=base * SIZE_MUL[lab], c=COL[lab],
                   linewidths=0, rasterized=True)
    pct = stats.loc[stats.Sample == s, "pct_neighbor"].iloc[0]
    ax.set_title(f"{s.split('_')[0]}   (Neighbor {pct:.1f}% of tumour cells)",
                 fontsize=15)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

handles = [Line2D([], [], marker="o", ls="", markersize=13,
                  markerfacecolor=COL[k], markeredgecolor="none", label=k)
           for k in ["Neighbor", "Not_neighbor", "NR CAF"]]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
           fontsize=17, bbox_to_anchor=(0.5, -0.005))
fig.tight_layout(rect=(0, 0.045, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIGURES_DIR, f"Supp7a_NR_CAF_neighbor_map.{ext}"),
                bbox_inches="tight")
plt.show()
