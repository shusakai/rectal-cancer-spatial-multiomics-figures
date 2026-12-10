"""Helpers shared by the scripts of reproduce/supp/.

Nothing in this module performs an analysis step: it only loads the parts of the input
objects that a panel needs and records run time and peak memory in the panel summary.
"""
import os
import resource
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402
import config  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def peak_memory_gb():
    """Peak resident memory of this process and of its child processes (GB, Linux: ru_maxrss in kB)."""
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return round(max(own, children) / 1024 ** 2, 2)


def write_summary(panel, summary, t0):
    """common.write_summary plus the peak memory of the run."""
    d = dict(summary)
    d["peak_memory_gb"] = peak_memory_gb()
    return C.write_summary(panel, d, t0)


def umap_adata(path, cols, mask=None):
    """obs columns and obsm['X_umap'] of an .h5ad file (empty 1-column X)."""
    return C.obs_only_adata(path, cols, mask=mask, obsm=("X_umap",))


def expression_adata(path, genes, cols, mask=None, obsm=("X_umap",)):
    """AnnData restricted to a few genes: X holds the stored values of `genes` for every cell
    (or for the cells selected by the boolean `mask`), obs the columns `cols`."""
    import anndata as ad
    import scipy.sparse as sp
    genes = list(dict.fromkeys(genes))
    x = C.read_gene_columns(path, genes).to_numpy()
    obs = C.read_obs(path, cols)
    if mask is not None:
        mask = np.asarray(mask)
        x = x[mask]
        obs = obs.loc[mask].copy()
    a = ad.AnnData(X=sp.csr_matrix(x), obs=obs, var=pd.DataFrame(index=genes))
    for k in obsm:
        arr = C.read_obsm(path, k)
        a.obsm[k] = arr[mask] if mask is not None else arr
    return a


def relapse_by_patient(path):
    """{'Pt-1': 'PD' | 'DFS', ...} read from obs['Relapse'] of an .h5ad file."""
    obs = C.read_obs(path, ["Patient", "Relapse"], with_index=False)
    return obs.groupby("Patient", observed=True)["Relapse"].first().astype(str).to_dict()


def pca_adata(path, cols, mask=None):
    """obs columns and obsm['X_pca'] of an .h5ad file for the cells selected by `mask`.

    X is an empty sparse matrix with the number of genes of the file, so that neighbour
    searches called without `use_rep` take obsm['X_pca'] exactly as they do on the full object.
    """
    import anndata as ad
    import scipy.sparse as sp
    obs = C.read_obs(path, cols)
    pca = C.read_obsm(path, "X_pca")
    names = C.var_names(path)
    if mask is not None:
        mask = np.asarray(mask)
        obs = obs.loc[mask].copy()
        pca = pca[mask]
    a = ad.AnnData(X=sp.csr_matrix((len(obs), len(names)), dtype=np.float32), obs=obs,
                   var=pd.DataFrame(index=pd.Index(names)))
    a.obsm["X_pca"] = pca
    return a


def rows_adata(path, cols, mask, chunk_rows=4000):
    """AnnData holding the rows of an .h5ad file selected by the boolean `mask`: X of these rows
    as a CSR matrix with the stored dtype, the obs columns `cols`, the original var names.

    A dense X is read in row chunks so that only the selected rows are ever held in memory.
    """
    import anndata as ad
    import h5py
    import scipy.sparse as sp
    mask = np.asarray(mask)
    rows = np.flatnonzero(mask)
    obs = C.read_obs(path, cols).iloc[rows].copy()
    names = C.var_names(path)
    with h5py.File(path, "r") as f:
        x = f["X"]
        if isinstance(x, h5py.Group):
            X = C.read_x_rows(path, rows)
        else:
            parts = []
            for r0 in range(0, x.shape[0], chunk_rows):
                r1 = min(x.shape[0], r0 + chunk_rows)
                sel = mask[r0:r1]
                if sel.any():
                    parts.append(sp.csr_matrix(x[r0:r1][sel]))
            X = sp.vstack(parts, format="csr")
    return ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=pd.Index(names)))
