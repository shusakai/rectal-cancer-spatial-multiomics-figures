"""Helpers shared by the scripts under reproduce/.

* light-weight readers for .h5ad files (obs columns, obsm arrays, single genes, row subsets
  of X) so that scripts whose analysis step needs only labels and coordinates do not have to
  load a multi-gigabyte expression matrix;
* cohort constants (patient IDs per response group);
* small utilities for writing outputs (figure files, tables, the per-panel summary that
  tests/validate_main_figures.py compares with the published values).

Nothing in this module performs an analysis step.
"""
from __future__ import annotations

import json
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

# ----------------------------------------------------------------------------- cohort
# obs['Response'] of the Xenium objects uses the original coding (SD / MPR / CR)
RESPONSE_LABEL = {"SD": "NR", "MPR": "MPR", "CR": "pCR"}
NR_PATIENTS = [f"Pt-{i}" for i in range(1, 9)]
MPR_PATIENTS = [f"Pt-{i}" for i in range(9, 17)]
PCR_PATIENTS = [f"Pt-{i}" for i in range(17, 25)]
ALL_PATIENTS = NR_PATIENTS + MPR_PATIENTS + PCR_PATIENTS
TIMEPOINTS = ["Pre", "JustAfter", "Resection"]
JUSTAFTER_PATIENTS = ["Pt-3", "Pt-5", "Pt-11", "Pt-13"]


def response_of(patient: str) -> str:
    n = int(patient.split("-")[1])
    return "NR" if n <= 8 else ("MPR" if n <= 16 else "pCR")


# ----------------------------------------------------------------------------- h5ad readers
def _decode(arr):
    if arr.dtype.kind in ("O", "S"):
        return np.array([x.decode("utf-8") if isinstance(x, bytes) else x for x in arr], dtype=object)
    return arr


def _read_elem(grp_or_ds):
    """Read one obs column (plain array or AnnData categorical group)."""
    if isinstance(grp_or_ds, h5py.Group):
        if "categories" in grp_or_ds and "codes" in grp_or_ds:
            cats = _decode(grp_or_ds["categories"][...])
            codes = grp_or_ds["codes"][...]
            out = np.empty(codes.shape[0], dtype=object)
            ok = codes >= 0
            out[ok] = cats[codes[ok]]
            out[~ok] = None
            return pd.Categorical(out, categories=list(cats))
        if "values" in grp_or_ds and "mask" in grp_or_ds:  # nullable arrays
            vals = grp_or_ds["values"][...]
            mask = grp_or_ds["mask"][...]
            vals = vals.astype(object)
            vals[mask] = None
            return vals
        raise ValueError(f"unsupported obs element {grp_or_ds.name}")
    return _decode(grp_or_ds[...])


def read_obs(path: str, cols: list[str] | None = None, with_index: bool = True) -> pd.DataFrame:
    """Read obs columns of an .h5ad file without touching X."""
    with h5py.File(path, "r") as f:
        obs = f["obs"]
        if cols is None:
            cols = [c for c in obs.attrs.get("column-order", [])]
        data = {c: _read_elem(obs[c]) for c in cols}
        df = pd.DataFrame(data)
        if with_index:
            idx_key = obs.attrs.get("_index", "_index")
            df.index = _decode(obs[idx_key][...])
    return df


def obs_columns(path: str) -> list[str]:
    with h5py.File(path, "r") as f:
        return list(f["obs"].attrs.get("column-order", []))


def var_names(path: str) -> np.ndarray:
    with h5py.File(path, "r") as f:
        var = f["var"]
        return _decode(var[var.attrs.get("_index", "_index")][...])


def read_obsm(path: str, key: str) -> np.ndarray:
    with h5py.File(path, "r") as f:
        return f["obsm"][key][...]


def x_info(path: str) -> dict:
    with h5py.File(path, "r") as f:
        x = f["X"]
        if isinstance(x, h5py.Group):
            return {"encoding": x.attrs.get("encoding-type"), "shape": tuple(x.attrs["shape"]),
                    "nnz": int(x["data"].shape[0]), "dtype": str(x["data"].dtype)}
        return {"encoding": "dense", "shape": x.shape, "dtype": str(x.dtype)}


def read_gene_columns(path: str, genes: list[str], chunk_rows: int = 200_000) -> pd.DataFrame:
    """Values of a few genes for every cell (X is CSR, CSC or dense), read in row chunks."""
    names = var_names(path)
    gidx = {g: int(np.where(names == g)[0][0]) for g in genes}
    with h5py.File(path, "r") as f:
        x = f["X"]
        if isinstance(x, h5py.Group):
            enc = x.attrs.get("encoding-type")
            n_obs, n_var = x.attrs["shape"]
            out = np.zeros((n_obs, len(genes)), dtype=np.float32)
            if enc == "csr_matrix":
                indptr = x["indptr"][...]
                col_of = {v: j for j, v in enumerate(gidx.values())}
                wanted = np.array(sorted(col_of))
                for r0 in range(0, n_obs, chunk_rows):
                    r1 = min(n_obs, r0 + chunk_rows)
                    a, b = int(indptr[r0]), int(indptr[r1])
                    ind = x["indices"][a:b]
                    dat = x["data"][a:b]
                    sel = np.isin(ind, wanted)
                    if not sel.any():
                        continue
                    pos = np.nonzero(sel)[0]
                    rows = np.searchsorted(indptr[r0:r1 + 1], pos + a, side="right") - 1 + r0
                    cols = np.array([col_of[c] for c in ind[pos]])
                    out[rows, cols] = dat[pos]
            elif enc == "csc_matrix":
                indptr = x["indptr"][...]
                for j, (g, gi) in enumerate(gidx.items()):
                    a, b = int(indptr[gi]), int(indptr[gi + 1])
                    out[x["indices"][a:b], j] = x["data"][a:b]
            else:
                raise ValueError(enc)
        else:
            cols = sorted(gidx.values())
            order = [cols.index(gidx[g]) for g in genes]
            out = np.empty((x.shape[0], len(genes)), dtype=np.float32)
            for r0 in range(0, x.shape[0], chunk_rows):
                r1 = min(x.shape[0], r0 + chunk_rows)
                out[r0:r1] = x[r0:r1, cols][:, order]
    return pd.DataFrame(out, columns=genes)


def read_x_rows(path: str, rows: np.ndarray):
    """CSR matrix of X restricted to the given (sorted) row positions."""
    import scipy.sparse as sp
    rows = np.asarray(rows)
    with h5py.File(path, "r") as f:
        x = f["X"]
        if not isinstance(x, h5py.Group):
            return sp.csr_matrix(x[rows, :]) if len(rows) < x.shape[0] else sp.csr_matrix(x[...])
        enc = x.attrs.get("encoding-type")
        n_obs, n_var = x.attrs["shape"]
        if enc != "csr_matrix":
            raise ValueError(enc)
        indptr = x["indptr"][...]
        # contiguous runs of rows are read in one go
        runs = np.split(rows, np.where(np.diff(rows) != 1)[0] + 1)
        data_parts, ind_parts, lens = [], [], []
        for run in runs:
            a, b = int(indptr[run[0]]), int(indptr[run[-1] + 1])
            data_parts.append(x["data"][a:b])
            ind_parts.append(x["indices"][a:b])
            lens.append(np.diff(indptr[run[0]:run[-1] + 2]))
        lens = np.concatenate(lens)
        new_indptr = np.concatenate([[0], np.cumsum(lens)])
        return sp.csr_matrix((np.concatenate(data_parts), np.concatenate(ind_parts), new_indptr),
                             shape=(len(rows), n_var))


def obs_only_adata(path: str, cols: list[str], mask=None, obsm: tuple = ("spatial",)):
    """AnnData that carries obs columns and obsm arrays of an .h5ad file and an empty 1-column X.

    For analysis steps that depend on labels and coordinates only (spatial graphs, neighbourhood
    counts); `mask` (boolean, one entry per cell of the file) selects the cells.
    """
    import anndata as ad
    import scipy.sparse as sp
    obs = read_obs(path, cols)
    if mask is not None:
        obs = obs.loc[np.asarray(mask)].copy()
    a = ad.AnnData(X=sp.csr_matrix((len(obs), 1), dtype=np.float32), obs=obs)
    for k in obsm:
        arr = read_obsm(path, k)
        a.obsm[k] = arr[np.asarray(mask)] if mask is not None else arr
    return a


# ----------------------------------------------------------------------------- output helpers
def use_agg():
    """Non-interactive matplotlib backend (the scripts run without a display)."""
    import matplotlib
    matplotlib.use("Agg")


def savefig(outdir: str, name: str, fig=None, dpi: int = 300, formats=("png", "pdf")) -> list[str]:
    import matplotlib.pyplot as plt
    fig = fig or plt.gcf()
    files = []
    for ext in formats:
        f = os.path.join(outdir, f"{name}.{ext}")
        fig.savefig(f, dpi=dpi, bbox_inches="tight")
        files.append(f)
    plt.close(fig)
    return files


def _plain(v):
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray, pd.Index, pd.Series)):
        return [_plain(x) for x in list(v)]
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.floating, float)):
        v = float(v)
        return None if np.isnan(v) else v
    return v


def write_summary(panel: str, summary: dict, t0: float | None = None) -> str:
    """Write <out_dir>/summary/<panel>.json: the summary statistics of a panel (test, n, P, ...).

    Only values at the level reported in the paper belong here (no per-patient or per-cell values).
    """
    d = dict(summary)
    if t0 is not None:
        d["run_time_s"] = round(time.time() - t0, 1)
    f = os.path.join(config.out_dir("summary"), f"{panel}.json")
    with open(f, "w", encoding="utf-8") as fh:
        json.dump(_plain(d), fh, indent=1, ensure_ascii=False)
    print(f"[{panel}] summary -> {f}", flush=True)
    return f


def short_names(index) -> list[str]:
    """Drop the 'c<number>_' prefix of subcluster names unless that would create duplicated names."""
    s = pd.Index(index).to_series()
    stripped = s.str.replace(r"^c\d+_", "", regex=True)
    dup = stripped[stripped.duplicated(keep=False)]
    return [o if st in dup.values else st for o, st in zip(s, stripped)]
