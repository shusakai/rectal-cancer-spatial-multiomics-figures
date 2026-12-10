"""Firth-penalised logistic regression.

With 8 patients per response group, ordinary maximum-likelihood logistic
regression is unstable and frequently separates.  Firth's penalised likelihood
(Firth 1993; Heinze & Schemper 2002) removes the small-sample bias and always
yields finite estimates, and penalised likelihood-ratio tests are used for
inference instead of Wald tests.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def _fit(X: np.ndarray, y: np.ndarray, fixed: dict[int, float] | None = None,
         max_iter: int = 500, tol: float = 1e-8) -> tuple[np.ndarray, float]:
    n, p = X.shape
    beta = np.zeros(p)
    fixed = fixed or {}
    free = np.array([j for j in range(p) if j not in fixed])
    for j, v in fixed.items():
        beta[j] = v

    ll_pen = -np.inf
    for _ in range(max_iter):
        eta = X @ beta
        pi = 1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30)))
        w = np.clip(pi * (1 - pi), 1e-10, None)
        XW = X * w[:, None]
        info = X.T @ XW
        info_inv = np.linalg.pinv(info)
        h = np.einsum("ij,jk,ik->i", XW, info_inv, X)
        u = X.T @ (y - pi + h * (0.5 - pi))
        if len(free) == 0:
            break
        step = np.zeros(p)
        step[free] = np.linalg.pinv(info[np.ix_(free, free)]) @ u[free]

        # step halving on the penalised log-likelihood
        best = None
        for f in (1.0, 0.5, 0.25, 0.125, 0.0625):
            cand = beta + f * step
            ll = _penalised_loglik(X, y, cand)
            if best is None or ll > best[1]:
                best = (cand, ll)
        beta_new, ll_new = best
        if abs(ll_new - ll_pen) < tol:
            beta, ll_pen = beta_new, ll_new
            break
        beta, ll_pen = beta_new, ll_new
    return beta, ll_pen


def _penalised_loglik(X: np.ndarray, y: np.ndarray, beta: np.ndarray) -> float:
    eta = np.clip(X @ beta, -30, 30)
    pi = 1.0 / (1.0 + np.exp(-eta))
    ll = float(np.sum(y * np.log(pi + 1e-12) + (1 - y) * np.log(1 - pi + 1e-12)))
    w = np.clip(pi * (1 - pi), 1e-10, None)
    info = X.T @ (X * w[:, None])
    sign, logdet = np.linalg.slogdet(info)
    return ll + 0.5 * logdet if sign > 0 else ll - 1e6


def firth_logit(X: np.ndarray, y: np.ndarray, names: list[str]):
    """Fit and return per-coefficient estimates with penalised LR-test p-values."""
    Xd = np.c_[np.ones(len(X)), X]
    all_names = ["intercept"] + list(names)
    beta, ll_full = _fit(Xd, y)

    rows = []
    for j, nm in enumerate(all_names):
        if nm == "intercept":
            rows.append(dict(term=nm, coef=beta[j], OR=np.exp(beta[j]), p=np.nan))
            continue
        _, ll_red = _fit(Xd, y, fixed={j: 0.0})
        lr = max(2.0 * (ll_full - ll_red), 0.0)
        rows.append(dict(term=nm, coef=beta[j], OR=float(np.exp(beta[j])),
                         p=float(stats.chi2.sf(lr, 1))))
    return rows
