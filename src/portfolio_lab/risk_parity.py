"""Risk budgeting and equal-risk-contribution (risk parity) portfolios.

Long-only risk budgeting solves: find ``w >= 0`` with ``sum(w) = 1`` such that asset ``i``
contributes the fraction ``b_i`` of portfolio variance, ``w_i (cov w)_i / (w' cov w) = b_i``.

Spinu (2013) shows this is the solution of the strictly convex problem
``min_y  1/2 y' cov y - sum_i b_i log(y_i)`` rescaled to ``w = y / sum(y)``. We minimise it by
cyclical coordinate descent (Griveau-Billion, Richard & Roncalli 2013): each coordinate has
a closed-form update, the root of ``cov_ii y_i^2 + c_i y_i - b_i = 0`` with
``c_i = sum_{j != i} cov_ij y_j``.
"""

from __future__ import annotations

import numpy as np

from .optimize import OptimizationError, risk_contributions


def risk_budget(
    cov: np.ndarray,
    budgets: np.ndarray | None = None,
    tol: float = 1e-10,
    max_iter: int = 10_000,
) -> np.ndarray:
    """Long-only portfolio whose variance contributions equal ``budgets``.

    ``budgets`` defaults to ``1/N`` for every asset (equal risk contribution).
    """
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    if budgets is None:
        b = np.full(n, 1.0 / n)
    else:
        b = np.asarray(budgets, dtype=float)
        if b.shape != (n,) or np.any(b <= 0):
            raise ValueError("budgets must be positive, one per asset")
        b = b / b.sum()
    diag = np.diag(cov)
    if np.any(diag <= 0):
        raise ValueError("every asset needs a positive variance")

    # Start from inverse-volatility weights scaled to unit portfolio volatility.
    y = 1.0 / np.sqrt(diag)
    y /= np.sqrt(y @ cov @ y)
    cov_y = cov @ y
    for _ in range(max_iter):
        y_old = y.copy()
        for i in range(n):
            c = cov_y[i] - cov[i, i] * y[i]
            new = (-c + np.sqrt(c * c + 4.0 * cov[i, i] * b[i])) / (2.0 * cov[i, i])
            cov_y += cov[:, i] * (new - y[i])
            y[i] = new
        if np.max(np.abs(y - y_old)) <= tol * np.max(np.abs(y)):
            return y / y.sum()
    raise OptimizationError("risk budgeting did not converge")


def equal_risk_contribution(cov: np.ndarray, **kwargs) -> np.ndarray:
    """Risk parity: every asset contributes the same share of portfolio variance."""
    return risk_budget(cov, None, **kwargs)


def inverse_volatility(cov: np.ndarray) -> np.ndarray:
    """Naive risk parity: weights proportional to ``1 / sigma_i`` (ignores correlations)."""
    inv = 1.0 / np.sqrt(np.diag(np.asarray(cov, dtype=float)))
    return inv / inv.sum()


__all__ = ["equal_risk_contribution", "inverse_volatility", "risk_budget", "risk_contributions"]
