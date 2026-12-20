"""Returns-based style analysis (Sharpe 1992).

Finds the long-only, fully invested mix of reference portfolios that best tracks a target
return series: ``min ||r - F w||^2`` subject to ``w >= 0`` and ``sum(w) = 1``.

In this project it recovers the market's industry weights from returns alone, which gives
Black-Litterman its market-cap prior when capitalisations are not in the dataset.
"""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from .optimize import SOLVER_OPTIONS, OptimizationError


@dataclass(frozen=True)
class StyleFit:
    weights: np.ndarray
    r_squared: float
    tracking_error: float  # standard deviation of the residual, per period


def style_weights(target: np.ndarray, factors: np.ndarray) -> StyleFit:
    r = np.asarray(target, dtype=float).ravel()
    f = np.asarray(factors, dtype=float)
    if f.ndim != 2 or f.shape[0] != r.shape[0]:
        raise ValueError("factors must be (T x K) with the same T as target")
    w = cp.Variable(f.shape[1])
    problem = cp.Problem(cp.Minimize(cp.sum_squares(r - f @ w)), [w >= 0, cp.sum(w) == 1])
    problem.solve(solver=cp.CLARABEL, **SOLVER_OPTIONS)
    if w.value is None:
        raise OptimizationError(f"solver status: {problem.status}")
    weights = np.clip(w.value, 0.0, None)
    weights /= weights.sum()
    resid = r - f @ weights
    r2 = 1.0 - resid.var() / r.var()
    return StyleFit(weights=weights, r_squared=float(r2), tracking_error=float(resid.std(ddof=1)))
