"""Mean-variance portfolio optimisers (Markowitz 1952), solved as convex programs with cvxpy.

All optimisers are fully invested (weights sum to 1). ``bounds`` sets per-asset limits:
``(0, 1)`` is long-only, ``None`` removes the limits (short selling allowed).
"""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np

Bounds = tuple[float, float] | None


# Portfolio problems are small and badly scaled (variances around 1e-3), so ask the
# interior-point solver for tighter tolerances than its defaults.
SOLVER_OPTIONS = {"tol_gap_abs": 1e-10, "tol_gap_rel": 1e-10, "tol_feas": 1e-10}


class OptimizationError(RuntimeError):
    """The solver did not return an optimal solution."""


def _check(mu: np.ndarray | None, cov: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
    cov = np.asarray(cov, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError("cov must be a square matrix")
    cov = 0.5 * (cov + cov.T)
    if mu is not None:
        mu = np.asarray(mu, dtype=float).ravel()
        if mu.shape[0] != cov.shape[0]:
            raise ValueError("mu and cov have different sizes")
    return mu, cov


def _box(w: cp.Variable, bounds: Bounds, scale: cp.Expression | float = 1.0) -> list:
    if bounds is None:
        return []
    lo, hi = bounds
    cons = []
    if lo is not None and np.isfinite(lo):
        cons.append(w >= lo * scale)
    if hi is not None and np.isfinite(hi):
        cons.append(w <= hi * scale)
    return cons


def _solve(problem: cp.Problem, w: cp.Variable) -> np.ndarray:
    problem.solve(solver=cp.CLARABEL, **SOLVER_OPTIONS)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or w.value is None:
        raise OptimizationError(f"solver status: {problem.status}")
    return np.asarray(w.value, dtype=float)


def _clean(w: np.ndarray, bounds: Bounds) -> np.ndarray:
    """Remove solver noise: clip to the bounds and renormalise to a sum of 1."""
    if bounds is not None:
        w = np.clip(w, bounds[0], bounds[1])
    return w / w.sum()


def min_variance(cov: np.ndarray, bounds: Bounds = (0.0, 1.0)) -> np.ndarray:
    """Global minimum-variance portfolio."""
    _, cov = _check(None, cov)
    w = cp.Variable(cov.shape[0])
    risk = cp.quad_form(w, cp.psd_wrap(cov))
    problem = cp.Problem(cp.Minimize(risk), [cp.sum(w) == 1, *_box(w, bounds)])
    return _clean(_solve(problem, w), bounds)


def mean_variance(
    mu: np.ndarray, cov: np.ndarray, risk_aversion: float, bounds: Bounds = (0.0, 1.0)
) -> np.ndarray:
    """Maximise ``mu'w - (risk_aversion / 2) w' cov w``."""
    mu, cov = _check(mu, cov)
    if risk_aversion <= 0:
        raise ValueError("risk_aversion must be positive")
    w = cp.Variable(cov.shape[0])
    utility = mu @ w - 0.5 * risk_aversion * cp.quad_form(w, cp.psd_wrap(cov))
    problem = cp.Problem(cp.Maximize(utility), [cp.sum(w) == 1, *_box(w, bounds)])
    return _clean(_solve(problem, w), bounds)


def efficient_return(
    mu: np.ndarray, cov: np.ndarray, target: float, bounds: Bounds = (0.0, 1.0)
) -> np.ndarray:
    """Minimum-variance portfolio with expected return equal to ``target``."""
    mu, cov = _check(mu, cov)
    w = cp.Variable(cov.shape[0])
    cons = [cp.sum(w) == 1, mu @ w == target, *_box(w, bounds)]
    problem = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(cov))), cons)
    return _clean(_solve(problem, w), bounds)


def max_sharpe(
    mu: np.ndarray, cov: np.ndarray, risk_free: float = 0.0, bounds: Bounds = (0.0, 1.0)
) -> np.ndarray:
    """Tangency (maximum Sharpe ratio) portfolio.

    The ratio is not concave, so we use the standard change of variables
    (Cornuejols & Tutuncu): with ``y = k w`` and ``(mu - rf)'y = 1``, maximising the Sharpe
    ratio is the same as minimising ``y' cov y``, which is a convex quadratic program.
    """
    mu, cov = _check(mu, cov)
    excess = mu - risk_free
    if np.all(excess <= 0):
        raise OptimizationError("no asset has an expected return above the risk-free rate")
    n = cov.shape[0]
    y = cp.Variable(n)
    k = cp.Variable(nonneg=True)
    cons = [excess @ y == 1, cp.sum(y) == k, *_box(y, bounds, scale=k)]
    problem = cp.Problem(cp.Minimize(cp.quad_form(y, cp.psd_wrap(cov))), cons)
    y_val = _solve(problem, y)
    return _clean(y_val / y_val.sum(), bounds)


@dataclass(frozen=True)
class Frontier:
    returns: np.ndarray  # expected return of each frontier portfolio
    volatilities: np.ndarray  # standard deviation of each frontier portfolio
    weights: np.ndarray  # (n_points x n_assets)


def efficient_frontier(
    mu: np.ndarray, cov: np.ndarray, n_points: int = 50, bounds: Bounds = (0.0, 1.0)
) -> Frontier:
    """Trace the efficient frontier from the minimum-variance portfolio to the highest
    attainable expected return under ``bounds``."""
    mu, cov = _check(mu, cov)
    w_min = min_variance(cov, bounds)
    r_lo = float(mu @ w_min)
    r_hi = float(_max_return(mu, bounds))
    targets = np.linspace(r_lo, r_hi, n_points)
    weights = np.array([efficient_return(mu, cov, r, bounds) for r in targets])
    vols = np.sqrt(np.einsum("ij,jk,ik->i", weights, cov, weights))
    return Frontier(returns=weights @ mu, volatilities=vols, weights=weights)


def _max_return(mu: np.ndarray, bounds: Bounds) -> float:
    if bounds is None:
        raise ValueError("the frontier is unbounded without weight limits")
    w = cp.Variable(mu.shape[0])
    problem = cp.Problem(cp.Maximize(mu @ w), [cp.sum(w) == 1, *_box(w, bounds)])
    return float(mu @ _solve(problem, w))


def portfolio_volatility(w: np.ndarray, cov: np.ndarray) -> float:
    return float(np.sqrt(w @ cov @ w))


def risk_contributions(w: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Fraction of portfolio variance contributed by each asset (sums to 1)."""
    w = np.asarray(w, dtype=float)
    marginal = cov @ w
    contrib = w * marginal
    return contrib / contrib.sum()
