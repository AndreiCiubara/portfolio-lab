"""Black-Litterman model (Black & Litterman 1992; He & Litterman 1999).

The prior is the vector of equilibrium returns implied by market weights,
``pi = delta * cov @ w_mkt``. Investor views are linear statements ``P @ mu = Q + e`` with
``e ~ N(0, Omega)``. The posterior mean and covariance are

    mu_bl  = pi + tau cov P' (P tau cov P' + Omega)^-1 (Q - P pi)
    cov_bl = cov + tau cov - tau cov P' (P tau cov P' + Omega)^-1 P tau cov

This "update" form is algebraically equal to the textbook precision-weighted form but does
not need ``Omega`` to be invertible, so a view held with 100% confidence (``Omega = 0``)
is allowed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def implied_returns(
    cov: np.ndarray, market_weights: np.ndarray, risk_aversion: float
) -> np.ndarray:
    """Equilibrium (reverse-optimised) excess returns ``pi = delta * cov @ w_mkt``."""
    return risk_aversion * np.asarray(cov, dtype=float) @ np.asarray(market_weights, dtype=float)


def implied_risk_aversion(market_excess_returns: np.ndarray) -> float:
    """``delta = E[r_m - r_f] / Var(r_m)``, estimated from a history of market excess returns."""
    r = np.asarray(market_excess_returns, dtype=float)
    return float(r.mean() / r.var(ddof=1))


@dataclass(frozen=True)
class Posterior:
    mean: np.ndarray
    cov: np.ndarray
    omega: np.ndarray


def view_uncertainty(
    cov: np.ndarray, P: np.ndarray, tau: float, confidences: np.ndarray | None = None
) -> np.ndarray:
    """Diagonal view-uncertainty matrix ``Omega``.

    Without ``confidences`` this is He & Litterman's choice ``diag(P tau cov P')``: each view
    is as uncertain as the prior on the same portfolio. With confidences ``c_k`` in ``(0, 1]``
    the k-th entry is scaled by ``(1 - c_k) / c_k``, so ``c_k = 0.5`` reproduces He-Litterman,
    and ``c_k = 1`` makes the view exact.
    """
    P = np.atleast_2d(np.asarray(P, dtype=float))
    base = np.diag(P @ (tau * cov) @ P.T).copy()
    if confidences is not None:
        c = np.asarray(confidences, dtype=float)
        if c.shape != base.shape or np.any((c <= 0) | (c > 1)):
            raise ValueError("confidences must be in (0, 1], one per view")
        base *= (1.0 - c) / c
    return np.diag(base)


def posterior(
    cov: np.ndarray,
    prior: np.ndarray,
    P: np.ndarray | None = None,
    Q: np.ndarray | None = None,
    tau: float = 0.05,
    omega: np.ndarray | None = None,
    confidences: np.ndarray | None = None,
) -> Posterior:
    """Combine the equilibrium prior with views ``P @ mu = Q``.

    ``P`` is (k x n), one row per view; ``Q`` has k expected returns, in the same units as
    ``prior``. If ``omega`` is not given it comes from :func:`view_uncertainty`.
    """
    cov = np.asarray(cov, dtype=float)
    pi = np.asarray(prior, dtype=float)
    tau_cov = tau * cov
    if P is None or len(P) == 0:
        return Posterior(mean=pi.copy(), cov=cov + tau_cov, omega=np.zeros((0, 0)))

    P = np.atleast_2d(np.asarray(P, dtype=float))
    Q = np.atleast_1d(np.asarray(Q, dtype=float))
    if P.shape != (Q.shape[0], cov.shape[0]):
        raise ValueError("P must be (k x n) and Q must have k entries")
    if omega is None:
        omega = view_uncertainty(cov, P, tau, confidences)
    omega = np.asarray(omega, dtype=float)

    a = P @ tau_cov @ P.T + omega
    gain = np.linalg.solve(a, P @ tau_cov).T  # tau cov P' A^-1, computed without inverting A
    mean = pi + gain @ (Q - P @ pi)
    post_cov = cov + tau_cov - gain @ P @ tau_cov
    return Posterior(mean=mean, cov=0.5 * (post_cov + post_cov.T), omega=omega)
