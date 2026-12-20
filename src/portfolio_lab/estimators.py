"""Estimators for expected returns and covariance matrices.

Every estimator takes a (T x N) array or DataFrame of periodic returns, one row per period,
and returns per-period quantities. Annualise outside, if needed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ArrayLike = np.ndarray | pd.DataFrame


def _as_array(returns: ArrayLike) -> np.ndarray:
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2:
        raise ValueError("returns must be a 2-D (periods x assets) array")
    if not np.isfinite(x).all():
        raise ValueError("returns contain NaN or infinite values")
    if x.shape[0] < 2:
        raise ValueError("need at least two periods")
    return x


def mean_returns(returns: ArrayLike) -> np.ndarray:
    """Arithmetic mean return of each asset."""
    return _as_array(returns).mean(axis=0)


def ewma_mean(returns: ArrayLike, halflife: float) -> np.ndarray:
    """Exponentially weighted mean, most recent observation weighted most."""
    x = _as_array(returns)
    w = _ewma_weights(x.shape[0], halflife)
    return w @ x


def sample_cov(returns: ArrayLike, ddof: int = 1) -> np.ndarray:
    """Sample covariance matrix."""
    return np.cov(_as_array(returns), rowvar=False, ddof=ddof)


def ewma_cov(returns: ArrayLike, halflife: float) -> np.ndarray:
    """Exponentially weighted covariance (RiskMetrics style, demeaned with the EWMA mean)."""
    x = _as_array(returns)
    w = _ewma_weights(x.shape[0], halflife)
    xc = x - w @ x
    return (xc * w[:, None]).T @ xc


def _ewma_weights(t: int, halflife: float) -> np.ndarray:
    if halflife <= 0:
        raise ValueError("halflife must be positive")
    decay = 0.5 ** (1.0 / halflife)
    w = decay ** np.arange(t - 1, -1, -1, dtype=float)
    return w / w.sum()


def ledoit_wolf(
    returns: ArrayLike, target: str = "constant_correlation"
) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf shrinkage covariance.

    Returns ``(sigma, delta)``, where ``sigma = delta * F + (1 - delta) * S``, ``S`` is the
    sample covariance (normalised by T) and ``F`` is the shrinkage target.

    target:
        ``"constant_correlation"``: every pair shares the average sample correlation
        (Ledoit & Wolf 2003, "Honey, I Shrunk the Sample Covariance Matrix").
        ``"identity"``: a scaled identity matrix (Ledoit & Wolf 2004, "A well-conditioned
        estimator for large-dimensional covariance matrices").
    """
    x = _as_array(returns)
    if target == "constant_correlation":
        return _lw_constant_correlation(x)
    if target == "identity":
        return _lw_identity(x)
    raise ValueError(f"unknown target {target!r}")


def _lw_identity(x: np.ndarray) -> tuple[np.ndarray, float]:
    t, n = x.shape
    xc = x - x.mean(axis=0)
    s = xc.T @ xc / t
    mu = np.trace(s) / n
    target = mu * np.eye(n)
    # Squared (unnormalised) Frobenius distances; the 1/n normalisation cancels in the ratio.
    d2 = np.sum((s - target) ** 2)
    row_norms = np.sum(xc**2, axis=1)
    b2_bar = (np.sum(row_norms**2) / t - np.sum(s**2)) / t
    b2 = min(b2_bar, d2)
    delta = 0.0 if d2 == 0 else b2 / d2
    return delta * target + (1 - delta) * s, float(delta)


def _lw_constant_correlation(x: np.ndarray) -> tuple[np.ndarray, float]:
    t, n = x.shape
    xc = x - x.mean(axis=0)
    s = xc.T @ xc / t
    var = np.diag(s)
    sd = np.sqrt(var)
    corr = s / np.outer(sd, sd)
    r_bar = (corr.sum() - n) / (n * (n - 1))
    f = r_bar * np.outer(sd, sd)
    np.fill_diagonal(f, var)

    # pi: sum of asymptotic variances of the sample covariance entries.
    y = xc**2
    pi_mat = y.T @ y / t - s**2
    pi_hat = pi_mat.sum()

    # rho: sum of asymptotic covariances between the target and the sample entries.
    # theta[i, j] estimates AsyCov(sqrt(T) s_ii, sqrt(T) s_ij).
    theta = (xc**3).T @ xc / t - var[:, None] * s
    np.fill_diagonal(theta, 0.0)
    ratio = sd[None, :] / sd[:, None]  # ratio[i, j] = sqrt(s_jj / s_ii)
    rho_hat = np.trace(pi_mat) + r_bar * np.sum(ratio * theta)

    gamma_hat = np.sum((f - s) ** 2)
    kappa = (pi_hat - rho_hat) / gamma_hat if gamma_hat > 0 else 0.0
    delta = float(np.clip(kappa / t, 0.0, 1.0))
    return delta * f + (1 - delta) * s, delta


def cov_to_corr(cov: np.ndarray) -> np.ndarray:
    sd = np.sqrt(np.diag(cov))
    return cov / np.outer(sd, sd)
