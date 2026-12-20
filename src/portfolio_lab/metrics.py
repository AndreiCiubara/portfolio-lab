"""Performance and risk statistics for periodic return series."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


def _excess(returns: pd.Series, risk_free: pd.Series | float | None) -> pd.Series:
    if risk_free is None:
        return returns
    return returns - risk_free


def annualised_return(returns: pd.Series, periods_per_year: int = 12) -> float:
    """Geometric (compound) annual growth rate."""
    growth = float(np.prod(1.0 + returns.to_numpy()))
    return growth ** (periods_per_year / len(returns)) - 1.0


def annualised_volatility(returns: pd.Series, periods_per_year: int = 12) -> float:
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(returns: pd.Series, risk_free=None, periods_per_year: int = 12) -> float:
    ex = _excess(returns, risk_free)
    return float(ex.mean() / ex.std(ddof=1) * np.sqrt(periods_per_year))


def sortino_ratio(returns: pd.Series, risk_free=None, periods_per_year: int = 12) -> float:
    ex = _excess(returns, risk_free)
    downside = np.sqrt(np.mean(np.minimum(ex.to_numpy(), 0.0) ** 2))
    return float(ex.mean() / downside * np.sqrt(periods_per_year))


def drawdowns(returns: pd.Series) -> pd.Series:
    wealth = (1.0 + returns).cumprod()
    return wealth / wealth.cummax().clip(lower=1.0) - 1.0


def max_drawdown(returns: pd.Series) -> float:
    return float(drawdowns(returns).min())


def cvar(returns: pd.Series, level: float = 0.95) -> float:
    """Historical expected shortfall: mean return over the worst ``1 - level`` of periods
    (reported as a negative number)."""
    r = np.sort(returns.to_numpy())
    k = max(1, int(np.floor((1.0 - level) * len(r) + 1e-9)))
    return float(r[:k].mean())


@dataclass(frozen=True)
class SharpeTest:
    sharpe_a: float  # annualised
    sharpe_b: float
    z: float
    p_value: float


def sharpe_difference_test(
    a: pd.Series, b: pd.Series, risk_free=None, periods_per_year: int = 12
) -> SharpeTest:
    """Jobson & Korkie (1981) test of equal Sharpe ratios, with Memmel's (2003) correction.

    Assumes jointly normal, serially independent returns; treat the p-value as indicative.
    """
    ea = _excess(a, risk_free).to_numpy()
    eb = _excess(b, risk_free).to_numpy()
    t = len(ea)
    sa = ea.mean() / ea.std(ddof=1)
    sb = eb.mean() / eb.std(ddof=1)
    rho = np.corrcoef(ea, eb)[0, 1]
    theta = (2 - 2 * rho + 0.5 * (sa**2 + sb**2 - 2 * sa * sb * rho**2)) / t
    if theta <= 0:  # identical series
        z, p = 0.0, 1.0
    else:
        z = (sa - sb) / np.sqrt(theta)
        p = 2 * stats.norm.sf(abs(z))
    scale = np.sqrt(periods_per_year)
    return SharpeTest(sharpe_a=sa * scale, sharpe_b=sb * scale, z=float(z), p_value=float(p))


def summary(
    returns: pd.Series,
    risk_free=None,
    turnover: pd.Series | None = None,
    periods_per_year: int = 12,
) -> dict[str, float]:
    """Headline statistics. Turnover is annualised and excludes the initial purchase."""
    out = {
        "CAGR": annualised_return(returns, periods_per_year),
        "Volatility": annualised_volatility(returns, periods_per_year),
        "Sharpe": sharpe_ratio(returns, risk_free, periods_per_year),
        "Sortino": sortino_ratio(returns, risk_free, periods_per_year),
        "Max drawdown": max_drawdown(returns),
        "CVaR 95% (monthly)": cvar(returns, 0.95),
    }
    if turnover is not None:
        out["Turnover / yr"] = float(turnover.iloc[1:].mean() * periods_per_year)
    return out
