"""Strategies compared in the study. Each maps a :class:`Window` of past data to weights.

All are long-only and fully invested. Estimation windows hold monthly data.
"""

from __future__ import annotations

import numpy as np

from . import black_litterman as bl
from .backtest import Window
from .estimators import ledoit_wolf, sample_cov
from .optimize import OptimizationError, max_sharpe, mean_variance, min_variance
from .risk_parity import equal_risk_contribution
from .style import style_weights

LONG_ONLY = (0.0, 1.0)


def equal_weight(window: Window) -> np.ndarray:
    n = window.assets.shape[1]
    return np.full(n, 1.0 / n)


def min_variance_sample(window: Window) -> np.ndarray:
    return min_variance(sample_cov(window.assets), LONG_ONLY)


def min_variance_shrunk(window: Window) -> np.ndarray:
    cov, _ = ledoit_wolf(window.assets)
    return min_variance(cov, LONG_ONLY)


def max_sharpe_sample(window: Window) -> np.ndarray:
    """Tangency portfolio from historical mean excess returns.

    Falls back to minimum variance when no industry beat cash over the window.
    """
    excess = window.assets.sub(window.risk_free, axis=0)
    cov, _ = ledoit_wolf(window.assets)
    try:
        return max_sharpe(excess.mean().to_numpy(), cov, 0.0, LONG_ONLY)
    except OptimizationError:
        return min_variance(cov, LONG_ONLY)


def risk_parity(window: Window) -> np.ndarray:
    cov, _ = ledoit_wolf(window.assets)
    return equal_risk_contribution(cov)


def momentum_12_1(window: Window) -> np.ndarray:
    """Cumulative return over months t-12 to t-2 (the most recent month is skipped)."""
    past = window.assets.iloc[-12:-1]
    return (1.0 + past).prod().to_numpy() - 1.0


class BlackLittermanMomentum:
    """Black-Litterman with a market-implied prior and one industry-momentum view.

    Prior: the market's industry weights are recovered by style analysis of market returns
    on industry returns over the window, then reverse-optimised into equilibrium excess
    returns ``pi = delta * cov @ w_mkt``.

    View: the ``n_side`` industries with the strongest 12-1 momentum outperform the
    ``n_side`` weakest by ``alpha`` per year *more than equilibrium implies*
    (``Q = P @ pi + alpha``), with He-Litterman uncertainty. Stating the view relative to
    the prior keeps it pointing the way the signal does: an absolute spread can be smaller
    than the one the prior already implies, and would then pull the winners down.

    Weights: long-only mean-variance on the posterior mean and covariance.

    The parameters are textbook defaults (delta 2.5, tau 0.05) and a round 3% alpha; they
    were not tuned on the backtest.
    """

    def __init__(
        self,
        risk_aversion: float = 2.5,
        tau: float = 0.05,
        alpha: float = 0.03,
        n_side: int = 3,
        periods_per_year: int = 12,
    ):
        self.risk_aversion = risk_aversion
        self.tau = tau
        self.alpha = alpha
        self.n_side = n_side
        self.periods_per_year = periods_per_year

    def market_weights(self, window: Window) -> np.ndarray:
        if window.market is None:
            raise ValueError("Black-Litterman needs market returns for the prior")
        return style_weights(window.market.to_numpy(), window.assets.to_numpy()).weights

    def prior(self, window: Window, cov: np.ndarray) -> np.ndarray:
        return bl.implied_returns(cov, self.market_weights(window), self.risk_aversion)

    def view(self, window: Window, prior: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mom = momentum_12_1(window)
        order = np.argsort(mom)
        p = np.zeros(len(mom))
        p[order[-self.n_side :]] = 1.0 / self.n_side
        p[order[: self.n_side]] = -1.0 / self.n_side
        q = np.array([p @ prior + self.alpha / self.periods_per_year])
        return p[None, :], q

    def posterior(self, window: Window) -> bl.Posterior:
        cov, _ = ledoit_wolf(window.assets)
        prior = self.prior(window, cov)
        P, Q = self.view(window, prior)
        return bl.posterior(cov, prior, P, Q, tau=self.tau)

    def __call__(self, window: Window) -> np.ndarray:
        post = self.posterior(window)
        return mean_variance(post.mean, post.cov, self.risk_aversion, LONG_ONLY)


STRATEGIES = {
    "Equal weight (1/N)": equal_weight,
    "Min variance (sample)": min_variance_sample,
    "Min variance (Ledoit-Wolf)": min_variance_shrunk,
    "Max Sharpe (historical means)": max_sharpe_sample,
    "Risk parity (ERC)": risk_parity,
    "Black-Litterman + momentum view": BlackLittermanMomentum(),
}
