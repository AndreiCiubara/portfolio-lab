"""Walk-forward backtester.

At each rebalance date ``t`` the strategy sees only the returns of periods strictly before
``t`` (a rolling or expanding window) and returns target weights. Those weights earn the
returns of period ``t``. Between rebalances, weights drift with prices. Trading costs are
charged on turnover, ``sum_i |w_target_i - w_drifted_i|``, the fraction of the portfolio traded.
The portfolio starts in cash, so the first rebalance pays to buy the whole book.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Window:
    """Information available to a strategy at a rebalance date."""

    assets: pd.DataFrame  # asset returns, periods strictly before the rebalance date
    risk_free: pd.Series | None = None
    market: pd.Series | None = None


Strategy = Callable[[Window], np.ndarray]


@dataclass(frozen=True)
class BacktestResult:
    returns: pd.Series  # net of trading costs
    gross_returns: pd.Series
    weights: pd.DataFrame  # weights held at the start of each period (after any rebalance)
    turnover: pd.Series
    costs: pd.Series


def walk_forward(
    assets: pd.DataFrame,
    strategy: Strategy,
    window: int,
    risk_free: pd.Series | None = None,
    market: pd.Series | None = None,
    rebalance_every: int = 1,
    cost_bps: float = 10.0,
    expanding: bool = False,
) -> BacktestResult:
    """Run ``strategy`` out of sample over ``assets`` (a periods x assets return table)."""
    if window < 2:
        raise ValueError("window must be at least 2 periods")
    if rebalance_every < 1:
        raise ValueError("rebalance_every must be at least 1")
    if len(assets) <= window:
        raise ValueError("not enough periods for one out-of-sample step")
    if assets.isna().to_numpy().any():
        raise ValueError("asset returns contain missing values")
    for name, series in (("risk_free", risk_free), ("market", market)):
        if series is not None and not series.index.equals(assets.index):
            raise ValueError(f"{name} must share the index of assets")

    r = assets.to_numpy(dtype=float)
    t_total, n = r.shape
    held = np.zeros(n)  # current (drifted) weights; start in cash
    out_index = assets.index[window:]
    gross = np.empty(len(out_index))
    turnover = np.zeros(len(out_index))
    weights = np.empty((len(out_index), n))

    for k, t in enumerate(range(window, t_total)):
        if k % rebalance_every == 0:
            start = 0 if expanding else t - window
            view = Window(
                assets=assets.iloc[start:t],
                risk_free=None if risk_free is None else risk_free.iloc[start:t],
                market=None if market is None else market.iloc[start:t],
            )
            target = np.asarray(strategy(view), dtype=float)
            if target.shape != (n,) or not np.isfinite(target).all():
                raise ValueError(f"strategy returned invalid weights at {assets.index[t]}")
            turnover[k] = np.abs(target - held).sum()
            held = target
        weights[k] = held
        gross[k] = held @ r[t]
        # Drift: each position grows with its own return; renormalise by the portfolio's.
        grown = held * (1.0 + r[t])
        held = grown / grown.sum() if grown.sum() != 0 else grown

    costs = turnover * cost_bps / 1e4
    net = (1.0 + gross) * (1.0 - costs) - 1.0
    return BacktestResult(
        returns=pd.Series(net, index=out_index, name="net"),
        gross_returns=pd.Series(gross, index=out_index, name="gross"),
        weights=pd.DataFrame(weights, index=out_index, columns=assets.columns),
        turnover=pd.Series(turnover, index=out_index, name="turnover"),
        costs=pd.Series(costs, index=out_index, name="costs"),
    )
