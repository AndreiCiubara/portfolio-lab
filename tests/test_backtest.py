import numpy as np
import pandas as pd
import pytest

from portfolio_lab.backtest import Window, walk_forward


def _assets(values, columns=("A", "B")):
    idx = pd.period_range("2020-01", periods=len(values), freq="M")
    return pd.DataFrame(values, index=idx, columns=list(columns))


def test_strategy_never_sees_the_period_it_trades(returns_frame):
    seen = []

    def spy(window: Window):
        seen.append(window.assets.index[-1])
        return np.full(window.assets.shape[1], 1 / window.assets.shape[1])

    res = walk_forward(returns_frame, spy, window=60)
    assert len(seen) == len(res.returns)
    for last_seen, traded in zip(seen, res.returns.index, strict=True):
        assert last_seen < traded
        assert last_seen + 1 == traded


def test_rolling_and_expanding_windows(returns_frame):
    sizes = {"rolling": [], "expanding": []}

    def record(key):
        def strategy(window):
            sizes[key].append(len(window.assets))
            return np.full(6, 1 / 6)

        return strategy

    walk_forward(returns_frame, record("rolling"), window=36)
    walk_forward(returns_frame, record("expanding"), window=36, expanding=True)
    assert set(sizes["rolling"]) == {36}
    assert sizes["expanding"] == list(range(36, len(returns_frame)))


def test_hand_computed_returns_drift_and_costs():
    r = _assets([[0.0, 0.0], [0.0, 0.0], [0.10, -0.10], [0.0, 0.0]])
    res = walk_forward(r, lambda w: np.array([0.5, 0.5]), window=2, cost_bps=100)
    # Period 3: buy from cash (turnover 1, cost 1%), then earn 0.5 * 10% - 0.5 * 10% = 0.
    assert res.turnover.iloc[0] == pytest.approx(1.0)
    assert res.returns.iloc[0] == pytest.approx(-0.01)
    # Weights drift to 0.55 / 0.45; rebalancing back to 50/50 trades 10% of the book.
    assert res.turnover.iloc[1] == pytest.approx(0.10)
    assert res.returns.iloc[1] == pytest.approx(-0.001)


def test_buy_and_hold_between_rebalances():
    r = _assets([[0.0, 0.0], [0.0, 0.0], [0.10, -0.10], [0.10, -0.10]])
    res = walk_forward(r, lambda w: np.array([0.5, 0.5]), window=2, rebalance_every=2, cost_bps=0)
    np.testing.assert_allclose(res.weights.iloc[1], [0.55, 0.45])
    assert res.turnover.iloc[1] == 0
    assert res.gross_returns.iloc[1] == pytest.approx(0.55 * 0.10 - 0.45 * 0.10)


def test_equal_weight_monthly_matches_direct_computation(returns_frame):
    res = walk_forward(returns_frame, lambda w: np.full(6, 1 / 6), window=12, cost_bps=0)
    expected = returns_frame.iloc[12:].mean(axis=1)
    np.testing.assert_allclose(res.returns.to_numpy(), expected.to_numpy())


def test_rejects_missing_data(returns_frame):
    bad = returns_frame.copy()
    bad.iloc[5, 2] = np.nan
    with pytest.raises(ValueError):
        walk_forward(bad, lambda w: np.full(6, 1 / 6), window=12)


def test_rejects_bad_weights(returns_frame):
    with pytest.raises(ValueError):
        walk_forward(returns_frame, lambda w: np.ones(3), window=12)
