import numpy as np
import pandas as pd
import pytest

from portfolio_lab import metrics


def _series(values):
    return pd.Series(values, index=pd.period_range("2000-01", periods=len(values), freq="M"))


def test_annualised_return_compounds():
    r = _series([0.01] * 24)
    assert metrics.annualised_return(r) == pytest.approx(1.01**12 - 1)


def test_max_drawdown_by_hand():
    # Wealth: 1.1, 0.88, 0.968, 1.1616 -> worst fall is from 1.1 to 0.88 = -20%.
    r = _series([0.10, -0.20, 0.10, 0.20])
    assert metrics.max_drawdown(r) == pytest.approx(-0.20)


def test_drawdown_counts_losses_from_the_start():
    assert metrics.max_drawdown(_series([-0.10, 0.05])) == pytest.approx(-0.10)


def test_sharpe_uses_excess_returns():
    r = _series([0.02, 0.00, 0.03, -0.01])
    rf = 0.005
    ex = r - rf
    expected = ex.mean() / ex.std(ddof=1) * np.sqrt(12)
    assert metrics.sharpe_ratio(r, rf) == pytest.approx(expected)


def test_cvar_is_mean_of_worst_tail():
    r = _series(np.linspace(-0.10, 0.09, 20))
    assert metrics.cvar(r, 0.90) == pytest.approx(np.mean([-0.10, -0.09]))


def test_sharpe_test_identical_series_is_not_significant(rng):
    a = _series(rng.normal(0.01, 0.04, 600))
    res = metrics.sharpe_difference_test(a, a.copy())
    assert res.z == pytest.approx(0.0)
    assert res.p_value == pytest.approx(1.0)


def test_sharpe_test_detects_a_large_difference(rng):
    noise = rng.normal(0, 0.04, 600)
    a = _series(0.02 + noise)
    b = _series(-0.01 + noise + rng.normal(0, 0.01, 600))
    res = metrics.sharpe_difference_test(a, b)
    assert res.sharpe_a > res.sharpe_b
    assert res.p_value < 0.01


def test_summary_keys():
    out = metrics.summary(_series([0.01, -0.02, 0.03]), 0.001, turnover=_series([1.0, 0.1, 0.1]))
    assert out["Turnover / yr"] == pytest.approx(1.2)
    assert set(out) >= {"CAGR", "Volatility", "Sharpe", "Max drawdown"}
