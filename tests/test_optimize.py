import numpy as np
import pytest

from portfolio_lab.optimize import (
    OptimizationError,
    efficient_frontier,
    efficient_return,
    max_sharpe,
    mean_variance,
    min_variance,
    risk_contributions,
)

MU = np.array([0.008, 0.009, 0.011, 0.006, 0.012, 0.010])


def test_unconstrained_min_variance_matches_closed_form(random_cov):
    inv = np.linalg.inv(random_cov)
    expected = inv @ np.ones(6) / (np.ones(6) @ inv @ np.ones(6))
    np.testing.assert_allclose(min_variance(random_cov, bounds=None), expected, atol=1e-7)


def test_unconstrained_tangency_matches_closed_form(random_cov):
    rf = 0.002
    raw = np.linalg.solve(random_cov, MU - rf)
    expected = raw / raw.sum()
    np.testing.assert_allclose(max_sharpe(MU, random_cov, rf, bounds=None), expected, atol=1e-6)


def test_long_only_weights_are_feasible(random_cov):
    for w in (
        min_variance(random_cov),
        max_sharpe(MU, random_cov),
        mean_variance(MU, random_cov, risk_aversion=3.0),
    ):
        assert w.sum() == pytest.approx(1.0)
        assert np.all(w >= 0)


def test_max_sharpe_beats_every_feasible_alternative(random_cov, rng):
    w = max_sharpe(MU, random_cov, 0.002)

    def sharpe(v):
        return (v @ MU - 0.002) / np.sqrt(v @ random_cov @ v)

    best = sharpe(w)
    for _ in range(2000):
        assert sharpe(rng.dirichlet(np.ones(6))) <= best + 1e-9


def test_min_variance_satisfies_kkt_conditions(random_cov):
    """At the long-only optimum every held asset has the same marginal variance, and assets
    left out have a marginal variance at least as large."""
    w = min_variance(random_cov)
    grad = random_cov @ w
    held = w > 1e-5
    assert held.sum() >= 2
    np.testing.assert_allclose(grad[held], grad[held].mean(), rtol=1e-4)
    assert np.all(grad[~held] >= grad[held].mean() * (1 - 1e-4))


def test_box_constraints_are_respected(random_cov):
    w = min_variance(random_cov, bounds=(0.05, 0.25))
    assert np.all(w >= 0.05 - 1e-8) and np.all(w <= 0.25 + 1e-8)


def test_mean_variance_with_implied_returns_recovers_the_market(random_cov):
    """Reverse optimisation round trip: if pi = delta * cov @ w_m, the optimiser returns w_m."""
    w_m = np.array([0.30, 0.20, 0.15, 0.15, 0.10, 0.10])
    pi = 2.5 * random_cov @ w_m
    np.testing.assert_allclose(mean_variance(pi, random_cov, 2.5), w_m, atol=1e-6)


def test_efficient_return_hits_target(random_cov):
    w = efficient_return(MU, random_cov, target=0.010)
    assert w @ MU == pytest.approx(0.010, abs=1e-8)


def test_frontier_is_monotone(random_cov):
    f = efficient_frontier(MU, random_cov, n_points=15)
    assert np.all(np.diff(f.returns) > 0)
    assert np.all(np.diff(f.volatilities) > -1e-10)
    assert f.weights.shape == (15, 6)


def test_max_sharpe_needs_a_positive_excess_return(random_cov):
    with pytest.raises(OptimizationError):
        max_sharpe(MU, random_cov, risk_free=0.05)


def test_risk_contributions_sum_to_one(random_cov):
    rc = risk_contributions(np.full(6, 1 / 6), random_cov)
    assert rc.sum() == pytest.approx(1.0)
