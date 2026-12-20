import numpy as np
import pytest

from portfolio_lab import black_litterman as bl

W_MKT = np.array([0.30, 0.20, 0.15, 0.15, 0.10, 0.10])


def test_no_views_returns_the_prior(random_cov):
    pi = bl.implied_returns(random_cov, W_MKT, 2.5)
    post = bl.posterior(random_cov, pi, tau=0.05)
    np.testing.assert_allclose(post.mean, pi)
    np.testing.assert_allclose(post.cov, 1.05 * random_cov)


def test_update_form_equals_precision_form(random_cov):
    """The implementation's update formula must equal the textbook expression
    [(tau S)^-1 + P' O^-1 P]^-1 [(tau S)^-1 pi + P' O^-1 Q]."""
    tau = 0.05
    pi = bl.implied_returns(random_cov, W_MKT, 2.5)
    P = np.array([[1, -1, 0, 0, 0, 0], [0, 0, 0.5, 0.5, -1, 0]], dtype=float)
    Q = np.array([0.002, -0.001])
    omega = np.diag([1e-5, 4e-5])
    post = bl.posterior(random_cov, pi, P, Q, tau=tau, omega=omega)

    prec_prior = np.linalg.inv(tau * random_cov)
    prec_views = P.T @ np.linalg.inv(omega) @ P
    m = np.linalg.inv(prec_prior + prec_views)
    expected_mean = m @ (prec_prior @ pi + P.T @ np.linalg.inv(omega) @ Q)
    np.testing.assert_allclose(post.mean, expected_mean, rtol=1e-9)
    np.testing.assert_allclose(post.cov, random_cov + m, rtol=1e-9)


def test_fully_confident_view_holds_exactly(random_cov):
    pi = bl.implied_returns(random_cov, W_MKT, 2.5)
    P = np.array([[0, 0, 1, -1, 0, 0]], dtype=float)
    Q = np.array([0.004])
    post = bl.posterior(random_cov, pi, P, Q, confidences=np.array([1.0]))
    assert P @ post.mean == pytest.approx(Q)


def test_confidence_one_half_is_he_litterman(random_cov):
    P = np.array([[1, 0, 0, 0, -1, 0]], dtype=float)
    default = bl.view_uncertainty(random_cov, P, 0.05)
    half = bl.view_uncertainty(random_cov, P, 0.05, confidences=np.array([0.5]))
    np.testing.assert_allclose(default, half)


def test_more_confidence_moves_the_posterior_further(random_cov):
    pi = bl.implied_returns(random_cov, W_MKT, 2.5)
    P = np.array([[1, 0, 0, 0, 0, 0]], dtype=float)
    Q = np.array([pi[0] + 0.01])
    shifts = [
        (bl.posterior(random_cov, pi, P, Q, confidences=np.array([c])).mean - pi)[0]
        for c in (0.2, 0.5, 0.8)
    ]
    assert 0 < shifts[0] < shifts[1] < shifts[2] < 0.01


def test_bullish_view_spills_over_to_correlated_assets(random_cov):
    pi = bl.implied_returns(random_cov, W_MKT, 2.5)
    P = np.array([[1, 0, 0, 0, 0, 0]], dtype=float)
    post = bl.posterior(random_cov, pi, P, np.array([pi[0] + 0.01]))
    shift = post.mean - pi
    # Each asset moves in proportion to its covariance with asset 0.
    np.testing.assert_allclose(shift / shift[0], random_cov[:, 0] / random_cov[0, 0], rtol=1e-9)


def test_implied_risk_aversion(rng):
    r = rng.normal(0.005, 0.04, size=100_000)
    assert bl.implied_risk_aversion(r) == pytest.approx(0.005 / 0.04**2, rel=0.05)
