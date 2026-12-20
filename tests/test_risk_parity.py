import numpy as np
import pytest

from portfolio_lab.optimize import risk_contributions
from portfolio_lab.risk_parity import equal_risk_contribution, inverse_volatility, risk_budget


def test_equal_risk_contributions(random_cov):
    w = equal_risk_contribution(random_cov)
    np.testing.assert_allclose(risk_contributions(w, random_cov), 1 / 6, atol=1e-9)
    assert w.sum() == pytest.approx(1.0)
    assert np.all(w > 0)


def test_custom_budgets(random_cov):
    b = np.array([0.4, 0.2, 0.1, 0.1, 0.1, 0.1])
    w = risk_budget(random_cov, b)
    np.testing.assert_allclose(risk_contributions(w, random_cov), b, atol=1e-9)


def test_uncorrelated_assets_reduce_to_inverse_volatility():
    vols = np.array([0.1, 0.2, 0.4])
    cov = np.diag(vols**2)
    np.testing.assert_allclose(equal_risk_contribution(cov), inverse_volatility(cov), atol=1e-12)


def test_uncorrelated_budgets_have_closed_form():
    """With no correlation, w_i^2 sigma_i^2 is proportional to b_i."""
    vols = np.array([0.1, 0.2, 0.4])
    b = np.array([0.5, 0.3, 0.2])
    expected = np.sqrt(b) / vols
    expected /= expected.sum()
    np.testing.assert_allclose(risk_budget(np.diag(vols**2), b), expected, atol=1e-12)


def test_rejects_bad_budgets(random_cov):
    with pytest.raises(ValueError):
        risk_budget(random_cov, np.array([1.0, -1.0, 1.0, 1.0, 1.0, 1.0]))
