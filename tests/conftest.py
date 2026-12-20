import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(7)


@pytest.fixture
def random_cov(rng):
    """A well-conditioned 6x6 covariance matrix with mixed correlations."""
    a = rng.normal(size=(6, 6))
    vols = np.array([0.04, 0.05, 0.06, 0.03, 0.08, 0.05])
    m = a @ a.T + 3 * np.eye(6)  # positive definite
    corr = m / np.sqrt(np.outer(np.diag(m), np.diag(m)))
    return corr * np.outer(vols, vols)


@pytest.fixture
def returns_frame(rng, random_cov):
    mu = np.array([0.008, 0.009, 0.011, 0.006, 0.012, 0.010])
    x = rng.multivariate_normal(mu, random_cov, size=240)
    idx = pd.period_range("2000-01", periods=240, freq="M")
    return pd.DataFrame(x, index=idx, columns=list("ABCDEF"))
