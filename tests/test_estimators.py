import numpy as np
import pytest

from portfolio_lab.estimators import (
    cov_to_corr,
    ewma_cov,
    ewma_mean,
    ledoit_wolf,
    sample_cov,
)


def test_sample_cov_matches_numpy(returns_frame):
    np.testing.assert_allclose(sample_cov(returns_frame), returns_frame.cov().to_numpy())


def test_ewma_with_huge_halflife_is_equal_weighted(returns_frame):
    x = returns_frame.to_numpy()
    np.testing.assert_allclose(ewma_mean(x, 1e12), x.mean(axis=0), rtol=1e-9)
    np.testing.assert_allclose(ewma_cov(x, 1e12), np.cov(x, rowvar=False, ddof=0), rtol=1e-8)


def test_ewma_weights_recent_data_more(rng):
    x = np.vstack([np.zeros((50, 1)), np.ones((50, 1))])
    assert ewma_mean(x, halflife=5)[0] > 0.99


def test_ledoit_wolf_identity_matches_sklearn(returns_frame):
    sklearn = pytest.importorskip("sklearn.covariance")
    x = returns_frame.to_numpy()
    ours, delta = ledoit_wolf(x, target="identity")
    ref = sklearn.LedoitWolf().fit(x)
    np.testing.assert_allclose(ours, ref.covariance_, rtol=1e-10)
    assert delta == pytest.approx(ref.shrinkage_, rel=1e-10)


def _constant_correlation_reference(x):
    """Element-by-element version of Ledoit & Wolf (2003), written from the paper's formulas."""
    t, n = x.shape
    xc = x - x.mean(axis=0)
    s = xc.T @ xc / t
    sd = np.sqrt(np.diag(s))
    r = s / np.outer(sd, sd)
    r_bar = sum(r[i, j] for i in range(n) for j in range(n) if i != j) / (n * (n - 1))
    f = np.array(
        [[s[i, i] if i == j else r_bar * sd[i] * sd[j] for j in range(n)] for i in range(n)]
    )
    pi = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            pi[i, j] = np.mean((xc[:, i] * xc[:, j] - s[i, j]) ** 2)

    def theta(a, b):  # AsyCov(s_aa, s_ab)
        return np.mean((xc[:, a] ** 2 - s[a, a]) * (xc[:, a] * xc[:, b] - s[a, b]))

    rho = sum(pi[i, i] for i in range(n))
    for i in range(n):
        for j in range(n):
            if i != j:
                rho += r_bar / 2 * (sd[j] / sd[i] * theta(i, j) + sd[i] / sd[j] * theta(j, i))
    gamma = np.sum((f - s) ** 2)
    delta = max(0.0, min(1.0, (pi.sum() - rho) / gamma / t))
    return delta * f + (1 - delta) * s, delta


def test_ledoit_wolf_constant_correlation_matches_reference(returns_frame):
    x = returns_frame.to_numpy()[:60]
    ours, delta = ledoit_wolf(x, target="constant_correlation")
    ref, ref_delta = _constant_correlation_reference(x)
    assert 0 < delta < 1
    assert delta == pytest.approx(ref_delta, rel=1e-10)
    np.testing.assert_allclose(ours, ref, rtol=1e-10)


def test_shrinkage_keeps_variances_and_improves_conditioning(returns_frame):
    x = returns_frame.to_numpy()[:40]
    shrunk, _ = ledoit_wolf(x)
    sample = np.cov(x, rowvar=False, ddof=0)
    np.testing.assert_allclose(np.diag(shrunk), np.diag(sample))
    assert np.linalg.cond(shrunk) < np.linalg.cond(sample)
    assert np.all(np.linalg.eigvalsh(shrunk) > 0)


def test_cov_to_corr_has_unit_diagonal(random_cov):
    np.testing.assert_allclose(np.diag(cov_to_corr(random_cov)), 1.0)


def test_rejects_missing_values():
    x = np.array([[0.01, np.nan], [0.02, 0.01], [0.0, 0.03]])
    with pytest.raises(ValueError):
        sample_cov(x)
