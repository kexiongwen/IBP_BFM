"""Conditional score draws in the initial PPCA state."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from NSFA_JAX import initialize_state
from NSFA_JAX.GS_NSFA import Hyperparameters, SamplerOptions


# Rows are variables. The eigenvalues of Y @ Y.T / 4 are 4, 1 and 1/4.
_Y = np.array([
    [1, 2.2, -2.2, -1],
    [2, 0.4, -0.4, -2],
    [0.5, -0.5, -0.5, 0.5],
], dtype=np.float32)


def _start(key, sample_noise=True):
    params = dict.fromkeys(Hyperparameters._fields, jnp.float32(1))
    params["fixed_noise_precision"] = jnp.float32(0.5)
    return initialize_state(
        key, jnp.asarray(_Y), jnp.ones_like(_Y, dtype=bool),
        max_factors=5, alpha=jnp.float32(1), hyper=Hyperparameters(**params),
        options=SamplerOptions(sample_noise=sample_noise, has_missing=False),
        init="ppca",
    )


def test_ppca_key_only_changes_scores():
    first = _start(jax.random.PRNGKey(72))
    repeat = _start(jax.random.PRNGKey(72))
    other = _start(jax.random.PRNGKey(73))
    for name in first._fields:
        np.testing.assert_array_equal(getattr(first, name), getattr(repeat, name))
        if name != "X":
            np.testing.assert_array_equal(getattr(first, name), getattr(other, name))
    assert not np.array_equal(first.X, other.X)


@pytest.mark.parametrize("sample_noise, variance", [(True, 0.25), (False, 2.0)])
def test_ppca_initial_score_moments(sample_noise, variance):
    state = _start(jax.random.PRNGKey(17), sample_noise)
    np.testing.assert_allclose(state.sigma2, variance, rtol=1e-6)
    active = np.asarray(state.Z).any(axis=0)
    assert active.sum() == 2
    G = np.asarray(state.G, dtype=float)[:, active]

    # Condition via the observation covariance, independently of the sampler's
    # factor-space Cholesky. Flatten by factor to check independence across data.
    gain = np.linalg.solve(G @ G.T + variance * np.eye(G.shape[0]), G).T
    mean = (gain @ _Y).ravel()
    cov = np.kron(np.eye(G.shape[1]) - gain @ G, np.eye(_Y.shape[1]))

    count = 8192
    keys = jax.random.split(jax.random.PRNGKey(157), count)
    draws = np.asarray(jax.vmap(lambda k: _start(k, sample_noise).X)(keys))
    assert np.all(draws[:, ~active] == 0)
    scores = draws[:, active].reshape(count, -1).astype(float)

    # Six Gaussian standard errors for each entry of the mean and covariance.
    var = np.diag(cov)
    assert np.all(np.abs(scores.mean(axis=0) - mean) < 6 * np.sqrt(var / count))
    cov_se = np.sqrt((np.outer(var, var) + cov**2) / (count - 1))
    assert np.all(np.abs(np.cov(scores, rowvar=False) - cov) < 6 * cov_se)
