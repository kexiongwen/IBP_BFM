"""Gaussian loading seeds and the first conditional factor-score draw."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from NSFA_JAX import GS_NSFA, GibbsNSFA, gaussian_initialization, initialize_state
from NSFA_JAX.GS_NSFA import Hyperparameters, SamplerOptions


Y = np.array([[1, 2, -3, 0], [0, 1, 1, -2], [2, 0, -1, -1]], dtype=np.float32)


def _expected_loadings(seed, k):
    return np.random.default_rng(seed).standard_normal((Y.shape[0], k)).astype(np.float32)


def _start(key, *, capacity=5, options=SamplerOptions(has_missing=False), **kwargs):
    params = dict.fromkeys(Hyperparameters._fields, jnp.float32(1))
    hyper = Hyperparameters(**params)._replace(
        c_loading=jnp.float32(7), fixed_loading_precision=jnp.float32(3),
        fixed_noise_precision=jnp.float32(4), proposal_pi=jnp.float32(0.1),
    )
    return initialize_state(
        key, jnp.asarray(Y), jnp.ones_like(Y, dtype=bool), capacity,
        jnp.float32(1), hyper, options, init="gaussian", **kwargs,
    )


def test_gaussian_defaults_and_padding():
    # The initial count is independent of the rank of Y and the storage size.
    state = _start(jax.random.PRNGKey(0), capacity=52)
    np.testing.assert_array_equal(state.G[:, :50], _expected_loadings(2026, 50))
    np.testing.assert_array_equal(state.G[:, 50:], 0)
    np.testing.assert_array_equal(state.Z, state.G != 0)
    np.testing.assert_array_equal(state.X[50:], 0)
    np.testing.assert_array_equal(state.sigma2, np.ones(3))
    np.testing.assert_array_equal(state.lambda_g, np.ones(52))
    assert state.G.dtype == state.X.dtype == np.float32
    assert np.isfinite(state.X).all() and not bool(state.overflow)


def test_gaussian_loading_and_score_seeds_are_independent():
    key = jax.random.PRNGKey(7)
    state = _start(key, gaussian_k=2, init_seed=41)
    expected = _expected_loadings(41, 2)
    np.testing.assert_array_equal(state.G[:, :2], expected)
    repeat = _start(key, gaussian_k=2, init_seed=41)
    np.testing.assert_array_equal(state.X, repeat.X)
    other = _start(jax.random.PRNGKey(8), gaussian_k=2, init_seed=41)
    np.testing.assert_array_equal(other.G, state.G)
    assert not np.array_equal(other.X, state.X)
    assert not np.array_equal(_start(key, gaussian_k=2, init_seed=42).G, state.G)
    larger = _start(key, gaussian_k=2, init_seed=41, capacity=8)
    np.testing.assert_array_equal(larger.G[:, :2], expected)


@pytest.mark.parametrize("sample_noise", [True, False])
@pytest.mark.parametrize("sample_loading", [True, False])
def test_gaussian_shared_precision_and_fixed_settings(sample_noise, sample_loading):
    options = SamplerOptions(
        sample_noise=sample_noise, sample_loading=sample_loading,
        per_factor=False, isotropic=True, has_missing=False,
    )
    state = _start(jax.random.PRNGKey(2), gaussian_k=2, options=options)
    np.testing.assert_array_equal(state.lambda_g, np.full(5, 1 if sample_loading else 3))
    np.testing.assert_array_equal(state.sigma2, np.full(3, 1 if sample_noise else 0.25))


@pytest.mark.parametrize("sample_noise", [True, False])
def test_gaussian_conditional_score_moments(sample_noise):
    options = SamplerOptions(sample_noise=sample_noise, has_missing=False)
    count = 8192
    keys = jax.random.split(jax.random.PRNGKey(32), count)
    draws = jax.vmap(lambda k: _start(k, gaussian_k=2, options=options).X)(keys)
    np.testing.assert_array_equal(draws[:, 2:], 0)

    # Condition via the observation covariance for nonorthogonal loadings.
    G = _expected_loadings(2026, 2).astype(float)
    variance = 1.0 if sample_noise else 0.25
    gain = np.linalg.solve(G @ G.T + variance * np.eye(3), G).T
    mean = gain @ Y
    cov = np.eye(2) - gain @ G
    # Whiten each draw and check all within- and across-observation moments.
    centered = np.asarray(draws[:, :2]) - mean
    white = np.linalg.solve(np.linalg.cholesky(cov), centered).reshape(count, -1)
    np.testing.assert_allclose(white.mean(axis=0), 0, atol=6 / np.sqrt(count))
    np.testing.assert_allclose(
        np.cov(white, rowvar=False), np.eye(white.shape[1]), atol=6 * np.sqrt(2 / (count - 1))
    )


@pytest.mark.parametrize("k", [0, -1, 1.5, True, 6])
def test_gaussian_rejects_invalid_count(k):
    with pytest.raises(ValueError, match="gaussian_k"):
        _start(jax.random.PRNGKey(0), gaussian_k=k)


@pytest.mark.parametrize("seed", [-1, True, 0.5])
def test_gaussian_rejects_invalid_seed(seed):
    with pytest.raises(ValueError, match="init_seed"):
        _start(jax.random.PRNGKey(0), gaussian_k=2, init_seed=seed)


def test_gaussian_capacity_boundary_and_fixed_noise_floor():
    state = _start(jax.random.PRNGKey(0), gaussian_k=np.int64(5), init_seed=0)
    np.testing.assert_array_equal(state.G, _expected_loadings(0, 5))
    with pytest.raises(ValueError, match="noise variance"):
        GS_NSFA(Y.T, 5, init="gaussian", gaussian_k=2, sample_noise=False,
                fixed_noise_precision=1e21)


def test_gaussian_requires_complete_data():
    mask = np.ones_like(Y, dtype=bool)
    mask[0, :] = False
    message = "init='gaussian' requires complete data"
    with pytest.raises(ValueError, match=message):
        GibbsNSFA(5, init="gaussian", gaussian_k=2).fit(Y.T, observed_mask=mask.T)
    with pytest.raises(ValueError, match=message):
        GS_NSFA(Y.T, 5, init="gaussian", gaussian_k=2, observed_mask=mask.T)
    with pytest.raises(ValueError, match=message):
        gaussian_initialization(jax.random.PRNGKey(0), Y, mask, 5, None,
                                SamplerOptions(has_missing=False), gaussian_k=2)


def test_gaussian_estimator_matches_functional_sampler():
    data = np.random.default_rng(11).normal(size=(14, 7)) + np.arange(7)
    kwargs = dict(max_factors=16, init="gaussian", gaussian_k=3, init_seed=42,
                  n_iter=12, burn_in=4, thin=2, seed=2025, verbose=False)
    model = GibbsNSFA(**kwargs).fit(data)
    out = GS_NSFA(data - data.mean(axis=0), observed_mask=np.ones_like(data, bool), **kwargs)
    assert model.raw_output_["K_init"] == out["K_init"] == 3
    for name in ("G", "Z", "sigma2", "K_trace", "K_burn_trace", "X_last", "lambda_g_last"):
        np.testing.assert_array_equal(model.raw_output_[name], out[name])
        assert np.isfinite(out[name]).all()
    assert np.any(out["sigma2"] != 1)
    assert np.any(out["lambda_g_last"] != 1)
