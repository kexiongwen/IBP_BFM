"""Checks of the Gaussian score update against independent dense formulas."""

from importlib import import_module

import jax
import jax.numpy as jnp
import numpy as np

from NSFA_JAX import GS_NSFA, eta_sample
from NSFA_JAX._factor_scores import sample_factor_scores


def _dense_draw(key, Y, G, sigma2):
    """Full float64 precision solve with the same noise in each original slot."""
    variance = np.maximum(sigma2.astype(float), np.sqrt(np.finfo(Y.dtype).tiny))
    weighted = G.T / variance
    precision = np.eye(G.shape[1]) + weighted @ G
    mean = np.linalg.solve(precision, weighted @ Y)
    z = jax.random.normal(key, mean.shape, dtype=Y.dtype)
    draw = mean + np.linalg.solve(np.linalg.cholesky(precision).T, np.asarray(z))
    draw[~G.any(axis=0)] = 0
    return draw


def test_score_draw_across_bucket_boundaries_and_slot_changes():
    # One compiled shape sees every bucket, unequal final capacity, and a
    # replacement that changes the active slots without changing their count.
    rng = np.random.default_rng(947)
    d, m, n = 11, 69, 4
    Y = rng.normal(size=(d, n)).astype(np.float32)
    sigma2 = rng.uniform(0.3, 2, d).astype(np.float32)
    loadings = rng.normal(scale=0.15, size=(d, m)).astype(np.float32)
    order = np.r_[0, m - 1, rng.permutation(np.arange(1, m - 1))]
    cases = [order[:k] for k in (0, 1, 7, 8, 9, 16, 17, 32, 33, 64, 65, m)]
    cases.insert(3, order[1:8])  # move slot 0 to a previously unused slot
    for seed, slots in enumerate(cases):
        G = np.zeros_like(loadings)
        G[:, slots] = loadings[:, slots]
        key = jax.random.PRNGKey(seed)
        result = np.asarray(eta_sample(key, Y, G, sigma2))
        assert result.shape == (m, n) and result.dtype == Y.dtype
        assert np.all(result[~G.any(axis=0)] == 0)
        np.testing.assert_allclose(
            result, _dense_draw(key, Y, G, sigma2), rtol=1e-5, atol=4e-6,
            err_msg=f"active slots: {slots}",
        )


def test_score_draw_preserves_variance_floor_and_tiny_nonzero_loadings():
    # With the variance floor, the first feature still carries an O(1) signal.
    sigma2 = np.array([1e-30, 0.75, 1e25], np.float32)
    Y = np.array([[3e-10, -2e-10], [0.2, 1], [1, 2]], np.float32)
    G = np.zeros((3, 13), np.float32)
    G[0, 0], G[1, 6], G[2, 12] = 4e-10, -1.5, 1e-25
    key = jax.random.PRNGKey(56)
    result = eta_sample(key, Y, G, sigma2)
    np.testing.assert_allclose(result, _dense_draw(key, Y, G, sigma2), atol=2e-6)


def test_dispatch_skips_empty_and_runs_only_smallest_fitting_solve(monkeypatch):
    module = import_module("NSFA_JAX.eta_sample")
    widths = []

    def record_width(Y, G, s, noise):
        widths.append(G.shape[1])
        return noise

    monkeypatch.setattr(module, "_solve_scores", record_width)
    Y = np.ones((2, 3), np.float32)
    sigma2 = np.ones(2, np.float32)
    key = jax.random.PRNGKey(34)
    cases = [(0, []), (8, [8]), (9, [16]), (17, [32]), (33, [64]), (65, [69])]
    # Observe the executed branch, not JAX tracing all possible branches.
    with jax.disable_jit():
        for count, expected in cases:
            G = np.zeros((2, 69), np.float32)
            G[:, :count] = 1
            widths.clear()
            eta_sample(key, Y, G, sigma2)
            assert widths == expected


def test_score_conditional_moments_from_joint_gaussian():
    # Repeating the observation yields independent conditional draws as columns.
    n = 2**14
    y = np.array([0.75, 1.5, -1, 0.25], np.float32)
    sigma2 = np.array([0.5, 1, 0.25, 1.25], np.float32)
    slots = [0, 3, 12]
    G = np.zeros((len(y), 13), np.float32)
    G[:, slots] = [[1, 0.5, 0], [0, -1, 0.25], [0.5, 1, -1], [0, 0.75, 1]]
    Y = np.repeat(y[:, None], n, axis=1)
    X = np.asarray(eta_sample(jax.random.PRNGKey(945), Y, G, sigma2))
    draws = X[slots].astype(float)

    # Condition via the observation covariance, independently of the
    # sampler's precision factorization. Use six Gaussian standard errors.
    A = G[:, slots].astype(float)
    weights = np.linalg.solve(A @ A.T + np.diag(sigma2), A).T
    mean = weights @ y
    cov = np.eye(len(slots)) - weights @ A
    var = np.diag(cov)
    assert np.all(np.abs(draws.mean(axis=1) - mean) < 6 * np.sqrt(var / n))
    cov_se = np.sqrt((np.outer(var, var) + cov**2) / (n - 1))
    assert np.all(np.abs(np.cov(draws) - cov) < 6 * cov_se)


def test_nonfinite_compact_solve_retries_full_with_original_noise(monkeypatch):
    module = import_module("NSFA_JAX.eta_sample")
    solve = module._solve_scores
    widths = []

    def fail_small(Y, G, s, noise):
        widths.append(G.shape[1])
        if G.shape[1] == 8:
            return jnp.full_like(noise, jnp.nan)
        return solve(Y, G, s, noise)

    monkeypatch.setattr(module, "_solve_scores", fail_small)
    Y = np.eye(4, dtype=np.float32)
    G = np.zeros((4, 11), np.float32)
    G[:, [0, 9]] = Y[:, :2]
    sigma2 = np.ones(4, np.float32)
    key = jax.random.PRNGKey(100)
    with jax.disable_jit():
        actual = eta_sample(key, Y, G, sigma2)
    assert widths == [8, 11]
    np.testing.assert_allclose(actual, _dense_draw(key, Y, G, sigma2), atol=1e-6)


def test_mixed_precision_preserves_dense_type_promotion():
    key = jax.random.PRNGKey(845)
    Y = np.eye(3, dtype=np.float32)
    G = np.zeros((3, 13), np.float64 if jax.config.x64_enabled else np.float16)
    G[:, [0, 10]] = Y[:, :2]
    sigma2 = np.ones(3, np.float32)
    X = eta_sample(key, Y, G, sigma2)
    assert X.dtype == np.result_type(G, Y, sigma2)
    np.testing.assert_allclose(X, _dense_draw(key, Y, G, sigma2), atol=1e-6)


def test_last_sweep_uses_updated_loadings_and_previous_noise_variance():
    seed, steps = 72, 7
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(15, 14)).astype(np.float32)
    data[:, :5] += rng.normal(size=(15, 1)).astype(np.float32) * 2
    mask = rng.random(data.shape) > 0.1
    out = GS_NSFA(data, max_factors=20, observed_mask=mask, n_iter=steps,
                  burn_in=0, thin=1, seed=seed, verbose=False)
    assert 0 < out["K"][-1] <= 16
    chain_key, _ = jax.random.split(jax.random.PRNGKey(seed))
    last_key = jax.random.split(chain_key, steps)[-1]
    key_x = jax.random.split(last_key, 6)[2]
    ref = _dense_draw(key_x, out["Y_last"], out["G_last"], out["sigma2"][-2])
    np.testing.assert_allclose(out["X_last"], ref, rtol=2e-5, atol=5e-6)


def test_posterior_scores_preserve_draw_indices_across_batches():
    rng = np.random.default_rng(472)
    Y = rng.normal(size=(5, 7)).astype(np.float32)
    counts = [0, 1, 8, 9, 3, 13, 5]
    G = rng.normal(size=(len(counts), 7, 13)).astype(np.float32)
    sigma2 = rng.uniform(0.5, 2, size=G.shape[:2]).astype(np.float32)
    for row, k in zip(G, counts):
        row[:, rng.permutation(13)[k:]] = 0
    X = sample_factor_scores(Y, G, sigma2, seed=21, batch_size=1)
    for size in (3, 32):
        other = sample_factor_scores(Y, G, sigma2, seed=21, batch_size=size)
        np.testing.assert_array_equal(other, X)
    master = jax.random.fold_in(jax.random.PRNGKey(21), 0x4E534641)
    for i, draw in enumerate(X):
        ref = _dense_draw(jax.random.fold_in(master, i), Y.T, G[i], sigma2[i])
        np.testing.assert_allclose(draw, ref, rtol=2e-5, atol=5e-6)
