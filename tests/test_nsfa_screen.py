"""Couple the squeeze and full MH with the same candidates and uniforms."""

import jax
import jax.numpy as jnp
import numpy as np

from NSFA_JAX import birth_sample as birth


def test_singleton_screen_against_unscreened_and_float64_decisions():
    rng = np.random.default_rng(107)
    n, draws = 100, 32768
    v = np.exp(rng.uniform(-25, 25, draws)).astype(np.float32)
    rss = (n * v * rng.uniform(0.1, 2.5, draws)).astype(np.float32)
    g = (rng.normal(size=draws) * np.sqrt(v)).astype(np.float32)
    log_u = np.log(rng.uniform(size=draws)).astype(np.float32)
    correction = rng.uniform(-10, 1, draws).astype(np.float32)

    def compare(v, r, g, u, c):
        bound = birth._singleton_bound(0, v, r, n, c, u)
        _, upper, usable = bound
        early = usable & (u >= upper)
        full = birth._singleton_accept(g, 0.0, v, r, n, c, u, bound)
        direct = u < c + birth._likelihood_change(0.0, g * g, v, r, n)
        return early, full, direct

    early, full, direct = jax.device_get(
        jax.jit(jax.vmap(compare))(v, rss, g, log_u, correction)
    )
    # Independent reference: for fixed g, integrated observations are iid
    # N(0, v + g**2) under the proposed singleton, and N(0, v) under the null.
    v0 = v.astype(np.float64)
    v1 = v0 + g.astype(np.float64)**2
    log_ratio = correction + 0.5 * (rss / v0 - rss / v1 - n * np.log(v1 / v0))
    assert early.any() and full.any() and (~early & ~full).any()
    assert not np.any(early & full)
    assert not np.any(early & direct)
    np.testing.assert_array_equal(full, log_u < log_ratio)


def test_screen_boundary_and_extreme_scale_fallback():
    # At RSS/n = sigma2 the maximum is at the null. Within one ulp of
    # the bound the candidate must be evaluated using the full MH test.
    for u in (-5.0, np.nextafter(np.float32(-5.0), np.float32(0.0)), -np.inf):
        _, _, usable = birth._singleton_bound(0, 1.0, 100.0, 100, -5.0, u)
        assert not bool(usable)
    assert not bool(birth._singleton_bound(1, 1.0, 100.0, 100, -5.0, -1.0)[2])
    assert not bool(birth._singleton_bound(0, 1e-30, 1e30, 100, -5.0, -1.0)[2])

    # Subnormal intermediates, overflow in RSS/lo, overflow in diff/lo,
    # and zero change under a large residual.
    v = np.array([2e-38, 1e-20, 1e-30, 1e-20], np.float32)
    ss = np.array([2e-38, 1e-30, 1e30, 0], np.float32)
    r = np.array([2e-38, 1e20, 1e-30, 1e20], np.float32)
    result = jax.jit(birth._likelihood_change)(0.0, ss, v, r, 1)
    x = ss.astype(np.float64) / v
    expected = 0.5 * (r.astype(np.float64) / v * x / (1 + x) - np.log1p(x))
    np.testing.assert_allclose(result, expected, rtol=4e-6, atol=2e-6)


def test_full_sweep_matches_direct_mh_with_same_random_inputs(monkeypatch):
    # Run identical sweeps with and without the shortcut. Return all state,
    # including singleton scores and precisions, plus the full move counters.
    d, m, n = 32, 12, 10
    y = jnp.zeros((d, n), dtype=jnp.float32).at[0].set(6.0)
    g = jnp.zeros((d, m), dtype=y.dtype).at[1, 3].set(0.7)

    def one(key):
        return birth.ZG_birth_sweep(
            key, y, jnp.zeros((m, n), dtype=y.dtype), g, g != 0,
            jnp.ones(m, dtype=y.dtype), 1.0, jnp.ones(d, dtype=y.dtype),
            1.0, 1.0, 0.6, 1.0, sample_loading=True, per_factor=True,
            return_diagnostics=True,
        )

    keys = jax.random.split(jax.random.PRNGKey(452), 16)
    actual = jax.device_get(jax.lax.map(one, keys))
    # Trace a fresh function so the second run cannot reuse the screened
    # executable even when the JAX compilation cache is enabled.
    monkeypatch.setattr(birth, "_singleton_bound", lambda *args: (0.0, 0.0, False))
    expected = jax.device_get(jax.lax.map(lambda key: one(key), keys))
    assert not np.any(actual[4])
    assert actual[-1][:, 3].sum() > 0
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)
