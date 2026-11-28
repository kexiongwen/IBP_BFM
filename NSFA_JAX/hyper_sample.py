"""Conjugate hyperparameter updates for NSFA."""

import jax
import jax.numpy as jnp

__all__ = ["loading_precision_sample", "alpha_sample"]


def loading_precision_sample(
    key: jax.Array,
    G: jax.Array,
    Z: jax.Array,
    d: jax.Array,
    c: jax.Array,
    c0: jax.Array,
    d0: jax.Array,
    *,
    per_factor: bool = True,
    learn_scale: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Sample loading precisions and optionally their shared Gamma rate."""
    dtype = G.dtype
    M = G.shape[1]
    active = jnp.any(Z, axis=0)
    counts = jnp.sum(Z, axis=0)
    ssq = jnp.sum(G * G, axis=0)

    if per_factor:
        rates = d + 0.5 * ssq
        key_lambda, key_d = jax.random.split(key)
        draws = jax.random.gamma(key_lambda, c + 0.5 * counts, (M,), dtype=dtype)
        lambda_g = draws / rates
        if learn_scale:
            K = jnp.sum(active)
            gamma = jax.random.gamma(key_d, c0 + c * K, (), dtype=dtype)
            d = gamma / (d0 + jnp.sum(jnp.where(active, lambda_g, 0)))
    else:
        total = jnp.sum(counts)
        rate = d + 0.5 * jnp.sum(ssq)
        draw = jax.random.gamma(key, c + 0.5 * total, (), dtype=dtype)
        lambda_g = jnp.full((M,), draw / rate, dtype=dtype)

    return lambda_g, d


def alpha_sample(
    key: jax.Array,
    Z: jax.Array,
    e: jax.Array,
    f: jax.Array,
) -> jax.Array:
    """Draw the one-parameter IBP concentration from its Gamma conditional."""
    e = jnp.asarray(e)
    f = jnp.asarray(f)
    D = Z.shape[0]
    K = jnp.sum(jnp.any(Z, axis=0))
    HD = jnp.sum(1.0 / jnp.arange(1, D + 1, dtype=e.dtype))
    return jax.random.gamma(key, e + K, (), dtype=e.dtype) / (f + HD)
