"""Conjugate updates for diagonal or isotropic observation noise."""

import jax
import jax.numpy as jnp

__all__ = ["sigma2_sample"]


def sigma2_sample(
    key: jax.Array,
    Y: jax.Array,
    G: jax.Array,
    X: jax.Array,
    observed_mask: jax.Array,
    a: jax.Array,
    b: jax.Array,
    a0: jax.Array,
    b0: jax.Array,
    *,
    isotropic: bool = False,
    share_noise: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Sample observation variances and optionally their shared rate.

    Gamma distributions use shape-rate parameterization. Missing/imputed
    entries do not contribute to this update: ``observed_mask`` is one for
    genuinely observed entries and zero otherwise. The returned variance
    vector always has shape ``(D,)``, including in the isotropic case.
    """
    Y = jnp.asarray(Y)
    G = jnp.asarray(G)
    X = jnp.asarray(X)
    observed_mask = jnp.asarray(observed_mask, dtype=Y.dtype)
    dtype = Y.dtype
    D = Y.shape[0]

    E = (Y - G @ X) * observed_mask
    rss = jnp.sum(E * E, axis=1)

    if isotropic:
        total = jnp.sum(observed_mask)
        rate = b + 0.5 * jnp.sum(rss)
        tau = jax.random.gamma(key, a + 0.5 * total, (), dtype=dtype) / rate
        tau = jnp.maximum(tau, jnp.finfo(dtype).tiny)
        return jnp.full((D,), 1.0 / tau, dtype=dtype), b

    counts = jnp.sum(observed_mask, axis=1)
    rates = b + 0.5 * rss
    key_tau, key_b = jax.random.split(key)
    gamma = jax.random.gamma(key_tau, a + 0.5 * counts, (D,), dtype=dtype)
    tau = jnp.maximum(gamma / rates, jnp.finfo(dtype).tiny)
    sigma2 = 1.0 / tau

    if share_noise:
        b = jax.random.gamma(key_b, a0 + a * D, (), dtype=dtype)
        b = b / (b0 + jnp.sum(tau))
    return sigma2, b
