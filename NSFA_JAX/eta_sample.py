"""Gaussian full conditional for the latent factor matrix."""

from functools import partial

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsla

__all__ = ["eta_sample"]

_SCORE_WIDTHS = (8, 16, 32, 64)


def _solve_scores(Y, G, s, noise):
    """Solve at the supplied width, with noise indexed like the columns of G."""
    C = G.T / s[None, :]
    Lam = C @ C.T + jnp.eye(G.shape[1], dtype=Y.dtype)
    rhs = C @ (Y / s[:, None])
    L = jnp.linalg.cholesky(Lam)
    intermediate = jsla.solve_triangular(L, rhs, lower=True)
    return jsla.solve_triangular(L.T, intermediate + noise, lower=False)


@jax.jit
def eta_sample(
    key: jax.Array,
    Y: jax.Array,
    G: jax.Array,
    sigma2: jax.Array,
) -> jax.Array:
    """Draw ``X | G, sigma2, Y``.

    Parameters use the paper's orientation: ``Y`` is ``(D, N)``, ``G`` is
    ``(D, K_max)``, and the returned ``X`` is ``(K_max, N)``. Inactive
    columns, identified by an all-zero loading column, are returned as zero.

    If ``C = G.T / sqrt(sigma2)`` and ``L L.T = C C.T + I``, then

        L^-T (L^-1 C (Y / sqrt(sigma2)) + z)

    has the required conditional mean and covariance for standard normal
    ``z``. Solve at the smallest static width that fits the nonzero columns,
    then restore their original positions in the fixed-size result.
    """
    Y = jnp.asarray(Y)
    G = jnp.asarray(G)
    sigma2 = jnp.asarray(sigma2)
    active = jnp.any(G != 0, axis=0)
    M = G.shape[1]
    s = jnp.sqrt(jnp.maximum(sigma2, jnp.finfo(Y.dtype).tiny ** 0.5))
    noise = jax.random.normal(key, (M, Y.shape[1]), dtype=Y.dtype)

    def full():
        X = _solve_scores(Y, G, s, noise)
        return jnp.where(active[:, None], X, 0)

    # Preserve the original type promotion for mixed-precision callers.
    if not (Y.dtype == G.dtype == sigma2.dtype):
        return full()

    widths = tuple(b for b in _SCORE_WIDTHS if b < M)
    if not widths:
        return jax.lax.cond(jnp.any(active), full, lambda: jnp.zeros_like(noise))

    def empty():
        return jnp.zeros_like(noise), jnp.asarray(False)

    def compact(width):
        # Zero padding appends an independent identity block to the precision.
        # Index M reads as zero and drops out on write, even if slot 0 is active.
        slots = jnp.nonzero(active, size=width, fill_value=M)[0]
        packed = G.at[:, slots].get(mode="fill", fill_value=0)
        z = noise.at[slots].get(mode="fill", fill_value=0)
        draw = _solve_scores(Y, packed, s, z)
        X = jnp.zeros_like(noise).at[slots].set(draw, mode="drop")
        return X, ~jnp.all(jnp.isfinite(draw))

    def use_full():
        return jnp.zeros_like(noise), jnp.asarray(True)

    # Share one full solve between the largest bucket and numerical fallback.
    # A retry reuses the same Gaussian variates in their original slots.
    count = jnp.sum(active, dtype=jnp.int32)
    index = jnp.sum(count > jnp.asarray((0, *widths)), dtype=jnp.int32)
    branches = [empty] + [partial(compact, b) for b in widths] + [use_full]
    X, needs_full = jax.lax.switch(index, branches)
    return jax.lax.cond(needs_full, full, lambda: X)
