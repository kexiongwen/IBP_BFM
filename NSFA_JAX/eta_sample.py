"""Gaussian full conditional for the latent factor matrix."""

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsla

__all__ = ["eta_sample"]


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
    ``z``. Two triangular solves suffice, using only ``(K_max, N)`` noise.
    """
    Y = jnp.asarray(Y)
    G = jnp.asarray(G)
    sigma2 = jnp.asarray(sigma2)
    dtype = Y.dtype

    s = jnp.sqrt(jnp.maximum(sigma2, jnp.finfo(dtype).tiny ** 0.5))
    C = G.T / s[None, :]
    Lam = C @ C.T + jnp.eye(G.shape[1], dtype=dtype)

    rhs = C @ (Y / s[:, None])
    L = jnp.linalg.cholesky(Lam)
    intermediate = jsla.solve_triangular(L, rhs, lower=True)
    noise = jax.random.normal(key, (G.shape[1], Y.shape[1]), dtype=dtype)
    X = jsla.solve_triangular(L.T, intermediate + noise, lower=False)
    active = jnp.any(G != 0, axis=0)
    return jnp.where(active[:, None], X, jnp.zeros((), dtype=dtype))
