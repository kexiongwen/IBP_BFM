"""Elementwise collapsed Gibbs updates for the IBP mask and loadings."""

import jax
import jax.numpy as jnp

__all__ = ["ZG_conditional", "sample_ZG_row"]


def _active_column_index(column_counts):
    """Padded ascending active slots and their valid length, for a sweep cache."""
    active = column_counts > 0
    slots = jnp.nonzero(active, size=column_counts.shape[0], fill_value=0)[0]
    return slots, jnp.sum(active, dtype=jnp.int32)


def ZG_conditional(
    residual: jax.Array,
    x_k: jax.Array,
    xx_k: jax.Array,
    m_excluding_d: jax.Array,
    D: int,
    lambda_gk: jax.Array,
    tau_d: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the loading precision, mean, and log-odds for ``Z[d,k]=1``.

    ``residual`` must exclude the current loading. The function is defined
    for an existing non-singleton IBP column, so ``m_excluding_d > 0`` and
    ``D - m_excluding_d > 0``.
    """
    dtype = residual.dtype
    m = jnp.asarray(m_excluding_d, dtype=dtype)
    Lam = tau_d * xx_k + lambda_gk
    mu = tau_d * jnp.dot(x_k, residual) / Lam
    log_likelihood_ratio = 0.5 * (
        jnp.log(lambda_gk) - jnp.log(Lam) + Lam * mu * mu
    )
    log_prior_odds = jnp.log(m) - jnp.log(jnp.asarray(D, dtype=dtype) - m)
    return Lam, mu, log_prior_odds + log_likelihood_ratio


def _zg_random_inputs(key, shape, dtype):
    """Independent inputs indexed by the original storage slot."""
    key_z, key_g = jax.random.split(key)
    return (
        jax.random.uniform(key_z, shape, dtype=dtype),
        jax.random.normal(key_g, shape, dtype=dtype),
    )


def sample_ZG_row(
    key: jax.Array,
    d: int,
    X: jax.Array,
    G: jax.Array,
    Z: jax.Array,
    E: jax.Array,
    column_counts: jax.Array,
    XX: jax.Array,
    lambda_g: jax.Array,
    sigma2: jax.Array,
    *,
    active_columns: tuple[jax.Array, jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Update all existing non-singleton loadings in one observed dimension.

    Empty columns and columns active only at row ``d`` are left for the
    birth/death kernel. Updates are sequential across columns and the
    residual is refreshed after every element, matching the official MATLAB
    sampler. ``column_counts`` is carried across rows and updated incrementally
    rather than recomputed with a full-matrix reduction. Only globally active
    slots enter the inner loop; this row's singletons are skipped. The sweep
    can provide a current ``active_columns=(slots, count)`` cache, avoiding
    repeated compaction while retaining the original ascending slot order.
    """
    uniforms, normals = _zg_random_inputs(key, (G.shape[1],), E.dtype)
    return _sample_ZG_row(
        uniforms, normals, d, X, G, Z, E, column_counts, XX, lambda_g, sigma2,
        active_columns=active_columns,
    )


def _sample_ZG_row(
    uniforms, normals, d, X, G, Z, E, column_counts, XX, lambda_g, sigma2,
    *, active_columns,
):
    D = G.shape[0]
    row_G = G[d]
    row_Z = Z[d]
    old_row_Z = row_Z
    row_E = E[d]
    # Other rows' membership does not change during this row's Gibbs update.
    # Existing-feature updates cannot empty a globally active column, because
    # they require at least one other row to use it. Only birth/death needs to
    # invalidate the sweep's active-slot cache.
    m_excluding_d = column_counts - row_Z.astype(jnp.int32)
    slots, n_active = (
        _active_column_index(column_counts) if active_columns is None else active_columns
    )

    def body(index, carry):
        k = slots[index]
        g_row, z_row, e_row = carry

        def update(_):
            residual = e_row + g_row[k] * X[k]
            Lam, mu, logit = ZG_conditional(
                residual, X[k], XX[k], m_excluding_d[k], D,
                lambda_g[k], 1.0 / sigma2[d],
            )
            # Bind randomness to the original slot, not its packed index.
            z_new = uniforms[k] < jax.nn.sigmoid(logit)
            g_draw = mu + normals[k] / jnp.sqrt(Lam)
            g_new = jnp.where(z_new, g_draw, jnp.zeros((), e_row.dtype))
            return (
                g_row.at[k].set(g_new),
                z_row.at[k].set(z_new),
                residual - g_new * X[k],
            )

        return jax.lax.cond(m_excluding_d[k] > 0, update, lambda _: carry, None)

    row_G, row_Z, row_E = jax.lax.fori_loop(0, n_active, body, (row_G, row_Z, row_E))
    column_counts = column_counts + row_Z.astype(jnp.int32) - old_row_Z.astype(jnp.int32)
    return (
        G.at[d].set(row_G),
        Z.at[d].set(row_Z),
        E.at[d].set(row_E),
        column_counts,
    )
