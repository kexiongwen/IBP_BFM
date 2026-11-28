"""Metropolis--Hastings birth/death moves for IBP singleton features."""

import jax
import jax.numpy as jnp

from .ZG_sample import _active_column_index, sample_ZG_row

__all__ = [
    "MOVE_DIAGNOSTIC_NAMES",
    "collapsed_log_likelihood",
    "poisson_logpmf",
    "proposal_logpmf",
    "birth_log_acceptance",
    "birth_death_row",
    "ZG_birth_sweep",
]


MOVE_DIAGNOSTIC_NAMES = (
    "proposals",
    "acceptances",
    "nonempty_proposals",
    "accepted_births",
    "accepted_deaths",
    "accepted_replacements",
    "accepted_noops",
)


def collapsed_log_likelihood(
    g: jax.Array,
    residual: jax.Array,
    sigma2_d: jax.Array,
) -> jax.Array:
    """Log likelihood after integrating independent latent feature rows.

    Conditional on the proposed loadings ``g``, each scalar residual is
    independently normal with variance ``sigma2_d + sum(g**2)``. Unused
    entries of a padded loading vector must be exactly zero.
    """
    residual = jnp.asarray(residual)
    g = jnp.asarray(g)
    N = residual.shape[0]
    variance = sigma2_d + jnp.sum(g * g)
    return -0.5 * N * jnp.log(2.0 * jnp.pi * variance) - 0.5 * jnp.sum(
        residual * residual
    ) / variance


def poisson_logpmf(k: jax.Array, rate: jax.Array) -> jax.Array:
    """Poisson log probability for scalar, nonnegative integer ``k``."""
    rate = jnp.asarray(rate)
    k_float = jnp.asarray(k, dtype=rate.dtype)
    return k_float * jnp.log(rate) - rate - jax.scipy.special.gammaln(k_float + 1.0)


def proposal_logpmf(
    k: jax.Array,
    gamma: jax.Array,
    proposal_pi: jax.Array,
    proposal_scale: jax.Array,
) -> jax.Array:
    """Log mass of the paper's accelerated Poisson/singleton proposal."""
    gamma = jnp.asarray(gamma)
    proposal_pi = jnp.asarray(proposal_pi, dtype=gamma.dtype)
    proposal_scale = jnp.asarray(proposal_scale, dtype=gamma.dtype)
    base = (
        jnp.log1p(-proposal_pi)
        + poisson_logpmf(k, proposal_scale * gamma)
    )
    spike = jnp.where(
        k == 1,
        jnp.log(proposal_pi),
        jnp.asarray(-jnp.inf, dtype=gamma.dtype),
    )
    return jnp.logaddexp(base, spike)


def _random_subset(
    key: jax.Array,
    eligible: jax.Array,
    k: jax.Array,
) -> jax.Array:
    """Choose a uniformly random ``k``-subset without priority ties."""
    order = jax.random.permutation(key, eligible.shape[0])
    ordered_eligible = eligible[order]
    ordered_rank = jnp.cumsum(ordered_eligible.astype(jnp.int32)) - 1
    ordered_selected = ordered_eligible & (ordered_rank < k)
    return jnp.zeros(eligible.shape, dtype=jnp.bool_).at[order].set(ordered_selected)


def _random_singleton_slot(key: jax.Array, eligible: jax.Array) -> jax.Array:
    """Choose an eligible slot uniformly; callers guard empty-mask overflow.

    The harmless empty-mask sentinel also keeps unselected traced branches
    well-defined when batching conditional execution.
    """
    ranks = jnp.cumsum(eligible.astype(jnp.int32))
    count = jnp.maximum(ranks[-1], 1)
    rank = jax.random.randint(key, (), 0, count, dtype=jnp.int32) + 1
    return jnp.argmax(eligible & (ranks == rank)).astype(jnp.int32)


def _singleton_factor_draw(
    key: jax.Array,
    g: jax.Array,
    residual: jax.Array,
    sigma2_d: jax.Array,
) -> jax.Array:
    """Draw one new score row without padded factor arrays."""
    variance = sigma2_d + g * g
    mean = (g / variance) * residual
    standard_deviation = jnp.sqrt(sigma2_d / variance)
    noise = jax.random.normal(key, residual.shape, dtype=residual.dtype)
    return mean + standard_deviation * noise


def birth_log_acceptance(
    g: jax.Array,
    current_g: jax.Array,
    residual: jax.Array,
    sigma2_d: jax.Array,
    knew: jax.Array,
    k0: jax.Array,
    gamma: jax.Array,
    proposal_pi: jax.Array,
    proposal_scale: jax.Array,
) -> jax.Array:
    """Full collapsed-MH log acceptance ratio, before the log-uniform draw."""
    result = collapsed_log_likelihood(g, residual, sigma2_d)
    result = result - collapsed_log_likelihood(current_g, residual, sigma2_d)
    result = result + poisson_logpmf(knew, gamma)
    result = result - proposal_logpmf(knew, gamma, proposal_pi, proposal_scale)
    result = result - poisson_logpmf(k0, gamma)
    # Uniform subset selection is reversible because the eligible set is
    # unchanged by replacement. Its cardinality-dependent subset probabilities
    # cancel against the same multiplicities in the exchangeable labeled-slot
    # representation of the IBP prior; only the count prior/proposal ratio remains.
    return result + proposal_logpmf(k0, gamma, proposal_pi, proposal_scale)


def _woodbury_factor_draw(
    key_zero: jax.Array,
    key_one: jax.Array,
    g: jax.Array,
    selected: jax.Array,
    residual: jax.Array,
    sigma2_d: jax.Array,
) -> jax.Array:
    """Draw the new factor rows using a rank-one Woodbury solve.

    For precision ``M = I + tau g g.T``, a perturb-and-solve draw is
    ``M^-1 (tau g residual + z0 + sqrt(tau) g z1)``. Its mean and covariance
    are exactly those of the conditional latent-factor distribution. The
    Woodbury identity makes the solve linear in the padded capacity.
    """
    dtype = g.dtype
    M = g.shape[0]
    N = residual.shape[0]
    tau = 1.0 / sigma2_d
    s = jnp.sum(g * g)

    z0 = jax.random.normal(key_zero, (M, N), dtype=dtype)
    z0 = jnp.where(selected[:, None], z0, jnp.zeros((), dtype=dtype))
    z1 = jax.random.normal(key_one, (1, N), dtype=dtype)
    rhs = tau * g[:, None] * residual[None, :]
    rhs = rhs + z0 + jnp.sqrt(tau) * g[:, None] * z1

    gt_rhs = jnp.sum(g[:, None] * rhs, axis=0, keepdims=True)
    draw = rhs - (tau / (1.0 + tau * s)) * g[:, None] * gt_rhs
    return jnp.where(selected[:, None], draw, jnp.zeros((), dtype=dtype))


def birth_death_row(
    key: jax.Array,
    d: jax.Array,
    Y: jax.Array,
    X: jax.Array,
    G: jax.Array,
    Z: jax.Array,
    E: jax.Array,
    column_counts: jax.Array,
    XX: jax.Array,
    lambda_g: jax.Array,
    alpha: jax.Array,
    sigma2: jax.Array,
    d_loading: jax.Array,
    c_loading: jax.Array,
    proposal_pi: jax.Array,
    proposal_scale: jax.Array,
    *,
    sample_loading: bool,
    per_factor: bool,
    return_diagnostics: bool = False,
):
    """Propose a replacement of the current row's singleton features.

    The proposal is exact for the one-parameter IBP. Both current and proposed
    feature counts are included in the prior/proposal correction, which also
    handles the case where the current row already owns singleton features.
    Proposals of zero or one feature avoid padded candidate draws; counts of
    two or more use the general block proposal.

    ``return_diagnostics`` appends an int32 vector ordered by
    ``MOVE_DIAGNOSTIC_NAMES``. Nonempty proposals exclude only ``0 -> 0``;
    births and deaths count accepted increases and decreases in factor count.
    """
    D, M = G.shape
    dtype = Y.dtype
    (
        key_base,
        key_spike,
        key_lambda,
        key_g,
        key_accept,
        key_zero,
        key_one,
        key_slots,
    ) = jax.random.split(key, 8)

    active = column_counts > 0
    singleton = (column_counts == 1) & Z[d]
    eligible = singleton | ~active
    k0 = jnp.sum(singleton).astype(jnp.int32)
    available = jnp.sum(eligible).astype(jnp.int32)

    gamma = alpha / D
    base = jax.random.poisson(key_base, proposal_scale * gamma, (), jnp.int32)
    use_singleton = jax.random.bernoulli(key_spike, proposal_pi)
    knew = jnp.where(use_singleton, jnp.asarray(1, jnp.int32), base)
    overflow = knew > available

    one = jnp.asarray(1, dtype=jnp.int32)
    zero = jnp.asarray(0, dtype=jnp.int32)

    def skip(_):
        return G, Z, X, lambda_g, XX, column_counts, E[d], overflow, one, zero

    def empty_noop(_):
        # The accelerated proposal is overwhelmingly 0 -> 0. Avoid all
        # candidate arrays while preserving the official acceptance count.
        return G, Z, X, lambda_g, XX, column_counts, E[d], overflow, one, one

    def propose(_):
        current_g = jnp.where(singleton, G[d], jnp.zeros((), dtype=dtype))
        residual = jax.lax.cond(
            k0 == 0,
            lambda _: E[d],
            lambda _: E[d] + current_g @ X,
            operand=None,
        )

        log_u = jnp.log(jax.random.uniform(key_accept, (), dtype=dtype))

        def cleared_singletons():
            # Eligible columns are zero outside this row. Preserve other rows
            # of G/Z, and clear score/precision state only for old singletons.
            row_Z = Z[d] & ~singleton
            row_G = jnp.where(singleton, 0.0, G[d])
            X_cleared = jnp.where(singleton[:, None], 0.0, X)
            inactive_lambda = (
                1.0 if sample_loading and per_factor else lambda_g[0]
            )
            lambda_cleared = jnp.where(singleton, inactive_lambda, lambda_g)
            XX_cleared = jnp.where(singleton, 0.0, XX)
            counts_cleared = column_counts - singleton.astype(jnp.int32)
            return row_G, row_Z, X_cleared, lambda_cleared, XX_cleared, counts_cleared

        def reject(_):
            return G, Z, X, lambda_g, XX, column_counts, E[d], zero

        def accept_or_reject(g, apply):
            # Scalars and padded vectors both use the complete collapsed MH
            # ratio, including current/proposed count and proposal corrections.
            log_accept = birth_log_acceptance(
                g,
                current_g,
                residual,
                sigma2[d],
                knew,
                k0,
                gamma,
                proposal_pi,
                proposal_scale,
            )
            return jax.lax.cond(log_u < log_accept, apply, reject, operand=None)

        def propose_death(_):
            def apply(_):
                row_G, row_Z, X_new, lambda_new, XX_new, counts_new = cleared_singletons()
                return (
                    G.at[d].set(row_G), Z.at[d].set(row_Z), X_new,
                    lambda_new, XX_new, counts_new, residual, one,
                )

            return accept_or_reject(jnp.zeros((), dtype=dtype), apply)

        def propose_singleton(_):
            slot = _random_singleton_slot(key_slots, eligible)
            if sample_loading and per_factor:
                candidate_lambda = jax.random.gamma(
                    key_lambda, c_loading, (), dtype=dtype
                ) / d_loading
            else:
                candidate_lambda = lambda_g[0]
            g = jax.random.normal(key_g, (), dtype=dtype) / jnp.sqrt(candidate_lambda)

            def apply(_):
                candidate_x = _singleton_factor_draw(key_zero, g, residual, sigma2[d])
                row_G, row_Z, X_cleared, lambda_cleared, XX_cleared, counts_cleared = (
                    cleared_singletons()
                )
                G_new = G.at[d].set(row_G.at[slot].set(g))
                Z_new = Z.at[d].set(row_Z.at[slot].set(True))
                X_new = X_cleared.at[slot].set(candidate_x)
                lambda_new = lambda_cleared.at[slot].set(candidate_lambda)
                XX_new = XX_cleared.at[slot].set(jnp.dot(candidate_x, candidate_x))
                counts_new = counts_cleared.at[slot].add(1)
                E_new = residual - g * candidate_x
                return G_new, Z_new, X_new, lambda_new, XX_new, counts_new, E_new, one

            return accept_or_reject(g, apply)

        def propose_multiple(_):
            selected = _random_subset(key_slots, eligible, knew)
            if sample_loading and per_factor:
                candidate_lambda = jax.random.gamma(
                    key_lambda, c_loading, (M,), dtype=dtype
                ) / d_loading
            else:
                candidate_lambda = jnp.full((M,), lambda_g[0], dtype=dtype)
            normal = jax.random.normal(key_g, (M,), dtype=dtype)
            g = jnp.where(selected, normal / jnp.sqrt(candidate_lambda), 0.0)

            def apply(_):
                candidate_X = _woodbury_factor_draw(
                    key_zero, key_one, g, selected, residual, sigma2[d]
                )
                row_G, row_Z, X_cleared, lambda_cleared, XX_cleared, counts_cleared = (
                    cleared_singletons()
                )
                G_new = G.at[d].set(jnp.where(selected, g, row_G))
                Z_new = Z.at[d].set(row_Z | selected)
                X_new = jnp.where(selected[:, None], candidate_X, X_cleared)
                lambda_new = jnp.where(selected, candidate_lambda, lambda_cleared)
                XX_new = jnp.where(
                    selected, jnp.sum(candidate_X * candidate_X, axis=1), XX_cleared
                )
                counts_new = counts_cleared + selected.astype(jnp.int32)
                E_new = residual - g @ candidate_X
                return G_new, Z_new, X_new, lambda_new, XX_new, counts_new, E_new, one

            return accept_or_reject(g, apply)

        G_next, Z_next, X_next, lambda_next, XX_next, counts_next, row_E, accepted = (
            jax.lax.cond(
                knew == 0,
                propose_death,
                lambda operand: jax.lax.cond(
                    knew == 1, propose_singleton, propose_multiple, operand
                ),
                operand=None,
            )
        )
        return (
            G_next,
            Z_next,
            X_next,
            lambda_next,
            XX_next,
            counts_next,
            row_E,
            overflow,
            one,
            accepted,
        )

    is_empty_noop = (k0 == 0) & (knew == 0)
    result = jax.lax.cond(
        overflow,
        skip,
        lambda operand: jax.lax.cond(is_empty_noop, empty_noop, propose, operand),
        operand=None,
    )
    if return_diagnostics:
        proposed, accepted = result[-2:]
        diagnostics = jnp.stack(
            (
                proposed,
                accepted,
                proposed * ((k0 > 0) | (knew > 0)).astype(jnp.int32),
                accepted * (knew > k0).astype(jnp.int32),
                accepted * (knew < k0).astype(jnp.int32),
                accepted * ((knew == k0) & (k0 > 0)).astype(jnp.int32),
                accepted * is_empty_noop.astype(jnp.int32),
            )
        )
        return (*result, diagnostics)
    return result


def ZG_birth_sweep(
    key: jax.Array,
    Y: jax.Array,
    X: jax.Array,
    G: jax.Array,
    Z: jax.Array,
    lambda_g: jax.Array,
    alpha: jax.Array,
    sigma2: jax.Array,
    d_loading: jax.Array,
    c_loading: jax.Array,
    proposal_pi: jax.Array,
    proposal_scale: jax.Array,
    *,
    sample_loading: bool,
    per_factor: bool,
    return_diagnostics: bool = False,
):
    """Run row-wise Z/G updates and factor birth/death.

    ``return_diagnostics`` appends the sum of row-level move diagnostics,
    ordered by ``MOVE_DIAGNOSTIC_NAMES``.
    """
    D = G.shape[0]
    E = Y - G @ X
    XX = jnp.sum(X * X, axis=1)
    column_counts = jnp.sum(Z, axis=0)
    active_slots, n_active = _active_column_index(column_counts)
    keys = jax.random.split(key, D)
    initial = (
        G,
        Z,
        X,
        lambda_g,
        E,
        XX,
        column_counts,
        jnp.asarray(False),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.zeros((len(MOVE_DIAGNOSTIC_NAMES),), dtype=jnp.int32),
        active_slots,
        n_active,
    )

    def body(d, carry):
        (
            G0, Z0, X0, lambda0, E0, XX0, counts0,
            overflow, proposals, acceptances, diagnostics,
            slots0, n_active0,
        ) = carry

        def process(_):
            key_zg, key_birth = jax.random.split(keys[d])
            G1, Z1, E1, counts1 = sample_ZG_row(
                key_zg, d, X0, G0, Z0, E0, counts0, XX0, lambda0, sigma2,
                active_columns=(slots0, n_active0),
            )
            (
                G2, Z2, X2, lambda2, XX2, counts2, row_E,
                new_overflow, proposed, accepted, row_diagnostics,
            ) = (
                birth_death_row(
                    key_birth,
                    d,
                    Y,
                    X0,
                    G1,
                    Z1,
                    E1,
                    counts1,
                    XX0,
                    lambda0,
                    alpha,
                    sigma2,
                    d_loading,
                    c_loading,
                    proposal_pi,
                    proposal_scale,
                    sample_loading=sample_loading,
                    per_factor=per_factor,
                    return_diagnostics=True,
                )
            )
            E2 = E1.at[d].set(row_E)
            # A replacement can keep K unchanged while moving to another slot.
            # Compare membership masks, not merely the active-column count.
            changed = jnp.any((counts1 > 0) != (counts2 > 0))
            slots2, n_active2 = jax.lax.cond(
                changed, lambda _: _active_column_index(counts2),
                lambda _: (slots0, n_active0), operand=None,
            )
            return (
                G2,
                Z2,
                X2,
                lambda2,
                E2,
                XX2,
                counts2,
                new_overflow,
                proposals + proposed,
                acceptances + accepted,
                diagnostics + row_diagnostics,
                slots2,
                n_active2,
            )

        def skip(_):
            return carry

        return jax.lax.cond(overflow, skip, process, operand=None)

    (
        G, Z, X, lambda_g, E, XX, column_counts,
        overflow, proposals, acceptances, diagnostics,
        active_slots, n_active,
    ) = (
        jax.lax.fori_loop(0, D, body, initial)
    )
    result = (G, Z, X, lambda_g, overflow, proposals, acceptances)
    return (*result, diagnostics) if return_diagnostics else result
