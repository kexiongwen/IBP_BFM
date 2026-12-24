"""Metropolis--Hastings birth/death moves for IBP singleton features."""

import jax
import jax.numpy as jnp

from .ZG_sample import _active_column_index, _sample_ZG_row, _zg_random_inputs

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


def _count_terms(gamma, proposal_pi, proposal_scale):
    """Sweep constants in log[p_IBP(k)/q(k)], up to an additive constant."""
    log_scale = jnp.log(proposal_scale)
    # The point mass increases q(1) by a factor 1 + pi/((1-pi)*Pois(1)).
    # Work in log space even for tiny rates and large proposal scales.
    log_odds = jnp.log(proposal_pi) - jnp.log1p(-proposal_pi)
    log_ratio = log_odds - jnp.log(gamma) - log_scale + proposal_scale * gamma
    penalty = jnp.where(proposal_pi == 0, 0.0, jnp.logaddexp(0.0, log_ratio))
    return log_scale, penalty


def _count_correction(knew, k0, terms):
    # Uniform slot probabilities cancel with labeled IBP multiplicities.
    log_scale, penalty = terms
    old_one = jnp.asarray(k0 == 1, dtype=jnp.int32)
    new_one = jnp.asarray(knew == 1, dtype=jnp.int32)
    return (k0 - knew) * log_scale + (old_one - new_one) * penalty


def _likelihood_change(old_ss, new_ss, sigma2, rss, n):
    """Difference of two collapsed log likelihoods with a common residual."""
    lo = sigma2 + jnp.minimum(old_ss, new_ss)
    hi = sigma2 + jnp.maximum(old_ss, new_ss)
    diff = jnp.abs(new_ss - old_ss)
    # log1p retains changes much smaller than the noise variance. If the
    # ratio overflows, the difference of the two logs is well conditioned.
    log_ratio = jnp.log1p(diff / lo)
    log_ratio = jnp.where(jnp.isfinite(log_ratio), log_ratio, jnp.log(hi) - jnp.log(lo))
    # Normalize first to keep small, similarly scaled energies out of the
    # subnormal range. For huge RSS/lo multiply by the bounded fraction first.
    scaled = rss / lo
    fraction = diff / hi
    quadratic = jnp.where(jnp.isfinite(scaled), scaled * fraction, (rss * fraction) / lo)
    change = 0.5 * (quadratic - n * log_ratio)
    return jnp.where(new_ss >= old_ss, change, -change)


def _singleton_bound(k0, sigma2, rss, n, correction, log_u):
    """Upper bound for a 0 -> 1 move, and whether to use the factorization."""
    # The log likelihood peaks at v* = max(sigma2, RSS/n). Its increase
    # above the null is n/2 * (h - log1p(h)), h = max(RSS/(n*sigma2)-1, 0).
    peak_ss = jnp.maximum(rss / n - sigma2, 0.0)
    h = peak_ss / sigma2
    gain = (0.5 * n) * (h - jnp.log1p(h))
    upper = gain + correction
    # When the decision is close or ill-scaled, use the direct likelihood
    # difference. This guard only disables the shortcut. The nonnegative
    # loss in the full comparison makes the bound hold in floating point.
    scale = n * (1 + h) + jnp.abs(correction)
    guard = 8 * jnp.finfo(upper.dtype).eps * scale
    usable = (
        (k0 == 0) & (upper < 0) & jnp.isfinite(upper) & jnp.isfinite(log_u)
        & (jnp.abs(upper - log_u) > guard)
    )
    return peak_ss, upper, usable


def _singleton_accept(g, old_ss, sigma2, rss, n, correction, log_u, bound):
    peak_ss, upper, usable = bound
    # For the bounded path, subtract the loss relative to the peak. Using
    # the same upper and uniform as the screen makes early rejection exact.
    change = _likelihood_change(
        jnp.where(usable, peak_ss, old_ss), g * g, sigma2, rss, n
    )
    ratio = jnp.where(usable, upper + jnp.minimum(change, 0.0), correction + change)
    return log_u < ratio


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
    terms = _count_terms(gamma, proposal_pi, proposal_scale)
    residual = jnp.asarray(residual)
    change = _likelihood_change(
        jnp.sum(jnp.square(current_g)), jnp.sum(jnp.square(g)), sigma2_d,
        jnp.sum(residual * residual), residual.size,
    )
    return change + _count_correction(knew, k0, terms)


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


def _sample_birth_counts(key, D, gamma, proposal_pi, proposal_scale):
    """Independent mixture draws, with no dependence on row membership."""
    key_base, key_spike = jax.random.split(key)
    base = jax.random.poisson(key_base, proposal_scale * gamma, (D,), jnp.int32)
    spike = jax.random.bernoulli(key_spike, proposal_pi, (D,))
    return jnp.where(spike, jnp.int32(1), base)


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
    gamma = alpha / G.shape[0]
    key_count, key_move = jax.random.split(key)
    knew = _sample_birth_counts(key_count, 1, gamma, proposal_pi, proposal_scale)[0]
    return _birth_death_row(
        key_move, d, X, G, Z, E, column_counts, XX, lambda_g, sigma2,
        d_loading, c_loading, knew,
        _count_terms(gamma, proposal_pi, proposal_scale),
        sample_loading=sample_loading, per_factor=per_factor,
        return_diagnostics=return_diagnostics,
    )


def _birth_death_row(
    key, d, X, G, Z, E, column_counts, XX, lambda_g, sigma2,
    d_loading, c_loading, knew, count_terms,
    *, sample_loading, per_factor, return_diagnostics,
):
    M = G.shape[1]
    dtype = E.dtype

    active = column_counts > 0
    singleton = (column_counts == 1) & Z[d]
    eligible = singleton | ~active
    k0 = jnp.sum(singleton).astype(jnp.int32)
    available = jnp.sum(eligible).astype(jnp.int32)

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
        key_lambda, key_g, key_accept, key_zero, key_one, key_slots = (
            jax.random.split(key, 6)
        )
        current_g = jnp.where(singleton, G[d], jnp.zeros((), dtype=dtype))
        residual = jax.lax.cond(
            k0 == 0,
            lambda _: E[d],
            lambda _: E[d] + current_g @ X,
            operand=None,
        )

        log_u = jnp.log(jax.random.uniform(key_accept, (), dtype=dtype))

        correction = _count_correction(knew, k0, count_terms)
        rss = jnp.sum(residual * residual)
        old_ss = jnp.sum(current_g * current_g)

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
            change = _likelihood_change(
                old_ss, jnp.sum(g * g), sigma2[d], rss, residual.size
            )
            return jax.lax.cond(log_u < change + correction, apply, reject, None)

        def propose_death(_):
            def apply(_):
                row_G, row_Z, X_new, lambda_new, XX_new, counts_new = cleared_singletons()
                return (
                    G.at[d].set(row_G), Z.at[d].set(row_Z), X_new,
                    lambda_new, XX_new, counts_new, residual, one,
                )

            return accept_or_reject(jnp.zeros((), dtype=dtype), apply)

        def draw_singleton(bound):
            if sample_loading and per_factor:
                candidate_lambda = jax.random.gamma(
                    key_lambda, c_loading, (), dtype=dtype
                ) / d_loading
            else:
                candidate_lambda = lambda_g[0]
            g = jax.random.normal(key_g, (), dtype=dtype) / jnp.sqrt(candidate_lambda)

            def apply(_):
                slot = _random_singleton_slot(key_slots, eligible)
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

            accepted = _singleton_accept(
                g, old_ss, sigma2[d], rss, residual.size, correction, log_u, bound
            )
            return jax.lax.cond(accepted, apply, reject, None)

        def propose_singleton(_):
            bound = _singleton_bound(
                k0, sigma2[d], rss, residual.size, correction, log_u
            )
            _, upper, usable = bound
            return jax.lax.cond(usable & (log_u >= upper), reject, draw_singleton, bound)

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
    gamma = alpha / D
    count_terms = _count_terms(gamma, proposal_pi, proposal_scale)
    # Alpha is fixed during the row loop. Counts and independent Z/G noise
    # are drawn up front. Membership, eligibility and capacity stay live.
    key_counts, key_rows, key_zg = jax.random.split(key, 3)
    proposed_counts = _sample_birth_counts(
        key_counts, D, gamma, proposal_pi, proposal_scale
    )
    uniforms, normals = _zg_random_inputs(key_zg, G.shape, Y.dtype)
    E = Y - G @ X
    XX = jnp.sum(X * X, axis=1)
    column_counts = jnp.sum(Z, axis=0)
    active_slots, n_active = _active_column_index(column_counts)
    keys = jax.random.split(key_rows, D)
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
            G1, Z1, E1, counts1 = _sample_ZG_row(
                uniforms[d], normals[d], d, X0, G0, Z0, E0, counts0, XX0, lambda0, sigma2,
                active_columns=(slots0, n_active0),
            )
            (
                G2, Z2, X2, lambda2, XX2, counts2, row_E,
                new_overflow, proposed, accepted, row_diagnostics,
            ) = (
                _birth_death_row(
                    keys[d],
                    d,
                    X0,
                    G1,
                    Z1,
                    E1,
                    counts1,
                    XX0,
                    lambda0,
                    sigma2,
                    d_loading,
                    c_loading,
                    proposed_counts[d],
                    count_terms,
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
