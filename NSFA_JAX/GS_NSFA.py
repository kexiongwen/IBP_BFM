"""JAX driver for nonparametric sparse factor analysis (NSFA).

The public data layout is ``(N, D)``. Internally the paper's ``(D, N)``
orientation is used. ``max_factors`` is a storage capacity, not a finite-IBP
truncation: an initialization or birth proposal that exceeds it aborts the
chain instead of silently clipping the model.
"""

from dataclasses import dataclass
from functools import partial
import os
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .birth_sample import MOVE_DIAGNOSTIC_NAMES, ZG_birth_sweep
from ._diagnostics import scalar_chain_diagnostics
from .eta_sample import eta_sample
from .hyper_sample import alpha_sample, loading_precision_sample
from .Sigma2_sample import sigma2_sample

__all__ = [
    "GS_NSFA",
    "NSFAState",
    "SamplerOptions",
    "Hyperparameters",
    "ibp_initialization",
    "svd_initialization",
    "initialize_state",
]

_CHUNK = 500
_CHUNK_BYTES = 256 * 2**20


class NSFAState(NamedTuple):
    """Complete Markov state carried between sweeps."""

    G: jax.Array
    Z: jax.Array
    X: jax.Array
    sigma2: jax.Array
    lambda_g: jax.Array
    alpha: jax.Array
    d_loading: jax.Array
    b_noise: jax.Array
    Y: jax.Array
    overflow: jax.Array


@dataclass(frozen=True)
class SamplerOptions:
    """Static sampler branches; changes intentionally trigger recompilation."""

    sample_alpha: bool = True
    sample_noise: bool = True
    sample_loading: bool = True
    isotropic: bool = False
    share_noise: bool = False
    per_factor: bool = True
    learn_loading_scale: bool = False
    add_noise_to_mv: bool = True
    has_missing: bool = True


class Hyperparameters(NamedTuple):
    """Floating hyperparameters; Gamma distributions use shape and rate."""

    a_noise: jax.Array
    b_noise: jax.Array
    a0_noise: jax.Array
    b0_noise: jax.Array
    c_loading: jax.Array
    d_loading: jax.Array
    c0_loading: jax.Array
    d0_loading: jax.Array
    e_alpha: jax.Array
    f_alpha: jax.Array
    fixed_noise_precision: jax.Array
    fixed_loading_precision: jax.Array
    proposal_pi: jax.Array
    proposal_scale: jax.Array


def _floating_hyperparameters(values, dtype) -> Hyperparameters:
    return Hyperparameters(*(jnp.asarray(v, dtype=dtype) for v in values))


def ibp_initialization(
    key: jax.Array,
    D: int,
    alpha: jax.Array,
    max_factors: int,
) -> tuple[jax.Array, jax.Array]:
    """Generate the official one-parameter IBP matrix in fixed storage.

    Customer ``i`` selects an existing dish with probability ``m_k / i`` and
    then tries ``Poisson(alpha / i)`` new dishes. Columns beyond the realized
    factor count remain all False. The second return value reports capacity
    overflow; it is never silently truncated into a valid-looking state.
    """
    alpha = jnp.asarray(alpha)
    dtype = alpha.dtype
    Z = jnp.zeros((D, max_factors), dtype=jnp.bool_)
    keys = jax.random.split(key, D)
    initial = (Z, jnp.asarray(False))

    def body(i, carry):
        Z, overflow = carry
        introduced = jnp.any(Z, axis=0)
        counts = jnp.sum(Z, axis=0)
        key_existing, key_new = jax.random.split(keys[i])
        probabilities = counts.astype(dtype) / (i + 1)
        existing_draw = introduced & jax.random.bernoulli(
            key_existing, probabilities, (max_factors,)
        )

        number_new = jax.random.poisson(
            key_new, alpha / (i + 1), (), jnp.int32
        )
        free = ~introduced
        free_rank = jnp.cumsum(free.astype(jnp.int32)) - 1
        new_columns = free & (free_rank < number_new)
        Z = Z.at[i].set(existing_draw | new_columns)
        overflow = overflow | (number_new > jnp.sum(free))
        return Z, overflow

    return jax.lax.fori_loop(0, D, body, initial)


def svd_initialization(
    Y: jax.Array,
    observed_mask: jax.Array,
    init_k: int,
    max_factors: int,
    hyper: Hyperparameters,
    options: SamplerOptions,
    *,
    svd_threshold: float = 2.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Initialize sparse loadings, scores, and scales via thresholded SVD.

    ``Y`` and ``observed_mask`` have internal shape ``(D, N)``; unobserved
    entries are zero-filled so held-out values never leak into initialization.
    From the rank-``init_k`` SVD ``U S V.T`` of observed data, scores are scaled
    to unit row variance (``sqrt(N) * V.T``) and raw loadings ``U S / sqrt(N)``
    are hard-thresholded at ``svd_threshold * sqrt(sigma2_svd / n_d)``, i.e. on
    each feature's loading standard-error scale.
    """
    Y = jnp.asarray(Y)
    D, N = Y.shape
    dtype = Y.dtype
    init_k = _integer("init_k", init_k, 0)
    max_factors = _integer("max_factors", max_factors, 1)
    if init_k > min(D, N):
        raise ValueError(
            f"init_k must be <= min(N, D) = {min(D, N)}, got {init_k}"
        )
    if (
        isinstance(svd_threshold, (bool, np.bool_))
        or not np.isfinite(svd_threshold)
        or svd_threshold < 0
    ):
        raise ValueError(
            f"svd_threshold must be finite and >= 0, got {svd_threshold!r}"
        )

    mask_bool = jnp.asarray(observed_mask, dtype=jnp.bool_)
    mask_f = mask_bool.astype(dtype)
    Y_obs = jnp.where(mask_bool, Y, jnp.zeros((), dtype=dtype))
    obs_counts = jnp.sum(mask_f, axis=1)
    safe_counts = jnp.maximum(obs_counts, 1.0)
    tiny = jnp.finfo(dtype).tiny

    if init_k > max_factors:
        Z = jnp.zeros((D, max_factors), dtype=jnp.bool_)
        G = jnp.zeros((D, max_factors), dtype=dtype)
        X = jnp.zeros((max_factors, N), dtype=dtype)
        overflow = jnp.asarray(True)
    elif init_k == 0:
        Z = jnp.zeros((D, max_factors), dtype=jnp.bool_)
        G = jnp.zeros((D, max_factors), dtype=dtype)
        X = jnp.zeros((max_factors, N), dtype=dtype)
        overflow = jnp.asarray(False)
    else:
        U, s, Vt = jnp.linalg.svd(Y_obs, full_matrices=False)
        U_k = U[:, :init_k]
        s_k = s[:init_k]
        Vt_k = Vt[:init_k, :]

        # Fix singular-vector signs deterministically across backends.
        max_idx = jnp.argmax(jnp.abs(U_k), axis=0)
        signs = jnp.sign(U_k[max_idx, jnp.arange(init_k)])
        signs = jnp.where(signs == 0, jnp.ones((), dtype=dtype), signs)
        U_k = U_k * signs[None, :]
        Vt_k = Vt_k * signs[:, None]

        sqrt_N = jnp.sqrt(jnp.asarray(N, dtype=dtype))
        X_raw = sqrt_N * Vt_k
        G_raw = (U_k * s_k[None, :]) / sqrt_N

        R_svd = (Y_obs - G_raw @ X_raw) * mask_f
        rss_svd = jnp.sum(R_svd * R_svd, axis=1)
        if options.sample_noise:
            if options.isotropic:
                iso_dof = jnp.maximum(
                    jnp.sum(obs_counts) - init_k * (D + N - init_k), 0.0
                )
                iso_var = (hyper.b_noise + 0.5 * jnp.sum(rss_svd)) / (
                    hyper.a_noise + 0.5 * iso_dof
                )
                sigma2_svd = jnp.full((D,), iso_var, dtype=dtype)
            else:
                dof_d = jnp.maximum(obs_counts - init_k, 0.0)
                sigma2_svd = (hyper.b_noise + 0.5 * rss_svd) / (
                    hyper.a_noise + 0.5 * dof_d
                )
        else:
            sigma2_svd = jnp.full(
                (D,), 1.0 / hyper.fixed_noise_precision, dtype=dtype
            )
        sigma2_svd = jnp.maximum(sigma2_svd, tiny)

        threshold_scale = jnp.asarray(svd_threshold, dtype=dtype)
        cutoff_d = threshold_scale * jnp.sqrt(sigma2_svd / safe_counts)
        Z_k = (jnp.abs(G_raw) > cutoff_d[:, None]) & (G_raw != 0.0)
        G_k = jnp.where(Z_k, G_raw, jnp.zeros((), dtype=dtype))

        Z = jnp.zeros((D, max_factors), dtype=jnp.bool_).at[:, :init_k].set(Z_k)
        G = jnp.zeros((D, max_factors), dtype=dtype).at[:, :init_k].set(G_k)
        active = jnp.any(Z, axis=0)
        X = jnp.zeros((max_factors, N), dtype=dtype).at[:init_k, :].set(X_raw)
        X = jnp.where(active[:, None], X, jnp.zeros((), dtype=dtype))
        overflow = jnp.asarray(False)

    active = jnp.any(Z, axis=0)
    if options.sample_noise:
        E_init = (Y_obs - G @ X) * mask_f
        rss = jnp.sum(E_init * E_init, axis=1)
        if options.isotropic:
            iso_sigma2 = (hyper.b_noise + 0.5 * jnp.sum(rss)) / (
                hyper.a_noise + 0.5 * jnp.sum(obs_counts)
            )
            sigma2 = jnp.full((D,), jnp.maximum(iso_sigma2, tiny), dtype=dtype)
        else:
            sigma2 = (hyper.b_noise + 0.5 * rss) / (
                hyper.a_noise + 0.5 * obs_counts
            )
            sigma2 = jnp.maximum(sigma2, tiny)
    else:
        tau = jnp.maximum(hyper.fixed_noise_precision, tiny)
        sigma2 = jnp.full((D,), 1.0 / tau, dtype=dtype)

    if options.sample_loading:
        counts = jnp.sum(Z.astype(dtype), axis=0)
        ssq = jnp.sum(G * G, axis=0)
        if options.per_factor:
            lambda_g = (hyper.c_loading + 0.5 * counts) / (
                hyper.d_loading + 0.5 * ssq
            )
            lambda_g = jnp.maximum(lambda_g, tiny)
            lambda_g = jnp.where(active, lambda_g, jnp.ones((), dtype=dtype))
        else:
            shared = (hyper.c_loading + 0.5 * jnp.sum(counts)) / (
                hyper.d_loading + 0.5 * jnp.sum(ssq)
            )
            shared = jnp.maximum(shared, tiny)
            lambda_g = jnp.full((max_factors,), shared, dtype=dtype)
    else:
        lambda_g = jnp.full(
            (max_factors,), hyper.fixed_loading_precision, dtype=dtype
        )

    return Z, G, X, sigma2, lambda_g, overflow


def initialize_state(
    key: jax.Array,
    Y: jax.Array,
    observed_mask: jax.Array,
    max_factors: int,
    alpha: jax.Array,
    hyper: Hyperparameters,
    options: SamplerOptions,
    *,
    init: str = "ibp",
    init_k: int | None = None,
    svd_threshold: float = 2.0,
) -> NSFAState:
    """Initialize Markov state via ``'ibp'`` prior draw or ``'svd'`` warm start."""
    if not isinstance(init, str) or init not in ("ibp", "svd"):
        raise ValueError(f"init must be 'ibp' or 'svd', got {init!r}")
    if (
        isinstance(svd_threshold, (bool, np.bool_))
        or not np.isfinite(svd_threshold)
        or svd_threshold < 0
    ):
        raise ValueError(
            f"svd_threshold must be finite and >= 0, got {svd_threshold!r}"
        )
    Y = jnp.asarray(Y)
    D, N = Y.shape
    dtype = Y.dtype

    if init == "svd":
        if init_k is None:
            raise ValueError("init='svd' requires an explicit integer init_k")
        Z, G, X, sigma2, lambda_g, overflow = svd_initialization(
            Y,
            observed_mask,
            init_k,
            max_factors,
            hyper,
            options,
            svd_threshold=svd_threshold,
        )
        return NSFAState(
            G=G,
            Z=Z,
            X=X,
            sigma2=sigma2,
            lambda_g=lambda_g,
            alpha=jnp.asarray(alpha, dtype=dtype),
            d_loading=hyper.d_loading,
            b_noise=hyper.b_noise,
            Y=jnp.where(observed_mask, Y, 0.0),
            overflow=overflow,
        )

    if init_k is not None:
        raise ValueError("init_k can only be specified when init='svd'")
    key_z, key_g, key_x, key_noise, key_loading = jax.random.split(key, 5)

    Z, overflow = ibp_initialization(key_z, D, alpha, max_factors)
    active = jnp.any(Z, axis=0)

    if options.sample_loading:
        if options.per_factor:
            lambda_g = jax.random.gamma(
                key_loading, hyper.c_loading, (max_factors,), dtype=dtype
            ) / hyper.d_loading
            lambda_g = jnp.where(active, lambda_g, 1.0)
        else:
            shared = jax.random.gamma(
                key_loading, hyper.c_loading, (), dtype=dtype
            ) / hyper.d_loading
            lambda_g = jnp.full((max_factors,), shared, dtype=dtype)
    else:
        lambda_g = jnp.full(
            (max_factors,), hyper.fixed_loading_precision, dtype=dtype
        )

    normal_G = jax.random.normal(key_g, (D, max_factors), dtype=dtype)
    G = jnp.where(Z, normal_G / jnp.sqrt(lambda_g)[None, :], 0.0)
    normal_X = jax.random.normal(key_x, (max_factors, N), dtype=dtype)
    X = jnp.where(active[:, None], normal_X, 0.0)

    if options.sample_noise:
        if options.isotropic:
            tau = jax.random.gamma(
                key_noise, hyper.a_noise, (), dtype=dtype
            ) / hyper.b_noise
            tau = jnp.full((D,), tau, dtype=dtype)
        else:
            tau = jax.random.gamma(
                key_noise, hyper.a_noise, (D,), dtype=dtype
            ) / hyper.b_noise
    else:
        tau = jnp.full((D,), hyper.fixed_noise_precision, dtype=dtype)
    tau = jnp.maximum(tau, jnp.finfo(dtype).tiny)

    return NSFAState(
        G=G,
        Z=Z,
        X=X,
        sigma2=1.0 / tau,
        lambda_g=lambda_g,
        alpha=jnp.asarray(alpha, dtype=dtype),
        d_loading=hyper.d_loading,
        b_noise=hyper.b_noise,
        Y=jnp.where(observed_mask, Y, 0.0),
        overflow=overflow,
    )


def _predictive_metrics(Y_pred, Y_original, observed_mask, sigma2):
    missing = ~observed_mask
    weights = missing.astype(Y_pred.dtype)
    count = jnp.sum(weights)
    difference = Y_pred - Y_original
    mse = jnp.sum(difference * difference * weights) / jnp.maximum(count, 1)
    log_terms = -0.5 * (
        jnp.log(2.0 * jnp.pi * sigma2[:, None])
        + difference * difference / sigma2[:, None]
    )
    log_likelihood = jnp.sum(log_terms * weights)
    return mse, log_likelihood


def _impute_missing(key, Y, observed_mask, G, X, sigma2, *, add_noise=True):
    """Conditionally draw missing entries; held-out truth only fills observed cells.

    ``add_noise=False`` preserves the legacy deterministic approximation.
    """
    predicted = G @ X
    if add_noise:
        predicted = predicted + jax.random.normal(
            key, predicted.shape, dtype=predicted.dtype
        ) * jnp.sqrt(sigma2)[:, None]
    return jnp.where(observed_mask, Y, predicted)


def _sweep_active(state, key, Y_original, observed_mask, hyper, options):
    (
        key_impute,
        key_zg,
        key_x,
        key_noise,
        key_loading,
        key_alpha,
    ) = jax.random.split(key, 6)

    if options.has_missing:
        Y_pred = state.G @ state.X
        pred_mse, pred_loglik = _predictive_metrics(
            Y_pred, Y_original, observed_mask, state.sigma2
        )
        Y_filled = _impute_missing(
            key_impute, Y_original, observed_mask, state.G, state.X, state.sigma2,
            add_noise=options.add_noise_to_mv,
        )
    else:
        pred_mse = jnp.asarray(0.0, dtype=state.G.dtype)
        pred_loglik = jnp.asarray(0.0, dtype=state.G.dtype)
        Y_filled = Y_original

    G, Z, X, lambda_g, overflow, proposals, acceptances, moves = ZG_birth_sweep(
        key_zg,
        Y_filled,
        state.X,
        state.G,
        state.Z,
        state.lambda_g,
        state.alpha,
        state.sigma2,
        state.d_loading,
        hyper.c_loading,
        hyper.proposal_pi,
        hyper.proposal_scale,
        sample_loading=options.sample_loading,
        per_factor=options.per_factor,
        return_diagnostics=True,
    )

    X = eta_sample(key_x, Y_filled, G, state.sigma2)

    sigma2 = state.sigma2
    b_noise = state.b_noise
    if options.sample_noise:
        sigma2, b_noise = sigma2_sample(
            key_noise,
            Y_filled,
            G,
            X,
            observed_mask,
            hyper.a_noise,
            b_noise,
            hyper.a0_noise,
            hyper.b0_noise,
            isotropic=options.isotropic,
            share_noise=options.share_noise,
        )

    d_loading = state.d_loading
    if options.sample_loading:
        lambda_g, d_loading = loading_precision_sample(
            key_loading,
            G,
            Z,
            d_loading,
            hyper.c_loading,
            hyper.c0_loading,
            hyper.d0_loading,
            per_factor=options.per_factor,
            learn_scale=options.learn_loading_scale,
        )

    alpha = state.alpha
    if options.sample_alpha:
        alpha = alpha_sample(key_alpha, Z, hyper.e_alpha, hyper.f_alpha)

    new_state = NSFAState(
        G=G,
        Z=Z,
        X=X,
        sigma2=sigma2,
        lambda_g=lambda_g,
        alpha=alpha,
        d_loading=d_loading,
        b_noise=b_noise,
        Y=Y_filled,
        overflow=overflow,
    )
    K = jnp.sum(jnp.any(Z, axis=0), dtype=jnp.int32)
    draws = (G, sigma2, K, alpha, proposals, acceptances, pred_mse, pred_loglik, moves)
    return new_state, draws


def _sweep(state, key, Y_original, observed_mask, hyper, options):
    def run(_):
        return _sweep_active(state, key, Y_original, observed_mask, hyper, options)

    def skip(_):
        K = jnp.sum(jnp.any(state.Z, axis=0), dtype=jnp.int32)
        zero_i = jnp.asarray(0, dtype=jnp.int32)
        zero_f = jnp.asarray(0.0, dtype=state.G.dtype)
        draws = (
            state.G,
            state.sigma2,
            K,
            state.alpha,
            zero_i,
            zero_i,
            zero_f,
            zero_f,
            jnp.zeros((len(MOVE_DIAGNOSTIC_NAMES),), dtype=jnp.int32),
        )
        return state, draws

    return jax.lax.cond(state.overflow, skip, run, operand=None)


@partial(jax.jit, static_argnames=("options",))
def _run_burn_impl(state, keys, Y, observed_mask, hyper, options):
    def body(state, key):
        state, draws = _sweep(state, key, Y, observed_mask, hyper, options)
        return state, (draws[2], draws[3])

    return jax.lax.scan(body, state, keys)


@partial(jax.jit, static_argnames=("options",))
def _run_keep_impl(state, keys, Y, observed_mask, hyper, keep_positions, options):
    """Retain only requested draws on device; keep cheap scalar traces every sweep.

    The shape of keep_positions fixes output storage at compile time. Its values
    handle thinning across arbitrary chunk boundaries without changing PRNG keys.
    """
    n_keep = keep_positions.shape[0]
    dtype = state.G.dtype
    buffers = (
        jnp.zeros((n_keep,) + state.G.shape, dtype=dtype),
        jnp.zeros((n_keep,) + state.sigma2.shape, dtype=dtype),
        jnp.zeros((n_keep,), dtype=jnp.int32),
        jnp.zeros((n_keep,), dtype=dtype),
        jnp.zeros((n_keep,), dtype=jnp.int32),
        jnp.zeros((n_keep,), dtype=jnp.int32),
        jnp.zeros((n_keep,), dtype=dtype),
        jnp.zeros((n_keep,), dtype=dtype),
    )
    zero = jnp.asarray(0, dtype=jnp.int32)
    initial = (
        state, buffers, zero,
        jnp.zeros((len(MOVE_DIAGNOSTIC_NAMES),), dtype=jnp.int32),
        zero, jnp.sum(jnp.any(state.Z, axis=0), dtype=jnp.int32),
        jnp.asarray(True),
    )

    def body(carry, item):
        state, kept, count, move_counts, k_changes, last_K, finite = carry
        index, key = item
        state, draws = _sweep(state, key, Y, observed_mask, hyper, options)
        G, sigma2, K, alpha, _, _, mse, loglik, moves = draws
        finite = finite & (
            jnp.all(jnp.isfinite(G)) & jnp.all(jnp.isfinite(sigma2))
            & jnp.isfinite(alpha) & jnp.isfinite(mse) & jnp.isfinite(loglik)
        )
        if n_keep:
            selected = (count < n_keep) & (
                index == keep_positions[jnp.minimum(count, n_keep - 1)]
            )

            def save(args):
                kept, count = args
                kept = tuple(buf.at[count].set(value) for buf, value in zip(kept, draws[:8]))
                return kept, count + 1

            kept, count = jax.lax.cond(
                selected, save, lambda args: args, (kept, count)
            )
        carry = (
            state, kept, count, move_counts + moves,
            k_changes + (K != last_K).astype(jnp.int32), K, finite,
        )
        return carry, (K, alpha)

    final, traces = jax.lax.scan(body, initial, (jnp.arange(keys.shape[0]), keys))
    state, buffers, count, moves, k_changes, _, finite = final
    return state, buffers, traces, moves, k_changes, finite


def _chunk_sizes(total: int, D: int, M: int) -> list[int]:
    per_sweep = (D * M + D) * 4 + 6 * 8
    chunk = max(1, min(_CHUNK, _CHUNK_BYTES // max(per_sweep, 1)))
    sizes = []
    while total > 0:
        size = min(chunk, total)
        sizes.append(size)
        total -= size
    return sizes


@jax.jit
def _state_is_finite(state: NSFAState):
    arrays = (
        state.G,
        state.X,
        state.sigma2,
        state.lambda_g,
        state.alpha,
        state.d_loading,
        state.b_noise,
        state.Y,
    )
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(a)) for a in arrays]))


def _audit_state(state: NSFAState, upto: int) -> None:
    # Reduce on device instead of transferring G, X and Y just for validation.
    if not bool(_state_is_finite(state)):
        raise FloatingPointError(
            f"non-finite NSFA state at sweep {upto}; discard the chain"
        )
    if bool(np.asarray(state.overflow)):
        K = int(np.asarray(state.Z).any(axis=0).sum())
        raise RuntimeError(
            f"factor storage overflow at or before sweep {upto} "
            f"(current K={K}, capacity={state.Z.shape[1]}); "
            "increase max_factors and rerun. The chain was not truncated."
        )


def _integer(name, value, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not float(value).is_integer():
        raise ValueError(f"{name} must be an integer, got {value!r}")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def GS_NSFA(
    Y: jax.Array,
    max_factors: int,
    observed_mask=None,
    n_iter: int = 2000,
    burn_in: int = 1000,
    thin: int = 1,
    alpha: float = 1.0,
    sample_alpha: bool = True,
    sample_noise: bool = True,
    sample_loading: bool = True,
    a_noise: float = 1.0,
    b_noise: float = 1.0,
    a0_noise: float = 1.0,
    b0_noise: float = 1.0,
    c_loading: float = 1.0,
    d_loading: float = 1.0,
    c0_loading: float = 1.0,
    d0_loading: float = 1.0,
    e_alpha: float = 1.0,
    f_alpha: float = 1.0,
    fixed_noise_precision: float = 10.0,
    fixed_loading_precision: float = 1.0,
    isotropic: bool = False,
    share_noise: bool = False,
    per_factor: bool = True,
    learn_loading_scale: bool = False,
    add_noise_to_mv: bool = True,
    proposal_pi: float = 0.1,
    proposal_scale: float = 1.0,
    init: str = "ibp",
    init_k: int | None = None,
    svd_threshold: float = 2.0,
    seed: int | None = None,
    verbose: bool = True,
) -> dict:
    """Run the NSFA Gibbs/MH sampler.

    ``Y`` has shape ``(N, D)`` and should be centered by the caller. Masked
    entries are treated as held-out values: their supplied numerical values
    are used only for predictive diagnostics, never as observed likelihood
    terms. Consequently ``Y`` must be finite even under a False mask.
    """
    t_total = time.perf_counter()
    max_factors = _integer("max_factors", max_factors, 1)
    n_iter = _integer("n_iter", n_iter, 1)
    burn_in = _integer("burn_in", burn_in, 0)
    thin = _integer("thin", thin, 1)
    if burn_in >= n_iter:
        raise ValueError("need 0 <= burn_in < n_iter")
    n_keep = (n_iter - burn_in) // thin
    if n_keep == 0:
        raise ValueError("no draws would be kept; reduce thin or burn_in")
    if not 0.0 <= proposal_pi < 1.0 or not np.float32(proposal_pi) < 1.0:
        raise ValueError("proposal_pi must be in [0, 1), also after float32 conversion")
    positive = {
        "alpha": alpha,
        "a_noise": a_noise,
        "b_noise": b_noise,
        "a0_noise": a0_noise,
        "b0_noise": b0_noise,
        "c_loading": c_loading,
        "d_loading": d_loading,
        "c0_loading": c0_loading,
        "d0_loading": d0_loading,
        "e_alpha": e_alpha,
        "f_alpha": f_alpha,
        "fixed_noise_precision": fixed_noise_precision,
        "fixed_loading_precision": fixed_loading_precision,
        "proposal_scale": proposal_scale,
    }
    for name, value in positive.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and > 0, got {value}")
    if share_noise and (isotropic or not sample_noise):
        raise ValueError("share_noise requires sampled non-isotropic noise")
    if learn_loading_scale and (not sample_loading or not per_factor):
        raise ValueError(
            "learn_loading_scale requires sampled per-factor precisions"
        )

    if not isinstance(init, str) or init not in ("ibp", "svd"):
        raise ValueError(f"init must be 'ibp' or 'svd', got {init!r}")
    if (
        isinstance(svd_threshold, (bool, np.bool_))
        or not np.isfinite(svd_threshold)
        or svd_threshold < 0
    ):
        raise ValueError(
            f"svd_threshold must be finite and >= 0, got {svd_threshold!r}"
        )
    if init == "ibp":
        if init_k is not None:
            raise ValueError("init_k can only be specified when init='svd'")
    else:
        if init_k is None:
            raise ValueError("init='svd' requires an explicit integer init_k")
        init_k = _integer("init_k", init_k, 0)
        if init_k > max_factors:
            raise ValueError(
                f"init_k ({init_k}) exceeds max_factors ({max_factors}); "
                "increase max_factors"
            )

    dtype = jnp.float32
    Y_public = jnp.asarray(Y, dtype=dtype)
    if Y_public.ndim != 2 or min(Y_public.shape) < 1:
        raise ValueError("Y must be a nonempty two-dimensional (N, D) matrix")
    if not bool(jnp.isfinite(Y_public).all()):
        raise ValueError("Y must contain only finite values")
    N, D = Y_public.shape
    if init == "svd" and init_k > min(N, D):
        raise ValueError(
            f"init_k must be <= min(N, D) = {min(N, D)}, got {init_k}"
        )
    Y_internal = Y_public.T

    if observed_mask is None:
        observed_mask = jnp.ones((N, D), dtype=jnp.bool_)
    else:
        observed_mask = jnp.asarray(observed_mask, dtype=jnp.bool_)
        if observed_mask.shape != (N, D):
            raise ValueError("observed_mask must have the same shape as Y")
    mask_internal = observed_mask.T

    options = SamplerOptions(
        sample_alpha=sample_alpha,
        sample_noise=sample_noise,
        sample_loading=sample_loading,
        isotropic=isotropic,
        share_noise=share_noise,
        per_factor=per_factor,
        learn_loading_scale=learn_loading_scale,
        add_noise_to_mv=add_noise_to_mv,
        has_missing=not bool(np.all(np.asarray(observed_mask))),
    )
    hyper = _floating_hyperparameters(
        (
            a_noise,
            b_noise,
            a0_noise,
            b0_noise,
            c_loading,
            d_loading,
            c0_loading,
            d0_loading,
            e_alpha,
            f_alpha,
            fixed_noise_precision,
            fixed_loading_precision,
            proposal_pi,
            proposal_scale,
        ),
        dtype,
    )

    if seed is None:
        seed = int.from_bytes(os.urandom(4), "little")
    seed = _integer("seed", seed, 0)
    if seed >= 2**32:
        raise ValueError("seed must be in [0, 2**32)")
    master = jax.random.PRNGKey(seed)
    key_chain, key_init = jax.random.split(master)
    keys = jax.random.split(key_chain, n_iter)
    state = initialize_state(
        key_init,
        Y_internal,
        mask_internal,
        max_factors,
        jnp.asarray(alpha, dtype=dtype),
        hyper,
        options,
        init=init,
        init_k=init_k,
        svd_threshold=svd_threshold,
    )
    _audit_state(state, 0)
    K_init = int(jnp.sum(jnp.any(state.Z, axis=0), dtype=jnp.int32))

    burn_sizes = _chunk_sizes(burn_in, D, max_factors)
    keep_sizes = _chunk_sizes(n_iter - burn_in, D, max_factors)
    keep_plan = []
    offset = 0
    for size in keep_sizes:
        positions = np.flatnonzero((offset + np.arange(size) + 1) % thin == 0)
        keep_plan.append((size, jnp.asarray(positions, dtype=jnp.int32)))
        offset += size
    initialization_sec = time.perf_counter() - t_total

    t_compile = time.perf_counter()
    for size in sorted(set(burn_sizes)):
        _run_burn_impl.lower(
            state, keys[:size], Y_internal, mask_internal, hyper, options=options
        ).compile()
    compiled_keep = set()
    for size, positions in keep_plan:
        signature = (size, positions.shape[0])
        if signature in compiled_keep:
            continue
        _run_keep_impl.lower(
            state,
            keys[burn_in : burn_in + size],
            Y_internal,
            mask_internal,
            hyper,
            positions,
            options=options,
        ).compile()
        compiled_keep.add(signature)
    compilation_sec = time.perf_counter() - t_compile

    t_allocate = time.perf_counter()
    G_keep = np.empty((n_keep, D, max_factors), dtype=np.float32)
    sigma2_keep = np.empty((n_keep, D), dtype=np.float32)
    K_keep = np.empty((n_keep,), dtype=np.int32)
    alpha_keep = np.empty((n_keep,), dtype=np.float32)
    proposal_keep = np.empty((n_keep,), dtype=np.int32)
    acceptance_keep = np.empty((n_keep,), dtype=np.int32)
    pred_mse_keep = np.empty((n_keep,), dtype=np.float32)
    pred_loglik_keep = np.empty((n_keep,), dtype=np.float32)
    K_burn_trace = np.empty((burn_in,), dtype=np.int32)
    alpha_burn_trace = np.empty((burn_in,), dtype=np.float32)
    K_trace = np.empty((n_iter - burn_in,), dtype=np.int32)
    alpha_trace = np.empty((n_iter - burn_in,), dtype=np.float32)
    move_totals = np.zeros((len(MOVE_DIAGNOSTIC_NAMES),), dtype=np.int64)
    k_changed_sweeps = 0
    initialization_sec += time.perf_counter() - t_allocate

    start = 0
    report = max(1, n_iter // 10)
    last_report = 0
    t_start = time.perf_counter()

    for size in burn_sizes:
        state, burn_traces = _run_burn_impl(
            state,
            keys[start : start + size],
            Y_internal,
            mask_internal,
            hyper,
            options=options,
        )
        K_burn_trace[start : start + size] = np.asarray(burn_traces[0])
        alpha_burn_trace[start : start + size] = np.asarray(burn_traces[1])
        start += size
        _audit_state(state, start)
        if verbose and start - last_report >= report:
            print(f"GS_NSFA: sweep {start}/{n_iter}", flush=True)
            last_report = start

    burn_sampling_sec = time.perf_counter() - t_start
    t_posterior = time.perf_counter()
    kept = 0
    for size, positions in keep_plan:
        state, draws, traces, moves, k_changes, finite = _run_keep_impl(
            state,
            keys[start : start + size],
            Y_internal,
            mask_internal,
            hyper,
            positions,
            options=options,
        )
        Gc, s2c, Kc, ac, pc, cc, msec, llc = (
            np.asarray(value) for value in draws
        )
        if not bool(finite):
            raise FloatingPointError(
                f"non-finite NSFA draw at or before sweep {start + size}"
            )
        count = positions.shape[0]
        G_keep[kept : kept + count] = Gc
        sigma2_keep[kept : kept + count] = s2c
        K_keep[kept : kept + count] = Kc
        alpha_keep[kept : kept + count] = ac
        proposal_keep[kept : kept + count] = pc
        acceptance_keep[kept : kept + count] = cc
        pred_mse_keep[kept : kept + count] = msec
        pred_loglik_keep[kept : kept + count] = llc
        trace_start = start - burn_in
        K_trace[trace_start : trace_start + size] = np.asarray(traces[0])
        alpha_trace[trace_start : trace_start + size] = np.asarray(traces[1])
        move_totals += np.asarray(moves, dtype=np.int64)
        k_changed_sweeps += int(k_changes)
        kept += count
        start += size
        _audit_state(state, start)
        if verbose and (
            start - last_report >= report or start == n_iter
        ):
            print(f"GS_NSFA: sweep {start}/{n_iter}", flush=True)
            last_report = start

    runtime = time.perf_counter() - t_start
    posterior_sampling_sec = time.perf_counter() - t_posterior
    if kept != n_keep:
        raise RuntimeError(f"kept {kept} draws but expected {n_keep}")

    t_diagnostics = time.perf_counter()
    chain_diagnostics = {
        name: scalar_chain_diagnostics(trace, sampling_seconds=posterior_sampling_sec)
        for name, trace in (("K", K_trace), ("alpha", alpha_trace))
    }
    move_counts = dict(zip(MOVE_DIAGNOSTIC_NAMES, map(int, move_totals)))
    move_counts.update(sweeps=n_iter - burn_in, k_changed_sweeps=k_changed_sweeps)
    result = {
        "G": G_keep,
        "Z": G_keep != 0,
        "sigma2": sigma2_keep,
        "K": K_keep,
        "alpha": alpha_keep,
        "birth_proposals": proposal_keep,
        "birth_acceptances": acceptance_keep,
        "predictive_mse": pred_mse_keep,
        "predictive_log_likelihood": pred_loglik_keep,
        "K_init": K_init,
        "K_burn_trace": K_burn_trace,
        "alpha_burn_trace": alpha_burn_trace,
        "K_trace": K_trace,
        "alpha_trace": alpha_trace,
        "move_counts": move_counts,
        "chain_diagnostics": chain_diagnostics,
        "G_last": np.asarray(state.G),
        "Z_last": np.asarray(state.Z),
        "X_last": np.asarray(state.X),
        "lambda_g_last": np.asarray(state.lambda_g),
        "sigma2_last": np.asarray(state.sigma2),
        "alpha_last": float(state.alpha),
        "Y_last": np.asarray(state.Y),
        "seed": seed,
        "runtime_sec": runtime,
    }
    result["timings"] = {
        "initialization_sec": initialization_sec,
        "compilation_sec": compilation_sec,
        "sampling_sec": runtime,
        "burn_in_sampling_sec": burn_sampling_sec,
        "posterior_sampling_sec": posterior_sampling_sec,
        "diagnostics_and_output_sec": time.perf_counter() - t_diagnostics,
        "total_sec": time.perf_counter() - t_total,
    }
    return result
