# SPDX-License-Identifier: GPL-2.0-only
"""Blockwise, single-chain covariance diagnostics for simulation studies.

Adapted from SRSR_GS/simulation_studies/ESS.py at commit 5f42109:
https://github.com/kexiongwen/SRSR_GS/blob/5f42109/simulation_studies/ESS.py

Changes for IBP_BFM: omit loading diagnostics, report counts of undefined
traces in each truth partition, and include Frobenius error by default.
Draws remain in chain order. Diagnostics use float64 locally on the default
JAX device, independently of the sampler's precision.
"""

from math import isqrt
from typing import NamedTuple

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np


ESS_SUMMARY_KEYS = ("min", "q25", "median", "q75", "max", "mean", "sd")

# Limit one batch of padded real FFT inputs to 64 MiB (plus FFT workspace).
# The two simulation designs use 1,000 draws, i.e. 4,096 traces per batch.
_FFT_BATCH_ELEMENTS = 2**23


def _fft_size(count):
    return 1 << (2 * count - 1).bit_length()


def _autocovariance_pairs(centered):
    """Return unnormalized sums a[2j] + a[2j+1] for complete pairs and a[0]."""
    count = centered.shape[-1]
    size = _fft_size(count)
    half = size // 2
    spectrum = jnp.fft.rfft(centered, n=size)
    power = spectrum.real**2 + spectrum.imag**2

    # Recover lag zero by Parseval without reading the input traces again.
    # Only DC and Nyquist have no conjugate partner in the full spectrum.
    endpoints = power[..., 0] + power[..., -1]
    lag0 = (power.sum(axis=-1) - 0.5 * endpoints) / half

    # Fold bins k and k+half of the power spectrum before the inverse FFT.
    # P[k+half] = P[half-k] by symmetry. With z = exp(2 pi i k / size),
    # the paired spectrum is ((1+z) P[k] + (1-z) P[half-k]) / 2.
    # The weights depend only on the static FFT size, so compute at trace time.
    k = np.arange(half // 2 + 1)
    weight = 0.5 * (1 - np.exp((2j * np.pi / size) * k))
    low = power[..., :half // 2 + 1]
    delta = power[..., half // 2:][..., ::-1] - low
    paired = lax.complex(low + weight.real * delta, weight.imag * delta)
    return jnp.fft.irfft(paired, n=half)[..., :count // 2], lag0


@jax.jit
def _trace_statistics(traces):
    """Geyer's initial monotone sequence on the last axis."""
    count = traces.shape[-1]
    traces = traces.astype(jnp.float64)
    mean = traces.mean(axis=-1)
    if count < 4:
        return jnp.full(mean.shape, jnp.nan, dtype=jnp.float64), mean

    centered = traces - mean[..., None]
    pairs, lag0 = _autocovariance_pairs(centered)
    # A constant trace can have a nonzero FFT after rounded mean subtraction.
    valid = (jnp.ptp(traces, axis=-1) > 0) & (lag0 > 0) & jnp.isfinite(lag0)
    # The positive lag-zero factor commutes with pairing, cummin and clipping.
    # Only one normalization per trace is needed after the reduction.
    # Once a pair is nonpositive, every subsequent running minimum is too.
    positive = jnp.maximum(lax.cummin(pairs, axis=pairs.ndim - 1), 0.)
    mass = positive.sum(axis=-1) / jnp.where(valid, lag0, 1.)
    tau = jnp.maximum(1., 2 * mass - 1)
    return jnp.where(valid, count / tau, jnp.nan), mean


def _block_width(p, count):
    return max(1, min(p, 64, isqrt(_FFT_BATCH_ELEMENTS // _fft_size(count))))


def _block_groups(p, width):
    """Yield equal-shape blocks in the order used by kernels and host indices.

    Each group gives row starts, column starts, local shape and whether to
    pack just the upper triangle. The last partial block is never padded.
    """
    full, tail = divmod(p, width)
    starts = np.arange(full, dtype=np.int32) * width
    if full > 1:
        i, j = np.triu_indices(full, k=1)
        yield starts[i], starts[j], width, width, False
    if tail:
        last = np.array([full * width], dtype=np.int32)
        yield starts, np.full_like(starts, last[0]), width, tail, False
    if full:
        yield starts, starts, width, width, True
    if tail:
        yield last, last, tail, tail, True


def _packed_coordinates(p, width):
    """Host coordinates of the p(p+1)/2 entries, in block order."""
    rows, cols = [], []
    for i, j, h, w, diagonal in _block_groups(p, width):
        if diagonal:
            r, c = np.triu_indices(h)
        else:
            r, c = divmod(np.arange(h * w), w)
        rows.append((i[:, None] + r.astype(np.int32)).ravel())
        cols.append((j[:, None] + c.astype(np.int32)).ravel())
    return np.concatenate(rows), np.concatenate(cols)


@jax.jit
def _covariance_kernel(B, sigma2):
    """Compute one ESS and mean per unique covariance entry in block order."""
    if B.ndim != 3 or sigma2.shape != B.shape[:2]:
        raise ValueError("Expected B_samples (draws, p, K) and sigma2_samples (draws, p)")
    count, p, _ = B.shape
    if p == 0:
        empty = jnp.empty((0,), dtype=jnp.float64)
        return empty, empty
    results = []
    for i, j, h, w, diagonal in _block_groups(p, _block_width(p, count)):
        if diagonal:
            upper = np.triu_indices(h)
            diag = jnp.arange(h)

        def block_ess(pair):
            row, col = pair
            left = lax.dynamic_slice_in_dim(B, row, h, axis=1).astype(jnp.float64)
            if diagonal:
                cov = left @ left.swapaxes(1, 2)
                noise = lax.dynamic_slice_in_dim(sigma2, row, h, axis=1).astype(jnp.float64)
                cov = cov.at[:, diag, diag].add(noise)
                traces = cov[:, upper[0], upper[1]]
            else:
                right = lax.dynamic_slice_in_dim(B, col, w, axis=1).astype(jnp.float64)
                traces = (left @ right.swapaxes(1, 2)).reshape(count, h * w)
            return _trace_statistics(traces.T)

        # Shape and diagonal handling are static per group. Map only over
        # block starts, never over the individual covariance trajectories.
        results.append(lax.map(block_ess, (jnp.asarray(i), jnp.asarray(j))))
    return tuple(jnp.concatenate([x.ravel() for x in part]) for part in zip(*results))


@jax.jit
def _partition_stats(values):
    """Compute the seven summary statistics in ESS_SUMMARY_KEYS order."""
    if values.size == 0:
        return jnp.full((len(ESS_SUMMARY_KEYS),), jnp.nan, dtype=jnp.float64)
    values = values.astype(jnp.float64)
    quantiles = jnp.nanquantile(values, jnp.array([0., 0.25, 0.5, 0.75, 1.]))
    return jnp.concatenate((quantiles, jnp.stack((jnp.nanmean(values), jnp.nanstd(values)))))


def _stats_dict(stats):
    return dict(zip(ESS_SUMMARY_KEYS, stats.tolist(), strict=True))


class CovariancePlan(NamedTuple):
    """Fixed truth and partition indices reusable across simulation replications."""
    width: int
    groups: tuple
    truth: jax.Array
    diagonal: jax.Array


def _group_indices(p, rows, cols, masks):
    """Translate the original upper-triangle masks into compact block offsets."""
    (i, j), nonzero, zero = jax.device_get(masks)
    # The canonical row-major upper-triangle ordinal of (i,j), including i=j.
    def ordinal(i, j):
        return i * p - i * (i + 1) // 2 + j

    inverse = np.empty(rows.size, dtype=np.int32)
    inverse[ordinal(rows, cols)] = np.arange(rows.size, dtype=np.int32)
    positions = inverse[ordinal(i, j)]
    return positions[nonzero], positions[zero]


def prepare_covariance(Sigma_true, count, upper_masks=None):
    """Upload truth and compact indices once for a fixed design and draw count."""
    p = Sigma_true.shape[0]
    width = _block_width(p, count)
    rows, cols = _packed_coordinates(p, width)
    truth = np.asarray(Sigma_true, dtype=np.float64)[rows, cols]
    if upper_masks is None:
        groups = tuple(np.flatnonzero(mask).astype(np.int32) for mask in (truth != 0, truth == 0))
    else:
        groups = _group_indices(p, rows, cols, upper_masks)
    diagonal = np.flatnonzero(rows == cols).astype(np.int32)
    with jax.enable_x64(True):
        return CovariancePlan(width, jax.device_put(groups), jnp.asarray(truth), jnp.asarray(diagonal))


@jax.jit
def _covariance_summary(B, sigma2, groups, reference):
    ess, mean = _covariance_kernel(B, sigma2)
    partitions = [ess[idx] for idx in groups]
    stats = jnp.stack([_partition_stats(values) for values in partitions])
    valid = jnp.stack([jnp.isfinite(values).sum() for values in partitions])
    if reference is None:
        return stats, valid, None
    truth, diagonal = reference
    # Strict upper entries occur twice in the Frobenius norm. Halve the
    # diagonal contributions before doubling the sum to avoid cancellation.
    squares = (mean - truth)**2
    squares = squares.at[diagonal].multiply(0.5)
    return stats, valid, jnp.sqrt(2 * squares.sum())


def summarize_replication(B_samples, sigma2_samples, upper_masks, *, include_error=True):
    """Summarize a chain using the plan returned by prepare_covariance.

    Inputs are loadings (draws, p, K) and variances (draws, p). A padded
    loading matrix is valid as long as unused columns are zero. Count each
    upper-triangle entry once, including the diagonal. Short or constant
    trajectories contribute to the undefined count only. If an entire
    group has no valid ESS, all seven statistics are NaN. The optional
    Frobenius error is absolute and uses the full posterior mean matrix.
    """
    with jax.enable_x64(True):
        B = jnp.asarray(B_samples)
        count, p, _ = B.shape
        width = _block_width(p, count)
        reference = None
        if isinstance(upper_masks, CovariancePlan):
            if upper_masks.width != width or upper_masks.truth.size != p * (p + 1) // 2:
                raise ValueError("Covariance plan does not match the draw shape")
            groups = upper_masks.groups
            if include_error:
                reference = upper_masks.truth, upper_masks.diagonal
        else:
            if include_error:
                raise ValueError("Computing the covariance error requires prepare_covariance")
            groups = _group_indices(p, *_packed_coordinates(p, width), upper_masks)
        stats, valid, error = jax.device_get(
            _covariance_summary(B, jnp.asarray(sigma2_samples), groups, reference)
        )
    metrics = {}
    for key, group, values, n in zip(("ess_nonzero", "ess_zero"), groups, stats, valid, strict=True):
        total = int(group.size)
        metrics[key] = _stats_dict(values)
        metrics[key + "_count"] = dict(total=total, valid=int(n), undefined=total - int(n))
    if include_error:
        metrics["frobenius"] = float(error)
    return metrics
