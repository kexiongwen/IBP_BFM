"""On-demand conditional factor draws for retained NSFA parameters."""

import jax
import jax.numpy as jnp
import numpy as np

from .eta_sample import eta_sample

__all__ = ["sample_factor_scores"]


@jax.jit
def _draw_score_batch(master_key, indices, Y, loadings, variances):
    def draw(args):
        index, G, sigma2 = args
        key = jax.random.fold_in(master_key, index)
        return eta_sample(key, Y, G, sigma2)

    return jax.lax.map(draw, (indices, loadings, variances))


def sample_factor_scores(
    Y,
    G_samples,
    sigma2_samples,
    *,
    seed=None,
    batch_size: int = 32,
) -> np.ndarray:
    """Draw paired factor scores with shape ``(S, max_factors, N)``.

    ``Y`` is public-layout ``(N, D)`` and must already use the same centering
    as the fitted data. Keys depend on original draw indices, not batching.
    """
    Y = np.asarray(Y, dtype=np.float32)
    G_samples = np.asarray(G_samples, dtype=np.float32)
    sigma2_samples = np.asarray(sigma2_samples, dtype=np.float32)
    if Y.ndim != 2 or not np.isfinite(Y).all():
        raise ValueError("Y must be a finite two-dimensional matrix")
    if G_samples.ndim != 3:
        raise ValueError("G_samples must have shape (S, D, M)")
    S, D, M = G_samples.shape
    if Y.shape[1] != D or sigma2_samples.shape != (S, D):
        raise ValueError("factor parameter and data shapes are inconsistent")
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if seed is None:
        seed = int(np.random.default_rng().integers(0, 2**32, dtype=np.uint32))
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError("seed must be in [0, 2**32)")

    master = jax.random.fold_in(jax.random.PRNGKey(int(seed)), 0x4E534641)
    Y_internal = jnp.asarray(Y.T)
    result = np.empty((S, M, Y.shape[0]), dtype=np.float32)
    for start in range(0, S, int(batch_size)):
        stop = min(S, start + int(batch_size))
        draw = _draw_score_batch(
            master,
            jnp.arange(start, stop, dtype=jnp.uint32),
            Y_internal,
            jnp.asarray(G_samples[start:stop]),
            jnp.asarray(sigma2_samples[start:stop]),
        )
        result[start:stop] = np.asarray(draw)
    if not np.isfinite(result).all():
        raise FloatingPointError("conditional factor sampling produced non-finite values")
    return result
