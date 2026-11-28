"""Memory-bounded posterior summaries invariant to factor labels."""

import numpy as np

__all__ = ["montecarlo_sigma_mean"]


def montecarlo_sigma_mean(
    G_samples,
    sigma2_samples,
    *,
    chunk_draws: int = 32,
) -> np.ndarray:
    """Return ``mean_s(G_s @ G_s.T + diag(sigma2_s))`` in float64.

    Draws are processed in chunks so no ``(S, D, D)`` array is allocated.
    This summary is invariant to per-draw factor signs and permutations.
    """
    G_samples = np.asarray(G_samples)
    sigma2_samples = np.asarray(sigma2_samples)
    if G_samples.ndim != 3:
        raise ValueError("G_samples must have shape (S, D, M)")
    S, D, _ = G_samples.shape
    if sigma2_samples.shape != (S, D):
        raise ValueError("sigma2_samples must have shape (S, D)")
    if S < 1 or not isinstance(chunk_draws, (int, np.integer)) or chunk_draws < 1:
        raise ValueError("need at least one draw and a positive chunk_draws")

    total = np.zeros((D, D), dtype=np.float64)
    noise = np.zeros((D,), dtype=np.float64)
    for start in range(0, S, int(chunk_draws)):
        stop = min(S, start + int(chunk_draws))
        block = np.asarray(G_samples[start:stop], dtype=np.float64)
        total += np.einsum("spk,sqk->pq", block, block, optimize=True)
        noise += np.sum(sigma2_samples[start:stop], axis=0, dtype=np.float64)
    total /= S
    total[np.diag_indices(D)] += noise / S
    return total
