"""Single-chain Monte Carlo precision diagnostics using NumPy only.

These estimates describe the supplied trace; they cannot establish convergence
or detect modes that the chain never visited. Constant and very short traces do
not receive an effective sample size.
"""

import numpy as np

__all__ = ["scalar_chain_diagnostics"]


def _autocovariance(values: np.ndarray) -> np.ndarray:
    """Biased autocovariances, with denominator n at every lag, via an FFT."""
    centered = values - values.mean()
    n = values.size
    fft_size = 1 << (2 * n - 1).bit_length()
    transformed = np.fft.rfft(centered, n=fft_size)
    return np.fft.irfft(transformed * transformed.conj(), n=fft_size)[:n] / n


def _initial_monotone_time(autocovariance: np.ndarray) -> float:
    """Geyer initial-positive/monotone paired estimate, conservatively >= 1.

    Pair gamma[0]+gamma[1], gamma[2]+gamma[3], ...; stop before the first
    nonpositive pair and enforce nonincreasing pairs. The resulting integrated
    autocorrelation-time estimate is -1 + 2 * sum(pairs) / gamma[0]. Capping
    it below at one avoids claiming more effective draws than observed draws
    when the estimated autocorrelations are negative.
    """
    pairs_count = autocovariance.size // 2
    pairs = autocovariance[: 2 * pairs_count].reshape(-1, 2).sum(axis=1)
    nonpositive = np.flatnonzero(pairs <= 0)
    if nonpositive.size:
        pairs = pairs[: nonpositive[0]]
    if not pairs.size:
        return 1.0
    pairs = np.minimum.accumulate(pairs)
    return max(1.0, float(-1.0 + 2.0 * pairs.sum() / autocovariance[0]))


def scalar_chain_diagnostics(
    trace,
    *,
    sampling_seconds: float | None = None,
    min_draws: int = 20,
) -> dict:
    """Estimate ESS and Monte Carlo SE of a scalar trace's sample mean.

    Supply consecutive post-burn-in draws, before thinning. ``sampling_seconds``
    is the caller's measured sampling cost, including burn-in if desired; ESS
    per second uses exactly that cost. The Geyer paired-sequence estimator is
    an approximate single-chain precision diagnostic, not a convergence test.
    In particular, the default minimum of 20 draws is an availability threshold,
    not a claim that 20 draws suffice for a reliable estimate.

    Returned values are JSON-compatible. ``reason`` is None when precision
    estimates are available, otherwise "too_short" or "constant_trace".
    Unavailable precision estimates are None, never zero or infinity. ESS is
    capped at the trace length; autocorrelation time is measured in sweeps.
    """
    values = np.asarray(trace, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("trace must be a finite one-dimensional array")
    if (
        isinstance(min_draws, (bool, np.bool_))
        or not isinstance(min_draws, (int, np.integer))
        or min_draws < 2
    ):
        raise ValueError("min_draws must be an integer of at least two")
    if sampling_seconds is not None:
        sampling_seconds = float(sampling_seconds)
        if not np.isfinite(sampling_seconds) or sampling_seconds <= 0:
            raise ValueError("sampling_seconds must be finite and positive")

    n = int(values.size)
    mean = float(values.mean()) if n else None
    variance = float(values.var(ddof=1)) if n > 1 else None
    if any(value is not None and not np.isfinite(value) for value in (mean, variance)):
        raise ValueError("trace moments are not representable in float64")
    result = {
        "n_draws": n,
        "mean": mean,
        "variance": variance,
        "ess": None,
        "ess_per_second": None,
        "mcse": None,
        "autocorrelation_time": None,
        "method": "geyer_initial_positive_monotone",
        "reason": None,
    }
    if n < min_draws:
        result["reason"] = "too_short"
        return result
    if np.all(values == values[0]) or variance == 0.0:
        result["reason"] = "constant_trace"
        return result

    tau = _initial_monotone_time(_autocovariance(values))
    ess = float(n / tau)
    result.update(
        ess=ess,
        ess_per_second=ess / sampling_seconds if sampling_seconds is not None else None,
        mcse=float(np.sqrt(variance / ess)),
        autocorrelation_time=tau,
    )
    return result
