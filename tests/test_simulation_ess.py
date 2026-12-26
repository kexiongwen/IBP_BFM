"""Check covariance diagnostics independently with dense NumPy calculations."""

import jax
import numpy as np
import pytest

from simulation_studies import ESS


def _direct_ess(trace):
    n = trace.size
    if n < 4 or trace.max() == trace.min():
        return np.nan
    residual = trace - np.mean(trace)
    products = np.array([residual[lag:] @ residual[:n - lag] for lag in range(n)])
    rho = products / products[0]
    pair_sums = rho[:n - n % 2].reshape(-1, 2).sum(axis=1)
    monotone = np.minimum.accumulate(pair_sums)
    tau = 2 * monotone[monotone > 0].sum() - 1
    return n / max(1., tau)


@pytest.mark.parametrize("n,p", [(17, 5), (16, 130)])
def test_summaries_match_dense_covariance_and_direct_lags(n, p):
    # p=130 exercises both off-diagonal blocks and a partial final block.
    rng = np.random.default_rng(163)
    G = rng.normal(size=(n, p, 4)).cumsum(axis=0).astype(np.float32)
    noise = rng.uniform(0.1, 1., (n, p)).astype(np.float32)
    G[:, :, -1] = 0.  # An unused storage column.
    G[:, 0, :] = 0.
    noise[:, 0] = 0.3  # Constant traces occur in both truth partitions.
    labels = np.arange(p) % 3
    truth = np.eye(p) + 0.2 * (labels[:, None] == labels[None, :])
    plan = ESS.prepare_covariance(truth, n)
    result = ESS.summarize_replication(G, noise, plan)

    dense = G.astype(np.float64)
    cov = dense @ dense.swapaxes(1, 2) + noise[:, None, :] * np.eye(p)
    error = np.linalg.norm(cov.mean(axis=0) - truth, ord="fro")
    assert result["frobenius"] == pytest.approx(error, rel=1e-12)
    upper = np.triu_indices(p)
    values = np.array([_direct_ess(cov[:, i, j]) for i, j in zip(*upper, strict=True)])
    assert ESS.ESS_SUMMARY_KEYS == ("min", "q25", "median", "q75", "max", "mean", "sd")
    for key, mask in (("ess_nonzero", truth[upper] != 0), ("ess_zero", truth[upper] == 0)):
        part = values[mask]
        valid = part[np.isfinite(part)]
        expected = [*np.percentile(valid, [0, 25, 50, 75, 100]), valid.mean(), valid.std()]
        assert tuple(result[key]) == ESS.ESS_SUMMARY_KEYS
        np.testing.assert_allclose(list(result[key].values()), expected, rtol=1e-12, atol=1e-12)
        counts = result[key + "_count"]
        assert counts == dict(total=part.size, valid=valid.size, undefined=part.size - valid.size)
        assert all(type(v) is int for v in counts.values())


@pytest.mark.parametrize("n", [3, 9])
def test_empty_and_undefined_groups_are_distinguishable(n):
    G = np.zeros((n, 2, 2))
    if n < 4:
        G[:, 0, 0] = np.arange(n)
    truth = np.eye(2) + 0.5
    plan = ESS.prepare_covariance(truth, n)
    result = ESS.summarize_replication(G, np.ones((n, 2)), plan)
    assert result["ess_nonzero_count"] == dict(total=3, valid=0, undefined=3)
    assert result["ess_zero_count"] == dict(total=0, valid=0, undefined=0)
    assert np.isfinite(result["frobenius"])
    for key in ("ess_nonzero", "ess_zero"):
        assert tuple(result[key]) == ESS.ESS_SUMMARY_KEYS
        assert np.isnan(list(result[key].values())).all()


def test_float64_diagnostics_are_local_and_error_is_optional():
    # A premature cast to float32 makes this chain appear constant.
    G = (1. + 2.**-32 * np.arange(16))[:, None, None]
    with jax.enable_x64(False):
        plan = ESS.prepare_covariance(np.eye(1), len(G))
        result = ESS.summarize_replication(G, np.ones((len(G), 1)), plan, include_error=False)
        assert not jax.config.x64_enabled
    assert "frobenius" not in result
    assert result["ess_nonzero_count"]["valid"] == 1
    assert result["ess_nonzero"]["mean"] == pytest.approx(_direct_ess(G[:, 0, 0] ** 2 + 1.))
