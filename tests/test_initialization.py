"""Initialization choices shared by the functional sampler and estimator."""

import inspect

import jax
import numpy as np
import pytest

import NSFA_JAX
from NSFA_JAX import GS_NSFA, GibbsNSFA, initialize_state


def _synthetic_block_data(seed=0, n=80, d=30):
    rng = np.random.default_rng(seed)
    G_true = np.zeros((d, 3), dtype=np.float32)
    G_true[:10, 0] = 1.2
    G_true[10:20, 1] = -1.5
    G_true[20:, 2] = 1.0
    X_true = rng.standard_normal((3, n)).astype(np.float32)
    noise = 0.3 * rng.standard_normal((d, n)).astype(np.float32)
    Y_dn = G_true @ X_true + noise
    return Y_dn.T, G_true


def test_ibp_default_reproducibility():
    Y, _ = _synthetic_block_data()
    out_default = GS_NSFA(
        Y, max_factors=12, n_iter=40, burn_in=20, thin=2, seed=42, verbose=False
    )
    out_explicit = GS_NSFA(
        Y,
        max_factors=12,
        n_iter=40,
        burn_in=20,
        thin=2,
        init="ibp",
        seed=42,
        verbose=False,
    )
    np.testing.assert_array_equal(out_default["G"], out_explicit["G"])
    np.testing.assert_array_equal(out_default["Z"], out_explicit["Z"])
    np.testing.assert_array_equal(out_default["sigma2"], out_explicit["sigma2"])
    np.testing.assert_array_equal(out_default["K_trace"], out_explicit["K_trace"])


def test_ibp_held_out_values_do_not_change_inference():
    rng = np.random.default_rng(9)
    Y = rng.standard_normal((30, 12))
    mask = rng.random(Y.shape) > 0.2
    kwargs = dict(max_factors=18, n_iter=10, burn_in=5, seed=3, verbose=False)
    original = GibbsNSFA(**kwargs).fit(Y, observed_mask=mask)
    changed = GibbsNSFA(init="ibp", **kwargs).fit(np.where(mask, Y, 1e3), observed_mask=mask)
    for field in ("G", "Z", "sigma2", "K_trace", "X_last"):
        np.testing.assert_array_equal(original.raw_output_[field], changed.raw_output_[field])
    assert not np.array_equal(
        original.raw_output_["predictive_mse"], changed.raw_output_["predictive_mse"]
    )


@pytest.mark.parametrize("method", ["svd", "pca", 123])
def test_unknown_initialization_is_rejected(method):
    Y = np.eye(3, dtype=np.float32)
    message = "init must be 'ibp', 'ppca' or 'gaussian'"
    with pytest.raises(ValueError, match=message):
        GibbsNSFA(5, init=method).fit(Y)
    with pytest.raises(ValueError, match=message):
        GS_NSFA(Y, 5, init=method)
    with pytest.raises(ValueError, match=message):
        initialize_state(
            jax.random.PRNGKey(0), Y.T, np.ones_like(Y.T, bool), 5, 1.0,
            None, None, init=method,
        )


def test_removed_initialization_api():
    assert not hasattr(NSFA_JAX, "svd_initialization")
    for entry_point in (GibbsNSFA, GS_NSFA, initialize_state):
        params = inspect.signature(entry_point).parameters
        assert {"init_k", "svd_threshold"}.isdisjoint(params)
    for option in ("init_k", "svd_threshold"):
        with pytest.raises(TypeError, match=option):
            GibbsNSFA(5, **{option: 2}).fit(np.eye(3))
