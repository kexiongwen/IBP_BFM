"""Unit tests for thresholded SVD warm-start initialization."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from NSFA_JAX import (
    GS_NSFA,
    GibbsNSFA,
    initialize_state,
    svd_initialization,
)
from NSFA_JAX.GS_NSFA import Hyperparameters, SamplerOptions


def _default_hyper(dtype=jnp.float32) -> Hyperparameters:
    return Hyperparameters(
        a_noise=jnp.asarray(1.0, dtype=dtype),
        b_noise=jnp.asarray(1.0, dtype=dtype),
        a0_noise=jnp.asarray(1.0, dtype=dtype),
        b0_noise=jnp.asarray(1.0, dtype=dtype),
        c_loading=jnp.asarray(1.0, dtype=dtype),
        d_loading=jnp.asarray(1.0, dtype=dtype),
        c0_loading=jnp.asarray(1.0, dtype=dtype),
        d0_loading=jnp.asarray(1.0, dtype=dtype),
        e_alpha=jnp.asarray(1.0, dtype=dtype),
        f_alpha=jnp.asarray(1.0, dtype=dtype),
        fixed_noise_precision=jnp.asarray(10.0, dtype=dtype),
        fixed_loading_precision=jnp.asarray(2.5, dtype=dtype),
        proposal_pi=jnp.asarray(0.1, dtype=dtype),
        proposal_scale=jnp.asarray(1.0, dtype=dtype),
    )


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


@pytest.mark.parametrize(
    "kwargs",
    [
        {"init": "pca", "init_k": 3},
        {"init": 123, "init_k": 3},
        {"init": "svd", "init_k": None},
        {"init": "ibp", "init_k": 3},
        {"init": "svd", "init_k": -1},
        {"init": "svd", "init_k": True},
        {"init": "svd", "init_k": 2.5},
        {"init": "svd", "init_k": 15},  # exceeds max_factors=10
        {"init": "svd", "init_k": 25},  # exceeds min(N=20, D=30)=20
        {"init": "svd", "init_k": 3, "svd_threshold": -0.1},
        {"init": "svd", "init_k": 3, "svd_threshold": np.nan},
        {"init": "svd", "init_k": 3, "svd_threshold": True},
    ],
)
def test_validation_errors(kwargs):
    rng = np.random.default_rng(1)
    Y = rng.standard_normal((20, 30)).astype(np.float32)
    with pytest.raises(ValueError):
        GS_NSFA(
            Y,
            max_factors=10,
            n_iter=10,
            burn_in=5,
            seed=0,
            verbose=False,
            **kwargs,
        )


def test_direct_svd_initialization_overflow_flag():
    Y_nd, _ = _synthetic_block_data(n=20, d=15)
    Y_dn = jnp.asarray(Y_nd.T)
    mask = jnp.ones_like(Y_dn, dtype=jnp.bool_)
    Z, G, X, sigma2, lambda_g, overflow = svd_initialization(
        Y_dn, mask, init_k=6, max_factors=4,
        hyper=_default_hyper(), options=SamplerOptions(),
    )
    assert bool(overflow) is True
    assert Z.shape == (15, 4)
    assert G.shape == (15, 4)
    assert X.shape == (4, 20)
    assert jnp.all(sigma2 > 0)
    assert jnp.all(lambda_g > 0)


def test_svd_state_invariants_and_monotonic_sparsity():
    Y_nd, _ = _synthetic_block_data(n=80, d=30)
    Y_dn = jnp.asarray(Y_nd.T)
    mask = jnp.ones_like(Y_dn, dtype=jnp.bool_)
    key = jax.random.PRNGKey(0)
    hyper = _default_hyper()
    options = SamplerOptions()

    state_dense = initialize_state(
        key, Y_dn, mask, max_factors=8, alpha=jnp.float32(1.0),
        hyper=hyper, options=options, init="svd", init_k=3, svd_threshold=0.0,
    )
    state_sparse = initialize_state(
        key, Y_dn, mask, max_factors=8, alpha=jnp.float32(1.0),
        hyper=hyper, options=options, init="svd", init_k=3, svd_threshold=2.0,
    )
    state_very_sparse = initialize_state(
        key, Y_dn, mask, max_factors=8, alpha=jnp.float32(1.0),
        hyper=hyper, options=options, init="svd", init_k=3, svd_threshold=100.0,
    )

    for st in (state_dense, state_sparse, state_very_sparse):
        assert bool(st.overflow) is False
        np.testing.assert_array_equal(np.asarray(st.Z), np.asarray(st.G != 0))
        active = np.any(np.asarray(st.Z), axis=0)
        np.testing.assert_array_equal(
            np.asarray(st.X)[~active], np.zeros((np.sum(~active), 80), dtype=np.float32)
        )
        np.testing.assert_array_equal(
            np.asarray(st.lambda_g)[~active], np.ones(np.sum(~active), dtype=np.float32)
        )
        assert np.all(np.isfinite(np.asarray(st.sigma2))) and np.all(np.asarray(st.sigma2) > 0)
        assert np.all(np.isfinite(np.asarray(st.lambda_g))) and np.all(np.asarray(st.lambda_g) > 0)

    # With svd_threshold=0.0, the top-3 scores have unit empirical second moment.
    row_msq = np.mean(np.asarray(state_dense.X)[:3] ** 2, axis=1)
    np.testing.assert_allclose(row_msq, np.ones(3), rtol=1e-5, atol=1e-5)

    # Support shrinks monotonically as svd_threshold increases.
    assert int(jnp.sum(state_dense.Z)) > int(jnp.sum(state_sparse.Z))
    assert int(jnp.sum(state_sparse.Z)) > int(jnp.sum(state_very_sparse.Z))


def test_zero_and_full_rank_and_option_branches():
    Y_nd, _ = _synthetic_block_data(n=12, d=18)
    Y_dn = jnp.asarray(Y_nd.T)
    mask = jnp.ones_like(Y_dn, dtype=jnp.bool_)
    key = jax.random.PRNGKey(7)
    hyper = _default_hyper()

    # init_k = 0 (empty start)
    st0 = initialize_state(
        key, Y_dn, mask, max_factors=15, alpha=jnp.float32(1.0),
        hyper=hyper, options=SamplerOptions(), init="svd", init_k=0,
    )
    assert int(jnp.sum(st0.Z)) == 0
    assert float(jnp.max(jnp.abs(st0.G))) == 0.0
    assert float(jnp.max(jnp.abs(st0.X))) == 0.0
    assert bool(jnp.all(st0.sigma2 > 0))

    # init_k = min(D, N) = 12 (zero SVD residual edge case)
    st_full = initialize_state(
        key, Y_dn, mask, max_factors=15, alpha=jnp.float32(1.0),
        hyper=hyper, options=SamplerOptions(), init="svd", init_k=12, svd_threshold=0.0,
    )
    assert bool(jnp.all(jnp.isfinite(st_full.sigma2))) and bool(jnp.all(st_full.sigma2 > 0))

    # Isotropic / fixed noise and shared / fixed loading precision branches
    opts_iso_shared = SamplerOptions(isotropic=True, per_factor=False)
    st_iso = initialize_state(
        key, Y_dn, mask, max_factors=15, alpha=jnp.float32(1.0),
        hyper=hyper, options=opts_iso_shared, init="svd", init_k=3,
    )
    np.testing.assert_allclose(np.asarray(st_iso.sigma2), st_iso.sigma2[0])
    np.testing.assert_allclose(np.asarray(st_iso.lambda_g), st_iso.lambda_g[0])

    opts_fixed = SamplerOptions(sample_noise=False, sample_loading=False)
    st_fixed = initialize_state(
        key, Y_dn, mask, max_factors=15, alpha=jnp.float32(1.0),
        hyper=hyper, options=opts_fixed, init="svd", init_k=3,
    )
    np.testing.assert_allclose(np.asarray(st_fixed.sigma2), 0.1, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(st_fixed.lambda_g), 2.5, rtol=1e-6)


def test_masked_entries_never_leak_into_svd_init():
    rng = np.random.default_rng(9)
    Y_dn = rng.standard_normal((20, 30)).astype(np.float32)
    mask = rng.uniform(size=(20, 30)) > 0.2
    Y_corrupted = np.where(mask, Y_dn, 1e5).astype(np.float32)
    key = jax.random.PRNGKey(3)
    hyper = _default_hyper()
    options = SamplerOptions()

    st1 = initialize_state(
        key, jnp.asarray(Y_dn), jnp.asarray(mask), max_factors=8,
        alpha=jnp.float32(1.0), hyper=hyper, options=options, init="svd", init_k=4,
    )
    st2 = initialize_state(
        key, jnp.asarray(Y_corrupted), jnp.asarray(mask), max_factors=8,
        alpha=jnp.float32(1.0), hyper=hyper, options=options, init="svd", init_k=4,
    )
    np.testing.assert_array_equal(np.asarray(st1.Z), np.asarray(st2.Z))
    np.testing.assert_array_equal(np.asarray(st1.G), np.asarray(st2.G))
    np.testing.assert_array_equal(np.asarray(st1.X), np.asarray(st2.X))
    np.testing.assert_array_equal(np.asarray(st1.sigma2), np.asarray(st2.sigma2))


@pytest.mark.parametrize("init_k", [0, 3, 7])
def test_end_to_end_gibbs_nsfa_with_svd_init(init_k):
    Y, _ = _synthetic_block_data(seed=11, n=60, d=24)
    rng = np.random.default_rng(12)
    mask = rng.uniform(size=Y.shape) > 0.1

    model = GibbsNSFA(
        max_factors=15,
        n_iter=60,
        burn_in=30,
        thin=3,
        init="svd",
        init_k=init_k,
        svd_threshold=2.0,
        seed=2025,
        verbose=False,
    ).fit(Y, observed_mask=mask)

    assert model.G_samples_.shape == (10, 24, 15)
    assert model.raw_output_["K_burn_trace"].shape == (30,)
    assert model.raw_output_["alpha_burn_trace"].shape == (30,)
    if init_k == 0:
        assert model.raw_output_["K_init"] == 0
    assert np.all(np.isfinite(model.Sigma_mean_))
    scores = model.sample_factors(Y, seed=1)
    assert scores.shape == (10, 15, 60)
    assert np.all(np.isfinite(scores))
