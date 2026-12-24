"""PPCA spectral estimates, state invariants, and sampler integration."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from NSFA_JAX import GS_NSFA, GibbsNSFA, initialize_state, ppca_initialization
from NSFA_JAX._ppca import ppca_seeds
from NSFA_JAX.GS_NSFA import Hyperparameters, SamplerOptions


def _hyper():
    params = dict.fromkeys(Hyperparameters._fields, jnp.float32(1))
    return Hyperparameters(**params)._replace(
        c_loading=jnp.float32(2), d_loading=jnp.float32(3),
        fixed_loading_precision=jnp.float32(4), fixed_noise_precision=jnp.float32(5),
        proposal_pi=jnp.float32(0.1),
    )


def test_wide_ppca_against_covariance_eigendecomposition():
    Y = np.random.default_rng(42).normal(size=(6, 10)).astype(np.float32)
    n, p = Y.shape
    state = initialize_state(
        jax.random.PRNGKey(1), Y.T, np.ones_like(Y.T, bool), 8, 1.0,
        _hyper(), SamplerOptions(), init="ppca",
    )
    # The full covariance includes p - n zero eigenvalues. Check the
    # individual axes up to sign, so a rotation cannot pass this test.
    A = Y.astype(np.float64)
    values, axes = np.linalg.eigh(A.T @ A / n)
    q = n - 1
    v = values[:p - q].mean()
    G = np.asarray(state.G)
    np.testing.assert_allclose(state.sigma2, v, rtol=2e-6)
    for h in range(q):
        axis = axes[:, -1 - h]
        np.testing.assert_allclose(
            np.outer(G[:, h], G[:, h]),
            (values[-1 - h] - v) * np.outer(axis, axis),
            rtol=2e-6, atol=1e-7,
        )
    np.testing.assert_array_equal(state.Z, G != 0)
    assert np.all(G[:, :q] != 0) and np.all(G[:, q:] == 0)
    assert not bool(state.overflow)
    assert G.dtype == state.sigma2.dtype == state.X.dtype == np.float32


@pytest.mark.parametrize("rank,q", [(2, 1), (50, 49), (51, 50), (56, 50)])
def test_rank_rule_independent_of_capacity(rank, q):
    d = np.arange(rank, 0, -1, dtype=np.float32)
    Y = np.diag(d)
    G, s2 = ppca_seeds(Y, 60)
    assert np.count_nonzero(G.any(axis=0)) == q
    v = np.mean(d[q:]**2) / rank
    np.testing.assert_allclose(s2, v, rtol=2e-6)
    expected = np.zeros(rank)
    expected[:q] = d[:q]**2 / rank - v
    np.testing.assert_allclose(G @ G.T, np.diag(expected), rtol=2e-6, atol=1e-7)


def test_rank_uses_input_precision_but_noise_includes_discarded_directions():
    tol = 4 * np.finfo(np.float32).eps
    Y = np.diag([1, 3 * tol, tol, tol / 2]).astype(np.float32)
    G, s2 = ppca_seeds(Y, 4)
    assert G[0, 0] != 0 and np.count_nonzero(G) == 1
    np.testing.assert_allclose(s2, (9 + 1 + 0.25) * tol**2 / (4 * 3), rtol=1e-6)


@pytest.mark.parametrize("options", [
    SamplerOptions(), SamplerOptions(per_factor=False, isotropic=True),
    SamplerOptions(sample_loading=False, sample_noise=False),
])
def test_tied_axis_and_precision_branches(options):
    # q = 2 equals capacity. The second eigenvalue equals the noise
    # estimate, leaving just the first factor active.
    Y = np.diag([6, 3, 3]).astype(np.float32)
    Z, G, X, s2, precision, overflow = ppca_initialization(
        jax.random.PRNGKey(10), Y, None, 2, _hyper(), options
    )
    assert not bool(overflow)
    np.testing.assert_array_equal(Z, [[True, False], [False, False], [False, False]])
    np.testing.assert_array_equal(X[1], 0)
    np.testing.assert_allclose(G @ G.T, np.diag([9, 0, 0]), rtol=1e-6)
    np.testing.assert_allclose(s2, 3 if options.sample_noise else 0.2)
    expected = 2.5 / (3 + 0.5 * 9)
    if not options.sample_loading:
        expected = [4, 4]
    elif options.per_factor:
        expected = [expected, 1]
    np.testing.assert_allclose(precision, expected, rtol=1e-6)


def test_ppca_rejects_mask_before_svd_at_all_entry_points(monkeypatch):
    Y = np.eye(4, dtype=np.float32)
    mask = np.ones_like(Y, dtype=bool)
    mask[0, 1] = False
    monkeypatch.setattr(np.linalg, "svd", lambda *a, **kw: pytest.fail("unexpected SVD"))
    with pytest.raises(ValueError, match="complete data"):
        GibbsNSFA(5, init="ppca").fit(Y, observed_mask=mask)
    with pytest.raises(ValueError, match="complete data"):
        GS_NSFA(Y, 5, init="ppca", observed_mask=mask)
    with pytest.raises(ValueError, match="complete data"):
        initialize_state(
            jax.random.PRNGKey(5), Y.T, mask.T, 5, 1.0, _hyper(),
            SamplerOptions(has_missing=False), init="ppca",
        )


def test_ppca_input_errors_and_score_solver_floor():
    Y = np.diag([8, 4, 2]).astype(np.float32)
    with pytest.raises(ValueError, match="max_factors"):
        GS_NSFA(Y, 1, init="ppca")
    with pytest.raises(ValueError, match="rank"):
        GS_NSFA(np.ones_like(Y), 5, init="ppca")
    with pytest.raises(ValueError, match="noise variance"):
        GS_NSFA(Y, 5, init="ppca", sample_noise=False, fixed_noise_precision=1e21)
    for scale in (1e-15, 1e20):
        with pytest.raises(ValueError, match="noise variance"):
            GS_NSFA(scale * Y, 5, init="ppca")
    boundary = np.diag([4, 2]).astype(np.float32) * 2.0**-32
    _, s2 = ppca_seeds(boundary, 1)
    np.testing.assert_array_equal(s2, np.sqrt(np.finfo(np.float32).tiny))


def test_ppca_reproducible_chain_and_centering():
    Y = np.random.default_rng(11).normal(size=(14, 7)) + np.arange(7)
    kwargs = dict(max_factors=16, init="ppca", n_iter=12, burn_in=4,
                  thin=2, seed=2025, verbose=False)
    model = GibbsNSFA(**kwargs).fit(Y)
    out = GS_NSFA(Y - Y.mean(axis=0), observed_mask=np.ones_like(Y, bool), **kwargs)
    assert model.raw_output_["K_init"] == out["K_init"] == 6
    assert model.G_samples_.shape == (4, 7, 16)
    for name in ("G", "Z", "sigma2", "K_trace", "K_burn_trace", "X_last"):
        np.testing.assert_array_equal(model.raw_output_[name], out[name])
        assert np.isfinite(out[name]).all()
    assert (out["sigma2"] > 0).all()
    np.testing.assert_array_equal(out["X_last"][~out["Z_last"].any(axis=0)], 0)
