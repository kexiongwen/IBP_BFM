"""Standalone checks against the SRSR_GS 5f42109 simulation design."""

from hashlib import sha256

import jax
import numpy as np
import pytest

from NSFA_JAX.GS_NSFA import Hyperparameters, SamplerOptions, initialize_state
from simulation_studies import experiment1 as ex1, experiment2 as ex2


def test_reference_seed_order_and_pairing():
    data = ex1.load_seeds()
    init = ex1.load_init_seeds(data_seeds=data)
    assert len(data) == len(init) == 50
    assert len(set(data + init)) == 100
    assert all(type(s) is int for s in data + init)
    # Canonical line endings let this check survive Git CRLF conversion.
    for values, digest in [
        (data, "228b3730762d04ed5b94f01b0647f03caaf837d496831b29b680168835434b16"),
        (init, "3f3f9087a8b5b033a527f4bfb527fe410a81f736725cf93e50635e1ebdcb8399"),
    ]:
        assert sha256("".join(f"{s}\n" for s in values).encode()).hexdigest() == digest
    with pytest.raises(ValueError, match="disjoint"):
        ex1.load_init_seeds(data_seeds=data[:-1] + [init[-1]])


@pytest.mark.parametrize("seeds", [range(49), [1] * 50, range(-1, 49), [*range(49), 2**32]])
def test_invalid_seed_files(tmp_path, monkeypatch, seeds):
    path = tmp_path / "seed.txt"
    path.write_text("\n".join(map(str, seeds)))
    monkeypatch.setattr(ex1, "SEED_PATH", path)
    with pytest.raises(ValueError):
        ex1.load_seeds()


@pytest.mark.parametrize("scenario, build, p, reference", [
    (ex1, ex1.build_scenario1_truth, 1956,
     [0.0729617982689434, -2.2911026955775062, -0.7491443027096962]),
    (ex2, ex2.build_scenario2_truth, 1000,
     [0.037849952955984506, 0.8170966770674242, 0.7723940751648135]),
])
def test_truth_and_first_dataset(scenario, build, p, reference):
    assert (scenario.N, scenario.P, scenario.K_TRUE) == (100, p, 5)
    B, omega, covariance = build()
    assert B.shape == (p, 5) and omega.shape == (p,) and covariance.shape == (p, p)
    if scenario is ex1:
        offset = np.arange(p)[:, None] - 364 * np.arange(5)
        np.testing.assert_array_equal(B, (offset >= 0) & (offset < 500))
        np.testing.assert_array_equal(omega, 1.0)
    else:
        assert ex2.TRUTH_SEED == 12
        np.testing.assert_array_equal(np.count_nonzero(B, axis=0), [364, 363, 351, 334, 331])
        assert np.all((B >= 0) & (B < 1)) and np.all((omega >= 0.1) & (omega < 1))
    np.testing.assert_allclose(np.diag(covariance), (B**2).sum(1) + omega)
    np.testing.assert_allclose(covariance[::2, 1::2], B[::2] @ B[1::2].T)

    X = scenario.generate_dataset(908163775, B, omega)
    assert X.shape == (100, p)
    assert X.dtype == covariance.dtype == B.dtype == omega.dtype == np.float64
    np.testing.assert_allclose(X[[0, 50, 99], [0, 300, -1]], reference, rtol=1e-12)
    rng = np.random.default_rng(2017213503)
    factors = rng.standard_normal((3, 5))
    noise = rng.normal(scale=np.sqrt(omega), size=(3, p))
    other = scenario.generate_dataset(2017213503, B, omega, n=3)
    np.testing.assert_allclose(other, factors @ B.T + noise, atol=1e-14)


@pytest.mark.parametrize("scenario, build", [
    (ex1, ex1.build_scenario1_truth), (ex2, ex2.build_scenario2_truth),
])
def test_simulation_loading_and_noise_starts(scenario, build):
    seeds = ex1.load_seeds()
    init_seed = ex1.load_init_seeds(data_seeds=seeds)[0]
    B, omega, _ = build()
    X = scenario.generate_dataset(seeds[0], B, omega).astype(np.float32)
    key = jax.random.split(jax.random.PRNGKey(seeds[0]))[1]
    hyper = Hyperparameters(**dict.fromkeys(Hyperparameters._fields, np.float32(1)))
    for method in ("gaussian", "ppca"):
        state = initialize_state(
            key, X.T, None, 128, 1.0, hyper, SamplerOptions(has_missing=False),
            init=method, gaussian_k=50, init_seed=init_seed,
        )
        G = np.asarray(state.G)
        assert G.dtype == state.sigma2.dtype == np.float32
        assert np.count_nonzero(G.any(axis=0)) == 50
        np.testing.assert_array_equal(G[:, 50:], 0)
        if method == "gaussian":
            expected = np.random.default_rng(init_seed).standard_normal((scenario.P, 50))
            np.testing.assert_array_equal(G[:, :50], expected.astype(np.float32))
            np.testing.assert_array_equal(state.sigma2, 1)
        else:
            # Independent dual eigensystem of uncentered data, up to axis signs.
            A = X.astype(np.float64)
            values, vectors = np.linalg.eigh(A @ A.T / scenario.N)
            v = values[:-50].sum() / (scenario.P - 50)
            top = values[-50:][::-1]
            left = vectors[:, -50:][:, ::-1]
            axes = (A.T @ left) / np.sqrt(scenario.N * top)
            expected = axes * np.sqrt(top - v)
            signs = np.sign((expected * G[:, :50]).sum(axis=0))
            np.testing.assert_allclose(G[:, :50] * signs, expected, rtol=2e-6, atol=1e-7)
            np.testing.assert_allclose(state.sigma2, v, rtol=2e-6)
