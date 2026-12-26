"""The Section 6.1 timer counts synchronized scans, including burn-in."""

from importlib import import_module
from types import SimpleNamespace

import numpy as np

from NSFA_JAX import GibbsNSFA

driver = import_module("NSFA_JAX.GS_NSFA")


def test_chunk_timer_excludes_input_wait_but_includes_output_wait(monkeypatch):
    clock = 0.0
    inputs = (object(), object())
    outputs = (object(), object())

    def wait(tree):
        nonlocal clock
        clock += 100.0 if tree == inputs else 5.0
        return tree

    def dispatch(*args):
        nonlocal clock
        assert args == inputs and clock == 100.0
        clock += 2.0
        return outputs

    monkeypatch.setattr(driver, "time", SimpleNamespace(perf_counter=lambda: clock))
    monkeypatch.setattr(driver, "jax", SimpleNamespace(block_until_ready=wait))
    result, elapsed = driver._timed_chunk(dispatch, *inputs)
    assert result == outputs
    assert elapsed == 7.0


def test_estimator_sums_all_compiled_chunks_and_reuses_executables(monkeypatch):
    monkeypatch.setattr(driver, "_CHUNK", 3)
    timed_chunk = driver._timed_chunk
    calls = []
    durations = []

    def record(run, *args):
        result, elapsed = timed_chunk(run, *args)
        calls.append(run)
        durations.append(elapsed)
        return result, elapsed

    monkeypatch.setattr(driver, "_timed_chunk", record)
    model = GibbsNSFA(
        16, n_iter=12, burn_in=6, thin=3, seed=12, verbose=False,
        init="gaussian", gaussian_k=2,
    ).fit(np.random.default_rng(43).standard_normal((10, 8)))
    assert len(calls) == 4
    assert calls[0] is calls[1] and calls[2] is calls[3]
    assert calls[0] is not calls[2]
    pure = model.timings_["pure_sampling_sec"]
    np.testing.assert_allclose(pure, sum(durations))
    assert 0 < pure <= model.timings_["sampling_sec"] == model.runtime_sec_
    assert model.raw_output_["timings"]["pure_sampling_sec"] == pure
