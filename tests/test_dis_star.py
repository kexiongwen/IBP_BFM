"""Paired IBP covariance comparisons using synthetic draws and real study checkpoints."""

import json
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from simulation_studies import _runner, experiment1, experiment2
from simulation_studies import run_dis_star as dis


@pytest.fixture
def study(tmp_path, monkeypatch):
    history, output = tmp_path / "history", tmp_path / "out"
    seeds, init_seeds = [13, 17], [23, 29]
    truth = np.diag([6., 8.])
    state = SimpleNamespace(calls=[], interrupt=False, drift=0.)
    monkeypatch.setattr(experiment1, "N_REPLICATIONS", len(seeds))
    monkeypatch.setattr(experiment1, "load_seeds", lambda: seeds)
    monkeypatch.setattr(experiment1, "load_init_seeds", lambda data_seeds: init_seeds)

    def model(**options):
        def fit(X):
            assert not jax.config.x64_enabled
            assert jax.config.jax_default_matmul_precision == "highest"
            i = seeds.index(options["seed"])
            ppca = options["init"] == "ppca"
            if not ppca and state.interrupt:
                raise KeyboardInterrupt
            state.calls.append((options, X.copy()))
            # Opposite signs give zero average loadings but nonzero mean Gram matrices.
            cross = 0 if ppca else i + 1
            delta = float(ppca) + (state.drift if ppca and i == 0 else 0.)
            sigma = truth + np.array([[0., cross], [cross, delta]])
            G = np.zeros((1000, 2, 128), dtype=np.float32)
            G[:, 0, 0] = 1
            G[:, 1, 0] = cross
            G[1::2] *= -1
            noise = np.diag(sigma) - np.sum(G[0] ** 2, axis=1)
            noise = np.tile(noise, (1000, 1)).astype(np.float32)
            noise[::2] += 0.25
            noise[1::2] -= 0.25
            return SimpleNamespace(
                G_samples_=G, sigma2_samples_=noise, Sigma_mean_=sigma,
                K_samples_=np.ones(1000, np.int32), alpha_samples_=np.ones(1000, np.float32),
                raw_output_={"K_init": 50},
                timings_=dict(pure_sampling_sec=1., sampling_sec=2.,
                              compilation_sec=0.5, initialization_sec=0.25),
            )
        return SimpleNamespace(fit=fit)

    monkeypatch.setattr(_runner, "GibbsNSFA", model)
    for scenario, ex in enumerate((experiment1, experiment2), 1):
        monkeypatch.setattr(ex, "N", 3)
        monkeypatch.setattr(ex, "P", 2)
        monkeypatch.setattr(ex, f"build_scenario{scenario}_truth", lambda: (None, None, truth))
        monkeypatch.setattr(ex, "generate_dataset", lambda seed, b, w, n=3, s=scenario:
                            np.tile([float(seed), s], (n, 1)))
        for init in ("ppca", "standard_normal"):
            folder = history / f"experiment{scenario}_{init}_ibp"
            _runner.run(scenario, init, results_dir=folder, allow_cpu=True)
    state.calls.clear()
    state.options = dict(history_dir=history, output_dir=output, allow_cpu=True)
    state.folder = output / "experiment1_ibp"
    return state


def test_both_scenarios_check_only_and_paired_statistics(study):
    history = study.options["history_dir"]
    original = {p: p.read_bytes() for p in history.rglob("*.json")}
    dis.run(**study.options, check_only=True)
    assert not study.calls and not study.options["output_dir"].exists()
    with jax.enable_x64(True), jax.default_matmul_precision("default"):
        dis.run(**study.options)
    assert len(study.calls) == 8
    # Count the off-diagonal difference twice. The population norm is 10.
    target = np.sqrt([3., 9.]) / 10
    for scenario in (1, 2):
        folder = study.options["output_dir"] / f"experiment{scenario}_ibp"
        summary = json.loads((folder / "summary.json").read_text())
        assert summary["dis_star_mean"] == pytest.approx(target.mean())
        assert summary["dis_star_sd"] == pytest.approx(target.std(ddof=1))
        assert summary["re_checks"] == 4 and summary["re_mismatches"] == 0
        assert summary["max_abs_re_diff"] == pytest.approx(0.)
        pairs = json.loads((folder / "checkpoint.json").read_text())["replications"]
        np.testing.assert_allclose([r["dis_star"] for r in pairs], target)
        assert [r["seed"] for r in pairs] == [13, 17]
        assert [r["init_seed"] for r in pairs] == [23, 29]
        for i, pair in enumerate(pairs):
            assert pair["ppca"]["relative_covariance_error"] == pytest.approx(0.1)
            normal = pair["standard_normal"]["relative_covariance_error"]
            assert normal == pytest.approx(np.sqrt(2) * (i + 1) / 10)
            for j, init in enumerate(("ppca", "standard_normal")):
                opts, X = study.calls[4 * (scenario - 1) + 2 * i + j]
                expected = dict(_runner.model_options(init), seed=pair["seed"])
                if j:
                    expected["init_seed"] = pair["init_seed"]
                assert opts == expected
                np.testing.assert_array_equal(X, np.tile([pair["seed"], scenario], (3, 1)))
    assert {p: p.read_bytes() for p in history.rglob("*") if p.is_file()} == original


def test_interrupt_after_ppca_then_resume_prefix_and_rebuild(study, monkeypatch):
    options = dict(study.options, scenario=1)
    pending = study.folder / "ppca_pending.npz"
    summary = study.folder / "summary.json"
    study.interrupt = True
    with pytest.raises(KeyboardInterrupt):
        dis.run(**options)
    assert pending.is_file() and len(study.calls) == 1
    study.interrupt = False
    saved = pending.read_bytes()
    with monkeypatch.context() as m:
        m.setattr(experiment1, "generate_dataset", lambda *args: np.zeros((3, 2)))
        with pytest.raises(ValueError, match="dataset"):
            dis.run(**options)
    assert pending.read_bytes() == saved and len(study.calls) == 1
    dis.run(**options, max_reps=1)
    assert not pending.exists() and not summary.exists()
    assert [opts["init"] for opts, _ in study.calls] == ["ppca", "gaussian"]
    dis.run(**options)
    assert [opts["seed"] for opts, _ in study.calls] == [13, 13, 17, 17]
    complete = summary.read_bytes()
    dis.run(**options, max_reps=1)
    assert summary.read_bytes() == complete
    summary.unlink()
    dis.run(**options)
    assert summary.read_bytes() == complete and len(study.calls) == 4


def test_re_difference_is_reported(study):
    study.drift = 3.
    dis.run(**study.options, scenario=1)
    summary = json.loads((study.folder / "summary.json").read_text())
    assert summary["re_mismatches"] == 1
    assert summary["max_abs_re_diff"] == pytest.approx(0.3)


def test_fresh_study_leaves_history_comparisons_undefined(study):
    output = study.options["output_dir"]
    dis.run(output_dir=output, scenario=2, allow_cpu=True, no_history=True)
    summary = json.loads((output / "experiment2_ibp" / "summary.json").read_text())
    assert summary["re_checks"] == 0
    assert summary["re_mismatches"] is None and summary["max_abs_re_diff"] is None
    assert summary["dis_star_mean"] == pytest.approx((np.sqrt(3) + 3) / 20)


@pytest.mark.parametrize("fault", ["seed", "init_seed", "truth_seed", "config", "missing"])
def test_reject_invalid_history_before_any_fit(study, fault):
    path = study.options["history_dir"] / "experiment2_standard_normal_ibp" / "checkpoint.json"
    data = json.loads(path.read_text())
    if fault == "config":
        data["hyperparameters"]["b_noise"] = 1.
    elif fault == "truth_seed":
        data["truth_seed"] = 99
    elif fault == "missing":
        del data["replications"]["1"]
    else:
        data["replications"]["1"][fault] = 99
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        dis.run(**study.options, max_reps=1)
    assert not study.calls and not study.options["output_dir"].exists()


def test_preflight_does_not_overwrite_history_or_allow_too_few_slots(study):
    history = study.options["history_dir"]
    with pytest.raises(ValueError, match="outside"):
        dis.run(history, history, allow_cpu=True)
    with pytest.raises(ValueError, match="max-factors"):
        dis.main(["--no-history", "--check-only", "--max-factors", "49"])
    assert not study.calls and not (history / "experiment1_ibp").exists()


def test_resume_rejects_environment_change_or_damaged_pair(study, monkeypatch):
    opts = dict(study.options, scenario=1)
    dis.run(**opts, max_reps=1)
    checkpoint = study.folder / "checkpoint.json"
    original = checkpoint.read_bytes()
    with monkeypatch.context() as m:
        m.setattr(jax, "__version__", "changed")
        with pytest.raises(ValueError, match="Environment changed"):
            dis.run(**opts)
    assert checkpoint.read_bytes() == original
    damaged = json.loads(original)
    damaged["replications"][0]["dis_star"] = 0.
    checkpoint.write_text(json.dumps(damaged))
    with pytest.raises(ValueError, match="checkpoint.json"):
        dis.run(**opts, check_only=True)
    assert len(study.calls) == 2


def test_corrupt_pending_does_not_start_normal_fit(study):
    opts = dict(study.options, scenario=2)
    study.interrupt = True
    with pytest.raises(KeyboardInterrupt):
        dis.run(**opts)
    path = study.options["output_dir"] / "experiment2_ibp" / "ppca_pending.npz"
    with np.load(path, allow_pickle=False) as pending:
        saved = dict(pending)
    saved["sigma"][0, 1] += 1.
    np.savez(path, **saved)
    with pytest.raises(ValueError, match="Invalid PPCA"):
        dis.run(**opts, check_only=True)
    assert path.exists() and len(study.calls) == 1
