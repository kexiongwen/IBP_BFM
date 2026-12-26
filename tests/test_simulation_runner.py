"""Check Section 6.1 entry points, aggregation and checkpoint compatibility."""

import json
import runpy
import sys
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from simulation_studies import _runner as runner
from simulation_studies import experiment1, experiment2
from simulation_studies._checkpoints import write_json


@pytest.fixture
def fits(monkeypatch, tmp_path):
    """Exercise the real runner and ESS on a tiny, deterministic chain."""
    records = []

    class TinyModel:
        def __init__(self, **options):
            self.options = options

        def fit(self, data):
            assert not jax.config.x64_enabled
            assert jax.config.jax_default_matmul_precision == "highest"
            opts = self.options
            records.append((opts, data))
            draws = (opts["n_iter"] - opts["burn_in"]) // opts["thin"]
            k = opts["max_factors"]
            # No loadings. Off-diagonal covariance traces stay exactly zero.
            noise = np.arange(1, draws + 1, dtype=np.float32)[:, None]
            return SimpleNamespace(
                G_samples_=np.zeros((draws, data.shape[1], k), np.float32),
                sigma2_samples_=np.repeat(noise, data.shape[1], axis=1),
                K_samples_=np.zeros(draws, np.int32),
                alpha_samples_=1 / noise[:, 0],
                raw_output_={"K_init": 50},
                timings_=dict(pure_sampling_sec=1.25, sampling_sec=4.0,
                              compilation_sec=2.5, initialization_sec=0.5),
            )

    def truth():
        return np.zeros((3, 1)), np.ones(3), np.eye(3)

    monkeypatch.setattr(runner, "GibbsNSFA", TinyModel)
    monkeypatch.setattr(experiment1, "P", 3)
    monkeypatch.setattr(experiment2, "P", 3)
    monkeypatch.setattr(experiment1, "build_scenario1_truth", truth)
    monkeypatch.setattr(experiment2, "build_scenario2_truth", truth)
    monkeypatch.setattr(runner, "RESULTS", tmp_path)
    for key in ("SRSR_MAX_REPS", "SRSR_RESULTS_DIR", "SRSR_ALLOW_CPU"):
        monkeypatch.delenv(key, raising=False)
    return records


@pytest.mark.parametrize("scenario", (1, 2))
@pytest.mark.parametrize("init", ("ppca", "standard_normal"))
def test_all_entry_points(fits, tmp_path, monkeypatch, scenario, init):
    name = f"experiment{scenario}_{init}_ibp"
    monkeypatch.setattr(sys, "argv", [name, "--smoke"])
    with jax.enable_x64(True), jax.default_matmul_precision("default"):
        runpy.run_module("simulation_studies.run_" + name, run_name="__main__")
        assert jax.config.x64_enabled
        assert jax.config.jax_default_matmul_precision == "default"
    options, X = fits[0]
    assert len(fits) == 1 and X.shape == (100, 3)
    assert options["seed"] == 908163775 and options["center"] is False
    assert options["b_noise"] == 0.3 and options["a_noise"] == 1
    assert options["alpha"] == options["e_alpha"] == options["f_alpha"] == 1
    assert options["sample_alpha"] is True
    assert options["sample_loading"] and options["per_factor"]
    if init == "ppca":
        assert options["init"] == "ppca" and "init_seed" not in options
    else:
        assert options["init"] == "gaussian" and options["gaussian_k"] == 50
        assert options["init_seed"] == 265146708
    directory = tmp_path / "smoke" / name
    saved = json.loads((directory / "summary.json").read_text())
    assert saved.get("truth_seed") == (12 if scenario == 2 else None)
    assert not saved["paper_run_complete"]
    assert saved["init_method"] == init and saved["scenario"] == scenario
    result = saved["summary"]
    assert result["sampling_sec_mean"] == 1.25
    assert result["relative_covariance_error_mean"] == pytest.approx(9.5)
    assert result["ess_zero_count"] == dict(total=3, valid=0, undefined=3)
    assert result["ess_nonzero_count"] == dict(total=3, valid=3, undefined=0)
    assert all(v is None for v in result["ess_zero_mean"].values())
    assert all(np.isfinite(v) for v in result["ess_nonzero_mean"].values())


def test_resume_compatible_prefix_and_skip_cached_fits(fits, tmp_path):
    first = runner.run(1, "standard_normal", tmp_path, smoke=True)
    assert len(fits) == 1
    assert runner.run(1, "standard_normal", tmp_path, smoke=True) == first
    assert len(fits) == 1
    two = runner.run(1, "standard_normal", tmp_path, max_reps=2, smoke=True)
    assert two["n_replications"] == 2
    assert [opts["seed"] for opts, _ in fits] == experiment1.load_seeds()[:2]
    assert [opts["init_seed"] for opts, _ in fits] == [265146708, 1083799392]
    # Simulate a crash between writing a new checkpoint and its summary.
    write_json(tmp_path / "summary.json", first)
    assert runner.run(1, "standard_normal", tmp_path, smoke=True) == two
    assert len(fits) == 2


def test_resume_rejects_mixed_or_broken_runs(fits, tmp_path):
    runner.run(2, "standard_normal", tmp_path, smoke=True)
    checkpoint = tmp_path / "checkpoint.json"
    summary = tmp_path / "summary.json"
    original = {path: path.read_bytes() for path in (checkpoint, summary)}
    for path in original:
        for field, key, value in [
            ("device", "device_kind", "other"),
            ("hyperparameters", "sample_alpha", False),
            ("hyperparameters", "max_factors", 256),
        ]:
            state = json.loads(original[path])
            state[field][key] = value
            write_json(path, state)
            snapshot = path.read_bytes()
            with pytest.raises(ValueError, match=path.name):
                runner.run(2, "standard_normal", tmp_path, smoke=True)
            assert path.read_bytes() == snapshot
            path.write_bytes(original[path])
    for key in ("init_seed", "seed", "sampling_sec", "n_draws", "dtype", "ess_zero_count"):
        state = json.loads(original[checkpoint])
        del state["replications"]["0"][key]
        write_json(checkpoint, state)
        with pytest.raises(ValueError, match="checkpoint"):
            runner.run(2, "standard_normal", tmp_path, max_reps=2, smoke=True)
    checkpoint.write_bytes(original[checkpoint])
    with pytest.raises(ValueError, match="checkpoint"):
        runner.run(2, "standard_normal", tmp_path, allow_cpu=True, max_reps=1)
    assert len(fits) == 1
    assert all(path.read_bytes() == content for path, content in original.items())


def test_paper_defaults_and_replication_statistics():
    assert len(experiment1.load_seeds()) == 50
    for init in ("ppca", "standard_normal"):
        options = runner.model_options(init)
        assert options["max_factors"] == 128
        assert (options["n_iter"], options["burn_in"], options["thin"]) == (20000, 10000, 10)
    records = []
    for value, count in ((1, 12), (3, 8)):
        row = dict(relative_covariance_error=value / 10, sampling_sec=value)
        for key in runner.PARTITIONS:
            row[key] = dict.fromkeys(runner.ESS.ESS_SUMMARY_KEYS, value)
            row[key + "_count"] = dict(total=12, valid=count, undefined=12-count)
        records.append(row)
    summary = runner.average_metrics(records)
    assert summary["sampling_sec_sd"] == pytest.approx(np.sqrt(2))
    assert summary["relative_covariance_error_mean"] == pytest.approx(0.2)
    assert summary["relative_covariance_error_sd"] == pytest.approx(np.sqrt(0.02))
    for key in runner.PARTITIONS:
        assert set(summary[key + "_mean"].values()) == {2}
        assert summary[key + "_count"] == dict(total=24, valid=20, undefined=4)
