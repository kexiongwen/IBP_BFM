# SPDX-License-Identifier: GPL-2.0-only
"""Compute Section 6.1 Dis* for IBP, following SRSR_GS/simulation_studies/run_dis_star.py.

    python simulation_studies/run_dis_star.py --check-only
    python simulation_studies/run_dis_star.py --scenario 1 --max-reps 1
    python simulation_studies/run_dis_star.py

Each pair refits PPCA and standard normal starts on the same dataset and records
covariance ESS, recovery error and pure sampling time for each chain. Existing
benchmark checkpoints are read-only references for checking recovery errors.
Run only one writer per scenario and reuse the output directory to resume.
"""

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import jax
import jaxlib
import numpy as np

if "__file__" in globals():
    SIM_DIR = Path(__file__).resolve().parent
else:  # Colab exec -f
    SIM_DIR = Path.cwd().resolve()
    if SIM_DIR.name != "simulation_studies":
        SIM_DIR /= "simulation_studies"
if not globals().get("__package__"):
    sys.path.insert(0, str(SIM_DIR.parent))

import NSFA_JAX
from simulation_studies import _runner
from simulation_studies._checkpoints import load_replications, validate_metrics, write_json

HISTORY_DIR = SIM_DIR / "results"
OUTPUT_DIR = SIM_DIR / "dis_star_results"
STARTS = ("ppca", "standard_normal")
# The original JAX tiles and Sigma_mean_ accumulate in different float64 orders.
RE_ATOL, RE_RTOL = 1e-10, 1e-8


def _digest(payload):
    data = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def _array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def _history(folder, expected, total):
    """Verify the original run on disk without requiring its GPU here."""
    path = folder / "checkpoint.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Check --history-dir or use --no-history.")
    saved = json.loads(path.read_text(encoding="utf-8"))
    device = saved.get("device") if isinstance(saved, dict) else None
    if (not isinstance(device, dict) or device.get("matmul_precision") != "highest"
            or not all(device.get(k) for k in ("platform", "device_kind", "jax_version", "numpy_version"))):
        raise ValueError(f"Invalid historical device settings in {path}")
    records = load_replications(folder, dict(expected, device=device))
    if len(records) < total:
        raise ValueError(f"Expected {total} completed replications in {path}")
    errors = [records[str(i)]["relative_covariance_error"] for i in range(total)]
    if any(type(e) not in (int, float) for e in errors):
        raise ValueError(f"Invalid historical RE in {path}")
    return errors, device


def _study(scenario, history, *, smoke, max_factors):
    package = Path(NSFA_JAX.__file__).resolve().parent
    if (package != (SIM_DIR.parent / "NSFA_JAX").resolve()
            or Path(_runner.__file__).resolve().parent != SIM_DIR):
        raise ImportError("Start a fresh process using NSFA_JAX and simulation_studies in this checkout.")
    models = {start: _runner.model_options(start, smoke=smoke, max_factors=max_factors)
              for start in STARTS}
    initial_k = models["standard_normal"]["gaussian_k"]
    if type(max_factors) is not int or max_factors < initial_k:
        raise ValueError(f"--max-factors must accommodate the {initial_k} initial Gaussian factors")
    configs = {start: _runner.study_config(scenario, start, models[start], smoke=smoke)
               for start in STARTS}
    design = configs["standard_normal"]
    seeds, init_seeds = design["data_seeds"], design["init_seeds"]
    if configs["ppca"]["data_seeds"] != seeds:
        raise ValueError("The two initializations must use the same dataset seeds")
    total = 1 if smoke else len(seeds)
    reference, devices = {}, {}
    if history is not None:
        for start in STARTS:
            folder = history / f"experiment{scenario}_{start}_ibp"
            reference[start], devices[start] = _history(folder, configs[start], total)

    # Scenario 2 imports the seed loaders and dataset generator from experiment1.
    sources = [SIM_DIR / name for name in ("experiment1.py", "_runner.py", "ESS.py",
                                            "_checkpoints.py", "run_dis_star.py")]
    if scenario == 2:
        sources.append(SIM_DIR / "experiment2.py")
    sources.extend(sorted(package.glob("*.py")))
    return dict(
        version=2, scenario=scenario, sampler_key="ibp", smoke=smoke, timing=design["timing"],
        n=design["n"], p=design["p"], truth_seed=design.get("truth_seed"),
        models=models, seeds=seeds[:total], init_seeds=init_seeds[:total],
        ppca_q_rule=configs["ppca"]["ppca_q_rule"], dtype="float32",
        historical_re=reference, historical_devices=devices, re_atol=RE_ATOL, re_rtol=RE_RTOL,
        source_sha256=hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest(),
    )


@dataclass
class _Fit:
    sigma: np.ndarray
    metrics: dict


def _validate_metrics(metrics, config, start):
    options = dict(config["models"][start], dtype=config["dtype"])
    validate_metrics(metrics, dict(p=config["p"], hyperparameters=options))


def _fit(config, i, start, data, plan, truth, norm):
    """Keep only the float64 covariance mean and chain summaries between fits."""
    init_seed = config["init_seeds"][i] if start == "standard_normal" else None
    model = _runner.fit_model(data, config["seeds"][i], init_seed, config["models"][start])
    sigma = model.Sigma_mean_
    if (sigma.dtype != np.float64 or sigma.shape != (config["p"], config["p"])
            or not np.isfinite(sigma).all()):
        raise ValueError(f"Invalid covariance for replication {i}, {start}")
    # Use the same covariance mean for Dis* and RE, and the retained draws for ESS.
    metrics = _runner.covariance_metrics(model, plan, include_error=False)
    refs = config["historical_re"].get(start)
    metrics.update(_compare_re(sigma, truth, norm, refs[i] if refs is not None else None))
    _validate_metrics(metrics, config, start)
    return _Fit(sigma, metrics)


def _distance(left, right, truth_norm):
    return float(np.linalg.norm(left - right, ord="fro") / truth_norm)


def _compare_re(sigma, truth, truth_norm, reference):
    error = _distance(sigma, truth, truth_norm)
    diff = abs(error - reference) if reference is not None else None
    return dict(relative_covariance_error=error, historical_re=reference, abs_diff=diff,
                matches=None if diff is None else diff <= RE_ATOL + RE_RTOL * reference)


@dataclass
class _Job:
    folder: Path
    config: dict
    limit: int
    pairs: list[dict] = field(default_factory=list)
    environment: dict | None = None
    pending: tuple[_Fit, np.ndarray] | None = None

    @property
    def needs_fit(self):
        return len(self.pairs) < self.limit

    @property
    def run_id(self):
        return _digest(dict(config=self.config, environment=self.environment))

    def summary(self):
        values = [pair["dis_star"] for pair in self.pairs]
        checks = [pair[start] for pair in self.pairs for start in STARTS
                  if pair[start]["matches"] is not None]
        summaries = {start: _runner.average_metrics([pair[start] for pair in self.pairs])
                     for start in STARTS}
        return dict(scenario=self.config["scenario"], sampler_key="ibp", smoke=self.config["smoke"],
                    n_replications=len(values), dis_star_mean=float(np.mean(values)),
                    dis_star_sd=float(np.std(values, ddof=1)) if len(values) > 1 else None,
                    re_checks=len(checks),
                    re_mismatches=sum(not c["matches"] for c in checks) if checks else None,
                    max_abs_re_diff=max((c["abs_diff"] for c in checks), default=None),
                    **summaries)

    def save(self):
        payload = dict(config=self.config, environment=self.environment, replications=self.pairs)
        write_json(self.folder / "checkpoint.json", dict(payload, checksum=_digest(payload)))


def _save_pending(path, job, index, data_hash, ppca):
    meta = dict(run_id=job.run_id, rep_index=index, data_hash=data_hash,
                sigma_hash=_array_hash(ppca.sigma), metrics=ppca.metrics)
    with NamedTemporaryFile("wb", dir=path.parent, suffix=".tmp", delete_on_close=False) as f:
        np.savez(f, metadata=json.dumps(meta), checksum=_digest(meta), sigma=ppca.sigma)
        f.close()
        Path(f.name).replace(path)


def _truth(scenario):
    experiment = _runner.SCENARIOS[scenario]
    return getattr(experiment, f"build_scenario{scenario}_truth")()


def _load_pending(path, job):
    """Validate the half-pair and regenerate the same dataset before any refits."""
    config, count = job.config, len(job.pairs)
    try:
        with np.load(path, allow_pickle=False) as saved:
            meta = json.loads(saved["metadata"].item())
            index, sigma, p = meta["rep_index"], saved["sigma"], config["p"]
            if (saved["checksum"].item() != _digest(meta) or meta["run_id"] != job.run_id
                    or type(index) is not int or index not in (count - 1, count)
                    or not 0 <= index < len(config["seeds"]) or sigma.dtype != np.float64
                    or sigma.shape != (p, p) or not np.isfinite(sigma).all()
                    or meta["sigma_hash"] != _array_hash(sigma)):
                raise ValueError("Wrong configuration, index or covariance")
            data_hash = meta["data_hash"]
            _validate_metrics(meta["metrics"], config, "ppca")
    except (BadZipFile, EOFError, KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"Invalid PPCA checkpoint {path}: {exc}") from exc
    if index < count:  # Pair was committed just before the old file could be removed.
        return None
    scenario = config["scenario"]
    b, omega, _ = _truth(scenario)
    data = _runner.SCENARIOS[scenario].generate_dataset(config["seeds"][index], b, omega)
    if _array_hash(data) != data_hash:
        raise ValueError(f"Regenerated dataset differs from {path}")
    return _Fit(sigma, meta["metrics"]), data


def _read_progress(job):
    checkpoint = job.folder / "checkpoint.json"
    if not checkpoint.exists():
        if job.folder.exists() and any(p.name != ".DS_Store" and p.suffix != ".tmp"
                                       for p in job.folder.iterdir()):
            raise ValueError(f"Missing {checkpoint} in nonempty directory")
        return
    state = json.loads(checkpoint.read_text(encoding="utf-8"))
    if (not isinstance(state, dict) or state.pop("checksum", None) != _digest(state)
            or state.get("config") != job.config):
        raise ValueError(f"Incompatible or damaged {checkpoint}. Use another --output-dir.")
    job.environment, job.pairs = state["environment"], state["replications"]
    total = len(job.config["seeds"])
    if len(job.pairs) > total or any(r["rep_index"] != i or r["seed"] != job.config["seeds"][i]
                                     or r["init_seed"] != job.config["init_seeds"][i]
                                     for i, r in enumerate(job.pairs)):
        raise ValueError(f"Incorrect replication order in {checkpoint}")
    for pair in job.pairs:
        for start in STARTS:
            try:
                _validate_metrics(pair[start], job.config, start)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid {start} metrics in {checkpoint}") from exc
    pending = job.folder / "ppca_pending.npz"
    if pending.exists():
        job.pending = _load_pending(pending, job)
    summary = job.folder / "summary.json"
    if summary.exists() and (len(job.pairs) != total
                             or json.loads(summary.read_text(encoding="utf-8")) != job.summary()):
        raise ValueError(f"Summary disagrees with {checkpoint}")


def _run_group(job):
    config = job.config
    scenario = config["scenario"]
    pending = job.folder / "ppca_pending.npz"
    if not (job.folder / "checkpoint.json").exists():
        job.save()
    if job.pending is None and pending.exists():  # Committed before an interrupted cleanup.
        pending.unlink(missing_ok=True)
    if job.needs_fit:
        b, omega, truth = _truth(scenario)
        norm = float(np.linalg.norm(truth, ord="fro"))
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError("Expected a finite nonzero population covariance")
        plan = _runner.covariance_plan(truth, config["models"]["ppca"])
    for i in range(len(job.pairs), job.limit):
        seed = config["seeds"][i]
        label = f"[{job.folder.name}] {i + 1}/{len(config['seeds'])}"
        if job.pending is None:
            data = _runner.SCENARIOS[scenario].generate_dataset(seed, b, omega)
            data_hash = _array_hash(data)
            print(f"{label} seed={seed} ppca", flush=True)
            ppca = _fit(config, i, "ppca", data, plan, truth, norm)
            _save_pending(pending, job, i, data_hash, ppca)
        else:
            ppca, data = job.pending
            job.pending = None
            print(f"{label} resuming after PPCA", flush=True)
        print(f"{label} standard_normal init_seed={config['init_seeds'][i]}", flush=True)
        normal = _fit(config, i, "standard_normal", data, plan, truth, norm)
        pair = dict(rep_index=i, seed=seed, init_seed=config["init_seeds"][i],
                    dis_star=_distance(ppca.sigma, normal.sigma, norm),
                    ppca=ppca.metrics, standard_normal=normal.metrics)
        for start in STARTS:
            metrics = pair[start]
            if metrics["matches"] is False:
                print(f"{label} WARNING {start} RE differs from history by {metrics['abs_diff']}",
                      flush=True)
        job.pairs.append(pair)
        job.save()
        pending.unlink()
        print(f"{label} Dis*={pair['dis_star']:.8f} | sampling_sec "
              f"ppca={ppca.metrics['sampling_sec']:.2f} "
              f"standard_normal={normal.metrics['sampling_sec']:.2f}", flush=True)

    if len(job.pairs) < len(config["seeds"]):
        return dict(n_completed=len(job.pairs))
    result = job.summary()
    if not (job.folder / "summary.json").exists():
        write_json(job.folder / "summary.json", result)
    paired = {key: value for key, value in result.items() if key not in STARTS}
    print(f"[{job.folder.name}] {paired}", flush=True)
    for start in STARTS:
        print(f"[{job.folder.name}] {start}", flush=True)
        _runner.print_summary(result[start])
    return result


@jax.default_matmul_precision("highest")
def run(history_dir=None, output_dir=OUTPUT_DIR, *, scenario=None, max_reps=None,
        check_only=False, allow_cpu=False, smoke=False, no_history=False,
        max_factors=_runner.DEFAULT_MAX_FACTORS):
    """Validate all selected scenarios before fitting or writing anything."""
    if scenario is not None and (type(scenario) is not int or scenario not in _runner.SCENARIOS):
        raise ValueError("Expected scenario 1 or 2")
    if history_dir is not None and no_history:
        raise ValueError("Choose either --history-dir or --no-history")
    history = Path(history_dir).resolve() if history_dir is not None else HISTORY_DIR
    output = Path(output_dir).resolve()
    if smoke:
        output /= "smoke"
        if history_dir is None:
            history /= "smoke"
    jobs = {}
    selected = _runner.SCENARIOS if scenario is None else (scenario,)
    for s in selected:
        name = f"experiment{s}_ibp"
        folder = (output / name).resolve()
        if folder.is_relative_to(history) or folder.is_relative_to(HISTORY_DIR.resolve()):
            raise ValueError("--output-dir must be outside the historical results directory")
        if any(job.folder == folder for job in jobs.values()):
            raise ValueError("Both scenarios would write to the same directory")
        # A fresh checkout has no benchmark results. Once either start is present,
        # validate both histories unless the caller explicitly opts out.
        available = any((history / f"experiment{s}_{start}_ibp").exists() for start in STARTS)
        compare = not no_history and (history_dir is not None or available)
        config = _study(s, history if compare else None, smoke=smoke, max_factors=max_factors)
        total = len(config["seeds"])
        limit = total if max_reps is None else max_reps
        if type(limit) is not int or not 1 <= limit <= total:
            raise ValueError(f"--max-reps must be between 1 and {total}")
        job = _Job(folder, config, limit)
        jobs[name] = job
        _read_progress(job)
        status = "historical REs validated" if compare else "no historical RE comparison"
        print(f"[{name}] {status}, {len(job.pairs)}/{total} Dis* pairs complete"
              + (", PPCA saved" if job.pending is not None else ""), flush=True)
    if check_only:
        return {name: len(job.pairs) for name, job in jobs.items()}

    if any(job.needs_fit for job in jobs.values()):
        device = _runner.device_info()
        if not (smoke or allow_cpu or device["platform"] == "gpu"):
            raise RuntimeError("Expected GPU. Use --smoke for a short test or --allow-cpu for CPU runs.")
        environment = dict(device, jaxlib_version=jaxlib.__version__,
                           prng_impl=jax.config.jax_default_prng_impl,
                           random_seed_offset=jax.config.jax_random_seed_offset,
                           threefry_partitionable=jax.config.jax_threefry_partitionable)
        for job in jobs.values():
            if job.needs_fit:
                if job.environment is not None and job.environment != environment:
                    raise ValueError(f"Environment changed for {job.folder}. Use another --output-dir.")
                job.environment = environment
                if any(d != device for d in job.config["historical_devices"].values()):
                    print(f"[{job.folder.name}] WARNING device or versions differ from history. "
                          "Review per-chain RE checks.", flush=True)
    return {name: _run_group(job) for name, job in jobs.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    history = parser.add_mutually_exclusive_group()
    history.add_argument("--history-dir", type=Path, help="Require matching original checkpoints here")
    history.add_argument("--no-history", action="store_true", help="Fit without historical RE comparisons")
    parser.add_argument("--output-dir", type=Path, default=os.getenv("SRSR_DIS_STAR_DIR") or OUTPUT_DIR,
                        help="Root for separate Dis* checkpoints (default: dis_star_results)")
    parser.add_argument("--scenario", type=int, choices=(1, 2))
    parser.add_argument("--max-reps", type=int, default=os.getenv("SRSR_MAX_REPS") or None,
                        help="Run the first N pairs per scenario, including completed pairs")
    parser.add_argument("--max-factors", type=int, default=_runner.DEFAULT_MAX_FACTORS,
                        help="Same storage capacity as the IBP runs")
    parser.add_argument("--check-only", action="store_true", help="Check inputs and progress without fitting")
    parser.add_argument("--allow-cpu", action="store_true", default=os.getenv("SRSR_ALLOW_CPU") == "1")
    parser.add_argument("--smoke", action="store_true", help="One pair per scenario using the 60-sweep test")
    if argv is None and "__file__" not in globals():
        argv = []
    return run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
