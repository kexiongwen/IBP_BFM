"""Common driver for the four Section 6.1 IBP benchmarks."""

import argparse
import os
from pathlib import Path

import jax
import numpy as np

from NSFA_JAX import GibbsNSFA
from . import ESS, experiment1, experiment2
from ._checkpoints import PARTITIONS, load_replications, validate_metrics, write_json

RESULTS = Path(__file__).resolve().parent / "results"
PAPER = dict(n_iter=20_000, burn_in=10_000, thin=10)
SMOKE = dict(n_iter=60, burn_in=20, thin=2)
INITIALIZATIONS = {"ppca": "PPCA", "standard_normal": "Standard normal"}
SCENARIOS = {1: experiment1, 2: experiment2}
DEFAULT_MAX_FACTORS = 128


def model_options(init_key, *, smoke=False, max_factors=DEFAULT_MAX_FACTORS):
    """Keep the model identical across starts, apart from the initial state."""
    options = dict(
        max_factors=max_factors, center=False, verbose=False,
        alpha=1.0, sample_alpha=True, e_alpha=1.0, f_alpha=1.0,
        sample_noise=True, a_noise=1.0, b_noise=0.3, isotropic=False, share_noise=False,
        sample_loading=True, per_factor=True, c_loading=1.0, d_loading=1.0,
        learn_loading_scale=False, proposal_pi=0.1, proposal_scale=1.0,
        **(SMOKE if smoke else PAPER),
    )
    if init_key == "standard_normal":
        return dict(options, init="gaussian", gaussian_k=50)
    if init_key == "ppca":
        return dict(options, init="ppca")
    raise ValueError(f"Unknown initialization: {init_key}")


def fit_model(data, seed, init_seed, options):
    """Use the same sampler, seed mapping and precision in both study drivers."""
    kwargs = {} if init_seed is None else {"init_seed": init_seed}
    with jax.enable_x64(False):
        model = GibbsNSFA(**options, seed=seed, **kwargs).fit(data)
    G, sigma2 = model.G_samples_, model.sigma2_samples_
    draws = (options["n_iter"] - options["burn_in"]) // options["thin"]
    if (
        G.shape != (draws, data.shape[1], options["max_factors"])
        or sigma2.shape != G.shape[:2]
        or G.dtype != np.float32
        or sigma2.dtype != np.float32
    ):
        raise RuntimeError("Unexpected IBP draw shape or precision")
    return model


def covariance_plan(truth, options):
    """Prepare the truth partitions once for all chains with this draw schedule."""
    draws = (options["n_iter"] - options["burn_in"]) // options["thin"]
    return ESS.prepare_covariance(truth, draws)


def covariance_metrics(model, plan, *, include_error=True):
    """Use the same ESS partitions and pure scan timing in both study drivers."""
    G, sigma2 = model.G_samples_, model.sigma2_samples_
    metrics = ESS.summarize_replication(G, sigma2, plan, include_error=include_error)
    for key in PARTITIONS:
        if metrics[key + "_count"]["valid"] == 0:
            # A whole group can stay exactly zero under a point-mass prior.
            metrics[key] = dict.fromkeys(ESS.ESS_SUMMARY_KEYS)
    metrics.update(sampling_sec=model.timings_["pure_sampling_sec"],
                   n_draws=len(G), dtype=str(G.dtype))
    return metrics


def _fit_one(data, seed, init_seed, options, plan, truth_norm):
    model = fit_model(data, seed, init_seed, options)
    metrics = covariance_metrics(model, plan)
    timing = model.timings_
    k, alpha = model.K_samples_, model.alpha_samples_
    metrics.update(
        relative_covariance_error=float(metrics.pop("frobenius") / truth_norm),
        compile_sec=timing["compilation_sec"],
        initialization_sec=timing["initialization_sec"],
        runtime_sec=timing["sampling_sec"],
        K_init=model.raw_output_["K_init"], K_min=int(k.min()), K_max=int(k.max()),
        K_mean=float(k.mean()), alpha_min=float(alpha.min()), alpha_max=float(alpha.max()),
        alpha_mean=float(alpha.mean(dtype=np.float64)),
    )
    return metrics


def average_metrics(records):
    """Average each within-dataset statistic, giving every dataset equal weight."""
    n = len(records)
    if not n:
        raise ValueError("At least one completed replication is required")
    summary = dict(n_replications=n)
    for key in PARTITIONS:
        counts = [r[key + "_count"] for r in records]
        # Do not silently use fewer than n replications for any table entry.
        if all(c["valid"] > 0 for c in counts):
            stats = {
                name: float(np.mean([r[key][name] for r in records]))
                for name in ESS.ESS_SUMMARY_KEYS
            }
        else:
            stats = dict.fromkeys(ESS.ESS_SUMMARY_KEYS)
        summary[key + "_mean"] = stats
        summary[key + "_count"] = {
            name: sum(c[name] for c in counts) for name in ("total", "valid", "undefined")
        }
    for key in ("relative_covariance_error", "sampling_sec"):
        values = [r[key] for r in records]
        summary[key + "_mean"] = float(np.mean(values))
        summary[key + "_sd"] = float(np.std(values, ddof=1 if n > 1 else 0))
    return summary


def print_summary(summary):
    for group in PARTITIONS:
        fields = summary[group + "_mean"]
        values = " ".join(f"{k}={v:.1f}" if v is not None else f"{k}=NA" for k, v in fields.items())
        print(f"{group}: {values} | undefined={summary[group + '_count']['undefined']}")
    for key, digits in (("relative_covariance_error", 4), ("sampling_sec", 2)):
        print(f"{key}: {summary[key + '_mean']:.{digits}f} ({summary[key + '_sd']:.{digits}f})")


def study_config(scenario, init_key, options, *, smoke):
    """Device-independent metadata shared with the paired Dis* runs."""
    experiment = SCENARIOS[scenario]
    seeds = experiment1.load_seeds()
    init_seeds = (experiment1.load_init_seeds(data_seeds=seeds)
                  if init_key == "standard_normal" else None)
    config = dict(
        scenario=scenario, n=experiment.N, p=experiment.P,
        init_key=init_key, init_method=init_key, init_title=INITIALIZATIONS[init_key],
        sampler_key="ibp", sampler_title="IBP", smoke=smoke,
        hyperparameters=dict(options, dtype="float32"),
        data_seeds=seeds, timing="pure_sampling_sec",
    )
    if scenario == 2:
        config["truth_seed"] = experiment2.TRUTH_SEED
    if init_seeds is None:
        config["ppca_q_rule"] = "min(50, r - 1)"
    else:
        config.update(init_seed_source="init_seed.txt", init_seeds=init_seeds)
    return config


def device_info():
    # Respect JAX's selected device even when the first visible GPU differs.
    device = jax.numpy.asarray(0).device
    return dict(platform=device.platform, device_kind=device.device_kind,
                matmul_precision=jax.config.jax_default_matmul_precision,
                jax_version=jax.__version__, numpy_version=np.__version__)


@jax.default_matmul_precision("highest")
def run(scenario, init_key, results_dir=None, *, max_reps=None, smoke=False,
        max_factors=DEFAULT_MAX_FACTORS, allow_cpu=False):
    """Run or resume a prefix of the 50 paired replications for one combination."""
    if scenario not in (1, 2):
        raise ValueError("scenario must be 1 or 2")
    options = model_options(init_key, smoke=smoke, max_factors=max_factors)
    config = study_config(scenario, init_key, options, smoke=smoke)
    seeds, init_seeds = config["data_seeds"], config.get("init_seeds")
    limit = max_reps if max_reps is not None else (1 if smoke else len(seeds))
    if not 1 <= limit <= len(seeds):
        raise ValueError(f"--max-reps must be in [1, {len(seeds)}]")
    device = device_info()
    config["device"] = device
    if not (smoke or allow_cpu or device["platform"] == "gpu"):
        raise RuntimeError("Expected a GPU. Use --smoke for a short test or --allow-cpu for CPU runs.")
    t4 = device["platform"] == "gpu" and "T4" in device["device_kind"].split()
    label = f"experiment{scenario}_{init_key}_ibp"
    root = RESULTS / "smoke" if smoke else (RESULTS if t4 else RESULTS / "non_t4")
    directory = Path(results_dir) if results_dir else root / label
    experiment = SCENARIOS[scenario]

    completed = load_replications(directory, config)
    print(f"{label} | {device['device_kind']} | smoke={smoke} | "
          f"{len(completed)} cached | target={limit} | {directory}", flush=True)
    if len(completed) < limit:
        build = experiment1.build_scenario1_truth if scenario == 1 else experiment2.build_scenario2_truth
        B, omega, truth = build()
        truth_norm = np.linalg.norm(truth, ord="fro")
        plan = covariance_plan(truth, options)
        for i in range(len(completed), limit):
            seed = seeds[i]
            init_seed = None if init_seeds is None else init_seeds[i]
            print(f"Rep {i + 1}/{limit} | seed={seed} | init_seed={init_seed}", flush=True)
            data = experiment.generate_dataset(seed, B, omega)
            record = _fit_one(data, seed, init_seed, options, plan, truth_norm)
            validate_metrics(record, config)
            record.update(rep_index=i, seed=seed)
            if init_seed is not None:
                record["init_seed"] = init_seed
            completed[str(i)] = record
            write_json(directory / "checkpoint.json", dict(config, replications=completed))
            print(f"  K_init={record['K_init']} | retained K={record['K_min']}..{record['K_max']} | "
                  f"error={record['relative_covariance_error']:.4f} | "
                  f"sampling={record['sampling_sec']:.2f}s", flush=True)

    # A smaller --max-reps must never shrink a previously completed summary.
    summary = average_metrics([completed[str(i)] for i in range(len(completed))])
    summary.update({k: config[k] for k in ("init_title", "init_method", "sampler_title")})
    payload = dict(config, n_replications=len(completed), summary=summary,
                   paper_run_complete=not smoke and t4 and len(completed) == len(seeds))
    write_json(directory / "summary.json", payload)
    print_summary(summary)
    return payload


def main(scenario, init_key, argv=None):
    parser = argparse.ArgumentParser(description=f"Section 6.1 IBP | {scenario} | {init_key}")
    parser.add_argument("--smoke", action="store_true", help="60 sweeps, 1 dataset by default")
    parser.add_argument("--max-reps", type=int, default=os.getenv("SRSR_MAX_REPS") or None,
                        help="run the first N datasets, including cached ones")
    parser.add_argument("--max-factors", type=int, default=DEFAULT_MAX_FACTORS, help="padded storage capacity")
    parser.add_argument("--results-dir", type=Path, default=os.getenv("SRSR_RESULTS_DIR") or None,
                        help="exact output directory for this combination")
    parser.add_argument("--allow-cpu", action="store_true", default=os.getenv("SRSR_ALLOW_CPU") == "1",
                        help="allow the full schedule without a GPU")
    run(scenario, init_key, **vars(parser.parse_args(argv)))
