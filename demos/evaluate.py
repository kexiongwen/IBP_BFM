"""Shared, label-invariant evaluation for the two NSFA demos."""

import json
import time

import numpy as np

from NSFA_JAX import GibbsNSFA


def add_common_arguments(parser, *, default_max_factors=50):
    parser.add_argument("--quick", action="store_true", help="run a short smoke chain")
    parser.add_argument("--max-factors", type=int, default=default_max_factors)
    parser.add_argument("--n-iter", type=int)
    parser.add_argument("--burn-in", type=int)
    parser.add_argument("--thin", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--metrics", help="optional JSON metrics output")


def schedule(args):
    if args.n_iter is not None or args.burn_in is not None:
        n_iter = args.n_iter if args.n_iter is not None else 20000
        burn_in = args.burn_in if args.burn_in is not None else n_iter // 2
    elif args.quick:
        n_iter, burn_in = 200, 100
    else:
        n_iter, burn_in = 20000, 10000
    return n_iter, burn_in


def evaluate(data, args):
    evaluation_started = time.perf_counter()
    n_iter, burn_in = schedule(args)
    model = GibbsNSFA(
        max_factors=args.max_factors,
        alpha=1.0,
        n_iter=n_iter,
        burn_in=burn_in,
        thin=args.thin,
        center=True,
        seed=args.seed,
        verbose=True,
    ).fit(data.Y)
    fitting_finished = time.perf_counter()

    Sigma = model.Sigma_mean_
    norm = np.linalg.norm(data.cov_true, ord="fro")
    covariance_error = float(np.linalg.norm(Sigma - data.cov_true, ord="fro") / norm)
    centered = data.Y - data.Y.mean(axis=0)
    baseline = np.diag(centered.var(axis=0, ddof=1))
    baseline_error = float(
        np.linalg.norm(baseline - data.cov_true, ord="fro") / norm
    )
    noise_mae = float(np.abs(model.sigma2_hat_ - data.sigma2_true).mean())
    constant_baseline = float(data.sigma2_true.mean())
    constant_mae = float(np.abs(data.sigma2_true - constant_baseline).mean())
    noise_correlation = None
    if np.std(data.sigma2_true) > 0 and np.std(model.sigma2_hat_) > 0:
        noise_correlation = float(
            np.corrcoef(data.sigma2_true, model.sigma2_hat_)[0, 1]
        )

    # This subspace comes from a label-invariant covariance summary, not from
    # rotating or aligning loading draws.
    common = Sigma - np.diag(model.sigma2_hat_)
    common = (common + common.T) / 2
    _, vectors = np.linalg.eigh(common)
    estimated = vectors[:, -data.B0.shape[1] :]
    truth = np.linalg.qr(data.B0)[0]
    principal_cosines = np.linalg.svd(
        estimated.T @ truth, compute_uv=False
    ).tolist()
    postprocessing_finished = time.perf_counter()
    timings = dict(model.raw_output_["timings"])
    timings.update(
        fit_sec=fitting_finished - evaluation_started,
        postprocessing_sec=postprocessing_finished - fitting_finished,
        end_to_end_sec=postprocessing_finished - evaluation_started,
    )

    metrics = {
        "n_samples": int(data.Y.shape[0]),
        "n_features": int(data.Y.shape[1]),
        "true_factors": int(data.B0.shape[1]),
        "max_factors": int(args.max_factors),
        "n_iter": int(n_iter),
        "burn_in": int(burn_in),
        "thin": int(args.thin),
        "kept_draws": int(model.K_samples_.size),
        "runtime_sec": float(model.runtime_sec_),
        "timings": timings,
        "timing_scope": "fit_and_posterior_evaluation_excluding_data_generation_and_output",
        "chain_diagnostics": model.raw_output_["chain_diagnostics"],
        "move_counts": model.raw_output_["move_counts"],
        "K": model.k_summary(),
        "K_min": int(model.K_samples_.min()),
        "K_max": int(model.K_samples_.max()),
        "birth_acceptance_rate": float(model.birth_acceptance_rate_),
        "noise_mae": noise_mae,
        "constant_noise_mae": constant_mae,
        "noise_correlation": noise_correlation,
        "covariance_relative_frobenius": covariance_error,
        "diagonal_baseline_relative_frobenius": baseline_error,
        "principal_angle_cosines": principal_cosines,
    }
    print(json.dumps(metrics, indent=2), flush=True)
    if args.metrics:
        with open(args.metrics, "w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2)
    return metrics
