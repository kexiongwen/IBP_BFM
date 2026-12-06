"""Parallel worker and summary aggregator for NSFA initialization sensitivity.

Compares ``init="ibp"`` against ``init="svd"`` (default ``init_k=30``) on both
Demo 1 and Demo 2. Designed for multi-machine execution in GitHub Actions: each
matrix job runs ``worker`` for one ``(scenario, init_tag)`` pair, and a final
``summarize`` job merges artifacts, computes cross-chain split-Rhat, renders
comparison plots, and writes a Markdown report (suitable for
``$GITHUB_STEP_SUMMARY``) plus ``init_sensitivity_results.json``.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import arviz as az
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from NSFA_JAX import GibbsNSFA, initialize_state
from NSFA_JAX.GS_NSFA import Hyperparameters, SamplerOptions


plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 160,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#5b6472",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e6eaf0",
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlepad": 8,
    "axes.labelsize": 10,
    "axes.labelcolor": "#30363f",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "legend.frameon": False,
    "font.family": "DejaVu Sans",
})

PALETTE = {
    "ibp": "#2f6fd0",
    "svd": "#d35400",
}


def make_demo1(seed: int = 1):
    """Generate five overlapping loading blocks with unit noise variance."""
    p, k, n = 1956, 5, 100
    loadings = np.zeros((p, k))
    for j in range(k):
        loadings[364 * j : 364 * j + 500, j] = 1.0
    covariance = loadings @ loadings.T + np.eye(p)

    np.random.seed(seed)
    observations = np.random.multivariate_normal(np.zeros(p), covariance, n)
    noise_variances = np.diag(covariance) - (loadings**2).sum(axis=1)
    return observations, loadings, noise_variances, covariance


def make_demo2(seed: int = 2):
    """Generate sparse random loadings with heteroscedastic noise."""
    p, k, n = 1000, 5, 100
    np.random.seed(seed)
    loadings = np.random.binomial(1, 1 / 3, (p, k)) * (
        0.5 + np.random.rand(p, k)
    )
    noise_variances = 0.1 + 0.9 * np.random.rand(p)
    covariance = loadings @ loadings.T + np.diag(noise_variances)
    observations = np.random.multivariate_normal(np.zeros(p), covariance, n)
    return observations, loadings, noise_variances, covariance


SCENARIO_SPECS = {
    "demo1": {
        "title": "Demo 1 (Overlapping blocks, homoscedastic, n=100, p=1956, r=5)",
        "generator": lambda: make_demo1(1),
        "default_max_factors": 80,
    },
    "demo2": {
        "title": "Demo 2 (Random sparse, heteroscedastic, n=100, p=1000, r=5)",
        "generator": lambda: make_demo2(2),
        "default_max_factors": 80,
    },
}


def init_spec_from_tag(init_tag: str, svd_k0: int, svd_threshold: float) -> tuple[str, dict, int]:
    if init_tag == "ibp":
        return "IBP prior", {"init": "ibp"}, 0
    if init_tag == "svd":
        return (
            f"SVD K0={svd_k0}",
            {"init": "svd", "init_k": svd_k0, "svd_threshold": svd_threshold},
            1,
        )
    raise ValueError(f"Unsupported init_tag: {init_tag!r} (expected 'ibp' or 'svd')")


def covariance_support_metrics(Sigma_estimate, Sigma_truth, threshold=0.1):
    estimated_zero = np.abs(Sigma_estimate) < threshold
    true_zero = Sigma_truth == 0.0
    np.fill_diagonal(estimated_zero, False)
    np.fill_diagonal(true_zero, False)
    rows, cols = np.triu_indices_from(estimated_zero, k=1)
    ez = estimated_zero[rows, cols]
    tz = true_zero[rows, cols]
    tp = int(np.count_nonzero(~ez & ~tz))
    fp = int(np.count_nonzero(~ez & tz))
    fn = int(np.count_nonzero(ez & ~tz))
    tn = int(np.count_nonzero(ez & tz))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "fdr": fp / (tp + fp) if (tp + fp) else 0.0,
        "fndr": fn / (fn + tn) if (fn + tn) else 0.0,
    }


def subsampled_covariance_ess(G_samples, sigma2_samples, *, stride=8, block_rows=16):
    S, D, _ = G_samples.shape
    if S < 4:
        return {
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "q25": None,
            "q75": None,
            "n_pairs": 0,
        }
    idx = np.arange(0, D, max(1, int(stride)))
    G_sub = np.asarray(G_samples[:, idx, :], dtype=np.float32)
    s2_sub = np.asarray(sigma2_samples[:, idx], dtype=np.float32)
    D_sub = idx.size

    upper_parts = []
    for i0 in range(0, D_sub, block_rows):
        i1 = min(D_sub, i0 + block_rows)
        block = (
            G_sub[:, i0:i1, :].astype(np.float64)
            @ G_sub[:, i0:, :].transpose(0, 2, 1).astype(np.float64)
        )
        for local_row, i in enumerate(range(i0, i1)):
            block[:, local_row, i - i0] += s2_sub[:, i]
        ess_block = np.asarray(az.ess(block[None, ...], method="bulk"), dtype=np.float64)
        for local_row, i in enumerate(range(i0, i1)):
            upper_parts.append(ess_block[local_row, i - i0 :])

    upper = np.concatenate(upper_parts)
    valid = upper[np.isfinite(upper)]
    if not valid.size:
        return {
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "q25": None,
            "q75": None,
            "n_pairs": int(upper.size),
        }
    return {
        "mean": float(np.mean(valid)),
        "median": float(np.median(valid)),
        "min": float(np.min(valid)),
        "max": float(np.max(valid)),
        "q25": float(np.quantile(valid, 0.25)),
        "q75": float(np.quantile(valid, 0.75)),
        "n_pairs": int(upper.size),
    }


def extract_probe_cov_traces(G_samples, sigma2_samples, n_grid=8):
    _, D, _ = G_samples.shape
    pts = np.linspace(0, D - 1, n_grid, dtype=int)
    G_p = G_samples[:, pts, :].astype(np.float64)
    block = G_p @ G_p.transpose(0, 2, 1)
    for loc, idx in enumerate(pts):
        block[:, loc, loc] += sigma2_samples[:, idx]
    r_idx, c_idx = np.triu_indices(n_grid)
    return block[:, r_idx, c_idx]


def run_worker(args: argparse.Namespace) -> None:
    spec = SCENARIO_SPECS[args.scenario]
    X_obs, B_0, s2_true, Sig_true = spec["generator"]()
    r_true = B_0.shape[1]
    max_factors = args.max_factors or max(spec["default_max_factors"], args.svd_k0 + 30)
    label, init_kwargs, seed_offset = init_spec_from_tag(
        args.init_tag, args.svd_k0, args.svd_threshold
    )
    chain_seed = args.sampler_seed + seed_offset

    # Capture Sweep-0 initial loading matrix G0 for visual inspection
    Y_dn = jnp.asarray(X_obs.T, dtype=jnp.float32)
    mask_dn = jnp.ones_like(Y_dn, dtype=jnp.bool_)
    hyper = Hyperparameters(
        *(jnp.float32(v) for v in (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 1.0, 0.1, 1.0))
    )
    options = SamplerOptions(has_missing=False)
    _, key_init = jax.random.split(jax.random.PRNGKey(chain_seed))
    st0 = initialize_state(
        key_init, Y_dn, mask_dn, max_factors, jnp.float32(args.alpha), hyper, options, **init_kwargs
    )
    G_init = np.asarray(st0.G, dtype=np.float32)

    print(
        f"[worker] scenario={args.scenario} | init={label} | seed={chain_seed} | "
        f"max_factors={max_factors} | sweeps={args.n_iter} (burn={args.burn_in}, thin={args.thin}) | "
        f"backend={jax.default_backend()} ({jax.devices()})",
        flush=True,
    )

    t0 = time.perf_counter()
    gs = GibbsNSFA(
        max_factors=max_factors,
        alpha=args.alpha,
        n_iter=args.n_iter,
        burn_in=args.burn_in,
        thin=args.thin,
        center=False,
        seed=chain_seed,
        verbose=True,
        **init_kwargs,
    ).fit(X_obs)
    wall_sec = time.perf_counter() - t0

    raw = gs.raw_output_
    k_init = int(raw["K_init"])
    k_burn = np.asarray(raw["K_burn_trace"], dtype=np.int32)
    k_post = np.asarray(raw["K_trace"], dtype=np.int32)
    k_full = np.concatenate(([k_init], k_burn, k_post))
    k_kept = np.asarray(gs.K_samples_, dtype=np.int32)
    k_summ = gs.k_summary()

    norm_Sig_true = float(np.linalg.norm(Sig_true, ord="fro"))
    truth_basis = np.linalg.qr(B_0)[0]

    sigma2_mean = gs.sigma2_hat_.astype(np.float64)
    G_mean = gs.G_hat_.astype(np.float32)
    g_col_l2_sq_mean = np.einsum(
        "spk,spk->sk", gs.G_samples_, gs.G_samples_, dtype=np.float64
    ).mean(axis=0).astype(np.float32)
    G_mean64 = G_mean.astype(np.float64)
    Sigma_plugin = G_mean64 @ G_mean64.T + np.diag(sigma2_mean)
    Sigma_mc = gs.Sigma_mean_

    rel_fro_mc = float(np.linalg.norm(Sigma_mc - Sig_true, ord="fro") / norm_Sig_true)
    rel_fro_plugin = float(np.linalg.norm(Sigma_plugin - Sig_true, ord="fro") / norm_Sig_true)
    noise_mae = float(np.abs(sigma2_mean - s2_true).mean())
    noise_corr = (
        float(np.corrcoef(s2_true, sigma2_mean)[0, 1])
        if np.std(s2_true) > 1e-12
        else None
    )

    common = 0.5 * ((Sigma_mc - np.diag(sigma2_mean)) + (Sigma_mc - np.diag(sigma2_mean)).T)
    _, vectors = np.linalg.eigh(common)
    estimated_basis = vectors[:, -r_true:]
    principal_cosines = np.linalg.svd(estimated_basis.T @ truth_basis, compute_uv=False)

    support = covariance_support_metrics(Sigma_mc, Sig_true, threshold=0.1)
    cov_ess = subsampled_covariance_ess(
        gs.G_samples_, gs.sigma2_samples_, stride=args.cov_ess_stride
    )
    probe_cov = extract_probe_cov_traces(gs.G_samples_, gs.sigma2_samples_)
    mean_sigma2_draws = gs.sigma2_samples_.mean(axis=1).astype(np.float64)
    alpha_kept = gs.alpha_samples_.astype(np.float64)

    hit_indices = np.flatnonzero(k_full == r_true)
    first_hit_sweep = int(hit_indices[0]) if hit_indices.size else None

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.scenario}_{args.init_tag}"

    metrics = {
        "scenario": args.scenario,
        "scenario_title": spec["title"],
        "init_tag": args.init_tag,
        "label": label,
        "init_kwargs": init_kwargs,
        "seed": chain_seed,
        "r_true": r_true,
        "max_factors": max_factors,
        "n_iter": args.n_iter,
        "burn_in": args.burn_in,
        "thin": args.thin,
        "cov_ess_stride": args.cov_ess_stride,
        "platform": platform.platform(),
        "backend": jax.default_backend(),
        "devices": [str(d) for d in jax.devices()],
        "K_init": k_init,
        "first_hit_r_true_sweep": first_hit_sweep,
        "K_mean": k_summ["mean"],
        "K_median": k_summ["median"],
        "K_ci": list(k_summ["ci"]),
        "prob_K_eq_r": float(np.mean(k_kept == r_true)),
        "rel_fro_mc": rel_fro_mc,
        "rel_fro_plugin": rel_fro_plugin,
        "noise_mae": noise_mae,
        "noise_corr": noise_corr,
        "principal_cosines": principal_cosines.tolist(),
        "min_principal_cosine": float(principal_cosines.min()),
        "mean_principal_cosine": float(principal_cosines.mean()),
        "support": support,
        "K_ess": gs.chain_diagnostics_["K"]["ess"],
        "K_ess_per_sec": gs.chain_diagnostics_["K"]["ess_per_second"],
        "alpha_ess": gs.chain_diagnostics_["alpha"]["ess"],
        "cov_ess": cov_ess,
        "effective_move_acc": float(gs.effective_move_acceptance_rate_),
        "k_change_rate": float(gs.k_change_rate_),
        "move_counts": gs.move_counts_,
        "timings": dict(gs.timings_),
        "wall_sec": wall_sec,
    }

    (out_dir / f"{stem}_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        out_dir / f"{stem}_arrays.npz",
        G_init=G_init,
        G_mean=G_mean,
        g_col_l2_sq_mean=g_col_l2_sq_mean,
        sigma2_mean=sigma2_mean.astype(np.float32),
        Sigma_mc=Sigma_mc.astype(np.float32),
        K_full_trace=k_full,
        K_kept=k_kept,
        alpha_kept=alpha_kept,
        mean_sigma2_draws=mean_sigma2_draws,
        probe_cov_draws=probe_cov,
    )
    del gs, Sigma_mc, Sigma_plugin, common, vectors
    gc.collect()
    print(
        f"[worker] finished {stem} in {wall_sec:.1f}s | "
        f"K_init={k_init} -> K_med={metrics['K_median']:.0f} | "
        f"RelFro(MC)={rel_fro_mc:.4f}",
        flush=True,
    )


def compute_multichain_rhat(arrays_list: list[dict]) -> dict | None:
    if len(arrays_list) < 2 or arrays_list[0]["K_kept"].size < 8:
        return None
    k_chains = np.stack([a["K_kept"].astype(np.float64) for a in arrays_list], axis=0)
    a_chains = np.stack([a["alpha_kept"].astype(np.float64) for a in arrays_list], axis=0)
    s2_chains = np.stack([a["mean_sigma2_draws"].astype(np.float64) for a in arrays_list], axis=0)
    cov_chains = np.stack([a["probe_cov_draws"].astype(np.float64) for a in arrays_list], axis=0)

    rhat_cov = np.asarray(az.rhat(cov_chains), dtype=np.float64)
    valid_cov = rhat_cov[np.isfinite(rhat_cov)]
    return {
        "K_rhat": float(az.rhat(k_chains)),
        "alpha_rhat": float(az.rhat(a_chains)),
        "mean_sigma2_rhat": float(az.rhat(s2_chains)),
        "probe_cov_rhat_median": float(np.median(valid_cov)) if valid_cov.size else None,
        "probe_cov_rhat_max": float(np.max(valid_cov)) if valid_cov.size else None,
    }


def _plot_scenario_figures(scenario: str, entries: list[tuple[dict, dict]], out_dir: Path) -> None:
    spec = SCENARIO_SPECS[scenario]
    _, B_0, _, Sig_true = spec["generator"]()
    r_true = B_0.shape[1]
    n_iter = entries[0][0]["n_iter"]
    burn_in = entries[0][0]["burn_in"]

    # 1. Sweep-0 initial loadings preview
    cols_show = max(r_true, max(m["K_init"] for m, _ in entries), 10)
    fig, axes = plt.subplots(1, 1 + len(entries), figsize=(4.2 * (1 + len(entries)), 3.8), constrained_layout=True)
    vmax_b = max(float(np.abs(B_0).max()), 1e-6)
    axes[0].imshow(B_0, aspect="auto", cmap="RdBu_r", vmin=-vmax_b, vmax=vmax_b, interpolation="nearest")
    axes[0].set_title(f"True $B_0$ (r={r_true}, density={(B_0 != 0).mean():.0%})", loc="left")
    axes[0].set_ylabel("variable index j")
    axes[0].set_xlabel("true factor k")
    axes[0].grid(False)

    for ax, (m, arr) in zip(axes[1:], entries):
        G0 = arr["G_init"]
        c_end = min(cols_show, G0.shape[1])
        lim = max(float(np.abs(G0[:, :c_end]).max()), 1.0)
        z0 = G0 != 0
        k0 = m["K_init"]
        act_density = float(z0[:, :max(k0, 1)].mean()) if k0 > 0 else 0.0
        ax.imshow(G0[:, :c_end], aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
        ax.set_title(f"{m['label']} (Sweep 0)\nK_init={k0}, active density={act_density:.0%}", loc="left")
        ax.set_xlabel(f"first {c_end} slots")
        ax.set_yticks([])
        ax.grid(False)
    fig.suptitle(f"Initial Loadings G^(0) — {spec['title']}", fontweight="bold", y=1.03)
    fig.savefig(out_dir / f"{scenario}_initial_loadings.png", bbox_inches="tight")
    plt.close(fig)

    # 2. K trajectory (early transient + full trace + posterior P(K|Y))
    fig, axes = plt.subplots(
        1, 3, figsize=(16.0, 3.8), constrained_layout=True,
        gridspec_kw={"width_ratios": [1.25, 1.35, 1.05]},
    )
    early_end = min(1500, n_iter)
    s_early = np.arange(0, early_end + 1)
    s_full = np.arange(0, n_iter + 1)

    for m, arr in entries:
        color = PALETTE.get(m["init_tag"], "#2c3e50")
        trace = arr["K_full_trace"]
        axes[0].plot(s_early, trace[: early_end + 1], lw=1.35, alpha=0.9, color=color, label=m["label"])
        axes[1].plot(s_full, trace, lw=0.85, alpha=0.8, color=color, label=m["label"])

    for ax in (axes[0], axes[1]):
        ax.axhline(r_true, color="#b03a2e", ls="--", lw=1.1, label=f"true r = {r_true}")
        ax.set_ylabel("Active factors K")

    axes[0].set_title(f"(a) Early transient (sweeps 0..{early_end})", loc="left")
    axes[0].set_xlabel("sweep")
    axes[0].legend(loc="best")

    axes[1].axvline(burn_in, color="#30363f", ls=":", lw=1.1, label="burn-in end")
    axes[1].set_title("(b) Full trajectory (burn-in + posterior)", loc="left")
    axes[1].set_xlabel("sweep")
    axes[1].legend(loc="best")

    k_min = min(int(arr["K_kept"].min()) for _, arr in entries)
    k_max = max(int(arr["K_kept"].max()) for _, arr in entries)
    k_vals = np.arange(max(0, min(k_min, r_true) - 1), max(k_max, r_true) + 2)
    width = 0.72 / len(entries)
    for idx, (m, arr) in enumerate(entries):
        color = PALETTE.get(m["init_tag"], "#2c3e50")
        probs = np.array([np.mean(arr["K_kept"] == kv) for kv in k_vals])
        offset = (idx - (len(entries) - 1) / 2.0) * width
        axes[2].bar(k_vals + offset, probs, width=width, color=color, alpha=0.9, label=m["label"])
    axes[2].set_xticks(k_vals)
    axes[2].set_xlabel("K")
    axes[2].set_ylabel("posterior probability")
    axes[2].set_title("(c) Post-burn-in posterior P(K | Y)", loc="left")
    axes[2].legend(loc="best")

    fig.suptitle(f"Factor Count Convergence — {spec['title']}", fontweight="bold", y=1.03)
    fig.savefig(out_dir / f"{scenario}_k_trajectory.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Accuracy, Subspace Recovery, ESS & Sampling Time
    labels = [m["label"] for m, _ in entries]
    colors = [PALETTE.get(m["init_tag"], "#2c3e50") for m, _ in entries]
    x = np.arange(len(entries))

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 3.8), constrained_layout=True)
    w = 0.34
    mc_err = [m["rel_fro_mc"] for m, _ in entries]
    plug_err = [m["rel_fro_plugin"] for m, _ in entries]
    b1 = axes[0].bar(x - w / 2, mc_err, width=w, color="#2f6fd0", label="MC posterior mean")
    axes[0].bar(x + w / 2, plug_err, width=w, color="#c9d3df", label="Unaligned plug-in")
    axes[0].bar_label(b1, fmt="%.4f", padding=2, fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("relative Frobenius error")
    axes[0].set_title("(a) Covariance error", loc="left")
    axes[0].legend(loc="best")

    n_mae = [m["noise_mae"] for m, _ in entries]
    b2 = axes[1].bar(x, n_mae, width=0.48, color=colors)
    axes[1].bar_label(b2, fmt="%.4f", padding=2, fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel(r"MAE of $\hat{\sigma}_j^2$")
    axes[1].set_title("(b) Noise variance MAE", loc="left")

    directions = np.arange(1, r_true + 1)
    for idx, (m, _) in enumerate(entries):
        axes[2].plot(
            directions, m["principal_cosines"], "o-",
            color=colors[idx], lw=1.6, ms=5, label=m["label"],
        )
    axes[2].axhline(1.0, color="#b03a2e", ls="--", lw=0.9)
    min_cos = min(m["min_principal_cosine"] for m, _ in entries)
    axes[2].set_ylim(max(0.0, min_cos - 0.03), 1.005)
    axes[2].set_xticks(directions)
    axes[2].set_xlabel("principal direction")
    axes[2].set_ylabel("principal-angle cosine")
    axes[2].set_title("(c) Subspace recovery", loc="left")
    axes[2].legend(loc="lower left")

    med_ess = [m["cov_ess"]["median"] or 0.0 for m, _ in entries]
    samp_sec = [m["timings"]["sampling_sec"] for m, _ in entries]
    b4 = axes[3].bar(x, med_ess, width=0.48, color=colors, alpha=0.88)
    axes[3].bar_label(b4, fmt="%.0f", padding=2, fontsize=8)
    axes[3].set_xticks(x)
    axes[3].set_xticklabels(labels)
    axes[3].set_ylabel("Median bulk ESS (strided upper triangle)")
    axes[3].set_title("(d) Covariance ESS & runtime", loc="left")

    ax_t = axes[3].twinx()
    ax_t.plot(x, samp_sec, "s--", color="#30363f", lw=1.2, ms=5.5)
    ax_t.set_ylabel("sampling time (s)")
    ax_t.spines["top"].set_visible(False)
    ax_t.grid(False)

    fig.suptitle(f"Posterior Accuracy & Mixing — {spec['title']}", fontweight="bold", y=1.03)
    fig.savefig(out_dir / f"{scenario}_metrics_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Covariance heatmaps (True Sigma_0 vs each initialization's MC posterior mean)
    panels = [(r"True covariance $\Sigma_0$", Sig_true)] + [
        (f"{m['label']} MC mean\n(RelFro={m['rel_fro_mc']:.4f})", arr["Sigma_mc"])
        for m, arr in entries
    ]
    vmax = float(
        np.percentile(
            np.concatenate([np.asarray(M, dtype=np.float32).ravel() for _, M in panels]),
            99.5,
        )
    )
    fig, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 4.4), constrained_layout=True)
    for ax, (title, mat) in zip(axes, panels):
        im = ax.imshow(mat, cmap="viridis", vmin=0.0, vmax=vmax, interpolation="nearest")
        ax.set_title(title, loc="left")
        ax.set_xlabel("variable index")
        ax.set_ylabel("variable index")
        ax.grid(False)
    cb = fig.colorbar(im, ax=axes, pad=0.01, shrink=0.9)
    cb.set_label(r"$\Sigma_{ij}$")
    fig.suptitle(f"Covariance Recovery — {spec['title']}", fontweight="bold", y=1.03)
    fig.savefig(out_dir / f"{scenario}_covariance_heatmaps.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Posterior loading structure & squared column norms
    fig, axes = plt.subplots(
        len(entries), 2, figsize=(14.5, 3.3 * len(entries)),
        constrained_layout=True, squeeze=False,
    )
    for row_idx, (m, arr) in enumerate(entries):
        G_mean = arr["G_mean"]
        max_f = G_mean.shape[1]
        lim = max(float(np.abs(G_mean).max()), 1e-6)
        im = axes[row_idx, 0].imshow(
            G_mean.T, aspect="auto", interpolation="nearest",
            cmap="RdBu_r", vmin=-lim, vmax=lim,
        )
        axes[row_idx, 0].set_title(f"{m['label']} — Posterior mean of G (unaligned)", loc="left")
        axes[row_idx, 0].set_xlabel("variable index j")
        axes[row_idx, 0].set_ylabel("storage slot")
        axes[row_idx, 0].grid(False)
        fig.colorbar(im, ax=axes[row_idx, 0], pad=0.01, shrink=0.9)

        col_sq = (
            arr["g_col_l2_sq_mean"]
            if "g_col_l2_sq_mean" in arr
            else np.sum(G_mean.astype(np.float64) ** 2, axis=0)
        )
        slots = np.arange(1, max_f + 1)
        color = PALETTE.get(m["init_tag"], "#2f6fd0")
        axes[row_idx, 1].bar(slots, col_sq, width=0.82, color=color)
        axes[row_idx, 1].set_title(
            f"{m['label']} — Posterior mean of ||G_(:,k)||_2^2", loc="left"
        )
        axes[row_idx, 1].set_xlabel("storage slot")
        axes[row_idx, 1].set_ylabel(r"mean $\|G_{\cdot k}\|_2^2$")
        axes[row_idx, 1].set_xlim(0.25, max_f + 0.75)

    fig.suptitle(f"Posterior Loading Structure — {spec['title']}", fontweight="bold", y=1.03)
    fig.savefig(out_dir / f"{scenario}_posterior_loadings.png", bbox_inches="tight")
    plt.close(fig)


def run_summarize(args: argparse.Namespace) -> None:
    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metric_files = sorted(in_dir.rglob("*_metrics.json"))
    if not metric_files:
        raise FileNotFoundError(f"No *_metrics.json files found under {in_dir}")

    grouped: dict[str, list[tuple[dict, dict]]] = {}
    for mf in metric_files:
        m = json.loads(mf.read_text(encoding="utf-8"))
        npz_path = mf.with_name(mf.name.replace("_metrics.json", "_arrays.npz"))
        with np.load(npz_path) as data:
            arr = {k: data[k] for k in data.files}
        grouped.setdefault(m["scenario"], []).append((m, arr))

    order = {"ibp": 0, "svd": 1}
    report_lines = [
        "# NSFA Initialization Sensitivity Report (`IBP prior` vs `SVD K0=30`)",
        "",
    ]
    file_only_figures: dict[str, list[str]] = {}
    combined_json = {"scenarios": {}}

    for scenario in sorted(grouped):
        entries = sorted(grouped[scenario], key=lambda item: order.get(item[0]["init_tag"], 99))
        rhat = compute_multichain_rhat([arr for _, arr in entries])
        _plot_scenario_figures(scenario, entries, out_dir)

        first_m = entries[0][0]
        report_lines.extend([
            f"## {first_m['scenario_title']}",
            "",
            f"- **Schedule**: `n_iter={first_m['n_iter']}`, `burn_in={first_m['burn_in']}`, `thin={first_m['thin']}`, `max_factors={first_m['max_factors']}`",
            "",
            "| Initialization | K0 | First Hit r=5 | K Mean (95% CI) | P(K=5) | RelFro (MC) | RelFro (Plug-in) | Noise MAE | Min Subspace Cos | FDR / FNDR | Cov ESS (med) | Sampling (s) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])

        for m, _ in entries:
            hit = str(m["first_hit_r_true_sweep"]) if m["first_hit_r_true_sweep"] is not None else "never"
            ci_lo, ci_hi = m["K_ci"]
            cov_med = m["cov_ess"]["median"]
            cov_str = f"{cov_med:.1f}" if cov_med is not None else "n/a"
            fdr_str = f"{m['support']['fdr']:.4f} / {m['support']['fndr']:.4f}"
            report_lines.append(
                f"| **{m['label']}** | {m['K_init']} | {hit} | "
                f"{m['K_mean']:.2f} ({ci_lo:.0f}, {ci_hi:.0f}) | {m['prob_K_eq_r']:.2f} | "
                f"{m['rel_fro_mc']:.4f} | {m['rel_fro_plugin']:.4f} | {m['noise_mae']:.4f} | "
                f"{m['min_principal_cosine']:.4f} | {fdr_str} | {cov_str} | "
                f"{m['timings']['sampling_sec']:.1f} |"
            )

        report_lines.append("")
        if rhat is not None:
            med_c = f"{rhat['probe_cov_rhat_median']:.4f}" if rhat["probe_cov_rhat_median"] is not None else "n/a"
            max_c = f"{rhat['probe_cov_rhat_max']:.4f}" if rhat["probe_cov_rhat_max"] is not None else "n/a"
            report_lines.append(
                f"- **Cross-initialization split-Rhat (2 chains)**: "
                f"`K = {rhat['K_rhat']:.4f}`, `alpha = {rhat['alpha_rhat']:.4f}`, "
                f"`mean(sigma2) = {rhat['mean_sigma2_rhat']:.4f}`, "
                f"`probe Sigma_ij median = {med_c}` (`max = {max_c}`)"
            )
            report_lines.append("")

        file_only_figures.setdefault(scenario, [
            f"### {scenario.upper()} Figures",
            "",
            f"![{scenario} initial loadings]({scenario}_initial_loadings.png)",
            "",
            f"![{scenario} K trajectory]({scenario}_k_trajectory.png)",
            "",
            f"![{scenario} metrics comparison]({scenario}_metrics_comparison.png)",
            "",
            f"![{scenario} covariance heatmaps]({scenario}_covariance_heatmaps.png)",
            "",
            f"![{scenario} posterior loadings]({scenario}_posterior_loadings.png)",
            "",
        ])

        combined_json["scenarios"][scenario] = {
            "title": first_m["scenario_title"],
            "multichain_rhat": rhat,
            "runs": [m for m, _ in entries],
        }

    step_summary_md = "\n".join(report_lines) + "\n"
    full_file_lines = list(report_lines)
    for sc_figs in file_only_figures.values():
        full_file_lines.extend(sc_figs)
    report_md = "\n".join(full_file_lines) + "\n"

    report_path = out_dir / "summary_report.md"
    report_path.write_text(report_md, encoding="utf-8")
    (out_dir / "init_sensitivity_results.json").write_text(
        json.dumps(combined_json, indent=2), encoding="utf-8"
    )

    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as fh:
            fh.write(step_summary_md)

    print(step_summary_md, flush=True)
    print(f"[summarize] wrote plots, summary_report.md, and init_sensitivity_results.json to {out_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    pw = sub.add_parser("worker", help="Run one (scenario, init_tag) MCMC chain")
    pw.add_argument("--scenario", choices=sorted(SCENARIO_SPECS), required=True)
    pw.add_argument("--init-tag", choices=("ibp", "svd"), required=True)
    pw.add_argument("--svd-k0", type=int, default=30)
    pw.add_argument("--svd-threshold", type=float, default=2.0)
    pw.add_argument("--max-factors", type=int, default=None)
    pw.add_argument("--n-iter", type=int, default=20000)
    pw.add_argument("--burn-in", type=int, default=10000)
    pw.add_argument("--thin", type=int, default=10)
    pw.add_argument("--alpha", type=float, default=1.0)
    pw.add_argument("--sampler-seed", type=int, default=2025)
    pw.add_argument("--cov-ess-stride", type=int, default=8)
    pw.add_argument("--output-dir", type=str, required=True)

    ps = sub.add_parser("summarize", help="Aggregate worker artifacts into tables and figures")
    ps.add_argument("--input-dir", type=str, required=True)
    ps.add_argument("--output-dir", type=str, required=True)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "worker":
        run_worker(args)
    elif args.command == "summarize":
        run_summarize(args)


if __name__ == "__main__":
    main()
