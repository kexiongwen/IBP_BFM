# NSFA-JAX

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![JAX](https://img.shields.io/badge/JAX-enabled-orange.svg)](https://github.com/jax-ml/jax)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](pyproject.toml)

**Nonparametric sparse factor analysis with an Indian buffet process prior, implemented in JAX.**

NSFA-JAX infers sparse factor loadings and the number of active factors without fixing the factor count in advance. It follows Knowles and Ghahramani (2011), combining collapsed Gibbs updates with Metropolis–Hastings factor birth, death, and replacement moves.

## Highlights

- **Nonparametric sparsity:** one-parameter IBP prior over the loading support.
- **Bayesian inference:** collapsed elementwise Gibbs updates and collapsed MH feature moves.
- **JAX-accelerated:** compiled scans, static padded storage, active-column caching, and device-side thinning.
- **Flexible noise models:** diagonal, isotropic, or hierarchically coupled observation noise.
- **Missing-data support:** conditional imputation and held-out predictive diagnostics.
- **Convenient APIs:** sklearn-style `GibbsNSFA` and functional `GS_NSFA` interfaces.
- **Posterior diagnostics:** full factor-count and concentration traces, move counts, ESS, and MCSE.

## Installation

Python 3.12 or later is required.

```bash
python -m pip install -e .
```

Optional dependencies:

```bash
# Tests
python -m pip install -e ".[test]"

# Demo plots and notebook diagnostics
python -m pip install -e ".[demo,ess]"
```

For GPU execution, install the appropriate JAX build for your platform before installing NSFA-JAX.

## Quick start

```python
import numpy as np
from NSFA_JAX import GibbsNSFA

rng = np.random.default_rng(0)

# N observations, D features, and three true factors
G_true = np.zeros((60, 3))
G_true[:20, 0] = 1.0
G_true[20:40, 1] = 1.5
G_true[40:, 2] = 0.8

Y = rng.standard_normal((400, 3)) @ G_true.T
Y += np.sqrt(0.5) * rng.standard_normal(Y.shape)

model = GibbsNSFA(
    max_factors=20,
    n_iter=2000,
    burn_in=1000,
    thin=5,
    seed=2025,
).fit(Y)

print(model.k_summary())
print(model.n_factors())
print(model.Sigma_mean_.shape)
print(model.chain_diagnostics_)
```

Public APIs accept observations in `(N, D)` layout. Internally, the sampler uses the paper's `(D, N)` orientation.

### Useful estimator attributes

| Attribute | Description |
| --- | --- |
| `G_samples_` | Retained loading draws, shaped `(S, D, max_factors)` |
| `Z_samples_` | Loading-support draws derived from `G_samples_ != 0` |
| `sigma2_samples_` | Retained observation-noise variances |
| `K_samples_` | Active factor count for each retained draw |
| `alpha_samples_` | Retained IBP concentration draws |
| `G_hat_` | Raw column-wise posterior mean of the loadings |
| `Sigma_mean_` | Posterior mean of \(GG^\top + \operatorname{diag}(\sigma^2)\) |
| `posterior_inclusion_probabilities_` | Inclusion frequencies by storage slot |
| `move_counts_` | Birth, death, replacement, and acceptance counts |
| `chain_diagnostics_` | ESS, ESS/second, MCSE, and autocorrelation-time estimates |
| `timings_` | Initialization, compilation, sampling, and output timings |

Here, `S = (n_iter - burn_in) // thin`.

> [!NOTE]
> Factor identities can change between draws. `G_hat_` and slot-wise inclusion probabilities are **not** aligned factor estimates. `Sigma_mean_` is invariant to factor signs and permutations. NSFA-JAX does not perform varimax, RSP, or other factor alignment.

Conditional factor scores can be generated on demand:

```python
X_draws = model.sample_factors(Y, seed=1)
# Shape: (S, max_factors, N)
```

## Model

Internally, observations are stored as \(Y\in\mathbb{R}^{D\times N}\):

\[
Y = GX + E, \qquad X_{kn}\sim N(0,1),
\]

\[
G_{dk}\mid Z_{dk}=1\sim N(0,\lambda_k^{-1}),
\qquad
G_{dk}\mid Z_{dk}=0=0.
\]

The binary matrix \(Z\) follows a one-parameter IBP prior. For a row of length \(D\):

- Existing non-singleton feature probability: \(m_{-d,k}/D\).
- New feature count: \(\operatorname{Poisson}(\alpha/D)\).
- All Gamma distributions use **shape-rate** parameterization.

## Initialization

Both `GibbsNSFA` and `GS_NSFA` accept three starts. They use the same Gibbs and MH updates after initialization.

| `init` | Initial state | Partial observations |
| --- | --- | --- |
| `"ibp"` (default) | Sequential IBP support, Gaussian active loadings and scores, and prior draws for sampled hyperparameters | Supported |
| `"ppca"` | Unrotated probabilistic PCA loadings and a conditional draw of factor scores | Complete data only |
| `"gaussian"` | Independent standard normal loadings and a conditional draw of factor scores | Complete data only |

### Gaussian initialization

```python
model = GibbsNSFA(
    max_factors=128, init="gaussian", gaussian_k=50, init_seed=2026, seed=2025,
).fit(Y)
print(model.raw_output_["K_init"])
```

The first `gaussian_k` columns of `G` are independent standard normal draws. The remaining columns are zero and the support is `Z = (G != 0)`. The default count is 50, independent of the data rank. Choose `1 <= gaussian_k <= max_factors` and leave room for births.

Loading precisions and residual variances start at **1** and are updated from the first sweep. With `sample_loading=False` or `sample_noise=False`, the corresponding quantity stays at `fixed_loading_precision` or `1 / fixed_noise_precision` throughout, including initialization.

`init_seed` controls the NumPy draw of the active loading block before padding. Changing `max_factors` alone preserves these loadings. The sampler's `seed` controls the initial score draw conditional on the data, loadings and residual variances, then the subsequent sweeps. Both `gaussian_k` and `init_seed` apply only to the Gaussian start.

### PPCA initialization

Use the data from the quick start above.

```python
model = GibbsNSFA(max_factors=80, init="ppca", seed=2025).fit(Y)
print(model.raw_output_["K_init"])
```

PPCA uses a float64 thin SVD of the prepared data. It keeps `q = min(50, r - 1)` axes, where `r` is the number of singular values above `max(N, D) * eps(float32) * d_max`. The numerical rank must be at least two.

For eigenvalues `d² / N`, the initial noise variance is the sum of discarded eigenvalues divided by `D - q`, including implicit zeros when `D > N`. Each retained principal axis is scaled by the square root of its eigenvalue minus this variance, floored at zero. PPCA applies no loading threshold. The support is exactly `G != 0`, so a tied eigenvalue can leave fewer than `q` active factors. Unused slots stay zero at initialization.

The first score draw uses the Gaussian conditional given the data, loadings, and noise variances. With `sample_noise=False`, the loadings still use the PPCA estimate and the score draw uses the configured fixed variance. The sampler's `seed` controls this draw and the subsequent sweeps through separate random keys.

Choose `max_factors` large enough for `q` and leave room for births. The sampler raises an error if `q` exceeds capacity. The example uses 80 slots for the quick-start data.

When trying PPCA on the two demo datasets, start with `max_factors=128`. In a short CPU run with `center=False` and `seed=2025`, both datasets started with 50 dense factors. The notebooks' original capacities of 64 and 50 overflowed during the first sweep. With 128 slots, both runs completed 30 sweeps. Longer runs may still require more space.

## Sampling options

The defaults sample diagonal noise variances, per-factor loading precisions, and \(\alpha\).

| Option | Purpose |
| --- | --- |
| `sample_alpha=False` | Fix \(\alpha\) at its initial value |
| `sample_noise=False` | Use `fixed_noise_precision` instead |
| `sample_loading=False` | Use `fixed_loading_precision` instead |
| `isotropic=True` | Share one observation-noise variance |
| `share_noise=True` | Couple diagonal noise dimensions hierarchically |
| `per_factor=False` | Share one loading precision across factors |
| `learn_loading_scale=True` | Sample the hierarchical loading rate |
| `proposal_pi=0` | Use the original prior-only Poisson feature proposal |
| `proposal_pi=0.1` | Use the accelerated singleton mixture proposal (default) |
| `init="ppca"` | Use probabilistic PCA on complete data |
| `init="gaussian"` | Draw Gaussian loadings on complete data with `gaussian_k=50` and `init_seed=2026` by default |

`proposal_pi` must remain in `[0, 1)` after float32 conversion.

The functional interface exposes the same sampler directly:

```python
from NSFA_JAX import GS_NSFA

out = GS_NSFA(
    Y,
    max_factors=20,
    n_iter=2000,
    burn_in=1000,
    thin=5,
    seed=2025,
)
```

It returns retained draws, full post-burn-in `K_trace` and `alpha_trace`, predictive metrics, move counts, diagnostics, timings, and the final sampler state. Unlike `GibbsNSFA`, it expects already centered data.

## Factor capacity

JAX requires static array shapes, so the sampler stores:

- `Z` and `G` as `(D, max_factors)`;
- `X` as `(max_factors, N)`.

> [!IMPORTANT]
> `max_factors` is **storage capacity, not a finite-IBP prior**. Initialization or a birth proposal that exceeds capacity raises an error; proposals are never clipped to make a chain appear valid. Increase `max_factors` and rerun if overflow occurs.

A larger capacity increases compilation, memory, and linear-algebra costs.

## Missing values

Pass an `observed_mask` with the same shape as `Y`. A `True` entry means observed. Use the default `init="ibp"` if any entries are missing. PPCA and Gaussian starts accept an omitted mask or an all-`True` mask.

```python
model = GibbsNSFA(max_factors=20, seed=2025)
model.fit(Y, observed_mask=mask)
```

- Masked entries are conditionally imputed by default (`add_noise_to_mv=True`).
- Only genuinely observed entries contribute to likelihood and noise updates.
- Numerical values under a `False` mask are retained as held-out truth for predictive MSE and log likelihood.
- `Y` must therefore be finite everywhere, including masked positions.
- With `center=True`, feature offsets use observed entries only; a completely unobserved feature raises an error.

## Section 6.1 simulation studies

See the [IBP simulation guide](simulation_studies/README.md) for the two
scenarios, PPCA and standard normal starts, paired seeds, checkpointing,
and covariance ESS, recovery error and runtime summaries.

```bash
python simulation_studies/run_experiment1_ppca_ibp.py --smoke
```

## Section 6.2 SHIP-TREND study

The [study guide](data/README.md) explains how to reproduce the IBP
results for Tables 5 and 6 using 1,162 whole-blood expression probes from
GSE36382. Each of 50 repetitions draws 120 participants without replacement
from a pool of 400. Both PPCA and standard normal starts use the same subset.
All repetitions share a fixed test set of 591 participants. The analysis
centres each probe without rescaling it.

Run the Section 6.2 tests on synthetic data without downloading the cohort.

```bash
python -m pytest -q data/test_ship.py
```

## Demos

Two synthetic scenarios reproduce the data generators used by the CSP_BFM notebooks:

| Demo | Scenario | Command |
| --- | --- | --- |
| 1 | Five overlapping sparse blocks, `N=100`, `D=1956` | `python -m demos.demo1 --quick` |
| 2 | Random sparse loadings, heteroscedastic noise, `N=100`, `D=1000` | `python -m demos.demo2 --quick` |

Useful options:

```bash
python -m demos.demo1 --quick --max-factors 64 --seed 2025
python -m demos.demo2 --n-iter 2000 --burn-in 1000 --thin 10
python -m demos.demo1 --quick --metrics demo1_metrics.json
```

The full schedules use 20,000 sweeps with 10,000 burn-in sweeps. `--quick` runs only 200 sweeps with 100 burn-in sweeps and is an execution smoke test, **not** evidence of posterior convergence.

The notebooks [demo1.ipynb](demos/demo1.ipynb) and [demo2.ipynb](demos/demo2.ipynb) provide additional posterior plots, subspace-recovery analysis, support recovery, and covariance ESS diagnostics.

## Implementation notes

- Active IBP column counts, residuals, and score norms are updated incrementally.
- A sweep-level cache traverses only globally active columns and refreshes after support changes.
- Zero- and one-factor proposals use specialized paths; larger proposals use a rank-one Woodbury update.
- Latent Gaussian scores use two triangular solves and `(max_factors, N)` random noise.
- Thinning occurs inside the compiled scan, reducing intermediate host transfers.
- The public sampler uses float32; covariance summaries and scalar diagnostics accumulate in float64.
- Retained loading draws still require host memory, and a full covariance summary still requires a `D × D` array.

Chain diagnostics describe Monte Carlo precision for the observed trace. They do not prove convergence, detect unvisited posterior modes, or replace multi-chain diagnostics such as R-hat.

## Project structure

```text
NSFA_JAX/
├── GS_NSFA.py          # Functional driver, initialization, and compiled scans
├── gibbs.py            # sklearn-style GibbsNSFA estimator
├── _ppca.py            # PPCA loadings and initial noise variance
├── ZG_sample.py        # Collapsed elementwise Z/G updates
├── birth_sample.py     # MH factor birth, death, and replacement
├── eta_sample.py       # Latent-score conditional draws
├── Sigma2_sample.py    # Observation-noise updates
├── hyper_sample.py     # Loading-precision and alpha updates
├── _factor_scores.py   # On-demand posterior factor scores
├── _posterior.py       # Label-invariant covariance summaries
└── _diagnostics.py     # Single-chain precision diagnostics
data/                   # Section 6.2 SHIP-TREND experiment and synthetic tests
demos/
├── data.py             # Synthetic data generators
├── evaluate.py         # Shared evaluation and metrics
├── demo1.py / demo1.ipynb
└── demo2.py / demo2.ipynb
```

## Reference

David A. Knowles and Zoubin Ghahramani (2011). **Nonparametric Bayesian Sparse Factor Models with Application to Gene Expression Modeling.** *The Annals of Applied Statistics*, 5(2B), 1534–1552.

[DOI: 10.1214/10-AOAS435](https://doi.org/10.1214/10-AOAS435)

## License

Released under the MIT License.
