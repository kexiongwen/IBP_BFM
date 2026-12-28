# Section 6.1 · IBP simulation studies

Run the four IBP benchmarks for the covariance ESS, recovery error and
runtime tables in Section 6.1 of `SRSR_Gibbs/main.tex`. The scripts use
the local `NSFA_JAX` sampler. All inputs are included in this repository.

## Quick check on a CPU

Run from the repository root with Python 3.12 or later. Use an environment
with NumPy and JAX, or install the experiment dependencies first.

```bash
python -m pip install -r simulation_studies/requirements.txt
python simulation_studies/run_experiment1_ppca_ibp.py --smoke
```

Each `--smoke` run uses the original data dimensions and the first dataset
by default. It runs 60 sweeps, discards 20 and keeps every second draw
(20 draws). This checks the pipeline only. It cannot establish convergence
or provide paper estimates. Set `JAX_PLATFORMS=cpu` to select the CPU on
a machine with a GPU.

## Full runs

Use an NVIDIA Tesla T4 with a CUDA-enabled JAX installation for paper
timings. The reference environment used JAX 0.11.1. On a Linux system
with a compatible CUDA 12 setup, the reference dependency is
`jax[cuda12]>=0.8.1`. Check the active device before launching.

```bash
python -c 'import jax; print(jax.__version__, jax.devices())'
python simulation_studies/run_experiment1_ppca_ibp.py
python simulation_studies/run_experiment1_standard_normal_ibp.py
python simulation_studies/run_experiment2_ppca_ibp.py
python simulation_studies/run_experiment2_standard_normal_ibp.py
```

Each command runs 50 datasets sequentially. Each chain uses 20,000 sweeps,
including 10,000 burn-in sweeps. Every tenth post-burn-in draw is kept.
Use the same device and capacity for comparisons. Run one process per
output directory and avoid competing workloads when timing.

| Option | Effect |
| --- | --- |
| `--smoke` | Select the short schedule and allow CPU execution. |
| `--max-reps N` | Process the first N datasets, including any already completed (1–50). The sweep schedule stays unchanged. |
| `--results-dir PATH` | Use this exact directory for one scenario and initialization. |
| `--max-factors M` | Set storage capacity (default 128). If a proposal overflows, restart with more capacity in a fresh directory. |
| `--allow-cpu` | Allow the full schedule on CPU. This can take a long time. |

The reference environment variables `SRSR_MAX_REPS`, `SRSR_RESULTS_DIR`
and `SRSR_ALLOW_CPU=1` also work. Command-line paths and replication
limits take precedence. Leave `SRSR_RESULTS_DIR` unset when running all
four commands with their default directories.

## Paired initialization discrepancy (Dis*)

[run_dis_star.py](run_dis_star.py) refits both starts on each dataset using
the same settings and seeds as the four benchmarks. Each fit averages
`G @ G.T + diag(sigma2)` over retained draws in float64. For each pair,
Dis* is the Frobenius distance between these two estimates divided by the
Frobenius norm of the true covariance. The original scalar recovery errors
alone cannot determine this distance.

```bash
python simulation_studies/run_dis_star.py --check-only
python simulation_studies/run_dis_star.py --smoke
python simulation_studies/run_dis_star.py --scenario 1 --max-reps 1
python simulation_studies/run_dis_star.py
```

The last command runs or resumes both scenarios on GPU, with 50 pairs
per scenario. Use `--scenario 1` or `--scenario 2` to select one. A prefix
limit includes already completed pairs. The short CPU-compatible
`--smoke` check uses one pair per scenario with the existing 60-sweep
schedule and a separate `smoke/` subdirectory.

By default, the script looks for both original benchmark directories
under `results/` (or `results/smoke/` for a short check). If neither is
present for a scenario, it computes Dis* and both recovery errors from
scratch. If either is present, it checks both histories before fitting.
Use `--history-dir PATH` to require matching checkpoints under a specific
directory or `--no-history` to skip the comparison. If historical files
appear after starting a run without them, resume with `--no-history`.
`--check-only` validates inputs and existing progress without fitting or writing.

Results go to `dis_star_results/experiment{1,2}_ibp/`. Use `--output-dir`
to change the root. Each fit supplies its own covariance ESS, recovery
error (RE) and pure sampling time, even when no history is available.

- `checkpoint.json` saves each completed pair with its seeds and `dis_star`.
  The `ppca` and `standard_normal` records each include `ess_nonzero`,
  `ess_zero`, their valid and undefined counts, `relative_covariance_error`,
  and `sampling_sec`. Timing includes burn-in and excludes ESS computation.
- After all pairs, `summary.json` reports `dis_star_mean`, sample `dis_star_sd`
  and historical RE checks. The `ppca` and `standard_normal` sections use
  the same aggregation as the individual benchmarks, including
  `ess_nonzero_mean`, `ess_zero_mean`, RE and sampling time means and
  sample SDs. See [Reading the summary](#reading-the-summary) below.
- `ppca_pending.npz` holds the PPCA covariance and diagnostics until the
  pair is saved. Rerun with the same settings to resume. Keep one writer
  per scenario. Earlier paired checkpoints lack ESS and timing. Use a
  fresh `--output-dir` to rerun those pairs.

Review `re_mismatches` before combining the results with the original table.
Differences above `1e-10 + 1e-8 * historical_RE` are flagged. With no
history, mismatch statistics are `null`.

## Design and pairing

Both scenarios use 100 observations and five true factors.

| Scenario | Variables | True loadings and noise |
| --- | ---: | --- |
| 1 | 1,956 | Five unit-loading blocks of length 500, stride 364, unit noise variances. |
| 2 | 1,000 | Nonzero probability 1/3 with uniform (0, 1) loadings. Noise variances are uniform (0.1, 1). Truth is generated once with seed 12. |

The same row of [seed.txt](seed.txt) selects the dataset and the sampler
seed across starts. Standard normal initialization takes its own seed from
the matching row of [init_seed.txt](init_seed.txt). It starts with 50
Gaussian loading columns and unit noise variances. PPCA starts with up to
`min(50, rank(X) - 1)` axes. The data have known zero mean (`center=False`).
The number of active IBP factors changes during sampling.

The experiment sets the noise variance prior to IG(1, 0.3). Each active
factor has a Gamma(1, 1) loading precision prior. The IBP concentration
starts at 1 and is sampled with a Gamma(1, 1) prior. Gamma parameters are
shape and rate. Sampling uses float32 and `highest` matmul precision.

## Individual benchmark outputs and resume

Each combination has its own directory, for example
`simulation_studies/results/experiment1_ppca_ibp/`. Short runs go under
`results/smoke/` and full schedules on other hardware under
`results/non_t4/`. Only a complete 50-replication T4 run on the full
schedule sets `paper_run_complete` to true.

- **checkpoint.json** records the configuration, seeds, device and metrics
  after each completed dataset. Indices start at zero. Only summaries
  are saved, so an interrupted chain restarts from its seed.
- **summary.json** reports the results over all completed datasets when
  the command finishes. Rerun the same command to resume or rebuild the
  summary. A smaller limit preserves previously completed replications.
  A changed configuration, device, version or seed list requires a separate
  directory.

For example, these two commands exercise resume with two short chains.

```bash
python simulation_studies/run_experiment2_standard_normal_ibp.py --smoke --max-reps 1
python simulation_studies/run_experiment2_standard_normal_ibp.py --smoke --max-reps 2
```

### Reading the summary

- `ess_nonzero_mean` and `ess_zero_mean` cover the covariance upper triangle,
  including the diagonal, partitioned by the **true** covariance. The
  float64 calculation uses Geyer's initial monotone sequence and caps ESS
  at the number of draws. Each replication yields the minimum, quartiles,
  median, maximum, mean and population SD. Each statistic is then averaged
  across datasets with equal weights.
- `ess_nonzero_count` and `ess_zero_count` record total, valid and undefined
  traces, summed over replications in the summary. Constant traces have
  undefined ESS and are excluded within each group. If an entire group is
  undefined for any replication, its aggregate statistics are JSON `null`.
- `relative_covariance_error_mean` and `relative_covariance_error_sd`
  summarize the relative Frobenius error. The estimator averages
  `G @ G.T + diag(sigma2)` over retained draws, including any zero-padded
  columns. Fixed-column loading diagnostics do not apply to the IBP tables.
- `sampling_sec_mean` and `sampling_sec_sd` use the synchronized execution
  time of compiled scans, including burn-in. Initial setup, compilation,
  host transfers, checks after each scan and diagnostics are excluded.
  Each checkpoint also records the broader sampler time as `runtime_sec`.
  Across replications, error and runtime use sample SD (0 for one run).

The data generators, seed files and covariance diagnostics follow
`SRSR_GS/simulation_studies` at revision `5f42109`. The adapted experiment
code is distributed with the reference [GPL-2.0-only license](LICENSE).
