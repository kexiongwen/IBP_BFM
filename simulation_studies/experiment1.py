"""Overlapping blocks and shared simulation inputs, adapted from SRSR_GS 5f42109."""

from pathlib import Path

import numpy as np


N = 100
P = 1956
K_TRUE = 5
BLOCK_STRIDE = 364
BLOCK_SIZE = 500
N_REPLICATIONS = 50
SEED_PATH = Path(__file__).with_name("seed.txt")
INIT_SEED_PATH = Path(__file__).with_name("init_seed.txt")


def _read_seeds(path: Path) -> list[int]:
    seeds = [int(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
    if len(seeds) != N_REPLICATIONS:
        raise ValueError(f"{path.name}: expected {N_REPLICATIONS} seeds, got {len(seeds)}")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"{path.name}: duplicate seeds")
    if any(not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError(f"{path.name}: seeds must be unsigned 32-bit integers")
    return seeds


def load_seeds() -> list[int]:
    """Read the dataset seeds in replication order."""
    return _read_seeds(SEED_PATH)


def load_init_seeds(*, data_seeds) -> list[int]:
    """Read the paired Gaussian loading seeds, separate from the dataset seeds."""
    seeds = _read_seeds(INIT_SEED_PATH)
    if not set(seeds).isdisjoint(data_seeds):
        raise ValueError("Initialization seeds must be disjoint from dataset seeds")
    return seeds


def build_scenario1_truth():
    """Return the five overlapping loading blocks, unit noise and covariance."""
    B_true = np.zeros((P, K_TRUE), dtype=np.float64)
    for k in range(K_TRUE):
        start = k * BLOCK_STRIDE
        B_true[start:start + BLOCK_SIZE, k] = 1.0
    omega_true = np.ones(P, dtype=np.float64)
    return B_true, omega_true, B_true @ B_true.T + np.diag(omega_true)


def generate_dataset(seed, B_true, omega_true, n=N):
    """Draw float64 observations in the reference order, factors before noise."""
    rng = np.random.default_rng(int(seed))
    p, k = B_true.shape
    eta = rng.standard_normal((n, k))
    eps = rng.standard_normal((n, p)) * np.sqrt(omega_true)
    return eta @ B_true.T + eps
