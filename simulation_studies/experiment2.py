"""Sparse loadings and heteroscedastic noise, adapted from SRSR_GS 5f42109."""

import numpy as np

from .experiment1 import K_TRUE, N, generate_dataset


P = 1000
TRUTH_SEED = 12


def build_scenario2_truth():
    """Keep the support, nonzero loadings and noise fixed across replications."""
    rng = np.random.default_rng(TRUTH_SEED)
    mask = rng.binomial(1, 1.0 / 3.0, size=(P, K_TRUE))
    B_true = mask * rng.uniform(0.0, 1.0, size=(P, K_TRUE))
    omega_true = rng.uniform(0.1, 1.0, size=P)
    return B_true, omega_true, B_true @ B_true.T + np.diag(omega_true)
