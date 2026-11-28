"""Deterministic data generators for the two CSP demos."""

from dataclasses import dataclass

import numpy as np


@dataclass
class DemoData:
    """Observations ``Y`` with shape ``(n, p)`` and their true parameters."""

    Y: np.ndarray
    B0: np.ndarray
    sigma2_true: np.ndarray
    cov_true: np.ndarray


def make_demo1() -> DemoData:
    """Generate demo 1 with five overlapping loading blocks."""
    DATA_SEED = 1
    P, K0, N = 1956, 5, 100

    B0 = np.zeros((P, K0))
    for j in range(K0):
        B0[364 * j : 364 * j + 500, j] = 1.0
    cov_true = B0 @ B0.T + np.eye(P)

    np.random.seed(DATA_SEED)
    Y = np.random.multivariate_normal(np.zeros(P), cov_true, N)
    sigma2_true = np.diag(cov_true) - (B0**2).sum(1)
    return DemoData(Y, B0, sigma2_true, cov_true)


def make_demo2() -> DemoData:
    """Generate demo 2 with sparse loadings and heteroscedastic noise."""
    DATA_SEED = 2
    P, K0, N = 1000, 5, 100

    np.random.seed(DATA_SEED)
    B0 = np.random.binomial(1, 1 / 3, (P, K0)) * (
        0.5 + np.random.rand(P, K0)
    )
    sigma2_true = 0.1 + 0.9 * np.random.rand(P)
    cov_true = B0 @ B0.T + np.diag(sigma2_true)
    Y = np.random.multivariate_normal(np.zeros(P), cov_true, N)
    return DemoData(Y, B0, sigma2_true, cov_true)
