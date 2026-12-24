"""Independent distribution checks for the IBP row updates."""

from itertools import product
import math

import jax
import jax.numpy as jnp
import numpy as np

from NSFA_JAX import ZG_conditional, sample_ZG_row
from NSFA_JAX.birth_sample import _sample_birth_counts, birth_log_acceptance


def _poisson_log_mass(k, rate):
    return k * math.log(rate) - rate - math.lgamma(k + 1)


def _log_weight(g, k, residual, sigma2, gamma, pi, scale):
    """Full log likelihood + log IBP count mass - log proposal in float64."""
    variance = float(sigma2) + np.dot(g, g)
    ll = -0.5 * np.sum(np.log(2 * np.pi * variance) + residual**2 / variance)
    base = math.log1p(-pi) + _poisson_log_mass(k, scale * gamma)
    spike = math.log(pi) if pi and k == 1 else -np.inf
    return ll + _poisson_log_mass(k, gamma) - np.logaddexp(base, spike)


def test_birth_mh_matches_full_log_masses_and_likelihoods():
    # Match the inputs seen by the sampler, especially the last float32 below 1.
    settings = np.asarray([
        (0.001, 0.1, 1.0),
        (0.005, 0.0, 1.0),
        (0.35, 0.0, 2.5),
        (1.8, 0.3, 0.25),
        (0.04, np.nextafter(np.float32(1), np.float32(0)), 3.0),
        (50.0, 0.4, 2.5),  # exp(125) would overflow float32
    ], dtype=np.float32).astype(np.float64)
    residual = np.array([0.375, -0.25, 1.25, 0.875, -2.0], dtype=np.float64)
    cases, expected = [], []
    for (gamma, pi, scale), old, new in product(settings, range(4), range(4)):
        # Unequal norms also exercise replacements when old == new > 0.
        current_g = np.array([0.25, -0.5, 0.75]) * (np.arange(3) < old)
        g = np.array([-0.75, 0.125, 1.5]) * (np.arange(3) < new)
        args = (residual, 0.625, gamma, pi, scale)
        expected.append(
            _log_weight(g, new, *args) - _log_weight(current_g, old, *args)
        )
        cases.append((g, current_g, residual, 0.625, new, old, gamma, pi, scale))

    inputs = [
        jnp.asarray(col, dtype=jnp.int32 if i in (4, 5) else jnp.float32)
        for i, col in enumerate(zip(*cases))
    ]
    result = jax.jit(jax.vmap(birth_log_acceptance))(*inputs)
    np.testing.assert_allclose(result, expected, rtol=3e-6, atol=4e-6)


def _check_frequency(indicator, probability):
    # Six binomial standard errors, with one count for rounding.
    mean = indicator.size * probability
    assert abs(indicator.sum() - mean) <= 6 * math.sqrt(mean * (1 - probability)) + 1


def test_batch_birth_count_law_and_independence():
    # Compare independent pairs both next to one another and half a batch apart.
    n = 2**15
    draw = jax.jit(_sample_birth_counts, static_argnums=(1,))
    for seed, (gamma, pi, scale) in enumerate([(0.5, 0.0, 1.5), (1.25, 0.4, 0.5)]):
        params = map(jnp.float32, (gamma, pi, scale))
        counts = np.asarray(draw(jax.random.PRNGKey(seed), n, *params))
        assert counts.shape == (n,) and counts.dtype == np.int32
        assert np.all(counts >= 0)
        probabilities = [
            (1 - pi) * math.exp(_poisson_log_mass(k, gamma * scale)) + pi * (k == 1)
            for k in range(3)
        ]
        probabilities.append(1 - sum(probabilities))
        bins = np.minimum(counts, 3)
        for k, p in enumerate(probabilities):
            _check_frequency(bins == k, p)
        for left, right in [(bins[::2], bins[1::2]), np.split(bins, 2)]:
            for a, b in product(range(4), repeat=2):
                _check_frequency(
                    (left == a) & (right == b), probabilities[a] * probabilities[b]
                )


def _dense_conditional(y, x, prior_variance, sigma2, p):
    """Integrate the scalar loading using the joint Gaussian covariance."""
    null_cov = np.eye(y.size) * sigma2
    cov = null_cov + prior_variance * np.outer(x, x)
    cross = x * prior_variance
    weights = np.linalg.solve(cov, cross)
    mu = weights @ y
    variance = prior_variance - weights @ cross

    def log_density(c):
        return -0.5 * (np.linalg.slogdet(c)[1] + y @ np.linalg.solve(c, y))

    odds = p / (1 - p) * np.exp(log_density(cov) - log_density(null_cov))
    return odds / (1 + odds), mu, variance


def test_zg_conditional_and_draws_in_noncontiguous_slots():
    # Orthogonal scores make the two exact posteriors independent despite
    # sequential updates. One slot starts present in this row, the other absent.
    X = np.zeros((4, 4))
    X[1], X[3] = [1, 0.5, -0.5, 0], [0, 1, 1, 0.5]
    G = np.zeros((5, 4))
    G[:, 1], G[:, 3] = [0.75, 0.25, -1, 0.5, 0], [0, 0, -0.25, 0, 1]
    Y = np.zeros((5, 4))
    Y[0] = [1, 0.75, -0.5, -1.5]
    sigma2 = np.full(5, 0.75)
    precisions = np.array([1, 1.25, 1, 0.875])
    counts = (G != 0).sum(axis=0).astype(np.int32)
    xx = np.sum(X**2, axis=1)
    operands = (X, G, Y - G @ X, xx, precisions, sigma2, Y[0])
    x, g, e, norms, lam, noise, y0 = (
        jnp.asarray(a, dtype=jnp.float32) for a in operands
    )

    def draw(key):
        gn, zn, _, _ = sample_ZG_row(
            key, 0, x, g, g != 0, e, jnp.asarray(counts), norms, lam, noise
        )
        return gn[0], zn[0]

    keys = jax.random.split(jax.random.PRNGKey(1234), 2**14)
    gs, zs = map(np.asarray, jax.jit(jax.vmap(draw))(keys))
    assert np.all(gs[~zs] == 0)
    assert not zs[:, [0, 2]].any()
    joint_p = 1.0
    for k in (1, 3):
        m = counts[k] - int(G[0, k] != 0)
        p, mu, var = _dense_conditional(
            Y[0], X[k], 1 / precisions[k], sigma2[0], m / len(G)
        )
        precision, mean, logit = ZG_conditional(
            y0, x[k], norms[k], m, len(G), lam[k], 1 / noise[0]
        )
        np.testing.assert_allclose(
            [precision, mean, jax.nn.sigmoid(logit)], [1 / var, mu, p], rtol=2e-6
        )
        _check_frequency(zs[:, k], p)
        active = gs[zs[:, k], k].astype(np.float64)
        assert abs(active.mean() - mu) < 6 * math.sqrt(var / active.size)
        variance_se = var * math.sqrt(2 / (active.size - 1))
        assert abs(active.var(ddof=1) - var) < 6 * variance_se
        joint_p *= p

    both = zs[:, 1] & zs[:, 3]
    _check_frequency(both, joint_p)
    assert abs(np.corrcoef(gs[both, 1], gs[both, 3])[0, 1]) < 6 / math.sqrt(both.sum())
