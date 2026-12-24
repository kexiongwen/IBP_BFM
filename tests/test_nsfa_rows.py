"""State and scan-order checks for the public IBP row kernels."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from NSFA_JAX import ZG_birth_sweep, birth_death_row, sample_ZG_row


def _trials(fn, cases, repeats=24):
    # Exercise several keys without tying a test to the sampler's key layout.
    inputs = jnp.repeat(jnp.asarray(cases, jnp.float32), repeats, axis=0)
    keys = jax.random.split(jax.random.PRNGKey(817), len(inputs))
    return jax.device_get(jax.lax.map(lambda args: fn(*args), (keys, inputs)))


def test_existing_columns_visit_ascending_slots_with_fresh_residuals():
    # Slots 1 and 3 have identical scores. Slot 1 should absorb the signal
    # before slot 3 is visited. Slot 2 belongs only to row 0 and must survive.
    x = jnp.array([[0, 0], [1, -1], [1, 1], [1, -1]], jnp.float32)
    g = jnp.array([[0, 0, 2, 0], [0, 1, 0, 1]], jnp.float32)
    y = jnp.array([[12, -8], [3, -1]], jnp.float32)
    z = g != 0
    residual = y - g @ x

    def update(key, _):
        return sample_ZG_row(
            key, 0, x, g, z, residual, z.sum(0), (x**2).sum(1),
            jnp.ones(4), jnp.full(2, 1e-6),
        )

    new_g, new_z, new_e, counts = _trials(update, [0])
    assert new_z[:, 0, 1].all()
    assert new_z[:, 0, 3].mean() < 0.25
    assert np.all(new_g[:, 0, 2] == 2)
    assert np.all(new_g[:, 1] == np.asarray(g[1]))
    np.testing.assert_array_equal(new_g != 0, new_z)
    np.testing.assert_array_equal(counts, new_z.sum(axis=1))
    np.testing.assert_allclose(new_e, np.asarray(y) - new_g @ np.asarray(x), atol=2e-6)


@pytest.mark.parametrize(
    "sample_loading, per_factor", [(False, True), (True, False), (True, True)]
)
def test_public_birth_row_updates_all_caches(sample_loading, per_factor):
    def update(key, case):
        old, signal, alpha, pi = case
        # Column 0 is shared. Only column 2 may be a singleton on entry.
        g = jnp.zeros((2, 4)).at[:, 0].set(jnp.array([1.25, -0.5]))
        g = g.at[0, 2].set(old)
        z = g != 0
        x = jnp.zeros((4, 8)).at[0].set(jnp.linspace(-1, 1, 8))
        x = x.at[2].set(jnp.where(old != 0, 1.0, 0.0))
        y = (g[:, :1] @ x[:1]).at[0].add(signal)
        precision = jnp.full(4, 2.5)
        if sample_loading and per_factor:
            precision = jnp.where(z.any(axis=0), precision, 1.0)
        result = birth_death_row(
            key, 0, y, x, g, z, y - g @ x, z.sum(0), (x**2).sum(1),
            precision, alpha, jnp.ones(2), 1.0, 1.0, pi, 1.0,
            sample_loading=sample_loading, per_factor=per_factor,
            return_diagnostics=True,
        )
        return g, x, precision, y, result

    old_g, old_x, old_precision, y, result = _trials(update, [
        # Initial singleton loading, residual signal, alpha, proposal_pi.
        [0, 0, 0.001, 0],       # empty proposal
        [3, 0, 0.001, 0],       # death
        [0, 0, 0.001, 0.999],   # rejected birth
        [0.01, 12, 2, 0.999],   # replacement
        [0, 12, 4, 0],          # Poisson proposals include multi-factor births
    ])
    g, z, x, precision, xx, counts, e, overflow, proposed, accepted, moves = result
    np.testing.assert_array_equal(g != 0, z)
    np.testing.assert_array_equal(counts, z.sum(axis=1))
    np.testing.assert_allclose(xx, (x**2).sum(axis=2), rtol=2e-6)
    np.testing.assert_allclose(e, (y - g @ x)[:, 0], atol=5e-6)
    np.testing.assert_array_equal(g[:, :, 0], old_g[:, :, 0])
    np.testing.assert_array_equal(g[:, 1], old_g[:, 1])
    np.testing.assert_array_equal(x[:, 0], old_x[:, 0])
    assert np.all(x[counts == 0] == 0)
    assert np.all(np.isfinite(precision) & (precision > 0))
    if sample_loading and per_factor:
        assert np.all(precision[counts == 0] == 1)
        assert np.all(precision[:, 0] == 2.5)
    else:
        np.testing.assert_array_equal(precision, old_precision)

    before = (old_g[:, 0, 2] != 0).astype(int)
    after = z[:, 0, 1:].sum(axis=1)
    noop = (accepted == 1) & (before == 0) & (after == 0)
    assert np.all(proposed == 1)
    assert not np.any(overflow & (accepted == 1))
    expected = np.column_stack([
        proposed, accepted, ~noop, accepted * (after > before),
        accepted * (after < before), accepted * ((after == before) & (before > 0)),
        noop,
    ])
    np.testing.assert_array_equal(moves, expected)
    assert np.all(moves[:, 3:].sum(axis=0) > 0)
    assert np.any(after >= 2)
    assert np.any((accepted == 0) & ~overflow)
    untouched = (accepted == 0) | noop
    for now, previous in ((g, old_g), (x, old_x), (precision, old_precision)):
        np.testing.assert_array_equal(now[untouched], previous[untouched])


def test_sweep_refreshes_slots_after_birth_or_replacement_and_checks_capacity():
    def sweep(key, case):
        old, full = case
        g = jnp.zeros((2, 4)).at[0, 2].set(old).at[1].set(full)
        y = jnp.full((2, 8), jnp.where(full > 0, 0.0, 20.0))
        return ZG_birth_sweep(
            key, y, jnp.zeros((4, 8)), g, g != 0, jnp.ones(4),
            jnp.float32(0.01), jnp.ones(2), 1.0, 1.0, jnp.float32(0.99999), 1.0,
            sample_loading=False, per_factor=True, return_diagnostics=True,
        )

    _, z, _, _, overflow, _, _, moves = _trials(sweep, [[0, 0], [0.001, 0], [0, 1]])
    births, replacements, full = np.split(np.arange(len(z)), 3)
    # With a strong signal in both rows the new slot should be visited and
    # activated in row 1. Its own birth proposal cannot select row 0's slot.
    new_slot = ~overflow & ~z[:, 0, 2] & (z[:, 0].sum(axis=1) == 1)
    for group, expected_replacements in ((births, 0), (replacements, 1)):
        moved = group[new_slot[group]]
        assert moved.size > 0
        assert np.all(moves[moved, 5] == expected_replacements)
        shared = np.any(z[moved, 0] & z[moved, 1], axis=1)
        assert shared.mean() > 0.5

    # Every slot is already held by row 1. A 0 -> 1 proposal in row 0 must
    # trigger overflow even when its likelihood bound permits early rejection.
    full_overflow = full[overflow[full]]
    assert full_overflow.size > 0
    assert np.all(moves[full_overflow] == [1, 0, 1, 0, 0, 0, 0])
