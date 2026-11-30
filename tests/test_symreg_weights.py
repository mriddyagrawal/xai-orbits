"""Tests for the inverse-error-variance weights of the exploratory [X2] search."""

import numpy as np
import pytest

from xai_orbits import data, readout, symreg
from xai_orbits.constants import DT
from xai_orbits.sampling import radius_bin


@pytest.fixture(scope="module")
def noisy_table():
    """A readout table whose 'model' is the truth plus radius-dependent position noise."""
    traj, _, _ = data.generate_test_set(data.TEST_SETS["in_range_test"], n_orbits=200)
    t_index = np.arange(1, traj.shape[1] - 1)
    truth = readout.truth_table(traj)
    rng = np.random.default_rng(0)
    sigma = 0.002 * (1.0 + truth["r"].to_numpy())           # error grows with radius
    noise = rng.standard_normal((len(truth), 2)) * sigma[:, None]
    pred = truth[["x_next", "y_next"]].to_numpy() + noise
    table = readout.table_from_predictions(traj, pred.reshape(traj.shape[0], len(t_index), 2), t_index)
    return table, sigma


def test_variance_matches_the_injected_error(noisy_table):
    table, sigma = noisy_table
    samples = symreg.build_samples(table)
    var = symreg.error_variance_by_bin(table, samples)
    use = np.isin(table["orbit"], samples.fit_orbits) & (table["t"] >= 20)
    bins = radius_bin(table["r"].to_numpy(), samples.edges)
    for b, row in var.iterrows():
        m = use & (bins == b)
        if m.sum() < 200:
            continue
        expected = np.mean((sigma[m] / DT**2) ** 2)
        assert row["error_variance"] == pytest.approx(expected, rel=0.15)
        assert row["n_rows"] == m.sum()


def test_weights_are_inverse_variance_and_normalised(noisy_table):
    table, _ = noisy_table
    samples = symreg.build_samples(table)
    rows = samples.fit[symreg.in_resolved_range(table["r"].to_numpy()[samples.fit], samples)]
    w = symreg.inverse_error_variance_weights(table, samples, rows)
    assert w.mean() == pytest.approx(1.0) and np.all(w > 0)
    var = symreg.error_variance_by_bin(table, samples)["error_variance"].to_numpy()
    bins = radius_bin(table["r"].to_numpy()[rows], samples.edges)
    assert np.allclose(w * var[bins], (w * var[bins])[0])      # w is proportional to 1 / variance
    # error grows with radius here, so outer rows must weigh less than inner rows
    r = table["r"].to_numpy()[rows]
    assert w[np.argmax(r)] < w[np.argmin(r)]


def test_weights_ignore_a_fd_newton_and_held_out_orbits(noisy_table):
    table, _ = noisy_table
    samples = symreg.build_samples(table)
    rows = samples.fit
    base = symreg.error_variance_by_bin(table, samples)["error_variance"].to_numpy()

    # Scrambling the a_FD, analytic and a_hat columns changes nothing: they are never read.
    scrambled = table.copy()
    for col in ("ax_fd", "ay_fd", "ax_an", "ay_an", "ax_hat", "ay_hat"):
        scrambled[col] = 123.0
    assert np.array_equal(symreg.error_variance_by_bin(scrambled, samples)["error_variance"].to_numpy(), base,
                          equal_nan=True)

    # Changing predictions on held-out orbits changes nothing: only fit orbits are used.
    held = table.copy()
    m = np.isin(held["orbit"], samples.held_orbits)
    held.loc[m, "x_pred"] += 5.0
    assert np.array_equal(symreg.error_variance_by_bin(held, samples)["error_variance"].to_numpy(), base,
                          equal_nan=True)

    # Changing predictions on fit orbits does change it.
    fit = table.copy()
    m = np.isin(fit["orbit"], samples.fit_orbits) & (fit["t"] >= 20)
    fit.loc[m, "x_pred"] += np.random.default_rng(1).normal(0, 0.05, size=m.sum())
    assert not np.allclose(symreg.error_variance_by_bin(fit, samples)["error_variance"].to_numpy(), base,
                           equal_nan=True)


def test_a_perfect_predictor_cannot_get_these_weights():
    traj, _, _ = data.generate_test_set(data.TEST_SETS["in_range_test"], n_orbits=60)
    truth = readout.truth_table(traj)
    samples = symreg.build_samples(truth)
    with pytest.raises(ValueError):
        symreg.inverse_error_variance_weights(truth, samples, samples.fit)


def test_protocols_for_the_exploratory_run():
    ivw, uni = symreg.PROTOCOLS["ivw_resolved"], symreg.PROTOCOLS["uniform_resolved"]
    assert ivw.weighted and ivw.weighting == "inverse_error_variance" and ivw.resolved_only
    assert ivw.niterations == 400 and ivw.seeds == (0, 1, 2)
    assert not uni.weighted and uni.resolved_only and uni.niterations == 400 and uni.seeds == (0, 1, 2)
    # the registered protocols are untouched
    assert symreg.PROTOCOLS["weighted"].weighting == "relative"
    assert symreg.PROTOCOLS["weighted_resolved"].weighting == "relative"
