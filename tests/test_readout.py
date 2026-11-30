"""Tests for the implied-acceleration readout."""

import numpy as np
import pytest
import torch

from xai_orbits import data, readout
from xai_orbits.constants import DT, NUM_POINTS, effective_dt
from xai_orbits.train import build_model


class _Config:
    def __init__(self, block_size):
        self.block_size = block_size


class _StubModel(torch.nn.Module):
    """Stand-in with the upstream forward signature and a known rule.

    rule="extrapolate": prediction at position i is 2 x_i - x_{i-1} (x_0 at i = 0),
    i.e. straight-line motion, whose implied acceleration is exactly zero.
    rule="persist": prediction is x_i, whose implied acceleration is (p_{t-1} - p_t) / dt^2.
    """

    def __init__(self, block_size, rule):
        super().__init__()
        self.config = _Config(block_size)
        self.rule = rule
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, targets=None):
        assert x.shape[1] <= self.config.block_size
        if self.rule == "persist":
            return x.clone(), None
        prev = torch.cat([x[:, :1], x[:, :-1]], dim=1)
        return 2 * x - prev, None


@pytest.fixture(scope="module")
def orbits():
    traj, _, params = data.generate_test_set(data.TEST_SETS["in_range_test"], n_orbits=6)
    return traj, params


def test_true_next_positions_give_a_fd_exactly(orbits):
    traj, _ = orbits
    tab = readout.truth_table(traj)
    assert np.array_equal(tab["ax_hat"].to_numpy(), tab["ax_fd"].to_numpy())
    assert np.array_equal(tab["ay_hat"].to_numpy(), tab["ay_fd"].to_numpy())
    assert np.all(tab["pos_err"] == 0.0)
    # And a_FD is the textbook second difference with dt = 20/99.
    o, t = 3, 40
    expected = (traj[o, t + 1].astype(np.float64) - 2 * traj[o, t].astype(np.float64)
                + traj[o, t - 1].astype(np.float64)) / (20 / 99) ** 2
    row = tab[(tab.orbit == o) & (tab.t == t)].iloc[0]
    assert row.ax_fd == expected[0] and row.ay_fd == expected[1]


def test_readout_uses_effective_dt_not_nominal():
    assert DT == pytest.approx(20 / 99)
    a = readout.fd_acceleration([0.0, 0.0], [1.0, 0.0], [3.0, 0.0])
    assert a[0] == pytest.approx(1.0 / (20 / 99) ** 2)


def test_a_fd_converges_to_analytic_law_as_dt_shrinks():
    """Second-order convergence of the finite difference to -r/r^3."""
    worst = {}
    for dt in (0.2, 0.1, 0.01):
        pos, _ = data.integrate_orbit(e=0.3, a=1.0, angle=0.7, dt=dt, num_points=NUM_POINTS)
        tab = readout.truth_table(pos[None], dt=effective_dt(dt, NUM_POINTS))
        a_fd, a_an = readout.vec(tab, "fd"), readout.vec(tab, "an")
        worst[dt] = np.max(np.linalg.norm(a_fd - a_an, axis=1) / np.linalg.norm(a_an, axis=1))
    assert worst[0.01] < 1e-3
    assert worst[0.2] > 5e-3  # the coarse step really is coarse
    assert 3.0 < worst[0.2] / worst[0.1] < 5.0  # halving dt quarters the error


def test_analytic_acceleration_is_inverse_square_and_central():
    p = np.array([[2.0, 0.0], [0.0, -0.5], [3.0, 4.0]])
    a = readout.analytic_acceleration(p)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0 / np.linalg.norm(p, axis=1) ** 2)
    cos = np.sum(a * -p, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(p, axis=1))
    assert np.allclose(cos, 1.0)


@pytest.mark.parametrize("block_size,t_min", [(2, 1), (10, 9), (100, 1)])
def test_t_index_per_context(block_size, t_min):
    t = readout.readout_t_index(block_size)
    assert t[0] == t_min and t[-1] == NUM_POINTS - 2
    assert np.array_equal(t, np.arange(t_min, NUM_POINTS - 1))


@pytest.mark.parametrize("block_size", [2, 10, 100])
def test_straight_line_stub_has_zero_implied_acceleration(orbits, block_size):
    """Any misalignment between t, the inputs and the prediction would break this."""
    traj, _ = orbits
    tab = readout.readout_table(_StubModel(block_size, "extrapolate"), traj)
    assert np.max(np.abs(tab[["ax_hat", "ay_hat"]].to_numpy())) < 1e-4
    assert len(tab) == traj.shape[0] * len(readout.readout_t_index(block_size))


@pytest.mark.parametrize("block_size", [2, 100])
def test_persistence_stub_implies_minus_step_over_dt_squared(orbits, block_size):
    traj, _ = orbits
    tab = readout.readout_table(_StubModel(block_size, "persist"), traj)
    expected_x = (tab["x_prev"] - tab["x"]) / DT**2
    expected_y = (tab["y_prev"] - tab["y"]) / DT**2
    assert np.allclose(tab["ax_hat"], expected_x, atol=1e-9)
    assert np.allclose(tab["ay_hat"], expected_y, atol=1e-9)


@pytest.mark.parametrize("block_size", [2, 100])
def test_real_model_table_shapes_and_alignment(orbits, block_size):
    traj, _ = orbits
    model = build_model(block_size, init_seed=0)
    tab = readout.readout_table(model, traj)
    n = traj.shape[0]
    assert len(tab) == n * 98
    assert tab["t"].min() == 1 and tab["t"].max() == 98
    for o, t in [(0, 1), (2, 57), (n - 1, 98)]:
        row = tab[(tab.orbit == o) & (tab.t == t)].iloc[0]
        assert (row.x, row.y) == tuple(traj[o, t].astype(np.float64))
        assert (row.x_prev, row.y_prev) == tuple(traj[o, t - 1].astype(np.float64))
        assert (row.x_next, row.y_next) == tuple(traj[o, t + 1].astype(np.float64))
        assert row.r == pytest.approx(np.hypot(row.x, row.y))
    # a_FD does not depend on the model.
    truth = readout.truth_table(traj)
    assert np.array_equal(tab["ax_fd"].to_numpy(), truth["ax_fd"].to_numpy())


def test_context2_prediction_depends_only_on_the_last_two_points(orbits):
    """The 2-step readout at t must not see anything before t - 1."""
    traj, _ = orbits
    model = build_model(2, init_seed=0)
    pred = readout.predict_next(model, traj)
    altered = traj.copy()
    altered[:, :40] += 5.0
    pred_altered = readout.predict_next(model, altered)
    t_index = readout.readout_t_index(2)
    untouched = t_index - 1 >= 40
    assert np.array_equal(pred[:, untouched], pred_altered[:, untouched])
    assert not np.allclose(pred[:, ~untouched], pred_altered[:, ~untouched])


def test_context100_prediction_is_causal(orbits):
    """The 100-step readout at t must not see points after t."""
    traj, _ = orbits
    model = build_model(100, init_seed=0)
    pred = readout.predict_next(model, traj)
    altered = traj.copy()
    altered[:, 60:] += 5.0
    pred_altered = readout.predict_next(model, altered)
    t_index = readout.readout_t_index(100)
    assert np.allclose(pred[:, t_index < 60], pred_altered[:, t_index < 60], atol=1e-6)


def test_two_models_in_one_process_do_not_share_config():
    m2 = build_model(2, init_seed=0)
    m100 = build_model(100, init_seed=0)
    assert m2.config.block_size == 2
    assert m100.config.block_size == 100
    assert m2.config is not m100.config


def test_scores():
    target = np.random.default_rng(0).normal(size=(200, 2))
    assert readout.pooled_r2(target, target) == 1.0
    assert readout.pooled_r2(np.zeros_like(target) + target.mean(axis=0), target) == pytest.approx(0.0)
    assert readout.median_relative_error(1.1 * target, target) == pytest.approx(0.1)
    bad = target.copy()
    bad[0, 0] = np.nan
    assert readout.pooled_r2(bad, target) == float("-inf")


def test_snr_table_and_storage_roundtrip(orbits, tmp_path):
    traj, _ = orbits
    model = build_model(2, init_seed=0)
    tab = readout.readout_table(model, traj)
    from xai_orbits.sampling import log_radius_edges
    edges = log_radius_edges(tab["r"].to_numpy(), 5)
    snr = readout.snr_by_radius(tab, edges)
    assert snr["n"].sum() == len(tab)
    assert (snr.loc[snr.n > 0, "snr_median"] > 0).all()
    readout.save_table(tab, tmp_path / "t.npz")
    assert readout.load_table(tmp_path / "t.npz").equals(tab)
