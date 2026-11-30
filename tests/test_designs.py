"""Tests for the round-three design: larger orbits, 200 snapshots."""

import numpy as np
import pytest

from xai_orbits import data, designs, readout, symreg
from xai_orbits.constants import DT
from xai_orbits.train import TrainConfig, prepare_data
from xai_orbits.upstream import kcb


def test_base_design_is_the_upstream_setting():
    base = designs.BASE
    assert base.dt == DT and base.num_points == 100
    assert base.sets == tuple(data.TEST_SETS)
    assert base.a_range == data.TRAIN_A_RANGE and base.e_range == data.TRAIN_E_RANGE
    for spec in data.TEST_SETS.values():
        assert spec.num_points == 100 and spec.dt == DT


def test_big_design_doubles_lengths_and_keeps_the_spacing():
    big, base = designs.BIG, designs.BASE
    assert big.num_points == 200
    assert big.dt == pytest.approx(40 / 199)            # upstream's linspace over (0, 200 * 0.2)
    assert abs(big.dt - base.dt) / base.dt < 0.006      # the same nominal spacing
    assert big.a_range == tuple(2 * v for v in base.a_range)
    assert big.grid_r_range == tuple(2 * v for v in base.grid_r_range)
    assert big.e_range == base.e_range
    assert big.sets == tuple(data.BIG_TEST_SETS)
    for name, spec in data.BIG_TEST_SETS.items():
        assert spec.num_points == 200 and spec.dt == big.dt
        assert designs.design_of_set(name) is big
    assert designs.design_of_set("ood_wide") is base
    with pytest.raises(KeyError):
        designs.design_of_set("train")


def test_no_seed_is_shared_between_designs():
    base_seeds = {s.seed for s in data.TEST_SETS.values()} | set(data.UPSTREAM_SEEDS)
    big_seeds = {s.seed for s in data.BIG_TEST_SETS.values()} | set(data.BIG_TRAIN.chunk_seeds)
    assert not base_seeds & big_seeds
    assert len(big_seeds) == len(data.BIG_TEST_SETS) + len(data.BIG_TRAIN.chunk_seeds)


def test_big_test_set_has_200_snapshots_and_a_small_finite_difference_error():
    spec = data.BIG_TEST_SETS["big_in_range"]
    traj, _, params = data.generate_test_set(spec, n_orbits=12)
    assert traj.shape == (12, 200, 2) and traj.dtype == np.float32
    assert params["a"].between(1.0, 4.0).all() and params["e"].between(0.0, 0.8).all()
    # every orbit starts at its perihelion
    assert np.allclose(np.linalg.norm(traj[:, 0], axis=-1), params["r_peri"], rtol=1e-5)
    # with the right spacing the finite difference is Newton's law to within 1% at most rows
    table = readout.truth_table(traj, spec.dt)
    gap = (np.linalg.norm(readout.vec(table, "fd") - readout.vec(table, "an"), axis=1)
           / np.linalg.norm(readout.vec(table, "an"), axis=1))
    assert np.median(gap) < 0.002
    # and the nominal 0.2 would be visibly wrong: (dt_eff / 0.2)^2 - 1 = 1.0%
    wrong = readout.truth_table(traj, 0.2)
    ratio = np.linalg.norm(readout.vec(wrong, "fd"), axis=1) / np.linalg.norm(readout.vec(table, "fd"), axis=1)
    assert np.allclose(ratio, (spec.dt / 0.2) ** 2)


def test_train_parameter_draws_are_fixed_by_the_chunk_seed():
    spec = data.BIG_TRAIN
    a = data.sample_train_params(spec, 0, 50)
    assert a.equals(data.sample_train_params(spec, 0, 50))
    assert not np.allclose(a["a"], data.sample_train_params(spec, 1, 50)["a"])
    assert a["a"].between(*spec.a_range).all() and a["e"].between(*spec.e_range).all()
    assert a["angle"].between(0, 2 * np.pi).all()
    # same order of draws as upstream: e, a, angle, orbit by orbit
    rng = np.random.RandomState(spec.chunk_seeds[0])
    e0, a0, ang0 = rng.uniform(*spec.e_range), rng.uniform(*spec.a_range), rng.uniform(0, 2 * np.pi)
    assert a.loc[0, ["e", "a", "angle"]].to_numpy() == pytest.approx([e0, a0, ang0])


@pytest.fixture(scope="module")
def tiny_big_train(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    data.save_custom_train_set(data.BIG_TRAIN, root, workers=2, chunk_size=6)
    return root


def test_custom_training_set_is_read_by_the_upstream_loaders(tiny_big_train):
    d = str(tiny_big_train / data.BIG_TRAIN.name)
    traj = kcb.load_trajectories(d)
    params = kcb.load_orbital_params(d)
    assert traj.shape == (12, 200, 2) and traj.dtype == np.float32
    assert len(params) == 12 and set(params[0]) == set(data.PARAM_KEYS)
    for p, orbit in zip(params, traj):
        assert 1.0 <= p["a"] <= 4.0 and 0.0 <= p["e"] <= 0.8
        assert p["b"] == pytest.approx(p["a"] * np.sqrt(1 - p["e"] ** 2), rel=1e-8)
        # the orbit starts at perihelion, along the stored direction (n_x, n_y)
        r_peri = p["a"] * (1 - p["e"])
        assert orbit[0] == pytest.approx([r_peri * p["n_x"], r_peri * p["n_y"]], rel=1e-5, abs=1e-6)
        # the Laplace-Runge-Lenz vector has magnitude e (GM = 1) and points at the perihelion
        assert p["LRL_magnitude"] == pytest.approx(p["e"], abs=1e-6)
    # the two chunks hold different orbits
    assert not np.allclose(traj[:6], traj[6:])
    traj2, frame = data.load_train(tiny_big_train, name=data.BIG_TRAIN.name)
    assert np.array_equal(traj2, traj) and list(frame["orbit"]) == list(range(12))
    assert data.set_dt(data.BIG_TRAIN.name, tiny_big_train) == pytest.approx(40 / 199)


def test_two_step_windows_come_from_all_200_snapshots(tiny_big_train):
    cfg = TrainConfig(block_size=2, seed=7, num_trajectories=6,
                      data_dir=str(tiny_big_train / data.BIG_TRAIN.name))
    d = prepare_data(cfg)
    # upstream draws num_points // block_size windows per orbit: 100 for 200 snapshots
    assert d["train_inputs"].shape == (6 * 100, 2, 2)
    assert d["train_targets"].shape == (6 * 100, 1, 2)
    assert d["train_trajectories"].shape == (6, 200, 2)
    # each window is two consecutive snapshots of some orbit, and its target the next one
    traj = d["train_trajectories"]
    w, target = d["train_inputs"][0].numpy(), d["train_targets"][0].numpy()
    hits = [(o, t) for o in range(6) for t in range(198) if np.array_equal(traj[o, t:t + 2], w)]
    assert hits and any(np.array_equal(traj[o, t + 2], target[0]) for o, t in hits)


def test_subject_kinds():
    assert symreg.kind_of("truth") == "truth"
    assert symreg.kind_of("noisy_ctx2_seed7_r3") == "noisy_truth"
    assert symreg.kind_of("ctx2_rand7") == "random"
    assert symreg.kind_of("ctx2_seed1_nf") == "noise_free"
    assert symreg.kind_of("ctx2_seed7_r3") == "round3"
    assert symreg.kind_of("ctx100_seed2") == "trained"


def test_round_three_cutoffs_match_the_true_orbit_table():
    """The registered cutoffs are the ones the 5% rule gives on the true orbits."""
    import pandas as pd

    from xai_orbits import grading
    from xai_orbits.constants import RESULTS_DIR

    path = RESULTS_DIR / "round3" / "true_orbits" / "resolved_bins.csv"
    if not path.exists():
        pytest.skip("results/round3/true_orbits has not been generated")
    table = pd.read_csv(path)
    for name in data.BIG_TEST_SETS:
        sub = table[table.dataset == name].sort_values("bin")
        resolved = sub["resolved"].to_numpy()
        assert resolved[np.argmax(resolved):].all()          # one block reaching the largest radius
        assert sub.loc[sub.resolved, "r_lo"].min() == pytest.approx(grading.RESOLVED_CUTOFFS[name], abs=1e-5)
        assert (sub.loc[sub.resolved, "median_rel_gap_fd_vs_analytic"] <= grading.RESOLVED_GAP).all()
        assert (sub.loc[~sub.resolved, "median_rel_gap_fd_vs_analytic"] > grading.RESOLVED_GAP).all()
