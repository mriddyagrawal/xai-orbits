"""Tests for dataset generation.

Tests marked ``needs_data`` read the real files in data/ and are skipped when
those have not been generated yet (they are gitignored).
"""

import json

import numpy as np
import pytest
from scipy.spatial import cKDTree

from xai_orbits import data
from xai_orbits.constants import DATA_DIR, DT, NUM_POINTS, RESULTS_DIR


@pytest.mark.parametrize("name", list(data.TEST_SETS))
def test_sampled_params_are_in_requested_ranges(name):
    spec = data.TEST_SETS[name]
    params = data.sample_params(spec)
    assert len(params) == spec.n_orbits == 1000
    assert params["a"].between(*spec.a_range).all()
    assert params["e"].between(*spec.e_range).all()
    assert params["angle"].between(0, 2 * np.pi).all()
    # The whole requested range is actually covered, not just a corner of it.
    assert params["a"].min() < spec.a_range[0] + 0.05 * (spec.a_range[1] - spec.a_range[0])
    assert params["a"].max() > spec.a_range[1] - 0.05 * (spec.a_range[1] - spec.a_range[0])
    assert params["e"].min() < spec.e_range[0] + 0.05 * (spec.e_range[1] - spec.e_range[0])
    assert params["e"].max() > spec.e_range[1] - 0.05 * (spec.e_range[1] - spec.e_range[0])


def test_sampling_is_deterministic():
    spec = data.TEST_SETS["ood_wide"]
    assert data.sample_params(spec).equals(data.sample_params(spec))


def test_seeds_are_distinct_and_differ_from_training_seeds():
    seeds = [s.seed for s in data.TEST_SETS.values()]
    assert len(set(seeds)) == len(seeds)
    assert not set(seeds) & set(data.UPSTREAM_SEEDS)


def test_ood_ranges_do_not_overlap_training_ranges():
    lo_a, hi_a = data.TRAIN_A_RANGE
    lo_e, hi_e = data.TRAIN_E_RANGE
    assert data.TEST_SETS["ood_wide"].a_range[0] >= hi_a
    assert data.TEST_SETS["ood_tight"].a_range[1] <= lo_a
    assert data.TEST_SETS["ood_ecc"].e_range[0] >= hi_e
    assert data.TEST_SETS["in_range_test"].a_range == (lo_a, hi_a)
    assert data.TEST_SETS["in_range_test"].e_range == (lo_e, hi_e)


def test_small_generated_set_has_expected_shape_and_physics():
    spec = data.TEST_SETS["ood_ecc"]
    traj, vels, params = data.generate_test_set(spec, n_orbits=5)
    assert traj.shape == vels.shape == (5, NUM_POINTS, 2)
    assert traj.dtype == np.float32
    assert np.all(np.isfinite(traj))
    # Starts at perihelion.
    r0 = np.linalg.norm(traj[:, 0].astype(np.float64), axis=-1)
    assert np.allclose(r0, params["r_peri"], rtol=1e-6)
    # Radius stays between perihelion and aphelion.
    r = np.linalg.norm(traj.astype(np.float64), axis=-1)
    assert np.all(r >= params["r_peri"].to_numpy()[:, None] * (1 - 1e-4))
    assert np.all(r <= params["r_apo"].to_numpy()[:, None] * (1 + 1e-4))
    # Energy is conserved by the integrator and equals -1/(2a).
    assert params["max_rel_energy_drift"].max() < 1e-4
    energy = data.specific_energy(traj[:, 0].astype(np.float64), vels[:, 0].astype(np.float64))
    assert np.allclose(energy, -1.0 / (2.0 * params["a"]), rtol=1e-5)


def test_lrl_vector_is_e_times_perihelion_direction():
    spec = data.TEST_SETS["in_range_test"]
    _, _, params = data.generate_test_set(spec, n_orbits=5)
    assert np.allclose(params["LRL_x"], params["e"] * np.cos(params["angle"]), atol=1e-9)
    assert np.allclose(params["LRL_y"], params["e"] * np.sin(params["angle"]), atol=1e-9)


# ---------------------------------------------------------------------------
# Checks on the real generated files
# ---------------------------------------------------------------------------

def _require(name):
    if not (DATA_DIR / name / "config.json").exists():
        pytest.skip(f"data/{name} not generated; run scripts/make_data.py")


@pytest.mark.needs_data
@pytest.mark.parametrize("name", list(data.TEST_SETS))
def test_real_set_matches_its_spec(name):
    _require(name)
    spec = data.TEST_SETS[name]
    traj, params = data.load_test_set(name)
    assert traj.shape == (spec.n_orbits, NUM_POINTS, 2)
    assert traj.dtype == np.float32
    assert params["a"].between(*spec.a_range).all()
    assert params["e"].between(*spec.e_range).all()
    assert np.all(np.isfinite(traj))
    assert params["max_rel_energy_drift"].max() < 1e-3


@pytest.mark.needs_data
def test_real_train_set_matches_upstream_defaults():
    _require("train")
    traj, params = data.load_train()
    assert traj.shape == (data.TRAIN_NUM_ORBITS, NUM_POINTS, 2)
    assert params["a"].between(*data.TRAIN_A_RANGE).all()
    assert params["e"].between(*data.TRAIN_E_RANGE).all()


@pytest.mark.needs_data
@pytest.mark.parametrize("name", list(data.TEST_SETS))
def test_real_set_does_not_overlap_training_orbits(name):
    _require("train")
    _require(name)
    _, train_params = data.load_train()
    traj, params = data.load_test_set(name)
    train_traj, _ = data.load_train()

    # No test orbit shares its (e, a, orientation) with a training orbit.
    train_key = np.column_stack(
        [train_params["e"], train_params["a"], train_params["n_x"], train_params["n_y"]]
    )
    key = np.column_stack([params["e"], params["a"], np.cos(params["angle"]), np.sin(params["angle"])])
    dist, _ = cKDTree(train_key).query(key, k=1)
    assert dist.min() > 1e-6

    # And no test trajectory starts where a training trajectory starts.
    start_dist, _ = cKDTree(train_traj[:, 0].astype(np.float64)).query(traj[:, 0].astype(np.float64), k=1)
    assert start_dist.min() > 0.0

    spec = data.TEST_SETS[name]
    if name in data.OOD_SETS:
        outside_a = (params["a"] >= data.TRAIN_A_RANGE[1]) | (params["a"] <= data.TRAIN_A_RANGE[0])
        outside_e = params["e"] >= data.TRAIN_E_RANGE[1]
        assert (outside_a | outside_e).all(), f"{spec.name} has orbits inside the training range"


@pytest.mark.needs_data
def test_data_summary_matches_files():
    path = RESULTS_DIR / "data_summary.json"
    if not path.exists():
        pytest.skip("results/data_summary.json not written yet")
    summary = json.loads(path.read_text())
    assert summary["dt_effective"] == pytest.approx(DT)
    for name in data.TEST_SETS:
        _require(name)
        traj, params = data.load_test_set(name)
        entry = summary["sets"][name]
        assert entry["n_orbits"] == traj.shape[0]
        assert entry["a_range"] == pytest.approx([params["a"].min(), params["a"].max()])
        assert entry["e_range"] == pytest.approx([params["e"].min(), params["e"].max()])
        assert entry["sha256"]["trajectories.npy"] == data.sha256_file(
            DATA_DIR / name / "trajectories.npy"
        )
