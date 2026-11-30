"""Checks on the upstream import wrapper and on facts the experiment relies on."""

import subprocess

import numpy as np
import pytest

from xai_orbits import DT, DT_NOMINAL, NUM_POINTS
from xai_orbits.constants import UPSTREAM_COMMIT, UPSTREAM_DIR, effective_dt
from xai_orbits.upstream import gen, kcb, model_cv, upstream_commit


def test_submodule_is_at_pinned_commit():
    assert upstream_commit() == UPSTREAM_COMMIT


def test_importing_upstream_leaves_submodule_clean():
    out = subprocess.run(
        ["git", "-C", str(UPSTREAM_DIR), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert out.stdout.strip() == ""


def test_upstream_modules_expose_what_we_use():
    assert callable(gen.generate_kepler_trajectory)
    assert callable(gen.generate_and_save_dataset)
    for name in (
        "load_trajectories",
        "load_orbital_params",
        "chop_trajectories_into_sequences",
        "setup_model",
        "train_model",
        "setup_activation_hooks",
    ):
        assert callable(getattr(kcb, name)), name
    assert hasattr(model_cv, "GPTCV") and hasattr(model_cv, "GPTConfigCV")


def test_upstream_generator_defaults_match_constants():
    assert gen.dt == DT_NOMINAL
    assert gen.num_points_per_trajectory == NUM_POINTS


def test_saved_points_are_20_over_99_apart_not_dt():
    """The generator's linspace includes the end point, so spacing != dt."""
    assert DT == pytest.approx(20 / 99)
    assert effective_dt(0.2, 100) == pytest.approx(0.2020202020)

    # Circular orbit of radius 1 has angular speed 1, so the angle between
    # consecutive saved points equals the time between them.
    pos, _ = gen.generate_kepler_trajectory(
        eccentricity=0.0, semi_major_axis=1.0, angle=0.0, dt=DT_NOMINAL, num_points=NUM_POINTS
    )
    angles = np.unwrap(np.arctan2(pos[:, 1], pos[:, 0]))
    spacing = np.diff(angles)
    assert np.allclose(spacing, DT, atol=1e-6)
    assert not np.allclose(spacing, DT_NOMINAL, atol=1e-4)
