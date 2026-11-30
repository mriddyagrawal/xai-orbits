"""Constants shared by every stage of the experiment."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_DIR = REPO_ROOT / "third_party" / "newton-kepler"
UPSTREAM_COMMIT = "d1e37bd3597ae507b1726e10d9b40ff942606ab3"

DATA_DIR = REPO_ROOT / "data"
CHECKPOINT_DIR = REPO_ROOT / "checkpoints"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"

# Upstream generator settings (generate_kepler_cv.py).
NUM_POINTS = 100
DT_NOMINAL = 0.2


def effective_dt(dt_nominal: float = DT_NOMINAL, num_points: int = NUM_POINTS) -> float:
    """Spacing between saved points of an upstream trajectory.

    The upstream generator integrates over (0, num_points * dt) and samples with
    ``np.linspace(0, num_points * dt, num_points)``. linspace includes both end
    points, so the saved points are ``num_points * dt / (num_points - 1)`` apart,
    not ``dt``. With the defaults that is 20/99 = 0.20202..., about 1% more than
    the nominal 0.2. Finite-difference accelerations must use this value;
    using 0.2 would inflate them by (20/99 / 0.2)^2 - 1 = 2.0%.
    """
    return dt_nominal * num_points / (num_points - 1)


DT = effective_dt()

# Seeds for the trained models.
MODEL_SEEDS = (1, 2, 3)
CONTEXTS = (2, 100)
