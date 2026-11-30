"""Datasets: the upstream training set and four fresh test sets.

The training set is produced by calling the upstream generator unchanged. The
test sets reuse the upstream integrator (``generate_kepler_trajectory``) and
only replace the parameter sampling, so every orbit in every set comes out of
the same numerical pipeline.

All test sets are stored as float32, like the upstream chunks, because that is
the precision the models are trained on and fed with.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from xai_orbits.constants import DATA_DIR, DT, DT_NOMINAL, NUM_POINTS, UPSTREAM_COMMIT
from xai_orbits.upstream import gen, kcb

GM = 1.0

# Upstream training distribution (generate_kepler_cv.generate_trajectories).
TRAIN_A_RANGE = (0.5, 2.0)
TRAIN_E_RANGE = (0.0, 0.8)
TRAIN_NUM_ORBITS = 20_000
TRAIN_CHUNK_SIZE = 10_000
# Upstream seeds chunk i with seed 1 + i, so the training data uses 1 and 2.
UPSTREAM_SEEDS = (1, 2)


@dataclass(frozen=True)
class SetSpec:
    """Sampling recipe for one test set."""

    name: str
    seed: int
    n_orbits: int
    a_range: tuple[float, float]
    e_range: tuple[float, float]
    description: str


TEST_SETS: dict[str, SetSpec] = {
    s.name: s
    for s in (
        SetSpec(
            "in_range_test", 101, 1000, TRAIN_A_RANGE, TRAIN_E_RANGE,
            "fresh orbits from the training distribution",
        ),
        SetSpec(
            "ood_wide", 102, 1000, (2.0, 3.5), TRAIN_E_RANGE,
            "larger orbits: positions beyond the training box",
        ),
        SetSpec(
            "ood_tight", 103, 1000, (0.3, 0.5), TRAIN_E_RANGE,
            "smaller orbits: closer to the sun, larger accelerations",
        ),
        SetSpec(
            "ood_ecc", 104, 1000, TRAIN_A_RANGE, (0.8, 0.95),
            "more eccentric orbits than any in training",
        ),
    )
}
OOD_SETS = ("ood_wide", "ood_tight", "ood_ecc")


def sample_params(spec: SetSpec, n_orbits: int | None = None) -> pd.DataFrame:
    """Draw (e, a, angle) for each orbit of a test set.

    Uses ``numpy.random.default_rng(spec.seed)``, a different generator and
    different seeds from the legacy ``np.random.seed(1)`` / ``seed(2)`` stream
    that produced the training set.
    """
    n = spec.n_orbits if n_orbits is None else n_orbits
    rng = np.random.default_rng(spec.seed)
    e = rng.uniform(spec.e_range[0], spec.e_range[1], size=n)
    a = rng.uniform(spec.a_range[0], spec.a_range[1], size=n)
    angle = rng.uniform(0.0, 2.0 * np.pi, size=n)
    return pd.DataFrame({"orbit": np.arange(n), "e": e, "a": a, "angle": angle})


def lrl_vector(pos: np.ndarray, vel: np.ndarray) -> tuple[float, float]:
    """Laplace-Runge-Lenz vector A = v x L - GM r_hat for one state (2D)."""
    x, y = pos
    vx, vy = vel
    r = np.hypot(x, y)
    lz = x * vy - y * vx
    return vy * lz - GM * x / r, -vx * lz - GM * y / r


def specific_energy(pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
    """Orbital energy per unit mass, v^2/2 - GM/r, along a trajectory."""
    return 0.5 * np.sum(vel**2, axis=-1) - GM / np.linalg.norm(pos, axis=-1)


def integrate_orbit(e: float, a: float, angle: float, dt: float = DT_NOMINAL,
                    num_points: int = NUM_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """One orbit from the upstream integrator, in float64.

    ``dt`` is the upstream *nominal* step; saved points are
    ``dt * num_points / (num_points - 1)`` apart (see constants.effective_dt).
    """
    pos, vel = gen.generate_kepler_trajectory(
        eccentricity=e, semi_major_axis=a, angle=angle, GM=GM, dt=dt, num_points=num_points
    )
    if pos.shape != (num_points, 2) or not np.all(np.isfinite(pos)):
        raise RuntimeError(f"Integration failed for e={e}, a={a}, angle={angle}")
    return pos, vel


def generate_test_set(spec: SetSpec, n_orbits: int | None = None):
    """Integrate every orbit of a test set.

    Returns (trajectories float32 (N, T, 2), velocities float32, params DataFrame).
    """
    params = sample_params(spec, n_orbits)
    n = len(params)
    traj = np.zeros((n, NUM_POINTS, 2), dtype=np.float64)
    vels = np.zeros((n, NUM_POINTS, 2), dtype=np.float64)
    lrl = np.zeros((n, 2))
    drift = np.zeros(n)
    for i, row in enumerate(params.itertuples(index=False)):
        pos, vel = integrate_orbit(row.e, row.a, row.angle)
        traj[i], vels[i] = pos, vel
        lrl[i] = lrl_vector(pos[0], vel[0])
        energy = specific_energy(pos, vel)
        drift[i] = np.max(np.abs(energy - energy[0])) / abs(energy[0])

    params["b"] = params["a"] * np.sqrt(1.0 - params["e"] ** 2)
    params["LRL_x"] = lrl[:, 0]
    params["LRL_y"] = lrl[:, 1]
    params["period"] = 2.0 * np.pi * params["a"] ** 1.5
    params["r_peri"] = params["a"] * (1.0 - params["e"])
    params["r_apo"] = params["a"] * (1.0 + params["e"])
    params["max_rel_energy_drift"] = drift
    return traj.astype(np.float32), vels.astype(np.float32), params


def save_test_set(spec: SetSpec, data_dir: Path = DATA_DIR, n_orbits: int | None = None) -> Path:
    out = Path(data_dir) / spec.name
    out.mkdir(parents=True, exist_ok=True)
    traj, vels, params = generate_test_set(spec, n_orbits)
    np.save(out / "trajectories.npy", traj)
    np.save(out / "velocities.npy", vels)
    params.to_csv(out / "params.csv", index=False, float_format="%.12g")
    config = {
        **asdict(spec),
        "n_orbits": len(params),
        "num_points": NUM_POINTS,
        "dt_nominal": DT_NOMINAL,
        "dt_effective": DT,
        "GM": GM,
        "integrator": "upstream generate_kepler_trajectory (solve_ivp RK45, rtol=atol=1e-8)",
        "sampler": "numpy.random.default_rng(seed); e, a, angle drawn as three arrays",
        "upstream_commit": UPSTREAM_COMMIT,
        "dtype": "float32",
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return out


def save_train_set(data_dir: Path = DATA_DIR, num_trajectories: int = TRAIN_NUM_ORBITS) -> Path:
    """Run the upstream generator, unchanged, into data/train."""
    out = Path(data_dir) / "train"
    gen.generate_and_save_dataset(
        num_trajectories=num_trajectories, output_dir=str(out), chunk_size=TRAIN_CHUNK_SIZE
    )
    config = {
        "name": "train",
        "generator": "upstream generate_kepler_cv.generate_and_save_dataset",
        "num_trajectories": num_trajectories,
        "chunk_size": TRAIN_CHUNK_SIZE,
        "seeds": "chunk i uses np.random.seed(1 + i)",
        "a_range": TRAIN_A_RANGE,
        "e_range": TRAIN_E_RANGE,
        "num_points": NUM_POINTS,
        "dt_nominal": DT_NOMINAL,
        "dt_effective": DT,
        "upstream_commit": UPSTREAM_COMMIT,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return out


def load_train(data_dir: Path = DATA_DIR, num_trajectories: int | None = None):
    """Training-set trajectories (float32) and orbital parameters, via upstream loaders."""
    d = str(Path(data_dir) / "train")
    traj = kcb.load_trajectories(d, num_trajectories_needed=num_trajectories)
    params = pd.DataFrame(kcb.load_orbital_params(d, num_trajectories_needed=num_trajectories))
    params.insert(0, "orbit", np.arange(len(params)))
    return np.asarray(traj, dtype=np.float32), params


def load_test_set(name: str, data_dir: Path = DATA_DIR):
    """Trajectories (float32, (N, T, 2)) and parameter table of a test set."""
    d = Path(data_dir) / name
    traj = np.load(d / "trajectories.npy")
    params = pd.read_csv(d / "params.csv")
    return traj, params


def _range(values) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    return [float(values.min()), float(values.max())]


def summarize(traj: np.ndarray, params: pd.DataFrame) -> dict:
    """Position and orbit-parameter ranges of a set."""
    r = np.linalg.norm(traj.astype(np.float64), axis=-1)
    out = {
        "n_orbits": int(traj.shape[0]),
        "points_per_orbit": int(traj.shape[1]),
        "x_range": _range(traj[..., 0]),
        "y_range": _range(traj[..., 1]),
        "r_range": _range(r),
        "a_range": _range(params["a"]),
        "e_range": _range(params["e"]),
        "r_percentiles_1_50_99": [float(v) for v in np.percentile(r, [1, 50, 99])],
    }
    if "period" in params:
        out["period_range"] = _range(params["period"])
        out["points_per_period_range"] = _range(params["period"] / DT)
    else:
        period = 2.0 * np.pi * np.asarray(params["a"]) ** 1.5
        out["period_range"] = _range(period)
        out["points_per_period_range"] = _range(period / DT)
    if "max_rel_energy_drift" in params:
        out["max_rel_energy_drift"] = float(params["max_rel_energy_drift"].max())
    return out


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()
