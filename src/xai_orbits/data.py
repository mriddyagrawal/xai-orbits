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

from xai_orbits.constants import DATA_DIR, DT, DT_NOMINAL, NUM_POINTS, UPSTREAM_COMMIT, effective_dt
from xai_orbits.designs import BIG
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
    num_points: int = NUM_POINTS
    dt_nominal: float = DT_NOMINAL

    @property
    def dt(self) -> float:
        """Spacing between saved snapshots of this set."""
        return effective_dt(self.dt_nominal, self.num_points)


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

# Round three (PREREGISTRATION_ROUND3.md): the same four sets with every semi-major
# axis doubled and 200 snapshots per orbit. Fresh seeds; no orbit is shared with
# the sets above.
BIG_TEST_SETS: dict[str, SetSpec] = {
    s.name: s
    for s in (
        SetSpec(
            "big_in_range", 301, 1000, BIG.a_range, BIG.e_range,
            "round three: fresh orbits from the round-three training distribution",
            BIG.num_points, BIG.dt_nominal,
        ),
        SetSpec(
            "big_ood_wide", 302, 1000, (4.0, 7.0), BIG.e_range,
            "round three: larger orbits than any in training",
            BIG.num_points, BIG.dt_nominal,
        ),
        SetSpec(
            "big_ood_tight", 303, 1000, (0.6, 1.0), BIG.e_range,
            "round three: smaller orbits, closer to the sun",
            BIG.num_points, BIG.dt_nominal,
        ),
        SetSpec(
            "big_ood_ecc", 304, 1000, BIG.a_range, (0.8, 0.95),
            "round three: more eccentric orbits than any in training",
            BIG.num_points, BIG.dt_nominal,
        ),
    )
}
ALL_TEST_SETS: dict[str, SetSpec] = {**TEST_SETS, **BIG_TEST_SETS}


@dataclass(frozen=True)
class TrainSpec:
    """Sampling recipe for a training set that upstream's generator cannot produce."""

    name: str
    chunk_seeds: tuple[int, ...]  # one legacy numpy seed per chunk
    chunk_size: int
    a_range: tuple[float, float]
    e_range: tuple[float, float]
    num_points: int
    dt_nominal: float

    @property
    def dt(self) -> float:
        return effective_dt(self.dt_nominal, self.num_points)

    @property
    def n_orbits(self) -> int:
        return self.chunk_size * len(self.chunk_seeds)


# Round-three training set: 20,000 orbits in two chunks, as upstream. Upstream
# seeds its chunks 1 and 2; these chunks use 201 and 202, so the orbits are new
# and not scaled copies of the upstream training orbits.
BIG_TRAIN = TrainSpec(BIG.train_set, (201, 202), 10_000, BIG.a_range, BIG.e_range,
                      BIG.num_points, BIG.dt_nominal)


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
    traj = np.zeros((n, spec.num_points, 2), dtype=np.float64)
    vels = np.zeros((n, spec.num_points, 2), dtype=np.float64)
    lrl = np.zeros((n, 2))
    drift = np.zeros(n)
    for i, row in enumerate(params.itertuples(index=False)):
        pos, vel = integrate_orbit(row.e, row.a, row.angle, dt=spec.dt_nominal, num_points=spec.num_points)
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
        "num_points": spec.num_points,
        "dt_nominal": spec.dt_nominal,
        "dt_effective": spec.dt,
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


def sample_train_params(spec: TrainSpec, chunk: int, n: int | None = None) -> pd.DataFrame:
    """(e, a, angle) for the orbits of one chunk of a custom training set.

    Uses the legacy generator ``numpy.random.RandomState(seed)``, as upstream
    does, and the same order of draws: e, then a, then the angle, orbit by orbit.
    """
    n = spec.chunk_size if n is None else n
    u = np.random.RandomState(spec.chunk_seeds[chunk]).random_sample((n, 3))
    return pd.DataFrame({
        "e": spec.e_range[0] + (spec.e_range[1] - spec.e_range[0]) * u[:, 0],
        "a": spec.a_range[0] + (spec.a_range[1] - spec.a_range[0]) * u[:, 1],
        "angle": 2.0 * np.pi * u[:, 2],
    })


def _train_orbit(job: tuple[float, float, float, float, int]):
    """One training orbit and its upstream-style parameter record (runs in a worker process)."""
    e, a, angle, dt_nominal, num_points = job
    pos, vel = integrate_orbit(e, a, angle, dt=dt_nominal, num_points=num_points)
    b = a * np.sqrt(1.0 - e**2)
    ax, ay = lrl_vector(pos[0], vel[0])
    record = {
        "e": float(e), "a": float(a), "b": float(b), "c": float(e * a),
        "average_radius": float(np.sqrt(a * b)),
        "LRL_x": float(ax), "LRL_y": float(ay),
        "LRL_magnitude": float(np.hypot(ax, ay)), "LRL_angle": float(np.arctan2(ay, ax)),
        "n_x": float(np.cos(angle)), "n_y": float(np.sin(angle)),
    }
    return pos.astype(np.float32), record


PARAM_KEYS = ("e", "a", "b", "c", "average_radius", "LRL_x", "LRL_y", "LRL_magnitude", "LRL_angle",
              "n_x", "n_y")


def save_custom_train_set(spec: TrainSpec, data_dir: Path = DATA_DIR, workers: int = 8,
                          chunk_size: int | None = None) -> Path:
    """Write a training set whose orbit size or snapshot count differs from upstream's.

    Why this is a reimplementation: upstream's ``generate_trajectories`` fixes
    the semi-major axis range (0.5 to 2.0) inside the function body and reads
    the snapshot count from a module constant, so it cannot produce larger
    orbits or longer ones. Only that sampling loop is replaced here. Every
    orbit still comes out of upstream's integrator
    (``generate_kepler_trajectory``), and the files follow upstream's chunk
    layout, so upstream's own loaders read them unchanged.

    Not written: upstream's ``euler_error_chunk`` files, which nothing reads.
    ``chunk_size`` overrides the spec's chunk size (used by the tests).
    """
    import torch
    from concurrent.futures import ProcessPoolExecutor

    size = spec.chunk_size if chunk_size is None else chunk_size
    out = Path(data_dir) / spec.name
    out.mkdir(parents=True, exist_ok=True)
    x_range, y_range = [np.inf, -np.inf], [np.inf, -np.inf]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for chunk in range(len(spec.chunk_seeds)):
            params = sample_train_params(spec, chunk, size)
            jobs = [(row.e, row.a, row.angle, spec.dt_nominal, spec.num_points)
                    for row in params.itertuples(index=False)]
            results = list(pool.map(_train_orbit, jobs, chunksize=max(1, size // (workers * 8))))
            traj = np.stack([r[0] for r in results])
            if not np.all(np.isfinite(traj)):
                raise RuntimeError(f"Integration failed in chunk {chunk} of {spec.name}")
            torch.save(torch.from_numpy(traj).float(), out / f"trajectories_chunk_{chunk:06d}.pt")
            lines = ["# Orbital parameters for Kepler trajectories (chunk)",
                     "# Generated by xai_orbits.data.save_custom_train_set, in upstream's layout", "",
                     "orbital_params = ["]
            for i, (_, record) in enumerate(results):
                comma = "," if i < len(results) - 1 else ""
                body = ", ".join(f"'{k}': {record[k]:.10f}" for k in PARAM_KEYS)
                lines.append(f"    {{{body}}}{comma}")
            lines.append("]")
            (out / f"orbital_params_chunk_{chunk:06d}.py").write_text("\n".join(lines) + "\n")
            x_range = [min(x_range[0], float(traj[..., 0].min())), max(x_range[1], float(traj[..., 0].max()))]
            y_range = [min(y_range[0], float(traj[..., 1].min())), max(y_range[1], float(traj[..., 1].max()))]

    n_total = size * len(spec.chunk_seeds)
    torch.save({
        "num_trajectories": n_total, "num_points_per_trajectory": spec.num_points,
        "chunk_size": size, "num_chunks": len(spec.chunk_seeds), "dt": spec.dt_nominal,
        "seed": spec.chunk_seeds[0], "x_range": x_range, "y_range": y_range,
    }, out / "metadata.pt")
    config = {
        "name": spec.name,
        "generator": "xai_orbits.data.save_custom_train_set (upstream integrator, own sampling loop)",
        "num_trajectories": n_total,
        "chunk_size": size,
        "seeds": f"chunk i uses numpy.random.RandomState({list(spec.chunk_seeds)}[i])",
        "a_range": spec.a_range,
        "e_range": spec.e_range,
        "num_points": spec.num_points,
        "dt_nominal": spec.dt_nominal,
        "dt_effective": spec.dt,
        "upstream_commit": UPSTREAM_COMMIT,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return out


def set_dt(name: str, data_dir: Path = DATA_DIR) -> float:
    """Snapshot spacing of a stored data set, read from its config file."""
    return float(json.loads((Path(data_dir) / name / "config.json").read_text())["dt_effective"])


def load_train(data_dir: Path = DATA_DIR, num_trajectories: int | None = None, name: str = "train"):
    """Training-set trajectories (float32) and orbital parameters, via upstream loaders."""
    d = str(Path(data_dir) / name)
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


def summarize(traj: np.ndarray, params: pd.DataFrame, dt: float = DT) -> dict:
    """Position and orbit-parameter ranges of a set. ``dt`` is its snapshot spacing."""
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
        out["points_per_period_range"] = _range(params["period"] / dt)
    else:
        period = 2.0 * np.pi * np.asarray(params["a"]) ** 1.5
        out["period_range"] = _range(period)
        out["points_per_period_range"] = _range(period / dt)
    if "max_rel_energy_drift" in params:
        out["max_rel_energy_drift"] = float(params["max_rel_energy_drift"].max())
    return out


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()
