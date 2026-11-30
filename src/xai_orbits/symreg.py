"""The outside view: symbolic regression on implied accelerations (PySR).

This module never imports torch or the upstream code. Julia (PySR's backend)
and torch are kept in separate processes; symbolic regression reads readout
tables from disk.

The search is "form-free, label-free, but Newton-framed": no target formula is
named and no physical quantity is labelled, but the choice to regress an
*acceleration* on *position* is itself a Newtonian framing.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

BINARY_OPERATORS = ["+", "-", "*", "/"]

# Library A (basic) and library B (rich). B tests whether a more flexible
# operator set invents spurious structure: the explanation method has priors too.
LIBRARIES: dict[str, dict[str, list[str]]] = {
    "A": {
        "binary_operators": BINARY_OPERATORS,
        "unary_operators": ["sqrt", "square", "cube"],
    },
    "B": {
        "binary_operators": BINARY_OPERATORS,
        "unary_operators": ["sqrt", "square", "cube", "exp", "log", "sin", "cos", "abs"],
    },
}

VARIABLE_NAMES = ("x", "y")


@dataclass(frozen=True)
class Protocol:
    """How a search is run: which loss, how long, and from which random seeds.

    When there are several seeds, the search is run once per seed and the run
    whose chosen formula has the lowest loss on the fit sample is kept.
    """

    name: str
    weighted: bool
    niterations: int
    seeds: tuple[int, ...]
    resolved_only: bool = False  # fit only on rows whose radius bin is resolved
    # How rows are weighted when ``weighted`` is True:
    #   "relative"                1 / (mean squared target magnitude in the row's radius bin)
    #   "inverse_error_variance"  1 / (variance of the model's implied-acceleration error in the bin)
    weighting: str = "relative"


# "weighted" carries the verdicts. "as_written" is the search exactly as first
# planned; it is run and reported beside the verdicts. See PREREGISTRATION.md,
# section 5.3, for why (synthetic benchmark in results/pysr_synthetic/).
PROTOCOLS: dict[str, Protocol] = {
    "weighted": Protocol("weighted", weighted=True, niterations=400, seeds=(0, 1, 2)),
    "as_written": Protocol("as_written", weighted=False, niterations=100, seeds=(0,)),
    # The conditional fallback of PREREGISTRATION.md section 10: the weighted protocol,
    # fitted only on fit-sample rows inside resolved radius bins.
    "weighted_resolved": Protocol("weighted_resolved", weighted=True, niterations=400, seeds=(0, 1, 2),
                                  resolved_only=True),
    # Exploratory [X2] (PREREGISTRATION.md, section 14): resolved-radii fit with weights from the
    # model's own prediction error, and the matching truth control with uniform weights.
    "ivw_resolved": Protocol("ivw_resolved", weighted=True, niterations=400, seeds=(0, 1, 2),
                             resolved_only=True, weighting="inverse_error_variance"),
    "uniform_resolved": Protocol("uniform_resolved", weighted=False, niterations=400, seeds=(0, 1, 2),
                                 resolved_only=True),
    # Two-iteration protocol used only to smoke-test the pipeline; never reported.
    "smoke": Protocol("smoke", weighted=True, niterations=2, seeds=(0, 1)),
}


@dataclass(frozen=True)
class PySRSettings:
    """Search settings shared by every run. Anything not listed is a PySR default."""

    niterations: int = 100
    maxsize: int = 30
    model_selection: str = "best"
    deterministic: bool = True
    parallelism: str = "serial"
    batching: bool = False
    precision: int = 32
    populations: int = 31
    population_size: int = 27
    ncycles_per_iteration: int = 380

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FitResult:
    library: str
    seed: int
    settings: dict
    hall_of_fame: pd.DataFrame  # complexity, loss, score, equation, sympy_format
    chosen_index: int
    chosen_equation: str
    chosen_sympy: str
    seconds: float
    pysr_version: str = ""
    extra: dict = field(default_factory=dict)


def fit_pysr(
    X: np.ndarray,
    y: np.ndarray,
    library: str,
    seed: int,
    settings: PySRSettings = PySRSettings(),
    scratch_dir: Path | str = "outputs/pysr",
    run_id: str | None = None,
    weights: np.ndarray | None = None,
) -> FitResult:
    """Fit one scalar target y = f(x, y) with PySR and return the full hall of fame.

    X has shape (n, 2) with columns (x, y). ``library`` is "A" or "B".
    ``weights`` (optional, one per row) turns the squared-error loss into a
    weighted one: sum_i w_i (f(X_i) - y_i)^2 / sum_i w_i.
    """
    import pysr
    from pysr import PySRRegressor

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != len(VARIABLE_NAMES):
        raise ValueError(f"X must have shape (n, {len(VARIABLE_NAMES)}), got {X.shape}")
    if y.shape != (X.shape[0],):
        raise ValueError(f"y must have shape ({X.shape[0]},), got {y.shape}")

    ops = LIBRARIES[library]
    model = PySRRegressor(
        binary_operators=list(ops["binary_operators"]),
        unary_operators=list(ops["unary_operators"]),
        niterations=settings.niterations,
        maxsize=settings.maxsize,
        model_selection=settings.model_selection,
        deterministic=settings.deterministic,
        parallelism=settings.parallelism,
        batching=settings.batching,
        precision=settings.precision,
        populations=settings.populations,
        population_size=settings.population_size,
        ncycles_per_iteration=settings.ncycles_per_iteration,
        random_state=seed,
        output_directory=str(scratch_dir),
        run_id=run_id,
        progress=False,
        verbosity=0,
    )
    t0 = time.time()
    model.fit(X, y, weights=weights, variable_names=list(VARIABLE_NAMES))
    seconds = time.time() - t0

    eqs = model.equations_
    hof = pd.DataFrame(
        {
            "complexity": eqs["complexity"].astype(int),
            "loss": eqs["loss"].astype(float),
            "score": eqs["score"].astype(float) if "score" in eqs else np.nan,
            "equation": eqs["equation"].astype(str),
            "sympy_format": eqs["sympy_format"].map(str),
        }
    ).reset_index(drop=True)
    best = model.get_best()
    chosen = int(hof.index[hof["equation"] == str(best["equation"])][0])
    return FitResult(
        library=library,
        seed=seed,
        settings=settings.to_dict(),
        hall_of_fame=hof,
        chosen_index=chosen,
        chosen_equation=str(best["equation"]),
        chosen_sympy=str(best["sympy_format"]),
        seconds=seconds,
        pysr_version=pysr.__version__,
    )


# ---------------------------------------------------------------------------
# Samples: which rows a search is fitted on and which rows it is graded on
# ---------------------------------------------------------------------------

@dataclass
class Samples:
    """Row selections of one data set, identical for every model and control.

    All index arrays are positions into the readout table (which has one row
    per orbit and t, the same rows for every subject of a data set).
    """

    edges: np.ndarray           # radius-bin edges from the primary rows
    fit: np.ndarray             # radius-stratified rows of the fit orbits (search input)
    grade: np.ndarray           # radius-stratified rows of the held-out orbits (thresholds)
    held_primary: np.ndarray    # every primary row of the held-out orbits
    resolved: np.ndarray        # per radius bin: finite difference within 5% of the analytic law
    fit_orbits: np.ndarray
    held_orbits: np.ndarray


def build_samples(table: pd.DataFrame, n_orbits: int | None = None,
                  t_min: int | None = None) -> Samples:
    """Fit and grading samples of a data set, from any subject's readout table.

    Uses only orbit, t, r and the true-orbit accelerations, so the result does
    not depend on which subject's table is passed. ``t_min`` defaults to the
    pre-registered primary rows (t >= 20); pass 1 for the all-t variant.
    """
    from xai_orbits import sampling
    from xai_orbits.grading import resolved_bins
    from xai_orbits.readout import vec

    orbit = table["orbit"].to_numpy()
    r = table["r"].to_numpy()
    primary = table["t"].to_numpy() >= (sampling.T_MIN_PRIMARY if t_min is None else t_min)
    n_orbits = int(orbit.max()) + 1 if n_orbits is None else n_orbits
    fit_orbits, held_orbits = sampling.orbit_split(n_orbits)
    edges = sampling.log_radius_edges(r[primary])

    def stratified(orbits):
        rows = np.flatnonzero(primary & np.isin(orbit, orbits))
        return rows[sampling.stratified_sample(r[rows], edges)]

    prim_rows = np.flatnonzero(primary)
    resolved = resolved_bins(r[prim_rows], vec(table.iloc[prim_rows], "fd"),
                             vec(table.iloc[prim_rows], "an"), edges)
    return Samples(
        edges=edges,
        fit=stratified(fit_orbits),
        grade=stratified(held_orbits),
        held_primary=np.flatnonzero(primary & np.isin(orbit, held_orbits)),
        resolved=resolved,
        fit_orbits=fit_orbits,
        held_orbits=held_orbits,
    )


def in_resolved_range(r: np.ndarray, samples: Samples) -> np.ndarray:
    """Boolean per row: does the row's radius fall in a resolved bin?"""
    from xai_orbits.sampling import radius_bin

    return samples.resolved[radius_bin(r, samples.edges)]


def error_variance_by_bin(table: pd.DataFrame, samples: Samples) -> pd.DataFrame:
    """Variance of a model's implied-acceleration error in each radius bin.

    The implied-acceleration error of a row is the model's position prediction
    error against the observed next position, divided by dt^2:
    (p_hat_{t+1} - p_{t+1}) / dt^2. Only the predicted and observed next
    positions are read; the a_FD and analytic columns are not touched. (The
    quantity is algebraically a_hat - a_FD, because a_FD is the finite
    difference through the observed next position. Newton's law is not used.)

    The variance is taken per coordinate about the bin mean and averaged over
    the two coordinates, over the t >= 20 rows of the fit orbits only.
    """
    from xai_orbits import sampling
    from xai_orbits.constants import DT

    err = (table[["x_pred", "y_pred"]].to_numpy(dtype=np.float64)
           - table[["x_next", "y_next"]].to_numpy(dtype=np.float64)) / DT**2
    use = (np.isin(table["orbit"].to_numpy(), samples.fit_orbits)
           & (table["t"].to_numpy() >= sampling.T_MIN_PRIMARY))
    bins = sampling.radius_bin(table["r"].to_numpy(), samples.edges)
    rows = []
    for b in range(len(samples.edges) - 1):
        m = use & (bins == b)
        var = float(np.mean(np.var(err[m], axis=0))) if m.sum() > 1 else float("nan")
        rows.append({"bin": b, "r_lo": samples.edges[b], "r_hi": samples.edges[b + 1], "n_rows": int(m.sum()),
                     "resolved": bool(samples.resolved[b]), "error_variance": var,
                     "error_std": float(np.sqrt(var)) if np.isfinite(var) else float("nan")})
    return pd.DataFrame(rows)


def inverse_error_variance_weights(table: pd.DataFrame, samples: Samples, rows: np.ndarray) -> np.ndarray:
    """Row weights 1 / (error variance of the row's radius bin), normalised to mean 1."""
    from xai_orbits import sampling

    var = error_variance_by_bin(table, samples)["error_variance"].to_numpy()
    bins = sampling.radius_bin(table["r"].to_numpy()[rows], samples.edges)
    v = var[bins]
    if not np.all(np.isfinite(v)) or np.any(v <= 0):
        raise ValueError("error variance is zero or undefined in a bin being fitted; "
                         "inverse-variance weights need a model with prediction error")
    w = 1.0 / v
    return w / w.mean()


# ---------------------------------------------------------------------------
# Tasks: one search = one subject, data set, library, protocol, component, seed
# ---------------------------------------------------------------------------

COMPONENTS = ("ax", "ay")


def kind_of(subject: str) -> str:
    """What a subject is, from its name: a control, or which family of trained model."""
    if subject == "truth":
        return "truth"
    if subject.startswith("noisy_"):
        return "noisy_truth"
    if "_rand" in subject:
        return "random"
    if subject.endswith("_nf"):
        return "noise_free"   # trained without input noise on the upstream orbits
    if subject.endswith("_r3"):
        return "round3"       # round three: no input noise, larger orbits, 200 snapshots
    return "trained"


def subject_table_path(subject: str, dataset: str, data_dir: Path) -> Path:
    return Path(data_dir) / "readout" / f"{subject}__{dataset}.npz"


def task_path(task: dict, task_dir: Path) -> Path:
    return (Path(task_dir) / task["dataset"] / task["subject"] /
            f"{task['library']}_{task['protocol']}_{task['component']}_seed{task['seed']}.json")


def make_tasks(subjects: list[str], dataset: str, libraries: list[str], protocols: list[str]) -> list[dict]:
    return [
        {"subject": s, "dataset": dataset, "library": lib, "protocol": p, "component": c, "seed": seed}
        for s in subjects for lib in libraries for p in protocols
        for c in COMPONENTS for seed in PROTOCOLS[p].seeds
    ]


def run_task(task: dict, data_dir: str, task_dir: str, scratch_dir: str) -> dict:
    """Run one search in the current process and write its JSON. Skips if already done."""
    import json

    from xai_orbits.grading import bin_weights
    from xai_orbits.readout import load_table, vec

    out_path = task_path(task, Path(task_dir))
    if out_path.exists():
        return json.loads(out_path.read_text())

    protocol = PROTOCOLS[task["protocol"]]
    table = load_table(subject_table_path(task["subject"], task["dataset"], Path(data_dir)))
    samples = build_samples(table)
    fit_rows = samples.fit
    if protocol.resolved_only:
        fit_rows = fit_rows[in_resolved_range(table["r"].to_numpy()[fit_rows], samples)]
    rows = table.iloc[fit_rows]
    X = rows[["x", "y"]].to_numpy(dtype=np.float64)
    target = vec(rows, "hat")
    y = target[:, COMPONENTS.index(task["component"])]
    if not protocol.weighted:
        weights = None
    elif protocol.weighting == "inverse_error_variance":
        weights = inverse_error_variance_weights(table, samples, fit_rows)
    else:
        weights = bin_weights(rows["r"].to_numpy(), target, samples.edges)

    run_id = "{dataset}__{subject}__{library}_{protocol}_{component}_seed{seed}".format(**task)
    res = fit_pysr(X, y, task["library"], task["seed"],
                   PySRSettings(niterations=protocol.niterations),
                   scratch_dir=scratch_dir, run_id=run_id, weights=weights)
    record = {
        **task,
        "n_fit_rows": int(len(rows)),
        "weighted": protocol.weighted,
        "settings": res.settings,
        "pysr_version": res.pysr_version,
        "seconds": round(res.seconds, 1),
        "chosen_index": res.chosen_index,
        "chosen_equation": res.chosen_equation,
        "chosen_sympy": res.chosen_sympy,
        "chosen_loss": float(res.hall_of_fame.loc[res.chosen_index, "loss"]),
        "chosen_complexity": int(res.hall_of_fame.loc[res.chosen_index, "complexity"]),
        "hall_of_fame": res.hall_of_fame.to_dict("records"),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1) + "\n")
    tmp.rename(out_path)
    return record


def collect_run(subject: str, dataset: str, library: str, protocol: str, task_dir: Path) -> dict | None:
    """Merge the searches of one run and apply the seed selection.

    Returns None if a component has no finished search. Otherwise a dict with
    the chosen formula per component (lowest chosen-formula loss across the
    finished seeds), the per-seed choices, the merged hall of fame as a
    DataFrame, and ``missing_searches``: seeds whose search did not finish
    (for example because the Julia backend crashed twice).
    """
    import json

    proto = PROTOCOLS[protocol]
    per_seed: dict[str, list[dict]] = {c: [] for c in COMPONENTS}
    hof_frames = []
    missing = []
    for c in COMPONENTS:
        for seed in proto.seeds:
            path = task_path({"subject": subject, "dataset": dataset, "library": library,
                              "protocol": protocol, "component": c, "seed": seed}, task_dir)
            if not path.exists():
                missing.append({"component": c, "seed": seed})
                continue
            rec = json.loads(path.read_text())
            per_seed[c].append(rec)
            hof = pd.DataFrame(rec["hall_of_fame"])
            hof.insert(0, "seed", seed)
            hof.insert(0, "component", c)
            hof["chosen_in_seed"] = hof.index == rec["chosen_index"]
            hof_frames.append(hof)

    if any(len(per_seed[c]) == 0 for c in COMPONENTS):
        return None
    chosen = {}
    for c in COMPONENTS:
        best = min(per_seed[c], key=lambda rec: rec["chosen_loss"])
        chosen[c] = {
            "seed": best["seed"], "equation": best["chosen_equation"], "sympy": best["chosen_sympy"],
            "loss": best["chosen_loss"], "complexity": best["chosen_complexity"],
        }
    return {
        "subject": subject, "dataset": dataset, "library": library, "protocol": protocol,
        "weighted": proto.weighted, "niterations": proto.niterations, "search_seeds": list(proto.seeds),
        "missing_searches": missing,
        "resolved_only": proto.resolved_only,
        "weighting": proto.weighting if proto.weighted else "uniform",
        "n_fit_rows": per_seed["ax"][0]["n_fit_rows"],
        "settings": per_seed["ax"][0]["settings"],
        "pysr_version": per_seed["ax"][0]["pysr_version"],
        "total_seconds": round(sum(r["seconds"] for c in COMPONENTS for r in per_seed[c]), 1),
        "chosen": chosen,
        "per_seed": {c: [{"seed": r["seed"], "equation": r["chosen_equation"], "sympy": r["chosen_sympy"],
                          "loss": r["chosen_loss"], "complexity": r["chosen_complexity"]}
                         for r in per_seed[c]] for c in COMPONENTS},
        "hall_of_fame": pd.concat(hof_frames, ignore_index=True),
    }
