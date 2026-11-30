"""Synthetic PySR benchmark: can the search recover an exact inverse-square law, and how long does it take?

The data here are NOT from any orbit or model. Positions are drawn
log-uniformly in radius (0.1 to 3.6, the training range) with random angles,
and the target is the analytic a_x = -x/r^3 with 1% multiplicative noise.
This is a test of the instrument on a known signal, run before any orbit data
were generated. It decided the loss and the search budget in the
pre-registration.

    .venv/bin/python scripts/pysr_synthetic.py --grid --workers 8   # the committed benchmark
    .venv/bin/python scripts/pysr_synthetic.py --library A --weighting binned --niterations 400 --seed 0

Writes results/pysr_synthetic/summary.csv and one JSON per run (with the full
hall of fame) under results/pysr_synthetic/runs/.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from xai_orbits.constants import REPO_ROOT, RESULTS_DIR

OUT_DIR = RESULTS_DIR / "pysr_synthetic"
R_RANGE = (0.1, 3.6)
N_POINTS = 5000
DATA_SEED = 0
RECOVERY_TOLERANCE = 0.02

# (library, weighting, niterations, noise, search seeds)
GRID = [
    ("A", "none", 100, 0.01, (0, 1, 2)),
    ("A", "none", 400, 0.01, (0, 1, 2, 3, 4)),
    ("A", "none", 100, 0.0, (0,)),
    ("A", "binned", 100, 0.01, (0, 1, 2, 3, 4)),
    ("A", "binned", 400, 0.01, (0, 1, 2, 3, 4)),
    ("B", "none", 100, 0.01, (0,)),
    ("B", "binned", 400, 0.01, (0, 1, 2)),
]


def make_data(noise: float):
    rng = np.random.default_rng(DATA_SEED)
    r = np.exp(rng.uniform(np.log(R_RANGE[0]), np.log(R_RANGE[1]), size=N_POINTS))
    phi = rng.uniform(0, 2 * np.pi, size=N_POINTS)
    X = np.column_stack([r * np.cos(phi), r * np.sin(phi)])
    a = -X / r[:, None] ** 3 * (1.0 + noise * rng.standard_normal((N_POINTS, 2)))
    return X, a, r


def run_one(config: dict) -> dict:
    """One search. Runs in its own process (Julia is started per process)."""
    from xai_orbits import grading
    from xai_orbits.sampling import log_radius_edges
    from xai_orbits.symreg import PySRSettings, fit_pysr

    run_id = "lib{library}_{weighting}_it{niterations}_noise{noise}_seed{seed}".format(**config)
    out = OUT_DIR / "runs" / f"{run_id}.json"
    if out.exists():  # finished in an earlier invocation
        return json.loads(out.read_text())

    X, a, r = make_data(config["noise"])
    weights = None
    if config["weighting"] == "binned":
        weights = grading.bin_weights(r, a, log_radius_edges(r))
    res = fit_pysr(X, a[:, 0], config["library"], config["seed"],
                   PySRSettings(niterations=config["niterations"]),
                   scratch_dir=REPO_ROOT / "outputs" / "pysr_synthetic", run_id=run_id, weights=weights)

    # Recovered = within 2% of |a| everywhere on the pre-registered correctness grid.
    gx, gy, gr = grading.polar_grid()
    f = grading.make_callable(res.chosen_sympy)(gx, gy)
    rel = np.abs(f - (-gx / gr**3)) * gr**2
    rel = np.where(np.isfinite(rel), rel, np.inf)
    report = {
        **config,
        "run_id": run_id,
        "n_points": N_POINTS,
        "seconds": round(res.seconds, 1),
        "chosen_complexity": int(res.hall_of_fame.loc[res.chosen_index, "complexity"]),
        "chosen_loss": float(res.hall_of_fame.loc[res.chosen_index, "loss"]),
        "max_rel_error_on_grid": float(rel.max()),
        "median_rel_error_on_grid": float(np.median(rel)),
        "recovered": bool(rel.max() < RECOVERY_TOLERANCE),
        "chosen_equation": res.chosen_equation,
        "chosen_simplified": grading.simplified(res.chosen_sympy),
        "settings": res.settings,
        "pysr_version": res.pysr_version,
        "hall_of_fame": res.hall_of_fame.to_dict("records"),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    return report


def summarize() -> pd.DataFrame:
    rows = []
    for path in sorted((OUT_DIR / "runs").glob("*.json")):
        d = json.loads(path.read_text())
        rows.append({k: d[k] for k in (
            "library", "weighting", "niterations", "noise", "seed", "seconds", "chosen_complexity",
            "chosen_loss", "max_rel_error_on_grid", "median_rel_error_on_grid", "recovered",
            "chosen_simplified")})
    df = pd.DataFrame(rows).sort_values(["library", "weighting", "niterations", "noise", "seed"])
    df.to_csv(OUT_DIR / "summary.csv", index=False)
    rate = (df.groupby(["library", "weighting", "niterations", "noise"])
              .agg(runs=("recovered", "size"), recovered=("recovered", "sum"),
                   mean_seconds=("seconds", "mean")).reset_index())
    rate.to_csv(OUT_DIR / "recovery_rate.csv", index=False)
    return rate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", action="store_true", help="run the committed benchmark grid")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--library", choices=["A", "B"], default="A")
    parser.add_argument("--weighting", choices=["none", "binned"], default="binned")
    parser.add_argument("--niterations", type=int, default=400)
    parser.add_argument("--noise", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.grid:
        configs = [
            {"library": lib, "weighting": w, "niterations": n, "noise": noise, "seed": seed}
            for lib, w, n, noise, seeds in GRID for seed in seeds
        ]
    else:
        configs = [{"library": args.library, "weighting": args.weighting,
                    "niterations": args.niterations, "noise": args.noise, "seed": args.seed}]

    with ProcessPoolExecutor(max_workers=min(args.workers, len(configs)),
                             mp_context=get_context("spawn")) as pool:
        for rep in pool.map(run_one, configs):
            print(f"{rep['run_id']}: recovered={rep['recovered']} "
                  f"max_rel_err={rep['max_rel_error_on_grid']:.3g} {rep['seconds']}s", flush=True)
    print(summarize().to_string(index=False))


if __name__ == "__main__":
    main()
