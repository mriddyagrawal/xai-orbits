"""How orbit size and snapshot count change the readout, on true orbits only.

    .venv/bin/python scripts/design_scan.py

No model is involved. For each orbit size (the upstream semi-major axis range
0.5 to 2 times a scale factor) and each way of storing an orbit (100 or 200
snapshots at the usual spacing, or 200 at half the spacing), 400 orbits are
integrated with upstream's integrator and two things are measured on the rows
with t >= 20:

  * how far the finite-difference acceleration a_FD is from Newton's law;
  * how precise a next-step predictor would have to be for its implied
    acceleration to reach R^2 = 0.99 against a_FD, if its position error were
    the same at every radius.

The two move together. With snapshot spacing dt the finite-difference error
scales as dt^2 / r^3 and the acceleration signal in the positions as
dt^2 / r^2: larger orbits remove the first and shrink the second.

Writes results/round3/design_scan.csv. This scan was run before round three
was registered, to choose its orbit size (PREREGISTRATION_ROUND3.md).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from xai_orbits import data, readout
from xai_orbits.constants import RESULTS_DIR, effective_dt
from xai_orbits.sampling import T_MIN_PRIMARY

N_ORBITS = 400
SEED = 7
SCALES = (1, 2, 3, 4, 6, 8)
STORAGE = ((100, 0.2), (200, 0.2), (200, 0.1))  # (snapshots, nominal spacing)
E_MAX = 0.8
LEARNED_R2 = 0.99


def scan_one(job: tuple[int, int, float]) -> dict:
    scale, num_points, dt_nominal = job
    rng = np.random.default_rng(SEED)
    e = rng.uniform(0.0, E_MAX, N_ORBITS)
    a = rng.uniform(0.5 * scale, 2.0 * scale, N_ORBITS)
    angle = rng.uniform(0.0, 2.0 * np.pi, N_ORBITS)
    dt = effective_dt(dt_nominal, num_points)
    traj = np.stack([data.integrate_orbit(e[i], a[i], angle[i], dt=dt_nominal, num_points=num_points)[0]
                     for i in range(N_ORBITS)])
    traj = traj.astype(np.float32).astype(np.float64)  # the precision the models are given

    p_prev, p_t, p_next = traj[:, T_MIN_PRIMARY - 1:-2], traj[:, T_MIN_PRIMARY:-1], traj[:, T_MIN_PRIMARY + 1:]
    a_fd = readout.fd_acceleration(p_prev, p_t, p_next, dt).reshape(-1, 2)
    a_n = readout.analytic_acceleration(p_t).reshape(-1, 2)
    r = np.linalg.norm(p_t, axis=-1).ravel()
    gap = np.linalg.norm(a_fd - a_n, axis=1) / np.linalg.norm(a_n, axis=1)

    # R^2(a_hat, a_FD) = 1 - (2 n MSE / dt^4) / SS_tot for a position error of mean square MSE
    ss_tot = np.sum((a_fd - a_fd.mean(axis=0)) ** 2)
    mse_for_learned = (1.0 - LEARNED_R2) * dt**4 * ss_tot / (2 * len(a_fd))
    period = 2.0 * np.pi * a**1.5
    covered = (num_points - 1) * dt / period
    return {
        "scale": scale, "a_lo": 0.5 * scale, "a_hi": 2.0 * scale, "snapshots": num_points,
        "dt_nominal": dt_nominal, "dt": dt, "e_max": E_MAX, "n_orbits": N_ORBITS, "n_rows": len(r),
        "r_p1": np.percentile(r, 1), "r_median": np.median(r), "r_p99": np.percentile(r, 99),
        "fd_gap_median": np.median(gap), "fd_gap_p99": np.percentile(gap, 99), "fd_gap_max": gap.max(),
        "rows_within_5pct": np.mean(gap <= 0.05), "rows_within_1pct": np.mean(gap <= 0.01),
        "r2_newton_vs_afd_all_rows": readout.pooled_r2(a_n, a_fd),
        "periods_covered_median": np.median(covered), "periods_covered_min": covered.min(),
        "share_of_orbits_under_half_a_period": np.mean(covered < 0.5),
        "snapshots_per_period_min": (period / dt).min(),
        "position_mse_for_learned": mse_for_learned,
        "position_rms_for_learned": np.sqrt(mse_for_learned),
        "signal_over_position_median": np.median(dt**2 / r**3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "round3" / "design_scan.csv")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    jobs = [(scale, n, dt) for scale in SCALES for n, dt in STORAGE]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(scan_one, jobs))
    table = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.6g")
    show = ["a_lo", "a_hi", "snapshots", "dt", "rows_within_5pct", "rows_within_1pct",
            "r2_newton_vs_afd_all_rows", "periods_covered_median", "position_mse_for_learned"]
    pd.set_option("display.width", 200)
    print(table[show].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
