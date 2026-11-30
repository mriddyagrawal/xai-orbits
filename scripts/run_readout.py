"""Implied-acceleration readout for every model on every test set.

    .venv/bin/python scripts/run_readout.py

For each model (trained and randomized-weights) and each test set this writes
a readout table to data/readout/<subject>__<set>.npz (gitignored), plus two
controls that go through exactly the same pipeline:

  truth__<set>            a perfect predictor: a_hat is a_FD
  noisy_<model>__<set>    true next position + Gaussian noise matched, per
                          radius bin, to that model's position error

Committed summaries go to results/readout/:
  accuracy.csv            model accuracy on each row selection
  snr_by_radius.csv       signal-to-noise of the readout per radius bin
  resolved_bins.csv       where the finite difference is within 5% of -r/r^3
  rows_summary.csv        radius range of the rows kept, and how much the 5% fallback removes
  quick_checks.csv        log-log slope and direction cosine of a_hat
  error_anatomy.csv       exploratory: readout error vs position and last step
  noise_levels.csv        the per-bin noise used for each noisy-truth control
  config.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from xai_orbits import data, grading, readout, sampling, symreg
from xai_orbits import train as T
from xai_orbits.constants import CHECKPOINT_DIR, CONTEXTS, DATA_DIR, MODEL_SEEDS, RESULTS_DIR, UPSTREAM_COMMIT
from xai_orbits.designs import DESIGNS

NOISE_SEED_BASE = 5000


def row_selections(table: pd.DataFrame) -> dict[str, np.ndarray]:
    """Named row selections. 'grade' is the pre-registered grading sample."""
    s20 = symreg.build_samples(table)
    s1 = symreg.build_samples(table, t_min=1)
    r = table["r"].to_numpy()
    grade_resolved = s20.grade[symreg.in_resolved_range(r[s20.grade], s20)]
    return {
        "grade": s20.grade,                              # held-out orbits, t >= 20, radius-stratified
        "grade_resolved": grade_resolved,                # the same, resolved radius bins only
        "held_primary": s20.held_primary,                # held-out orbits, t >= 20, every row
        "grade_all_t": s1.grade,                         # held-out orbits, all t, radius-stratified
        "held_all_t": s1.held_primary,                   # held-out orbits, all t, every row
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contexts", type=int, nargs="+", default=list(CONTEXTS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(MODEL_SEEDS))
    parser.add_argument("--design", default="base", choices=list(DESIGNS),
                        help="base: upstream orbits, 100 snapshots. big: round three, orbits twice the size, "
                             "200 snapshots")
    parser.add_argument("--sets", nargs="+", default=None, help="default: every test set of the design")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "readout")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tag", default="",
                        help="suffix of a model variant, e.g. _nf for the models trained without input noise; "
                             "only trained models with that suffix are read out")
    parser.add_argument("--include-random", action="store_true",
                        help="with --tag, also read out the randomized-weights models of the same seeds")
    args = parser.parse_args()
    design = DESIGNS[args.design]
    dt = design.dt
    if args.sets is None:
        args.sets = list(design.sets)

    kinds = (True, False) if (not args.tag or args.include_random) else (True,)
    subjects = [(T.model_id(c, s, trained) + (args.tag if trained else ""), c, s, trained)
                for trained in kinds for c in args.contexts for s in args.seeds]
    accuracy, snr, quick, anatomy, resolved_rows, noise_rows, rows_summary = [], [], [], [], [], [], []

    def summarize(subject: str, kind: str, dataset: str, table: pd.DataFrame, sel: dict, edges, edges_all):
        for name, rows in sel.items():
            sub = table.iloc[rows]
            accuracy.append({"subject": subject, "kind": kind, "dataset": dataset, "rows": name,
                             **readout.accuracy_summary(sub)})
            quick.append({"subject": subject, "kind": kind, "dataset": dataset, "rows": name,
                          **grading.quick_checks(sub["x"].to_numpy(), sub["y"].to_numpy(),
                                                 readout.vec(sub, "hat"))})
        for label, mask, e in (("t>=20", table["t"] >= sampling.T_MIN_PRIMARY, edges),
                               ("all_t", table["t"] >= 1, edges_all)):
            tab = readout.snr_by_radius(table[mask.to_numpy()], e)
            tab.insert(0, "rows", label)
            tab.insert(0, "dataset", dataset)
            tab.insert(0, "kind", kind)
            tab.insert(0, "subject", subject)
            snr.append(tab)
        if kind != "truth":
            anatomy.append({"subject": subject, "kind": kind, "dataset": dataset, "rows": "grade",
                            **readout.error_anatomy(table.iloc[sel["grade"]], dt)})

    for dataset in args.sets:
        traj, _ = data.load_test_set(dataset, args.data_dir)
        if abs(data.set_dt(dataset, args.data_dir) - dt) > 1e-12 or traj.shape[1] != design.num_points:
            raise SystemExit(f"{dataset} was not generated for the '{design.name}' design")
        truth = readout.truth_table(traj, dt)
        readout.save_table(truth, symreg.subject_table_path("truth", dataset, args.data_dir))
        samples = symreg.build_samples(truth)
        edges_all = symreg.build_samples(truth, t_min=1).edges
        sel = row_selections(truth)
        summarize("truth", "truth", dataset, truth, sel, samples.edges, edges_all)

        r_all = truth["r"].to_numpy()
        prim_mask = (truth["t"] >= sampling.T_MIN_PRIMARY).to_numpy()
        res_prim = symreg.in_resolved_range(r_all[prim_mask], samples)
        res_grade = symreg.in_resolved_range(r_all[sel["grade"]], samples)
        rows_summary.append({
            "dataset": dataset,
            "rows_t>=20": int(prim_mask.sum()),
            "r_min_t>=20": float(r_all[prim_mask].min()), "r_max_t>=20": float(r_all[prim_mask].max()),
            "rows_all_t": int(len(truth)), "r_min_all_t": float(r_all.min()), "r_max_all_t": float(r_all.max()),
            "grading_sample_rows": int(len(sel["grade"])),
            "grading_sample_r_min": float(r_all[sel["grade"]].min()),
            "grading_sample_r_max": float(r_all[sel["grade"]].max()),
            "fit_sample_rows": int(len(samples.fit)),
            "all_t_grading_sample_rows": int(len(sel["grade_all_t"])),
            "radius_bins_resolved": int(samples.resolved.sum()), "radius_bins_total": int(len(samples.resolved)),
            "resolved_r_min": float(samples.edges[:-1][samples.resolved].min()) if samples.resolved.any() else np.nan,
            "resolved_r_max": float(samples.edges[1:][samples.resolved].max()) if samples.resolved.any() else np.nan,
            "share_of_t>=20_rows_removed_by_fallback": float(1 - res_prim.mean()),
            "share_of_grading_sample_removed_by_fallback": float(1 - res_grade.mean()),
        })
        prim = truth[truth["t"] >= sampling.T_MIN_PRIMARY]
        gap = readout.snr_by_radius(prim, samples.edges)[["bin", "r_lo", "r_hi", "n", "median_rel_gap_fd_vs_analytic"]]
        gap.insert(0, "dataset", dataset)
        gap["resolved"] = samples.resolved
        resolved_rows.append(gap)

        for subject, context, seed, trained in subjects:
            ckpt = args.checkpoint_dir / f"{subject}.pt"
            if not ckpt.exists():
                print(f"[skip] {subject}: no checkpoint at {ckpt}")
                continue
            model, _ = T.load_model(ckpt, args.device)
            table = readout.readout_table(model, traj, dt)
            readout.save_table(table, symreg.subject_table_path(subject, dataset, args.data_dir))
            kind = symreg.kind_of(subject)
            summarize(subject, kind, dataset, table, sel, samples.edges, edges_all)

            if trained:
                noisy, sigma = readout.noisy_truth_table(
                    traj, table, samples.edges, seed=NOISE_SEED_BASE + 10 * context + seed, dt=dt)
                name = f"noisy_{subject}"
                readout.save_table(noisy, symreg.subject_table_path(name, dataset, args.data_dir))
                summarize(name, "noisy_truth", dataset, noisy, sel, samples.edges, edges_all)
                sigma.insert(0, "dataset", dataset)
                sigma.insert(0, "subject", name)
                noise_rows.append(sigma)
            grade_r2 = readout.accuracy_summary(table.iloc[sel["grade"]])["r2_ahat_vs_afd"]
            print(f"[{dataset}] {subject}: R2(a_hat, a_FD) on grading sample = {grade_r2:.4f}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(accuracy).to_csv(args.out / "accuracy.csv", index=False)
    pd.concat(snr, ignore_index=True).to_csv(args.out / "snr_by_radius.csv", index=False)
    pd.DataFrame(quick).to_csv(args.out / "quick_checks.csv", index=False)
    pd.DataFrame(anatomy).to_csv(args.out / "error_anatomy.csv", index=False)
    pd.concat(resolved_rows, ignore_index=True).to_csv(args.out / "resolved_bins.csv", index=False)
    pd.DataFrame(rows_summary).to_csv(args.out / "rows_summary.csv", index=False)
    if noise_rows:
        pd.concat(noise_rows, ignore_index=True).to_csv(args.out / "noise_levels.csv", index=False)
    (args.out / "config.json").write_text(json.dumps({
        "design": design.name, "dt": dt, "contexts": args.contexts, "seeds": args.seeds, "sets": args.sets,
        "t_min_primary": sampling.T_MIN_PRIMARY, "split_seed": sampling.SPLIT_SEED,
        "sample_seed": sampling.SAMPLE_SEED, "n_radius_bins": sampling.N_RADIUS_BINS,
        "per_bin": sampling.PER_BIN, "resolved_gap": grading.RESOLVED_GAP,
        "noise_seed": "5000 + 10 * context + model seed", "inputs": "clean (noise-free) true positions",
        "upstream_commit": UPSTREAM_COMMIT,
        "row_selections": {
            "grade": "held-out orbits, t >= 20, up to 500 rows per radius bin (pre-registered grading sample)",
            "grade_resolved": "grading sample restricted to resolved radius bins",
            "held_primary": "held-out orbits, t >= 20, every row",
            "grade_all_t": "held-out orbits, all t, up to 500 rows per radius bin",
            "held_all_t": "held-out orbits, all t, every row",
        },
    }, indent=2) + "\n")
    print(f"wrote summaries to {args.out}")


if __name__ == "__main__":
    main()
