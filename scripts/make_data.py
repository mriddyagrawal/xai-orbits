"""Generate the training set (upstream generator, unchanged) and the test sets.

    .venv/bin/python scripts/make_data.py            # everything
    .venv/bin/python scripts/make_data.py --sets ood_wide ood_ecc

Writes data/<set>/ (gitignored) and results/data_summary.json (committed).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from xai_orbits import data
from xai_orbits.constants import DATA_DIR, DT, DT_NOMINAL, RESULTS_DIR, UPSTREAM_COMMIT

BASE_SETS = ("train", *data.TEST_SETS)
BIG_SETS = (data.BIG_TRAIN.name, *data.BIG_TEST_SETS)
ALL_SETS = (*BASE_SETS, *BIG_SETS)
TRAIN_SETS = ("train", data.BIG_TRAIN.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", default="base", choices=["base", "big"],
                        help="base: the upstream training set and the four test sets. big: the round-three "
                             "sets (orbits twice the size, 200 snapshots)")
    parser.add_argument("--sets", nargs="+", default=None, choices=ALL_SETS,
                        help="default: every set of the design")
    parser.add_argument("--workers", type=int, default=8, help="processes for the round-three training set")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--num-train", type=int, default=data.TRAIN_NUM_ORBITS)
    parser.add_argument("--summary", type=Path, default=None,
                        help="default: results/data_summary.json (base) or results/round3/data_summary.json (big)")
    parser.add_argument("--force", action="store_true", help="regenerate sets that already exist")
    args = parser.parse_args()
    design_sets = BIG_SETS if args.design == "big" else BASE_SETS
    if args.sets is None:
        args.sets = list(design_sets)
    if args.summary is None:
        args.summary = RESULTS_DIR / ("round3/data_summary.json" if args.design == "big" else "data_summary.json")
    dt = data.BIG_TRAIN.dt if args.design == "big" else DT

    for name in args.sets:
        out = args.data_dir / name
        if (out / "config.json").exists() and not args.force:
            print(f"[{name}] exists, skipping (use --force to regenerate)")
            continue
        t0 = time.time()
        if name == "train":
            data.save_train_set(args.data_dir, args.num_train)
        elif name == data.BIG_TRAIN.name:
            data.save_custom_train_set(data.BIG_TRAIN, args.data_dir, workers=args.workers)
        else:
            data.save_test_set(data.ALL_TEST_SETS[name], args.data_dir)
        print(f"[{name}] generated in {time.time() - t0:.1f}s -> {out}")

    summary = {
        "design": args.design,
        "dt_nominal": DT_NOMINAL,
        "dt_effective": dt,
        "upstream_commit": UPSTREAM_COMMIT,
        "sets": {},
    }
    for name in design_sets:
        if not (args.data_dir / name / "config.json").exists():
            continue
        if name in TRAIN_SETS:
            big = name == data.BIG_TRAIN.name
            traj, params = data.load_train(args.data_dir, name=name)
            entry = data.summarize(traj, params, dt)
            entry["seeds"] = list(data.BIG_TRAIN.chunk_seeds if big else data.UPSTREAM_SEEDS)
            entry["requested_a_range"] = list(data.BIG_TRAIN.a_range if big else data.TRAIN_A_RANGE)
            entry["requested_e_range"] = list(data.BIG_TRAIN.e_range if big else data.TRAIN_E_RANGE)
            entry["sha256"] = {
                p.name: data.sha256_file(p) for p in sorted((args.data_dir / name).glob("trajectories_chunk_*.pt"))
            }
        else:
            spec = data.ALL_TEST_SETS[name]
            traj, params = data.load_test_set(name, args.data_dir)
            entry = data.summarize(traj, params, dt)
            entry["seed"] = spec.seed
            entry["requested_a_range"] = list(spec.a_range)
            entry["requested_e_range"] = list(spec.e_range)
            entry["description"] = spec.description
            entry["sha256"] = {"trajectories.npy": data.sha256_file(args.data_dir / name / "trajectories.npy")}
        summary["sets"][name] = entry

    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.summary}")


if __name__ == "__main__":
    main()
