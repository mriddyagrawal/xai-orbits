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

ALL_SETS = ("train", *data.TEST_SETS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sets", nargs="+", default=list(ALL_SETS), choices=ALL_SETS)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--num-train", type=int, default=data.TRAIN_NUM_ORBITS)
    parser.add_argument("--summary", type=Path, default=RESULTS_DIR / "data_summary.json")
    parser.add_argument("--force", action="store_true", help="regenerate sets that already exist")
    args = parser.parse_args()

    for name in args.sets:
        out = args.data_dir / name
        if (out / "config.json").exists() and not args.force:
            print(f"[{name}] exists, skipping (use --force to regenerate)")
            continue
        t0 = time.time()
        if name == "train":
            data.save_train_set(args.data_dir, args.num_train)
        else:
            data.save_test_set(data.TEST_SETS[name], args.data_dir)
        print(f"[{name}] generated in {time.time() - t0:.1f}s -> {out}")

    summary = {
        "dt_nominal": DT_NOMINAL,
        "dt_effective": DT,
        "upstream_commit": UPSTREAM_COMMIT,
        "sets": {},
    }
    for name in ALL_SETS:
        if not (args.data_dir / name / "config.json").exists():
            continue
        if name == "train":
            traj, params = data.load_train(args.data_dir)
            entry = data.summarize(traj, params)
            entry["seeds"] = list(data.UPSTREAM_SEEDS)
            entry["requested_a_range"] = list(data.TRAIN_A_RANGE)
            entry["requested_e_range"] = list(data.TRAIN_E_RANGE)
            entry["sha256"] = {
                p.name: data.sha256_file(p) for p in sorted((args.data_dir / name).glob("trajectories_chunk_*.pt"))
            }
        else:
            spec = data.TEST_SETS[name]
            traj, params = data.load_test_set(name, args.data_dir)
            entry = data.summarize(traj, params)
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
