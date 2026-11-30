"""Time a short training run per context and extrapolate to the full plan.

Upstream's ``train_model`` always runs its probe evaluation at step 0, and
again every ``prob_freq`` steps. To separate the two costs this script runs
1 step (evaluation only) and N steps (evaluation + N steps) and takes the
difference.

    .venv/bin/python scripts/time_training.py --steps 300

Writes results/training/timing.json.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import time

import torch

from xai_orbits import train as T
from xai_orbits.constants import DATA_DIR, RESULTS_DIR


def run(context: int, n_steps: int, device: str, threads: int, data_dir: str) -> float:
    cfg = T.TrainConfig(block_size=context, seed=1, n_steps=n_steps, prob_freq=10**9,
                        device=device, threads=threads, data_dir=data_dir)
    torch.set_num_threads(threads)
    data = T.prepare_data(cfg)
    model = T.build_model(context, init_seed=T.INIT_SEED_OFFSET + 1, device=device)
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()), T.upstream_device(device):
        T.kcb.train_model(
            model, data["train_inputs"], data["train_targets"], data["test_inputs"],
            data["test_targets"], data["train_trajectories"], data["test_trajectories"],
            n_steps=n_steps, lr=cfg.lr, weight_decay=cfg.weight_decay, noise_scale=cfg.noise_scale,
            prob_freq=cfg.prob_freq, batch_size=cfg.batch_size, loss_mask=cfg.loss_mask,
            seed=cfg.seed, orbital_params=data["train_params"],
        )
    return time.time() - t0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--contexts", type=int, nargs="+", default=[2, 100])
    parser.add_argument("--devices", nargs="+", default=["cpu"])
    parser.add_argument("--threads", type=int, nargs="+", default=[1])
    parser.add_argument("--full-steps", type=int, default=20_001)
    parser.add_argument("--n-evals", type=int, default=5, help="upstream evaluations in a full run")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--data-dir", default=str(DATA_DIR / "train"))
    args = parser.parse_args()

    rows = []
    for device in args.devices:
        for threads in args.threads:
            for context in args.contexts:
                t_eval = run(context, 1, device, threads, args.data_dir)
                t_all = run(context, args.steps, device, threads, args.data_dir)
                per_step = (t_all - t_eval) / (args.steps - 1)
                full = per_step * args.full_steps + args.n_evals * t_eval
                rows.append({
                    "context": context, "device": device, "threads": threads,
                    "seconds_eval_once": round(t_eval, 2),
                    "seconds_per_step": round(per_step, 5),
                    "projected_seconds_one_model": round(full, 1),
                })
                print(rows[-1])

    summary = {"timed_steps": args.steps, "full_steps": args.full_steps,
               "evaluations_per_full_run": args.n_evals, "runs": rows, "projections": []}
    for device in args.devices:
        for threads in args.threads:
            total = sum(r["projected_seconds_one_model"] for r in rows
                        if r["device"] == device and r["threads"] == threads) * args.seeds
            summary["projections"].append({
                "device": device, "threads": threads,
                "projected_hours_all_models_sequential": round(total / 3600, 3),
                "models": f"{len(args.contexts)} contexts x {args.seeds} seeds",
            })
    T.write_json(RESULTS_DIR / "training" / "timing.json", summary)
    print(summary["projections"])


if __name__ == "__main__":
    main()
