"""Train one orbit transformer with the upstream hyperparameters and save it.

    .venv/bin/python scripts/train.py --context 2 --seed 1
    .venv/bin/python scripts/train.py --context 100 --seed 1
    .venv/bin/python scripts/train.py --context 2 --seed 1 --random-init   # untrained control

Writes checkpoints/ctx{K}_seed{S}.pt (gitignored) and
results/training/ctx{K}_seed{S}.json (committed: config, losses, wall time,
upstream's in-training probe scores, checkpoint hash).
"""

from __future__ import annotations

import argparse
import contextlib
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

from xai_orbits import train as T
from xai_orbits.constants import CHECKPOINT_DIR, DATA_DIR, REPO_ROOT, RESULTS_DIR, UPSTREAM_COMMIT
from xai_orbits.data import sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=int, required=True, help="block size (2 or 100)")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n-steps", type=int, default=20_001)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--noise-scale", type=float, default=0.1)
    parser.add_argument("--n-layer", type=int, default=2)
    parser.add_argument("--n-embd", type=int, default=32)
    parser.add_argument("--num-trajectories", type=int, default=10_000)
    parser.add_argument("--prob-freq", type=int, default=5000,
                        help="how often upstream's in-training probes run")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR / "train")
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR / "training")
    parser.add_argument("--log-dir", type=Path, default=REPO_ROOT / "logs")
    parser.add_argument("--random-init", action="store_true",
                        help="save a freshly initialized, untrained model (randomized-weights control)")
    parser.add_argument("--tag", default="", help="suffix for output names (used by the timing run)")
    args = parser.parse_args()

    trained = not args.random_init
    name = T.model_id(args.context, args.seed, trained) + args.tag
    ckpt_path = args.checkpoint_dir / f"{name}.pt"
    json_path = args.results_dir / f"{name}.json"

    cfg = T.TrainConfig(
        block_size=args.context, seed=args.seed, n_layer=args.n_layer, n_embd=args.n_embd,
        num_trajectories=args.num_trajectories, n_steps=args.n_steps, lr=args.lr,
        noise_scale=args.noise_scale, prob_freq=args.prob_freq, device=args.device,
        threads=args.threads, data_dir=str(args.data_dir),
    )

    if trained:
        args.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = args.log_dir / f"train_{name}.log"
        print(f"[{name}] training; upstream's step-by-step output goes to {log_path}")
        with open(log_path, "w") as log_file, contextlib.redirect_stdout(log_file):
            model, metrics = T.train(cfg, log=lambda m: print(m, file=sys.stderr))
    else:
        torch.set_num_threads(args.threads)
        t0 = time.time()
        model = T.build_model(cfg.block_size, cfg.n_layer, cfg.n_embd,
                              init_seed=T.INIT_SEED_OFFSET + cfg.seed, device=cfg.device)
        metrics = {"wall_time_seconds": time.time() - t0,
                   "n_parameters": sum(p.numel() for p in model.parameters())}

    T.save_checkpoint(ckpt_path, model, cfg, metrics, trained=trained)
    record = {
        "model_id": name,
        "trained": trained,
        "train_config": {**asdict(cfg), "batch_size": cfg.batch_size,
                         "init_seed": T.INIT_SEED_OFFSET + cfg.seed},
        "model_config": T.model_config_dict(model),
        "training_loop": "upstream kepler_cv_blocksize.train_model, called unchanged" if trained else None,
        "upstream_commit": UPSTREAM_COMMIT,
        "torch_version": torch.__version__,
        "checkpoint": str(ckpt_path.relative_to(REPO_ROOT)) if ckpt_path.is_relative_to(REPO_ROOT) else str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        **metrics,
    }
    T.write_json(json_path, record)
    if trained:
        print(f"[{name}] done in {metrics['wall_time_seconds']:.0f}s | "
              f"clean test MSE {metrics['clean_test_mse']:.3e} | saved {ckpt_path}")
    else:
        print(f"[{name}] saved untrained model to {ckpt_path}")


if __name__ == "__main__":
    main()
