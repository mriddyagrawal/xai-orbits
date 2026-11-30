"""Training wrapper around the upstream pieces, with checkpoints.

What is upstream and what is mine
---------------------------------
Called unchanged from upstream ``kepler_cv_blocksize``:
  ``load_trajectories``, ``load_orbital_params``,
  ``chop_trajectories_into_sequences``, ``setup_model``, ``train_model``.

Reimplemented here (about 20 lines of glue from upstream ``train_one_model``):
  the train/test split and input/target preparation. Upstream's version is
  inlined in a function that hardcodes the data folder, builds the model as a
  local variable and returns only metrics, so the weights cannot be recovered
  from it. The logic is the same: first half of the orbits train, second half
  test; windows chopped with seed (train) and seed + 1 (test); batch size
  128 * 100 // block_size.

Deliberate differences from upstream, all recorded in each run's config:
  * Weights are saved (upstream never saves them).
  * ``torch.manual_seed(10_000 + seed)`` is set just before the model is built.
    Upstream builds the model before ``train_model`` seeds anything, so its
    initial weights depend on whatever ran earlier in the process, not on the
    seed argument.
  * ``model.config`` is replaced by a per-model snapshot. Upstream passes the
    ``GPTConfigCV`` *class* as the config and mutates class attributes, so two
    models in one process would share (and overwrite) one config.
  * ``prob_freq`` is 5000 instead of 100, so upstream's in-training probes run
    5 times instead of 201. They still run on the final step, which gives the
    in-sample probe R^2 that upstream's own code reports for these weights.
  * Upstream's sweep function is not used (its skip-check and save filenames
    disagree about the seed, so multi-seed runs overwrite each other).
"""

from __future__ import annotations

import contextlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from xai_orbits.constants import CHECKPOINT_DIR, DATA_DIR, UPSTREAM_COMMIT
from xai_orbits.upstream import kcb, model_cv

INIT_SEED_OFFSET = 10_000


@dataclass
class TrainConfig:
    block_size: int
    seed: int
    n_layer: int = 2
    n_head: int = 1  # fixed inside upstream setup_model
    n_embd: int = 32
    num_trajectories: int = 10_000  # per split; 2x this many orbits are loaded
    n_steps: int = 20_001
    lr: float = 1e-3
    weight_decay: float = 0.0
    noise_scale: float = 0.1
    base_batch_size: int = 128
    prob_freq: int = 5000
    loss_mask: str = "all"
    device: str = "cpu"
    threads: int = 1
    data_dir: str = str(DATA_DIR / "train")

    @property
    def batch_size(self) -> int:
        return self.base_batch_size * 100 // self.block_size


def model_id(block_size: int, seed: int, trained: bool = True) -> str:
    return f"ctx{block_size}_seed{seed}" if trained else f"ctx{block_size}_rand{seed}"


@contextlib.contextmanager
def upstream_device(device: str):
    """Point upstream's module-level ``device`` at ``device`` for the duration.

    Upstream chooses cuda-or-cpu once at import and its training loop reads
    that global. Nothing in the submodule is edited; the attribute is set on
    the imported module object and restored afterwards.
    """
    old = kcb.device
    kcb.device = torch.device(device)
    try:
        yield
    finally:
        kcb.device = old


def build_model(block_size: int, n_layer: int = 2, n_embd: int = 32,
                init_seed: int | None = None, device: str = "cpu"):
    """Build an upstream GPTCV with its own config snapshot.

    ``init_seed`` controls the initial weights. Pass None when the weights are
    about to be overwritten by ``load_state_dict``.
    """
    if init_seed is not None:
        torch.manual_seed(init_seed)
    with contextlib.redirect_stdout(None):
        model = kcb.setup_model(block_size=block_size, n_layer=n_layer, n_embd=n_embd,
                                device=torch.device(device))
    cls = model_cv.GPTConfigCV
    # setup_model leaves the settings on the class; copy them onto an instance
    # so a later setup_model call cannot change this model's config.
    model.config = cls(
        block_size=cls.block_size,
        n_layer=cls.n_layer,
        n_head=cls.n_head,
        n_embd=cls.n_embd,
        dropout=cls.dropout,
        bias=cls.bias,
        input_dim=cls.input_dim,
        attention_alpha=cls.attention_alpha,
    )
    return model


def model_config_dict(model) -> dict:
    return asdict(model.config)


def prepare_data(cfg: TrainConfig) -> dict:
    """Load, split and window the training data the way upstream does."""
    with contextlib.redirect_stdout(None):
        traj = kcb.load_trajectories(cfg.data_dir, num_trajectories_needed=2 * cfg.num_trajectories)
        params = kcb.load_orbital_params(cfg.data_dir, num_trajectories_needed=2 * cfg.num_trajectories)
    n = traj.shape[0]
    if n != 2 * cfg.num_trajectories:
        raise ValueError(f"Wanted {2 * cfg.num_trajectories} orbits, found {n} in {cfg.data_dir}")
    train_traj, test_traj = traj[: n // 2], traj[n // 2:]
    train_params, test_params = params[: n // 2], params[n // 2:]

    # Upstream compares the context with its module constant (100 snapshots). The
    # same rule is applied to the snapshots actually loaded, so that a 200-snapshot
    # set is windowed the same way.
    if cfg.block_size < traj.shape[1]:
        train_in, train_tg = kcb.chop_trajectories_into_sequences(train_traj, cfg.block_size, seed=cfg.seed)
        test_in, test_tg = kcb.chop_trajectories_into_sequences(test_traj, cfg.block_size, seed=cfg.seed + 1)
    else:
        train_in, train_tg = train_traj[:, :-1], train_traj[:, 1:]
        test_in, test_tg = test_traj[:, :-1], test_traj[:, 1:]

    return {
        "train_inputs": torch.from_numpy(np.ascontiguousarray(train_in)).float(),
        "train_targets": torch.from_numpy(np.ascontiguousarray(train_tg)).float(),
        "test_inputs": torch.from_numpy(np.ascontiguousarray(test_in)).float(),
        "test_targets": torch.from_numpy(np.ascontiguousarray(test_tg)).float(),
        "train_trajectories": train_traj,
        "test_trajectories": test_traj,
        "train_params": train_params,
        "test_params": test_params,
    }


@torch.no_grad()
def clean_mse(model, inputs: torch.Tensor, targets: torch.Tensor, loss_mask: str = "all",
              max_samples: int = 50_000, batch: int = 4096) -> float:
    """Mean squared error on noise-free inputs, using upstream's loss function."""
    model.eval()
    device = next(model.parameters()).device
    n = min(inputs.shape[0], max_samples)
    total, count = 0.0, 0
    for i in range(0, n, batch):
        x = inputs[i:i + batch].to(device)
        y = targets[i:i + batch].to(device)
        pred, _ = model.forward(x, None)
        total += kcb.compute_loss_with_mask(pred, y, loss_mask=loss_mask).item() * x.shape[0]
        count += x.shape[0]
    return total / count


def _best_over_layers(probe_results: dict | None) -> dict:
    """{target: {'r2': max over layers, 'r2_last': max over layers}} from upstream's nested dict."""
    if not probe_results:
        return {}
    best: dict[str, dict[str, float]] = {}
    for layer, probes in probe_results.items():
        for target, scores in probes.items():
            entry = best.setdefault(target, {"r2": -np.inf, "r2_last": -np.inf, "layer_r2": "", "layer_r2_last": ""})
            for key in ("r2", "r2_last"):
                if scores[key] > entry[key]:
                    entry[key] = float(scores[key])
                    entry[f"layer_{key}"] = layer
    return best


def summarize_upstream_evals(eval_results: list[dict]) -> list[dict]:
    """Compact, JSON-friendly version of upstream's in-training evaluations."""
    out = []
    for ev in eval_results:
        out.append({
            "step": int(ev["step"]),
            "force_probes_in_sample_best_layer": _best_over_layers(ev.get("probe_results")),
            "geometry_probes_in_sample_best_layer": _best_over_layers(ev.get("geometry_probe_results")),
            "rollout_mean_error_train": float(ev["error_stats_train"]["mean_error"]),
            "rollout_mean_error_test": float(ev["error_stats_test"]["mean_error"]),
        })
    return out


def train(cfg: TrainConfig, log=print):
    """Train one model with upstream's ``train_model``. Returns (model, metrics)."""
    torch.set_num_threads(cfg.threads)
    data = prepare_data(cfg)
    model = build_model(cfg.block_size, cfg.n_layer, cfg.n_embd,
                        init_seed=INIT_SEED_OFFSET + cfg.seed, device=cfg.device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"[{model_id(cfg.block_size, cfg.seed)}] {n_params} parameters, "
        f"{data['train_inputs'].shape[0]} train windows, batch {cfg.batch_size}, device {cfg.device}")

    t0 = time.time()
    with upstream_device(cfg.device):
        out = kcb.train_model(
            model,
            data["train_inputs"], data["train_targets"],
            data["test_inputs"], data["test_targets"],
            data["train_trajectories"], data["test_trajectories"],
            n_steps=cfg.n_steps, lr=cfg.lr, weight_decay=cfg.weight_decay,
            noise_scale=cfg.noise_scale, prob_freq=cfg.prob_freq,
            batch_size=cfg.batch_size, loss_mask=cfg.loss_mask, seed=cfg.seed,
            orbital_params=data["train_params"],
        )
    wall = time.time() - t0

    train_losses = np.asarray(out["train_losses"])
    test_losses = np.asarray(out["test_losses"])
    tail = min(200, len(train_losses))
    metrics = {
        "wall_time_seconds": wall,
        "n_parameters": n_params,
        "final_train_loss": float(train_losses[-1]),
        "final_test_loss": float(test_losses[-1]),
        "train_loss_mean_last_200_steps": float(train_losses[-tail:].mean()),
        "test_loss_mean_last_200_steps": float(test_losses[-tail:].mean()),
        "clean_train_mse": clean_mse(model, data["train_inputs"], data["train_targets"], cfg.loss_mask),
        "clean_test_mse": clean_mse(model, data["test_inputs"], data["test_targets"], cfg.loss_mask),
        "loss_curve_every_100_steps": {
            "step": list(range(0, len(train_losses), 100)),
            "train": [float(v) for v in train_losses[::100]],
            "test": [float(v) for v in test_losses[::100]],
        },
        "upstream_in_training_evals": summarize_upstream_evals(out["eval_results"]),
        "notes": {
            "final_train_loss": "single last batch, inputs carry training noise (upstream definition)",
            "final_test_loss": "single last batch, clean inputs (upstream definition)",
            "clean_*_mse": "noise-free inputs, up to 50,000 windows of that split",
        },
    }
    return model, metrics


def save_checkpoint(path: Path, model, cfg: TrainConfig | None, metrics: dict, trained: bool,
                    extra: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_config": model_config_dict(model),
        "train_config": asdict(cfg) if cfg is not None else None,
        "trained": trained,
        "final_train_loss": metrics.get("final_train_loss"),
        "final_test_loss": metrics.get("final_test_loss"),
        "wall_time_seconds": metrics.get("wall_time_seconds"),
        "upstream_commit": UPSTREAM_COMMIT,
        "torch_version": torch.__version__,
        **(extra or {}),
    }
    torch.save(payload, path)


def load_model(path: Path, device: str = "cpu"):
    """Rebuild a model from a checkpoint. Returns (model in eval mode, checkpoint dict)."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    mc = ckpt["model_config"]
    model = build_model(mc["block_size"], mc["n_layer"], mc["n_embd"], init_seed=None, device=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def checkpoint_path(block_size: int, seed: int, trained: bool = True,
                    checkpoint_dir: Path = CHECKPOINT_DIR) -> Path:
    return Path(checkpoint_dir) / f"{model_id(block_size, seed, trained)}.pt"


def write_json(path: Path, obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")
