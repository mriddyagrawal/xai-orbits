"""The implied-acceleration readout: what force does a model's prediction imply?

A next-step predictor outputs a position, not a force. Given the two most
recent true positions and the model's predicted next position, the
acceleration its prediction implies is the second finite difference

    a_hat_t = (p_hat_{t+1} - 2 p_t + p_{t-1}) / dt^2 .

The same formula applied to the *true* next position gives ``a_FD``, which is
what this pipeline returns for a perfect predictor. With dt = 20/99 the finite
difference is coarse: near the perihelion of eccentric orbits a_FD differs a
lot from the analytic -r/r^3. Correctness is therefore judged against a_FD.

Dividing by dt^2 = 0.0408 multiplies any position error by 24.5, so the
signal-to-noise ratio of the readout is reported by radius bin.

torch is imported only inside the functions that run a model, so the rest of
this module can be used from the symbolic-regression process.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from xai_orbits.constants import DT, NUM_POINTS
from xai_orbits.sampling import radius_bin

GM = 1.0


def fd_acceleration(p_prev, p_t, p_next, dt: float = DT) -> np.ndarray:
    """Second finite difference (p_next - 2 p_t + p_prev) / dt^2."""
    p_prev, p_t, p_next = (np.asarray(v, dtype=np.float64) for v in (p_prev, p_t, p_next))
    return (p_next - 2.0 * p_t + p_prev) / dt**2


def analytic_acceleration(p) -> np.ndarray:
    """Newtonian acceleration -GM r / |r|^3 at positions p (..., 2)."""
    p = np.asarray(p, dtype=np.float64)
    r = np.linalg.norm(p, axis=-1, keepdims=True)
    return -GM * p / r**3


def readout_t_index(block_size: int, num_points: int = NUM_POINTS) -> np.ndarray:
    """The time indices t at which a model with this context gives a readout.

    A readout at t needs p_{t-1}, p_t and a prediction for p_{t+1}, so
    1 <= t <= num_points - 2. A model with context K < num_points also needs K
    input points ending at t, so t >= K - 1.
    """
    t_min = 1 if block_size >= num_points else max(1, block_size - 1)
    return np.arange(t_min, num_points - 1)


def window_inputs(traj: np.ndarray, block_size: int, t_index: np.ndarray) -> np.ndarray:
    """Input windows [p_{t-K+1}, ..., p_t] for every orbit and every t in ``t_index``.

    Returns float32 (n_orbits * len(t_index), K, 2), ordered by orbit then t.
    """
    traj = np.asarray(traj, dtype=np.float32)
    # windows[o, j] = traj[o, j : j + K]; the window ending at t starts at t - K + 1.
    windows = np.lib.stride_tricks.sliding_window_view(traj, block_size, axis=1)
    windows = np.moveaxis(windows, -1, 2)  # (n_orbits, T - K + 1, K, 2)
    starts = np.asarray(t_index) - block_size + 1
    return np.ascontiguousarray(windows[:, starts]).reshape(-1, block_size, 2)


def predict_next(model, traj: np.ndarray, batch_size: int = 8192, device: str | None = None) -> np.ndarray:
    """Model predictions of p_{t+1} for every t in ``readout_t_index``.

    Inputs are always the clean (noise-free) true positions.

    * Context K < number of points: each window [p_{t-K+1}, ..., p_t] is fed
      separately and the prediction at its last position is kept. This is how
      the model was trained (loss on the last position only).
    * Context >= number of points (the 100-step model): points 0..T-2 are fed
      once and the prediction at every position t is kept. This is also how
      it was trained (loss on every position).

    Returns float32 array (n_orbits, n_t, 2).
    """
    import torch

    traj = np.asarray(traj, dtype=np.float32)
    n_orbits, num_points, _ = traj.shape
    block_size = int(model.config.block_size)
    t_index = readout_t_index(block_size, num_points)
    dev = torch.device(device) if device else next(model.parameters()).device
    model.eval()
    out = np.zeros((n_orbits, len(t_index), 2), dtype=np.float32)

    with torch.no_grad():
        if block_size >= num_points:
            orbit_batch = max(1, batch_size // num_points)
            for i in range(0, n_orbits, orbit_batch):
                x = torch.from_numpy(traj[i:i + orbit_batch, : num_points - 1]).to(dev)
                pred, _ = model.forward(x, None)  # pred[:, t] is the prediction for p_{t+1}
                out[i:i + orbit_batch] = pred[:, t_index].cpu().numpy()
        else:
            flat = window_inputs(traj, block_size, t_index)
            preds = np.zeros((flat.shape[0], 2), dtype=np.float32)
            for i in range(0, flat.shape[0], batch_size):
                x = torch.from_numpy(flat[i:i + batch_size]).to(dev)
                pred, _ = model.forward(x, None)
                preds[i:i + batch_size] = pred[:, -1].cpu().numpy()
            out = preds.reshape(n_orbits, len(t_index), 2)
    return out


def table_from_predictions(traj: np.ndarray, pred_next: np.ndarray, t_index: np.ndarray,
                           dt: float = DT) -> pd.DataFrame:
    """One row per (orbit, t) with implied, finite-difference and analytic accelerations.

    ``pred_next[o, j]`` is the predicted p_{t+1} for orbit o at t = t_index[j].
    All arithmetic is float64 on the stored float32 positions.
    """
    traj64 = np.asarray(traj, dtype=np.float64)
    pred64 = np.asarray(pred_next, dtype=np.float64)
    n_orbits = traj64.shape[0]
    t_index = np.asarray(t_index)
    if pred64.shape != (n_orbits, len(t_index), 2):
        raise ValueError(f"pred_next has shape {pred64.shape}, expected {(n_orbits, len(t_index), 2)}")

    p_prev = traj64[:, t_index - 1]
    p_t = traj64[:, t_index]
    p_next = traj64[:, t_index + 1]
    a_hat = fd_acceleration(p_prev, p_t, pred64, dt)
    a_fd = fd_acceleration(p_prev, p_t, p_next, dt)
    a_an = analytic_acceleration(p_t)

    def flat(a):
        return a.reshape(-1)

    return pd.DataFrame({
        "orbit": np.repeat(np.arange(n_orbits), len(t_index)),
        "t": np.tile(t_index, n_orbits),
        "x": flat(p_t[..., 0]), "y": flat(p_t[..., 1]),
        "r": flat(np.linalg.norm(p_t, axis=-1)),
        "ax_hat": flat(a_hat[..., 0]), "ay_hat": flat(a_hat[..., 1]),
        "ax_fd": flat(a_fd[..., 0]), "ay_fd": flat(a_fd[..., 1]),
        "ax_an": flat(a_an[..., 0]), "ay_an": flat(a_an[..., 1]),
        "pos_err": flat(np.linalg.norm(pred64 - p_next, axis=-1)),
        "x_prev": flat(p_prev[..., 0]), "y_prev": flat(p_prev[..., 1]),
        "x_next": flat(p_next[..., 0]), "y_next": flat(p_next[..., 1]),
        "x_pred": flat(pred64[..., 0]), "y_pred": flat(pred64[..., 1]),
    })


def readout_table(model, traj: np.ndarray, dt: float = DT, **kwargs) -> pd.DataFrame:
    """Implied-acceleration table for a model on a set of true orbits."""
    pred = predict_next(model, traj, **kwargs)
    t_index = readout_t_index(int(model.config.block_size), traj.shape[1])
    return table_from_predictions(traj, pred, t_index, dt)


def truth_table(traj: np.ndarray, dt: float = DT, t_index: np.ndarray | None = None) -> pd.DataFrame:
    """The readout of a perfect predictor: a_hat is a_FD by construction."""
    traj = np.asarray(traj)
    if t_index is None:
        t_index = np.arange(1, traj.shape[1] - 1)
    return table_from_predictions(traj, traj[:, np.asarray(t_index) + 1], t_index, dt)


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------

def pooled_r2(pred: np.ndarray, target: np.ndarray) -> float:
    """R^2 pooled over both vector components: 1 - sum|pred - target|^2 / sum|target - mean|^2."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if not np.all(np.isfinite(pred)):
        return float("-inf")
    ss_res = np.sum((pred - target) ** 2)
    ss_tot = np.sum((target - target.mean(axis=0, keepdims=True)) ** 2)
    return float(1.0 - ss_res / ss_tot)


def median_relative_error(pred: np.ndarray, target: np.ndarray) -> float:
    """Median over rows of |pred - target| / |target| (vector norms)."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    err = np.linalg.norm(pred - target, axis=-1) / np.linalg.norm(target, axis=-1)
    err = np.where(np.isfinite(err), err, np.inf)
    return float(np.median(err))


def vec(table: pd.DataFrame, which: str) -> np.ndarray:
    """(n, 2) array of an acceleration from a readout table: which in {'hat', 'fd', 'an'}."""
    return table[[f"ax_{which}", f"ay_{which}"]].to_numpy(dtype=np.float64)


def accuracy_summary(table: pd.DataFrame) -> dict:
    """How close the model's implied acceleration is to that of the true orbit."""
    a_hat, a_fd, a_an = vec(table, "hat"), vec(table, "fd"), vec(table, "an")
    noise = np.linalg.norm(a_hat - a_fd, axis=-1)
    signal = np.linalg.norm(a_fd, axis=-1)
    return {
        "n_rows": int(len(table)),
        "pos_err_median": float(table["pos_err"].median()),
        "pos_err_mean": float(table["pos_err"].mean()),
        "pos_err_rms": float(np.sqrt(np.mean(table["pos_err"] ** 2))),
        "r2_ahat_vs_afd": pooled_r2(a_hat, a_fd),
        "median_rel_err_ahat_vs_afd": median_relative_error(a_hat, a_fd),
        "r2_ahat_vs_analytic": pooled_r2(a_hat, a_an),
        "r2_afd_vs_analytic": pooled_r2(a_fd, a_an),
        "median_rel_gap_afd_vs_analytic": median_relative_error(a_fd, a_an),
        "snr_median": float(np.median(signal / noise)) if np.all(noise > 0) else float("inf"),
        "snr_rms": float(np.sqrt(np.mean(signal**2) / np.mean(noise**2))) if np.any(noise > 0) else float("inf"),
    }


def snr_by_radius(table: pd.DataFrame, edges: np.ndarray) -> pd.DataFrame:
    """Signal-to-noise ratio |a_FD| / |a_hat - a_FD| of the readout in each radius bin.

    Also reports the discretisation gap between a_FD and the analytic law, which
    is a property of the pipeline and not of any model.
    """
    a_hat, a_fd, a_an = vec(table, "hat"), vec(table, "fd"), vec(table, "an")
    noise = np.linalg.norm(a_hat - a_fd, axis=-1)
    signal = np.linalg.norm(a_fd, axis=-1)
    gap = np.linalg.norm(a_fd - a_an, axis=-1) / np.linalg.norm(a_an, axis=-1)
    bins = radius_bin(table["r"].to_numpy(), edges)
    rows = []
    for b in range(len(edges) - 1):
        m = bins == b
        if not m.any():
            rows.append({"bin": b, "r_lo": edges[b], "r_hi": edges[b + 1], "n": 0})
            continue
        with np.errstate(divide="ignore"):
            ratio = signal[m] / noise[m]
        rows.append({
            "bin": b, "r_lo": edges[b], "r_hi": edges[b + 1], "n": int(m.sum()),
            "median_abs_a_fd": float(np.median(signal[m])),
            "median_abs_err": float(np.median(noise[m])),
            "snr_median": float(np.median(ratio)),
            "snr_rms": float(np.sqrt(np.mean(signal[m] ** 2) / np.mean(noise[m] ** 2)))
            if np.any(noise[m] > 0) else float("inf"),
            "median_pos_err": float(np.median(table["pos_err"].to_numpy()[m])),
            "median_rel_gap_fd_vs_analytic": float(np.median(gap[m])),
        })
    return pd.DataFrame(rows)


def error_anatomy(table: pd.DataFrame, dt: float = DT) -> dict:
    """Exploratory: how much of the readout error is explained by position, and by the last step?

    Fits e = a_hat - a_FD by least squares with scalar coefficients on two
    vectors: the last step in acceleration units, d / dt^2 with
    d = p_t - p_{t-1}, and the position p_t.

    If the model predicted p_hat = p_t + alpha d + (true curvature), the
    coefficient on d / dt^2 would be alpha - 1: zero for an exact integrator,
    negative for a predictor that shrinks the velocity it sees. Training on
    noisy inputs gives a model reason to do exactly that.
    """
    e = vec(table, "hat") - vec(table, "fd")
    p = table[["x", "y"]].to_numpy(dtype=np.float64)
    d = (p - table[["x_prev", "y_prev"]].to_numpy(dtype=np.float64)) / dt**2

    def fit(*basis):
        A = np.stack([b.ravel() for b in basis], axis=1)
        coef, *_ = np.linalg.lstsq(A, e.ravel(), rcond=None)
        resid = e.ravel() - A @ coef
        return coef, 1.0 - np.sum(resid**2) / np.sum(e.ravel() ** 2)

    (c_d, c_p), r2_both = fit(d, p)
    (c_d_only,), r2_d = fit(d)
    (c_p_only,), r2_p = fit(p)
    return {
        "coef_step": float(c_d), "coef_position": float(c_p),
        "explained_by_step_and_position": float(r2_both),
        "explained_by_step_only": float(r2_d), "coef_step_only": float(c_d_only),
        "explained_by_position_only": float(r2_p), "coef_position_only": float(c_p_only),
        "rms_error": float(np.sqrt(np.mean(np.sum(e**2, axis=1)))),
        "rms_a_fd": float(np.sqrt(np.mean(np.sum(vec(table, "fd") ** 2, axis=1)))),
    }


def noisy_truth_table(traj: np.ndarray, model_table: pd.DataFrame, edges: np.ndarray,
                      seed: int, dt: float = DT, t_min: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Noisy-truth control matched to one model's position error.

    The "prediction" is the true next position plus independent Gaussian noise.
    In each radius bin the noise standard deviation equals the
    root-mean-square of that model's per-coordinate position error over the
    rows with t >= t_min in the bin. Returns (table, per-bin sigma table).
    """
    traj = np.asarray(traj)
    t_index = np.arange(1, traj.shape[1] - 1)
    truth = truth_table(traj, dt, t_index)
    if len(truth) != len(model_table) or not np.array_equal(truth["t"], model_table["t"]):
        raise ValueError("model table and truth table are not row-aligned")

    err = model_table[["x_pred", "y_pred"]].to_numpy() - model_table[["x_next", "y_next"]].to_numpy()
    bins = radius_bin(model_table["r"].to_numpy(), edges)
    primary = model_table["t"].to_numpy() >= t_min
    sigma = np.zeros(len(edges) - 1)
    for b in range(len(edges) - 1):
        m = primary & (bins == b)
        sigma[b] = np.sqrt(np.mean(err[m] ** 2)) if m.any() else np.nan
    sigma = np.where(np.isfinite(sigma), sigma, np.nanmean(sigma))

    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(err.shape) * sigma[bins][:, None]
    pred = truth[["x_next", "y_next"]].to_numpy() + noise
    n_orbits = traj.shape[0]
    table = table_from_predictions(traj, pred.reshape(n_orbits, len(t_index), 2), t_index, dt)
    sigma_table = pd.DataFrame({"bin": np.arange(len(sigma)), "r_lo": edges[:-1], "r_hi": edges[1:],
                                "sigma_per_coordinate": sigma})
    return table, sigma_table


# ---------------------------------------------------------------------------
# Storage (tables are large; they live in the gitignored data/ folder)
# ---------------------------------------------------------------------------

def save_table(table: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{c: table[c].to_numpy() for c in table.columns})


def load_table(path: Path) -> pd.DataFrame:
    with np.load(Path(path)) as z:
        return pd.DataFrame({k: z[k] for k in z.files})
