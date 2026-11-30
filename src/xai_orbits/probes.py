"""The inside view: linear probes on activations, scored on held-out orbits.

Differences from upstream's probes (``run_linear_probes``, ``run_geometry_probes``):

* Upstream fits ordinary least squares and scores R^2 on the same samples.
  Here the probe is ridge regression fitted on 70% of the orbits and scored on
  the other 30%; no orbit is in both.
* Upstream reports the best of 13 hook sites as measured on the fitting data.
  Here the site is chosen on a validation split inside the fit orbits, and
  then scored once on the held-out orbits.
* Control targets are probed next to the real ones (Hewitt & Liang 2019).

Upstream's own number (in-sample OLS, best site) is also computed, so the two
can be compared.

Activations are collected with upstream's ``setup_activation_hooks``.
"""

from __future__ import annotations

import contextlib

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import r2_score

from xai_orbits import readout
from xai_orbits.grading import R2_THRESHOLD, SELECTIVITY_THRESHOLD
from xai_orbits.upstream import kcb, model_cv

ALPHAS = np.logspace(-6, 3, 10)
CONTROL_SEED = 0

NEWTON_TARGETS = ("Fx", "Fy", "Fmag")
KEPLER_TARGETS = ("a", "e", "LRL_x", "LRL_y")
EXTRA_TARGETS = ("b",)
REAL_TARGETS = NEWTON_TARGETS + KEPLER_TARGETS + EXTRA_TARGETS
PER_ORBIT_TARGETS = KEPLER_TARGETS + EXTRA_TARGETS

# For each real target, the control targets its selectivity is measured against.
CONTROLS: dict[str, dict[str, str]] = {
    "Fx": {"wrong_law_1_over_r": "W1x", "wrong_law_1_over_r3": "W3x"},
    "Fy": {"wrong_law_1_over_r": "W1y", "wrong_law_1_over_r3": "W3y"},
    "Fmag": {"wrong_law_1_over_r": "W1mag", "wrong_law_1_over_r3": "W3mag"},
}
for _t in REAL_TARGETS:
    CONTROLS.setdefault(_t, {})
    CONTROLS[_t]["smooth_function"] = "ctrl_smooth"
    CONTROLS[_t]["shuffled_labels"] = f"shuf_{_t}"


def site_names(n_layer: int) -> list[str]:
    names = ["input_embed", "after_pos_emb"]
    for i in range(n_layer):
        names += [f"block_{i}_attn_output", f"block_{i}_after_attn_merge", f"block_{i}_mlp_output",
                  f"block_{i}_after_mlp_merge", f"block_{i}_mlp_hidden"]
    return names + ["after_ln_f"]


@torch.no_grad()
def collect_activations(model, traj: np.ndarray, batch_size: int = 8192,
                        keep: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Activations at every hook site, aligned with the readout rows.

    ``keep`` (boolean over the readout time index) keeps only those columns,
    which saves memory when only the last token of many orbits is needed.

    Returns {site: array (n_orbits, n_t, width)} where n_t matches
    ``readout.readout_t_index``. For a context shorter than the orbit, entry
    (o, j) is the *last-token* activation of the window ending at t_j. For the
    full-context model it is the activation at position t_j of the single pass
    over points 0..T-2.
    """
    traj = np.asarray(traj, dtype=np.float32)
    n_orbits, num_points, _ = traj.shape
    block_size = int(model.config.block_size)
    t_index = readout.readout_t_index(block_size, num_points)
    if keep is not None:
        t_index = t_index[np.asarray(keep, dtype=bool)]
    device = next(model.parameters()).device
    model.eval()

    # upstream's hook setup reads the layer count from the config *class*.
    model_cv.GPTConfigCV.n_layer = model.config.n_layer
    with contextlib.redirect_stdout(None):
        hooks, live = kcb.setup_activation_hooks(model)
    sites = site_names(model.config.n_layer)
    chunks: dict[str, list[np.ndarray]] = {s: [] for s in sites}
    try:
        if block_size >= num_points:
            step = max(1, batch_size // num_points)
            for i in range(0, n_orbits, step):
                x = torch.from_numpy(traj[i:i + step, : num_points - 1]).to(device)
                model.forward(x, None)
                for s in sites:
                    chunks[s].append(live[s][:, t_index].cpu().numpy())
            return {s: np.concatenate(chunks[s], axis=0) for s in sites}

        flat = readout.window_inputs(traj, block_size, t_index)
        for i in range(0, flat.shape[0], batch_size):
            x = torch.from_numpy(flat[i:i + batch_size]).to(device)
            model.forward(x, None)
            for s in sites:
                chunks[s].append(live[s][:, -1].cpu().numpy())
        return {s: np.concatenate(chunks[s], axis=0).reshape(n_orbits, len(t_index), -1) for s in sites}
    finally:
        for h in hooks:
            h.remove()


def smooth_control(x: np.ndarray, y: np.ndarray, seed: int = CONTROL_SEED) -> np.ndarray:
    """A random smooth function of position with no physical meaning, fixed by seed.

    sin(w1 x + phi1) * cos(w2 y + phi2) + c x y, with w ~ U(1.5, 3.5),
    phi ~ U(0, 2 pi), c ~ U(0.3, 0.7).
    """
    rng = np.random.default_rng(seed)
    w1, w2 = rng.uniform(1.5, 3.5, size=2)
    phi1, phi2 = rng.uniform(0.0, 2.0 * np.pi, size=2)
    c = rng.uniform(0.3, 0.7)
    return np.sin(w1 * x + phi1) * np.cos(w2 * y + phi2) + c * x * y


def build_targets(traj: np.ndarray, params: pd.DataFrame, t_index: np.ndarray,
                  seed: int = CONTROL_SEED) -> dict[str, np.ndarray]:
    """Every probe target as an (n_orbits, n_t) array, computed at the last input position p_t."""
    p = np.asarray(traj, dtype=np.float64)[:, t_index]
    x, y = p[..., 0], p[..., 1]
    r = np.hypot(x, y)
    n_orbits, n_t = x.shape
    out = {
        "Fx": -x / r**3, "Fy": -y / r**3, "Fmag": 1.0 / r**2,
        # wrong-law forces: -r_hat / r and -r_hat / r^3
        "W1x": -x / r**2, "W1y": -y / r**2, "W1mag": 1.0 / r,
        "W3x": -x / r**4, "W3y": -y / r**4, "W3mag": 1.0 / r**3,
        "ctrl_smooth": smooth_control(x, y, seed),
    }
    for name in PER_ORBIT_TARGETS:
        out[name] = np.repeat(params[name].to_numpy(dtype=np.float64)[:, None], n_t, axis=1)

    rng = np.random.default_rng(seed)
    for name in REAL_TARGETS:
        if name in PER_ORBIT_TARGETS:
            perm = rng.permutation(n_orbits)
            out[f"shuf_{name}"] = out[name][perm]
        else:
            out[f"shuf_{name}"] = rng.permutation(out[name].ravel()).reshape(n_orbits, n_t)
    return out


def _standardize(train: np.ndarray, *others: np.ndarray):
    mean = train.mean(axis=0, keepdims=True)
    std = train.std(axis=0, keepdims=True) + 1e-12
    return [(a - mean) / std for a in (train, *others)]


def _ridge_r2(x_fit, y_fit, x_score, y_score) -> np.ndarray:
    x_fit, x_score = _standardize(x_fit, x_score)
    probe = RidgeCV(alphas=ALPHAS, alpha_per_target=True).fit(x_fit, y_fit)
    return r2_score(y_score, probe.predict(x_score), multioutput="raw_values")


def probe_table(acts: dict[str, np.ndarray], targets: dict[str, np.ndarray], t_mask: np.ndarray,
                fit_orbits: np.ndarray, held_orbits: np.ndarray,
                select_train: np.ndarray, select_val: np.ndarray) -> pd.DataFrame:
    """R^2 of every target at every site.

    ``t_mask`` picks which of the n_t columns are used as samples. Columns of
    the result: site, target, r2_val (fit on select_train, scored on
    select_val), r2_heldout (fit on fit_orbits, scored on held_orbits), and
    r2_insample_ols (upstream's method: OLS fitted and scored on all orbits).
    """
    names = list(targets)
    t_mask = np.asarray(t_mask, dtype=bool)

    def y_of(orbits):
        return np.stack([targets[n][orbits][:, t_mask].ravel() for n in names], axis=1)

    all_orbits = np.sort(np.concatenate([fit_orbits, held_orbits]))
    y = {k: y_of(v) for k, v in (("st", select_train), ("sv", select_val), ("fit", fit_orbits),
                                 ("held", held_orbits), ("all", all_orbits))}
    rows = []
    for site, a in acts.items():
        def x_of(orbits):
            return a[orbits][:, t_mask].reshape(-1, a.shape[-1]).astype(np.float64)

        r2_val = _ridge_r2(x_of(select_train), y["st"], x_of(select_val), y["sv"])
        r2_held = _ridge_r2(x_of(fit_orbits), y["fit"], x_of(held_orbits), y["held"])
        x_all = x_of(all_orbits)
        ols = LinearRegression().fit(x_all, y["all"])
        r2_in = r2_score(y["all"], ols.predict(x_all), multioutput="raw_values")
        for j, name in enumerate(names):
            rows.append({"site": site, "target": name, "r2_val": float(r2_val[j]),
                         "r2_heldout": float(r2_held[j]), "r2_insample_ols": float(r2_in[j])})
    out = pd.DataFrame(rows)
    out["n_fit_samples"] = int(len(fit_orbits) * t_mask.sum())
    out["n_heldout_samples"] = int(len(held_orbits) * t_mask.sum())
    return out


def best_layer(per_site: pd.DataFrame) -> pd.DataFrame:
    """One row per real target: best-layer held-out R^2 and selectivity against each control.

    The site is the one with the highest validation R^2 (chosen without the
    held-out orbits). Controls are scored at that same site.
    """
    wide_val = per_site.pivot(index="site", columns="target", values="r2_val")
    wide_held = per_site.pivot(index="site", columns="target", values="r2_heldout")
    wide_in = per_site.pivot(index="site", columns="target", values="r2_insample_ols")
    rows = []
    for target in REAL_TARGETS:
        site = wide_val[target].idxmax()
        row = {
            "target": target,
            "site": site,
            "r2_heldout": float(wide_held.loc[site, target]),
            "r2_heldout_max_over_sites": float(wide_held[target].max()),
            "r2_insample_ols_best_site": float(wide_in[target].max()),
        }
        for label, control in CONTROLS[target].items():
            row[f"r2_{label}"] = float(wide_held.loc[site, control])
            row[f"selectivity_vs_{label}"] = row["r2_heldout"] - row[f"r2_{label}"]
            row[f"r2_{label}_own_best_site"] = float(wide_held.loc[wide_val[control].idxmax(), control])
        rows.append(row)
    return pd.DataFrame(rows)


def primary_mode(block_size: int, num_points: int) -> str:
    return "last_token" if block_size < num_points else "last_token_t98"


def t_masks(block_size: int, num_points: int, t_min_primary: int = 20) -> dict[str, np.ndarray]:
    """Named sample selections over the readout time index.

    Short contexts: every row is already a last-token activation.
    Full context: the paper's "last token" is position T-2 (= 98) only.
    """
    t_index = readout.readout_t_index(block_size, num_points)
    if block_size < num_points:
        return {"last_token": np.ones(len(t_index), dtype=bool),
                "last_token_t>=20": t_index >= t_min_primary}
    return {"last_token_t98": t_index == num_points - 2,
            "all_positions": np.ones(len(t_index), dtype=bool),
            "all_positions_t>=20": t_index >= t_min_primary}


def reproduction_check(best: pd.DataFrame, threshold: float = R2_THRESHOLD) -> dict:
    """Apply the pre-registered reproduction threshold.

    ``best`` holds the primary-mode best-layer rows of the trained models, with
    columns context, seed, target, r2_heldout.
    """
    mean = best.groupby(["context", "target"])["r2_heldout"].mean()
    force = {t: float(mean.get((2, t), np.nan)) for t in ("Fx", "Fy")}
    geometry = {t: float(mean.get((100, t), np.nan)) for t in KEPLER_TARGETS}
    pass_force = all(v >= threshold for v in force.values())
    pass_geometry = any(v >= threshold for v in geometry.values())
    return {
        "threshold": threshold,
        "ctx2_force_mean_r2": force,
        "ctx100_geometry_mean_r2": geometry,
        "pass_force_in_2_step_model": bool(pass_force),
        "pass_geometry_in_100_step_model": bool(pass_geometry),
        "reproduction_passes": bool(pass_force and pass_geometry),
    }


# ---------------------------------------------------------------------------
# Round two: selectivity against randomized weights (PREREGISTRATION_ROUND2.md, section 6)
# ---------------------------------------------------------------------------

def random_weights_selectivity(best: pd.DataFrame) -> pd.DataFrame:
    """Trained minus randomized-weights held-out R^2, per context and target (means over seeds).

    ``best`` holds primary-mode best-layer rows with columns kind, context,
    seed, target, r2_heldout; kind is "random" for the untrained models.
    """
    best = best.assign(group=np.where(best["kind"] == "random", "random", "trained"))
    mean = best.groupby(["context", "target", "group"])["r2_heldout"].mean().unstack("group")
    out = mean.reset_index().rename(columns={"trained": "r2_trained", "random": "r2_random_weights"})
    out["selectivity"] = out["r2_trained"] - out["r2_random_weights"]
    out["in_rule"] = out["target"].isin(NEWTON_TARGETS)
    out["passes"] = out["selectivity"] >= SELECTIVITY_THRESHOLD
    return out


def inside_view_verdict(best: pd.DataFrame, r2_threshold: float = R2_THRESHOLD,
                        selectivity_threshold: float = SELECTIVITY_THRESHOLD) -> dict:
    """Does the inside view report force? Needs R^2 >= 0.99 for F_x and F_y and a selective probe."""
    sel = random_weights_selectivity(best)
    out = {"r2_threshold": r2_threshold, "selectivity_threshold": selectivity_threshold, "contexts": {}}
    for context, sub in sel.groupby("context"):
        rows = sub.set_index("target")
        force_r2 = {t: float(rows.loc[t, "r2_trained"]) for t in ("Fx", "Fy")}
        selectivity = {t: float(rows.loc[t, "selectivity"]) for t in NEWTON_TARGETS}
        high = all(v >= r2_threshold for v in force_r2.values())
        selective = all(v >= selectivity_threshold for v in selectivity.values())
        # Round three's ceiling rule (PREREGISTRATION_ROUND3.md, section 6): if an untrained
        # network already scores above 1 - threshold, the selectivity cannot be reached.
        baseline = {t: float(rows.loc[t, "r2_random_weights"]) for t in NEWTON_TARGETS}
        reachable = all(v <= 1.0 - selectivity_threshold for v in baseline.values())
        out["contexts"][str(int(context))] = {
            "force_r2_mean_over_seeds": force_r2,
            "force_r2_at_least_threshold": bool(high),
            "selectivity_vs_random_weights": selectivity,
            "selective": bool(selective),
            "inside_view_reports_force": bool(high and selective),
            "random_weights_r2_mean_over_seeds": baseline,
            "selectivity_test_informative": bool(reachable),
        }
    return out
