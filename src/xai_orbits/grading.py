"""Grading a formula twice: against the model (faithful) and against Newton (correct).

A formula is a pair of sympy expressions (f_x, f_y) in the variables x, y.
This module never imports torch.
"""

from __future__ import annotations

import signal
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import sympy as sp

from xai_orbits.readout import median_relative_error, pooled_r2
from xai_orbits.sampling import radius_bin

X_SYM, Y_SYM = sp.symbols("x y", real=True)

# Pre-registered thresholds (PREREGISTRATION.md, section 6).
R2_THRESHOLD = 0.99
COSINE_THRESHOLD = 0.999
P_WINDOW = (1.95, 2.05)
P_REF_TOLERANCE = 0.05
K_TOLERANCE = 0.10
RESOLVED_GAP = 0.05

# Pre-registered correctness grid.
GRID_R_RANGE = (0.2, 3.0)
GRID_N_R = 30
GRID_N_THETA = 72

NEWTON = ("-x/(x**2 + y**2)**(3/2)", "-y/(x**2 + y**2)**(3/2)")

# Round two (PREREGISTRATION_ROUND2.md, section 4): resolved-radius cutoffs, fixed
# from the true orbits only. A row or grid radius is resolved if r >= cutoff.
RESOLVED_CUTOFFS = {
    "in_range_test": 0.456215,
    "ood_wide": 0.572297,
    "ood_tight": 0.408882,
    "ood_ecc": 0.606770,
    # Round three (PREREGISTRATION_ROUND3.md, section 4): the same rule on the larger
    # orbits (results/round3/true_orbits/resolved_bins.csv). Every bin of big_ood_wide
    # is resolved, so its cutoff is the smallest radius of its rows.
    "big_in_range": 0.622864,
    "big_ood_wide": 2.729834,
    "big_ood_tight": 0.482142,
    "big_ood_ecc": 0.708302,
}
# Round two, section 6: trained minus randomized-weights probe R^2 for F_x, F_y, |F|.
SELECTIVITY_THRESHOLD = 0.10


# ---------------------------------------------------------------------------
# Formulas
# ---------------------------------------------------------------------------

def parse_formula(text: str) -> sp.Expr:
    """Parse a PySR ``sympy_format`` string (or any sympy string) in x and y."""
    return sp.sympify(text, locals={"x": X_SYM, "y": Y_SYM})


def make_callable(expr: sp.Expr | str):
    """Vectorised numpy function f(x, y). Invalid operations give nan, not errors."""
    if isinstance(expr, str):
        expr = parse_formula(expr)
    fn = sp.lambdify((X_SYM, Y_SYM), expr, modules="numpy")

    def f(x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        with np.errstate(all="ignore"):
            out = fn(x, y)
        out = np.asarray(out)
        if np.iscomplexobj(out):
            out = np.where(np.abs(out.imag) > 0, np.nan, out.real)
        out = np.broadcast_to(out.astype(np.float64), np.broadcast(x, y).shape).copy()
        out[~np.isfinite(out)] = np.nan
        return out

    return f


@dataclass
class Formula:
    """A 2D force law (f_x, f_y) as functions of position."""

    fx_text: str
    fy_text: str

    def __post_init__(self):
        self.fx_expr = parse_formula(self.fx_text)
        self.fy_expr = parse_formula(self.fy_text)
        self._fx = make_callable(self.fx_expr)
        self._fy = make_callable(self.fy_expr)

    def __call__(self, x, y) -> np.ndarray:
        """(n, 2) array of the formula's output at positions (x, y)."""
        return np.stack([self._fx(x, y), self._fy(x, y)], axis=-1)


NEWTON_FORMULA = Formula(*NEWTON)


@contextmanager
def _time_limit(seconds: float):
    def handler(signum, frame):
        raise TimeoutError

    old = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _round_floats(expr: sp.Expr, digits: int) -> sp.Expr:
    return expr.xreplace({f: sp.Float(sp.N(f, digits), digits) for f in expr.atoms(sp.Float)})


def simplified(expr: sp.Expr | str, digits: int = 4, seconds: float = 20.0) -> str:
    """Simplified form for the record, with constants rounded to ``digits`` significant figures.

    sympy's simplify can hang on large expressions, so it is time-limited; on a
    timeout the rounded but unsimplified expression is returned.
    """
    if isinstance(expr, str):
        expr = parse_formula(expr)
    rounded = _round_floats(expr, digits)
    try:
        with _time_limit(seconds):
            out = sp.simplify(rounded)
        return str(_round_floats(out, digits))
    except Exception:  # timeout or a sympy failure
        return str(rounded)


# ---------------------------------------------------------------------------
# Correctness: is the formula an inverse-square central force?
# ---------------------------------------------------------------------------

def grid_radii(r_range=GRID_R_RANGE, n_r: int = GRID_N_R) -> np.ndarray:
    return np.geomspace(r_range[0], r_range[1], n_r)


def polar_grid(r_range=GRID_R_RANGE, n_r: int = GRID_N_R, n_theta: int = GRID_N_THETA,
               radii: np.ndarray | None = None):
    """Test positions: log-spaced radii times evenly spaced angles. Returns (x, y, r) flat arrays.

    Pass ``radii`` to use an explicit set of radii (e.g. only the resolved ones).
    """
    radii = grid_radii(r_range, n_r) if radii is None else np.asarray(radii, dtype=np.float64)
    theta = np.arange(n_theta) * 2.0 * np.pi / n_theta
    rr, tt = np.meshgrid(radii, theta, indexing="ij")
    return (rr * np.cos(tt)).ravel(), (rr * np.sin(tt)).ravel(), rr.ravel()


def mean_cosine_to_center(vectors: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    """Mean cosine between each vector and the inward radial direction -r_hat.

    A non-finite or zero vector counts as cosine -1 (worst case).
    """
    r = np.hypot(x, y)
    mag = np.linalg.norm(vectors, axis=-1)
    with np.errstate(all="ignore"):
        cos = -(vectors[:, 0] * x + vectors[:, 1] * y) / (mag * r)
    cos = np.where(np.isfinite(cos), cos, -1.0)
    return float(np.mean(cos))


def power_law_fit(r: np.ndarray, magnitude: np.ndarray) -> tuple[float, float]:
    """Least-squares fit of log|a| = log k - p log r. Returns (p, k); nan if it cannot be fitted."""
    r = np.asarray(r, dtype=np.float64)
    magnitude = np.asarray(magnitude, dtype=np.float64)
    ok = np.isfinite(magnitude) & (magnitude > 0) & (r > 0)
    if ok.sum() < 3 or ok.mean() < 0.5:
        return float("nan"), float("nan")
    slope, intercept = np.polyfit(np.log(r[ok]), np.log(magnitude[ok]), 1)
    return float(-slope), float(np.exp(intercept))


def reference_power_law(r: np.ndarray, a_fd: np.ndarray, r_range=GRID_R_RANGE) -> tuple[float, float]:
    """(p_ref, k_ref): the power law of |a_FD| on true-orbit rows inside the grid's radius range."""
    r = np.asarray(r, dtype=np.float64)
    inside = (r >= r_range[0]) & (r <= r_range[1])
    return power_law_fit(r[inside], np.linalg.norm(a_fd[inside], axis=-1))


def correctness(formula: Formula, p_ref: float, k_ref: float, r_range=GRID_R_RANGE,
                n_r: int = GRID_N_R, n_theta: int = GRID_N_THETA,
                radii: np.ndarray | None = None) -> dict:
    """The three-part correctness test on a polar grid."""
    gx, gy, gr = polar_grid(r_range, n_r, n_theta, radii)
    r_range = (float(gr.min()), float(gr.max()))
    out = formula(gx, gy)
    finite = np.all(np.isfinite(out), axis=-1)
    cosine = mean_cosine_to_center(out, gx, gy)
    p, k = power_law_fit(gr, np.linalg.norm(out, axis=-1))

    pass_direction = bool(cosine >= COSINE_THRESHOLD)
    pass_p = bool(np.isfinite(p) and P_WINDOW[0] <= p <= P_WINDOW[1])
    pass_p_ref = bool(np.isfinite(p) and abs(p - p_ref) <= P_REF_TOLERANCE)
    pass_k = bool(np.isfinite(k) and abs(k - k_ref) <= K_TOLERANCE * k_ref)
    return {
        "grid_r_lo": float(r_range[0]), "grid_r_hi": float(r_range[1]),
        "grid_nonfinite_fraction": float(1.0 - finite.mean()),
        "mean_cosine": cosine,
        "p": p, "k": k, "p_ref": float(p_ref), "k_ref": float(k_ref),
        "pass_direction": pass_direction,
        "pass_p": pass_p,
        "pass_p_relative_to_ref": pass_p_ref,
        "pass_k": pass_k,
        "correct": bool(pass_direction and pass_p and pass_k),
        "correct_with_relative_p": bool(pass_direction and pass_p_ref and pass_k),
    }


# ---------------------------------------------------------------------------
# Agreement between a formula (or any prediction) and a target on rows
# ---------------------------------------------------------------------------

def bin_weights(r: np.ndarray, target: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Relative-error weights: 1 / (mean squared magnitude of the target in the row's radius bin).

    With these weights every radius bin contributes to a squared-error loss in
    proportion to its *relative* error, so the few small-radius rows, where
    accelerations are hundreds of times larger, no longer decide the fit.
    The weights use only the numbers being fitted, never the true law.
    """
    bins = radius_bin(r, edges)
    mag2 = np.sum(np.asarray(target, dtype=np.float64) ** 2, axis=-1)
    weights = np.zeros(len(mag2))
    for b in np.unique(bins):
        m = bins == b
        weights[m] = 1.0 / np.mean(mag2[m])
    return weights / np.mean(weights)


def weighted_r2(pred: np.ndarray, target: np.ndarray, weights: np.ndarray) -> float:
    """Pooled R^2 with row weights: 1 - sum w|pred - target|^2 / sum w|target - weighted mean|^2."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if not np.all(np.isfinite(pred)):
        return float("-inf")
    w = np.asarray(weights, dtype=np.float64)[:, None]
    mean = np.sum(w * target, axis=0, keepdims=True) / np.sum(w)
    return float(1.0 - np.sum(w * (pred - target) ** 2) / np.sum(w * (target - mean) ** 2))


def agreement(pred: np.ndarray, target: np.ndarray, r: np.ndarray, edges: np.ndarray) -> dict:
    """How well ``pred`` matches ``target`` on a set of rows.

    r2 is the pre-registered pooled R^2. r2_relative uses bin weights computed
    from the target, and median_rel_err is the median relative error.
    """
    return {
        "n_rows": int(len(target)),
        "r2": pooled_r2(pred, target),
        "r2_relative": weighted_r2(pred, target, bin_weights(r, target, edges)),
        "median_rel_err": median_relative_error(pred, target),
        "nonfinite_fraction": float(1.0 - np.all(np.isfinite(pred), axis=-1).mean()),
    }


def resolved_bins(r: np.ndarray, a_fd: np.ndarray, a_an: np.ndarray, edges: np.ndarray,
                  gap: float = RESOLVED_GAP) -> np.ndarray:
    """Boolean per radius bin: is the finite difference within ``gap`` of the analytic law there?

    A bin is resolved when the median of |a_FD - a_N| / |a_N| over its rows is
    at most ``gap``. This is a property of the pipeline (the time step) and of
    the orbits, not of any model.
    """
    rel = np.linalg.norm(a_fd - a_an, axis=-1) / np.linalg.norm(a_an, axis=-1)
    bins = radius_bin(r, edges)
    out = np.zeros(len(edges) - 1, dtype=bool)
    for b in range(len(edges) - 1):
        m = bins == b
        out[b] = bool(m.any() and np.median(rel[m]) <= gap)
    return out


# ---------------------------------------------------------------------------
# Quick checks that need no symbolic regression
# ---------------------------------------------------------------------------

def quick_checks(x: np.ndarray, y: np.ndarray, acc: np.ndarray) -> dict:
    """Log-log slope of |a| against r and mean cosine between a and -r_hat, on rows.

    An inverse-square central force gives slope -2 and cosine 1.
    """
    r = np.hypot(x, y)
    p, k = power_law_fit(r, np.linalg.norm(acc, axis=-1))
    return {
        "loglog_slope": float(-p),
        "loglog_k": k,
        "mean_cosine": mean_cosine_to_center(np.asarray(acc, dtype=np.float64), x, y),
        "slope_is_inverse_square": bool(np.isfinite(p) and P_WINDOW[0] <= p <= P_WINDOW[1]),
    }


# ---------------------------------------------------------------------------
# The four outcomes (PREREGISTRATION.md, section 7)
# ---------------------------------------------------------------------------

def outcome(learned: bool, faithful: bool, correct: bool) -> str:
    """Map (model learned the law, formula faithful, formula correct) to one of the four outcomes."""
    if learned and correct and faithful:
        return "Discovery works"
    if learned and not correct:
        return "Learned but hidden"
    if learned and correct and not faithful:
        return "Explanation unfaithful (right law, not shown to be the model's)"
    if not learned and correct and not faithful:
        return "Explanation unfaithful (describes the world, not the model)"
    if not learned and not correct:
        return "Never learned (and the explanation says so)" if faithful else "Never learned (nothing found)"
    return "Inconsistent: faithful and correct for a model that did not learn"
