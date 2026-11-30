"""Orbit splits and radius-stratified row samples, shared by every explanation method.

Fixed here so that probes, symbolic regression and grading all use the same
orbits and the same rows for every model.
"""

from __future__ import annotations

import numpy as np

SPLIT_SEED = 0
SAMPLE_SEED = 0
FIT_FRACTION = 0.7
PROBE_SELECT_FRACTION = 0.8  # share of the fit orbits used to choose the probe site
N_RADIUS_BINS = 10
PER_BIN = 500
T_MIN_PRIMARY = 20  # rows with t >= 20 are the primary analysis rows


def orbit_split(n_orbits: int, seed: int = SPLIT_SEED, fit_fraction: float = FIT_FRACTION):
    """Random split of orbit ids into (fit, held_out). No orbit is in both."""
    perm = np.random.default_rng(seed).permutation(n_orbits)
    n_fit = int(round(fit_fraction * n_orbits))
    return np.sort(perm[:n_fit]), np.sort(perm[n_fit:])


def probe_selection_split(fit_orbits: np.ndarray, seed: int = SPLIT_SEED,
                          fraction: float = PROBE_SELECT_FRACTION):
    """Split the fit orbits into (select_train, select_val) for choosing a probe site."""
    perm = np.random.default_rng(seed + 1).permutation(len(fit_orbits))
    n_train = int(round(fraction * len(fit_orbits)))
    fit_orbits = np.asarray(fit_orbits)
    return np.sort(fit_orbits[perm[:n_train]]), np.sort(fit_orbits[perm[n_train:]])


def log_radius_edges(r: np.ndarray, n_bins: int = N_RADIUS_BINS) -> np.ndarray:
    """n_bins log-spaced radius bins spanning the smallest to the largest r."""
    r = np.asarray(r, dtype=np.float64)
    lo, hi = float(r.min()), float(r.max())
    edges = np.geomspace(lo, hi, n_bins + 1)
    edges[0], edges[-1] = lo, hi
    return edges


def radius_bin(r: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin index 0..len(edges)-2 for each radius (values on the outer edges are included)."""
    idx = np.searchsorted(edges, np.asarray(r, dtype=np.float64), side="right") - 1
    return np.clip(idx, 0, len(edges) - 2)


def stratified_sample(r: np.ndarray, edges: np.ndarray, per_bin: int = PER_BIN,
                      seed: int = SAMPLE_SEED) -> np.ndarray:
    """Indices of up to ``per_bin`` rows from every radius bin, without replacement.

    Bins with fewer than ``per_bin`` rows contribute all of their rows.
    The returned indices are sorted.
    """
    rng = np.random.default_rng(seed)
    bins = radius_bin(r, edges)
    chosen = []
    for b in range(len(edges) - 1):
        members = np.flatnonzero(bins == b)
        if len(members) > per_bin:
            members = rng.choice(members, size=per_bin, replace=False)
        chosen.append(members)
    return np.sort(np.concatenate(chosen))
