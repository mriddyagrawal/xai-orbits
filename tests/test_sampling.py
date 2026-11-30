"""Tests for orbit splits and radius-stratified sampling."""

import numpy as np

from xai_orbits import sampling


def test_orbit_split_is_disjoint_complete_and_deterministic():
    fit, held = sampling.orbit_split(1000)
    assert len(fit) == 700 and len(held) == 300
    assert not set(fit) & set(held)
    assert set(fit) | set(held) == set(range(1000))
    fit2, held2 = sampling.orbit_split(1000)
    assert np.array_equal(fit, fit2) and np.array_equal(held, held2)


def test_probe_selection_split_stays_inside_fit_orbits():
    fit, held = sampling.orbit_split(1000)
    tr, va = sampling.probe_selection_split(fit)
    assert len(tr) == 560 and len(va) == 140
    assert not set(tr) & set(va)
    assert set(tr) | set(va) == set(fit)
    assert not (set(tr) | set(va)) & set(held)


def test_log_radius_edges_span_the_data():
    r = np.random.default_rng(0).uniform(0.1, 3.6, size=5000)
    edges = sampling.log_radius_edges(r, 10)
    assert len(edges) == 11
    assert edges[0] == r.min() and edges[-1] == r.max()
    ratios = edges[1:] / edges[:-1]
    assert np.allclose(ratios, ratios[0])
    bins = sampling.radius_bin(r, edges)
    assert bins.min() == 0 and bins.max() == 9


def test_stratified_sample_caps_each_bin_and_keeps_small_bins_whole():
    rng = np.random.default_rng(1)
    r = np.concatenate([rng.uniform(1.0, 2.0, size=5000), rng.uniform(0.1, 0.12, size=30)])
    edges = sampling.log_radius_edges(r, 10)
    idx = sampling.stratified_sample(r, edges, per_bin=200)
    assert len(np.unique(idx)) == len(idx)
    counts = np.bincount(sampling.radius_bin(r[idx], edges), minlength=10)
    full = np.bincount(sampling.radius_bin(r, edges), minlength=10)
    assert np.all(counts <= 200)
    assert np.all(counts == np.minimum(full, 200))
    assert np.array_equal(idx, sampling.stratified_sample(r, edges, per_bin=200))
