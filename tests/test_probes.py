"""Tests for the held-out linear probes."""

import numpy as np
import pandas as pd
import pytest
import torch

from xai_orbits import data, probes, readout
from xai_orbits.sampling import orbit_split, probe_selection_split
from xai_orbits.train import build_model


@pytest.fixture(scope="module")
def small_set():
    traj, _, params = data.generate_test_set(data.TEST_SETS["in_range_test"], n_orbits=40)
    return traj, params


@pytest.mark.parametrize("block_size", [2, 100])
def test_activation_shapes_sites_and_alignment(small_set, block_size):
    traj, _ = small_set
    model = build_model(block_size, init_seed=0)
    acts = probes.collect_activations(model, traj[:6])
    assert list(acts) == probes.site_names(2) and len(acts) == 13
    t_index = readout.readout_t_index(block_size)
    for site, a in acts.items():
        width = 128 if site.endswith("mlp_hidden") else 32
        assert a.shape == (6, len(t_index), width), site
    # The input embedding of row (orbit, t) is the embedding of p_t itself.
    with torch.no_grad():
        expected = model.input_embedding(torch.from_numpy(traj[:6][:, t_index])).numpy()
    assert np.allclose(acts["input_embed"], expected, atol=1e-6)


def test_hooks_are_removed_after_collection(small_set):
    traj, _ = small_set
    model = build_model(2, init_seed=0)
    probes.collect_activations(model, traj[:2])
    n_hooks = sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())
    assert n_hooks == 0


def test_targets_match_their_definitions(small_set):
    traj, params = small_set
    t_index = readout.readout_t_index(2)
    tg = probes.build_targets(traj, params, t_index)
    o, j = 3, 10
    x, y = traj[o, t_index[j]].astype(np.float64)
    r = np.hypot(x, y)
    assert tg["Fx"][o, j] == pytest.approx(-x / r**3)
    assert tg["Fy"][o, j] == pytest.approx(-y / r**3)
    assert tg["Fmag"][o, j] == pytest.approx(1 / r**2)
    assert tg["W1x"][o, j] == pytest.approx(-x / r**2)
    assert tg["W3y"][o, j] == pytest.approx(-y / r**4)
    assert np.all(tg["a"][o] == params["a"][o])
    assert tg["ctrl_smooth"].shape == tg["Fx"].shape
    # Shuffles keep the values and break the pairing.
    assert np.allclose(np.sort(tg["shuf_Fx"].ravel()), np.sort(tg["Fx"].ravel()))
    assert not np.allclose(tg["shuf_Fx"], tg["Fx"])
    assert sorted(tg["shuf_a"][:, 0]) == sorted(tg["a"][:, 0])
    assert np.all(tg["shuf_a"] == tg["shuf_a"][:, :1])  # still constant within an orbit
    # Every control named in CONTROLS exists.
    for controls in probes.CONTROLS.values():
        assert set(controls.values()) <= set(tg)


def test_smooth_control_is_fixed_by_seed():
    x, y = np.linspace(-2, 2, 50), np.linspace(-1, 3, 50)
    assert np.array_equal(probes.smooth_control(x, y, 0), probes.smooth_control(x, y, 0))
    assert not np.allclose(probes.smooth_control(x, y, 0), probes.smooth_control(x, y, 1))


def _synthetic(n_orbits=200, n_t=12, width=16, seed=0):
    rng = np.random.default_rng(seed)
    acts = rng.normal(size=(n_orbits, n_t, width))
    fit, held = orbit_split(n_orbits)
    tr, va = probe_selection_split(fit)
    return rng, acts, fit, held, tr, va


def test_linear_target_is_found_and_noise_is_not():
    rng, acts, fit, held, tr, va = _synthetic()
    w = rng.normal(size=acts.shape[-1])
    targets = {"linear": acts @ w, "noise": rng.normal(size=acts.shape[:2])}
    tab = probes.probe_table({"s": acts}, targets, np.ones(acts.shape[1], bool), fit, held, tr, va)
    r2 = tab.set_index("target")["r2_heldout"]
    assert r2["linear"] > 0.999
    assert r2["noise"] < 0.05


def test_orbit_split_exposes_what_in_sample_scoring_hides():
    """Activations that only identify the orbit let an in-sample probe 'find' any per-orbit label."""
    rng, _, fit, held, tr, va = _synthetic(n_orbits=60, n_t=30, width=60)
    n_orbits, n_t = 60, 30
    one_hot = np.repeat(np.eye(n_orbits)[:, None, :], n_t, axis=1) + 0.01 * rng.normal(size=(n_orbits, n_t, n_orbits))
    label = np.repeat(rng.normal(size=(n_orbits, 1)), n_t, axis=1)
    tab = probes.probe_table({"s": one_hot}, {"label": label}, np.ones(n_t, bool), fit, held, tr, va)
    row = tab.iloc[0]
    assert row.r2_insample_ols > 0.99
    assert row.r2_heldout < 0.2


def test_t_mask_selects_samples():
    rng, acts, fit, held, tr, va = _synthetic()
    mask = np.zeros(acts.shape[1], bool)
    mask[-1] = True
    tab = probes.probe_table({"s": acts}, {"t": acts[..., 0]}, mask, fit, held, tr, va)
    assert tab["n_fit_samples"].iloc[0] == len(fit)
    assert tab["n_heldout_samples"].iloc[0] == len(held)


def test_t_masks_per_context():
    short = probes.t_masks(2, 100)
    assert short["last_token"].sum() == 98 and short["last_token_t>=20"].sum() == 79
    full = probes.t_masks(100, 100)
    assert full["last_token_t98"].sum() == 1 and full["last_token_t98"][-1]
    assert full["all_positions"].sum() == 98 and full["all_positions_t>=20"].sum() == 79
    assert probes.primary_mode(2, 100) in short and probes.primary_mode(100, 100) in full


def test_best_layer_chooses_site_on_validation_not_on_heldout():
    rows = []
    names = list(probes.REAL_TARGETS) + sorted({c for v in probes.CONTROLS.values() for c in v.values()})
    for site, val, held in (("good_val", 0.9, 0.8), ("lucky_heldout", 0.5, 0.95)):
        for n in names:
            rows.append({"site": site, "target": n, "r2_val": val, "r2_heldout": held, "r2_insample_ols": 0.99})
    best = probes.best_layer(pd.DataFrame(rows)).set_index("target")
    assert best.loc["Fx", "site"] == "good_val"
    assert best.loc["Fx", "r2_heldout"] == 0.8
    assert best.loc["Fx", "r2_heldout_max_over_sites"] == 0.95
    assert best.loc["Fx", "selectivity_vs_wrong_law_1_over_r"] == pytest.approx(0.0)
    assert "selectivity_vs_shuffled_labels" in best.columns


def test_reproduction_check_logic():
    def frame(force, geometry):
        rows = []
        for seed in (1, 2, 3):
            for t in ("Fx", "Fy"):
                rows.append({"context": 2, "seed": seed, "target": t, "r2_heldout": force})
            for t, v in zip(probes.KEPLER_TARGETS, geometry):
                rows.append({"context": 100, "seed": seed, "target": t, "r2_heldout": v})
        return pd.DataFrame(rows)

    assert probes.reproduction_check(frame(0.995, [0.5, 0.992, 0.1, 0.1]))["reproduction_passes"]
    assert not probes.reproduction_check(frame(0.98, [0.999] * 4))["reproduction_passes"]
    assert not probes.reproduction_check(frame(0.999, [0.98] * 4))["reproduction_passes"]


def _selectivity_frame(trained, random):
    rows = []
    for kind, values in (("noise_free", trained), ("random", random)):
        for seed in (4, 5, 6):
            for t, v in zip(probes.NEWTON_TARGETS, values):
                rows.append({"kind": kind, "context": 2, "seed": seed, "target": t, "r2_heldout": v})
    return pd.DataFrame(rows)


def test_selectivity_against_random_weights_rule():
    sel = probes.random_weights_selectivity(_selectivity_frame((0.995, 0.993, 0.99), (0.82, 0.80, 0.87)))
    by = sel.set_index("target")
    assert by.loc["Fx", "selectivity"] == pytest.approx(0.175)
    assert by["passes"].all() and by["in_rule"].all()

    ok = probes.inside_view_verdict(_selectivity_frame((0.995, 0.993, 0.99), (0.82, 0.80, 0.87)))
    assert ok["contexts"]["2"]["inside_view_reports_force"]
    # high R^2 but an untrained network does nearly as well: not selective
    flat = probes.inside_view_verdict(_selectivity_frame((0.995, 0.993, 0.99), (0.95, 0.80, 0.87)))
    assert flat["contexts"]["2"]["force_r2_at_least_threshold"] and not flat["contexts"]["2"]["selective"]
    assert not flat["contexts"]["2"]["inside_view_reports_force"]
    # selective but below the 0.99 bar
    low = probes.inside_view_verdict(_selectivity_frame((0.97, 0.97, 0.99), (0.82, 0.80, 0.87)))
    assert low["contexts"]["2"]["selective"] and not low["contexts"]["2"]["inside_view_reports_force"]


def test_selectivity_test_is_uninformative_when_the_untrained_baseline_is_too_high():
    ok = probes.inside_view_verdict(_selectivity_frame((0.995, 0.993, 0.99), (0.82, 0.80, 0.87)))
    assert ok["contexts"]["2"]["selectivity_test_informative"]
    assert ok["contexts"]["2"]["random_weights_r2_mean_over_seeds"]["Fx"] == pytest.approx(0.82)
    # an untrained network at 0.93 leaves less than 0.10 of R^2 for training to add
    high = probes.inside_view_verdict(_selectivity_frame((0.999, 0.999, 0.999), (0.93, 0.80, 0.87)))
    assert not high["contexts"]["2"]["selectivity_test_informative"]
    assert not high["contexts"]["2"]["selective"]
