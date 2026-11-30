"""Tests for formula parsing and the faithfulness / correctness grading."""

import numpy as np
import pytest

from xai_orbits import grading
from xai_orbits.sampling import log_radius_edges


def _rows(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    r = np.exp(rng.uniform(np.log(0.2), np.log(3.0), size=n))
    phi = rng.uniform(0, 2 * np.pi, size=n)
    return r * np.cos(phi), r * np.sin(phi), r


def test_parse_pysr_style_strings():
    f = grading.make_callable("x/(-7.45e-7 - sqrt((x**2 + y**2)**3))")
    assert f(np.array([1.0]), np.array([0.0]))[0] == pytest.approx(-1.0, abs=1e-5)
    g = grading.make_callable("Abs(x) + exp(y) - log(x) + sin(x)*cos(y)")
    assert np.isfinite(g(np.array([2.0]), np.array([0.5]))[0])


def test_invalid_operations_give_nan_not_errors():
    f = grading.make_callable("sqrt(x) + log(y) + 1/(x - 1)")
    out = f(np.array([-1.0, 1.0, 2.0]), np.array([1.0, 1.0, -1.0]))
    assert np.all(np.isnan(out))


def test_constant_formula_broadcasts():
    f = grading.make_callable("0.5")
    assert f(np.zeros(4), np.zeros(4)).shape == (4,)


def test_newton_formula_is_correct():
    res = grading.correctness(grading.NEWTON_FORMULA, p_ref=2.0, k_ref=1.0)
    assert res["mean_cosine"] == pytest.approx(1.0)
    assert res["p"] == pytest.approx(2.0) and res["k"] == pytest.approx(1.0)
    assert res["correct"] and res["correct_with_relative_p"]


@pytest.mark.parametrize(
    "fx,fy,failed",
    [
        ("-x/(x**2 + y**2)", "-y/(x**2 + y**2)", "pass_p"),            # 1/r law
        ("-x/(x**2 + y**2)**2", "-y/(x**2 + y**2)**2", "pass_p"),       # 1/r^3 law
        ("-24.5*x", "-24.5*y", "pass_p"),                               # Hooke spring
        ("-1.3*x/(x**2 + y**2)**(3/2)", "-1.3*y/(x**2 + y**2)**(3/2)", "pass_k"),   # wrong strength
        ("x/(x**2 + y**2)**(3/2)", "y/(x**2 + y**2)**(3/2)", "pass_direction"),     # repulsive
        ("y/(x**2 + y**2)**(3/2)", "-x/(x**2 + y**2)**(3/2)", "pass_direction"),    # tangential
        ("-x/(x**2 + y**2)**(3/2)", "-0.5*y/(x**2 + y**2)**(3/2)", "pass_direction"),  # anisotropic
    ],
)
def test_wrong_laws_fail_the_right_part(fx, fy, failed):
    res = grading.correctness(grading.Formula(fx, fy), p_ref=2.0, k_ref=1.0)
    assert not res[failed]
    assert not res["correct"]


def test_formula_with_singularities_fails_direction():
    f = grading.Formula("-x/(x**2 + y**2)**(3/2) + sqrt(x - 10)", "-y/(x**2 + y**2)**(3/2)")
    res = grading.correctness(f, p_ref=2.0, k_ref=1.0)
    assert res["grid_nonfinite_fraction"] == 1.0
    assert res["mean_cosine"] == -1.0 and not res["correct"]


def test_power_law_fit_recovers_exponent_and_strength():
    r = np.geomspace(0.2, 3.0, 50)
    p, k = grading.power_law_fit(r, 1.7 / r**2.3)
    assert p == pytest.approx(2.3) and k == pytest.approx(1.7)


def test_relative_p_window_follows_the_reference():
    f = grading.Formula("-x/(x**2 + y**2)**1.45", "-y/(x**2 + y**2)**1.45")  # p = 1.9
    res = grading.correctness(f, p_ref=1.9, k_ref=1.0)
    assert not res["pass_p"] and res["pass_p_relative_to_ref"]
    assert not res["correct"] and res["correct_with_relative_p"]


def test_agreement_and_bin_weights():
    x, y, r = _rows()
    target = grading.NEWTON_FORMULA(x, y)
    edges = log_radius_edges(r)
    exact = grading.agreement(target, target, r, edges)
    assert exact["r2"] == 1.0 and exact["r2_relative"] == 1.0 and exact["median_rel_err"] == 0.0

    # A formula that is right only at small radii looks fine to raw R^2,
    # which is dominated by large accelerations, but not to the relative score.
    inner_only = np.where((r < 0.5)[:, None], target, 0.0)
    res = grading.agreement(inner_only, target, r, edges)
    assert res["r2"] > 0.9
    assert res["r2_relative"] < 0.5

    w = grading.bin_weights(r, target, edges)
    assert w.mean() == pytest.approx(1.0)
    assert w[np.argmax(r)] > 100 * w[np.argmin(r)]


def test_resolved_bins_flags_where_fd_departs_from_the_law():
    x, y, r = _rows()
    a_an = grading.NEWTON_FORMULA(x, y)
    a_fd = a_an * np.where(r < 0.5, 0.7, 1.01)[:, None]
    edges = log_radius_edges(r)
    resolved = grading.resolved_bins(r, a_fd, a_an, edges)
    centers = np.sqrt(edges[:-1] * edges[1:])
    assert not resolved[centers < 0.4].any()
    assert resolved[centers > 0.6].all()


def test_simplified_rounds_and_survives_big_expressions():
    assert grading.simplified("x*1.00004 + x*2.00001") == "3.0*x"
    text = grading.simplified("-0.9997301 / (sqrt(y**2 + x**2) * (x + (y**2 / x)))")
    f = grading.make_callable(text)
    assert f(np.array([1.0]), np.array([1.0]))[0] == pytest.approx(-1 / 2**1.5, rel=1e-3)


def test_quick_checks_on_exact_laws():
    x, y, _ = _rows()
    newton = grading.quick_checks(x, y, grading.NEWTON_FORMULA(x, y))
    assert newton["loglog_slope"] == pytest.approx(-2.0)
    assert newton["mean_cosine"] == pytest.approx(1.0)
    assert newton["slope_is_inverse_square"]
    hooke = grading.quick_checks(x, y, np.stack([-24.5 * x, -24.5 * y], axis=1))
    assert hooke["loglog_slope"] == pytest.approx(1.0)
    assert hooke["mean_cosine"] == pytest.approx(1.0)
    assert not hooke["slope_is_inverse_square"]


def test_outcome_mapping_covers_all_eight_cases():
    o = grading.outcome
    assert o(True, True, True) == "Discovery works"
    assert o(True, True, False) == o(True, False, False) == "Learned but hidden"
    assert o(True, False, True).startswith("Explanation unfaithful (right law")
    assert o(False, False, True).startswith("Explanation unfaithful (describes the world")
    assert o(False, True, False).startswith("Never learned (and")
    assert o(False, False, False).startswith("Never learned (nothing")
    assert o(False, True, True).startswith("Inconsistent")


def test_correctness_on_explicit_radii():
    radii = grading.grid_radii()[10:20]
    res = grading.correctness(grading.NEWTON_FORMULA, p_ref=2.0, k_ref=1.0, radii=radii)
    assert res["correct"]
    assert res["grid_r_lo"] == pytest.approx(radii.min()) and res["grid_r_hi"] == pytest.approx(radii.max())


@pytest.mark.needs_data
@pytest.mark.parametrize("dataset", list(grading.RESOLVED_CUTOFFS))
def test_registered_cutoffs_come_from_the_true_orbits_alone(dataset):
    """Round two: the resolved range is r >= a fixed cutoff computed from true positions only."""
    from xai_orbits import data, readout, symreg
    from xai_orbits.constants import DATA_DIR
    if not (DATA_DIR / dataset / "trajectories.npy").exists():
        pytest.skip("data not generated")
    traj, _ = data.load_test_set(dataset)
    truth = readout.truth_table(traj)          # built from positions; no model involved
    samples = symreg.build_samples(truth)
    assert samples.resolved[np.argmax(samples.resolved):].all()      # one block up to the largest radius
    cut = samples.edges[:-1][samples.resolved].min()
    assert cut == pytest.approx(grading.RESOLVED_CUTOFFS[dataset], abs=1e-5)
    r = truth["r"].to_numpy()[samples.grade]
    assert np.array_equal(symreg.in_resolved_range(r, samples), r >= cut)
