"""Grade every formula: faithful to the model? correct against Newton? In range and out of range.

    .venv/bin/python scripts/grade_symreg.py

Reads the chosen formulas from results/symreg/<dataset>/<subject>/run_*.json and
the readout tables from data/readout/. Fast; no symbolic regression is run.

Formula sources graded for each subject on each data set:
  newton                       Newton's law itself, as a reference (no search)
  in_range:<lib>:<protocol>    the formula found on that subject's in-range readout
                               (on an OOD set this is the transferred formula)
  refit:<lib>:<protocol>       the formula refitted on that OOD set's own readout
  in_range:...:seed<k>         each individual search seed (in range only)

Writes to results/symreg/:
  formulas.csv     every chosen formula with its simplified form
  grades_rows.csv  agreement with the model (faithfulness) and with a_FD, per row selection
  grades_form.csv  direction / exponent / strength test on the grid
  ceilings.csv     the best case per data set (truth-control formula and Newton)
  verdicts.csv     learned / faithful / correct and the four-outcome label

Verdict rules (PREREGISTRATION.md sections 6, 7 and amendment A3):
  learned    R^2(a_hat, a_FD) >= 0.99 on the full grading sample (t >= 20)
  faithful   R^2(formula, a_hat) >= 0.99 on the full grading sample; never restricted
  correct    reported twice: without the 5% finite-difference fallback, and with
             it (radii inside resolved bins only). In range it is the
             direction / exponent / strength test on the grid; out of range it
             is R^2(formula, a_FD) >= 0.99 on that set's grading sample.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from xai_orbits import data, grading, readout, symreg
from xai_orbits.constants import DATA_DIR, RESULTS_DIR
from xai_orbits.designs import DESIGNS

# Set from --design in main(): the in-range set, the out-of-range sets and the in-range grid radii.
IN_RANGE = "in_range_test"
OOD_SETS = data.OOD_SETS
GRID_R_RANGE = grading.GRID_R_RANGE


def simplify_job(text: str) -> str:
    return grading.simplified(text, seconds=8.0)


def load_runs(results_dir: Path) -> list[dict]:
    runs = []
    for path in sorted(results_dir.glob("*/*/run_*.json")):
        runs.append(json.loads(path.read_text()))
    return runs


kind_of = symreg.kind_of


def row_sets(table: pd.DataFrame, samples: symreg.Samples) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Named row selections, each with the radius-bin edges used for relative weights."""
    r = table["r"].to_numpy()
    all_t = symreg.build_samples(table, t_min=1)
    return {
        "grade": (samples.grade, samples.edges),
        "grade_resolved": (samples.grade[symreg.in_resolved_range(r[samples.grade], samples)], samples.edges),
        "held_primary": (samples.held_primary, samples.edges),
        "grade_all_t": (all_t.grade, all_t.edges),  # secondary: all t (amendment A1)
    }


def grids(dataset: str, truth: pd.DataFrame, samples: symreg.Samples) -> dict[str, np.ndarray]:
    """Radii of the correctness grid: the pre-registered grid in range, the set's own range out of it."""
    if dataset == IN_RANGE:
        radii = grading.grid_radii(GRID_R_RANGE)
    else:
        r = truth["r"].to_numpy()[samples.grade]
        radii = grading.grid_radii((float(r.min()), float(r.max())))
    from xai_orbits.sampling import radius_bin
    inside = (radii >= samples.edges[0]) & (radii <= samples.edges[-1])
    resolved = np.zeros(len(radii), dtype=bool)
    resolved[inside] = samples.resolved[radius_bin(radii[inside], samples.edges)]
    return {"full": radii, "resolved": radii[resolved]}


def reference_law(truth: pd.DataFrame, rows: np.ndarray, radii: np.ndarray) -> tuple[float, float]:
    if len(radii) < 3 or len(rows) < 3:
        return float("nan"), float("nan")
    sub = truth.iloc[rows]
    return grading.reference_power_law(sub["r"].to_numpy(), readout.vec(sub, "fd"),
                                       (float(radii.min()), float(radii.max())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR / "symreg")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--rules", choices=["round1", "round2", "round3"], default="round1",
                        help="round1: PREREGISTRATION.md with its amendments. round2: PREREGISTRATION_ROUND2.md "
                             "(faithfulness and correctness on the resolved rows only; learned on all rows). "
                             "round3: PREREGISTRATION_ROUND3.md, the round-two rules on the larger orbits")
    parser.add_argument("--design", default=None, choices=list(DESIGNS),
                        help="which data sets and correctness grid (default: big for round3, else base)")
    parser.add_argument("--verdict-protocol", default=None,
                        help="search protocol whose truth-control run sets the ceilings "
                             "(default: weighted for round1, weighted_resolved for round2)")
    args = parser.parse_args()
    round2 = args.rules in ("round2", "round3")  # round three grades by the round-two rules
    design = DESIGNS[args.design or ("big" if args.rules == "round3" else "base")]
    global IN_RANGE, OOD_SETS, GRID_R_RANGE
    IN_RANGE, OOD_SETS, GRID_R_RANGE = design.in_range, design.ood, design.grid_r_range
    verdict_protocol = args.verdict_protocol or ("weighted_resolved" if round2 else "weighted")

    runs = load_runs(args.results_dir)
    if not runs:
        raise SystemExit("no runs found; run scripts/run_symreg.py first")
    by_key = {(r["subject"], r["dataset"], r["library"], r["protocol"]): r for r in runs}

    # ---- formulas table (with simplified forms, computed in parallel; sympy can be slow)
    formula_rows = []
    for r in runs:
        for comp in symreg.COMPONENTS:
            ch = r["chosen"][comp]
            formula_rows.append({
                "subject": r["subject"], "kind": kind_of(r["subject"]), "fit_dataset": r["dataset"],
                "library": r["library"], "protocol": r["protocol"], "component": comp,
                "selected_seed": ch["seed"], "loss": ch["loss"], "complexity": ch["complexity"],
                "equation": ch["equation"], "sympy": ch["sympy"],
                "per_seed_losses": json.dumps({str(s["seed"]): s["loss"] for s in r["per_seed"][comp]}),
            })
    formulas = pd.DataFrame(formula_rows)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        formulas["simplified"] = list(pool.map(simplify_job, formulas["sympy"], chunksize=1))
    formulas.drop(columns=["sympy"]).to_csv(args.results_dir / "formulas.csv", index=False)

    def formula_of(run: dict, seed: int | None = None) -> grading.Formula:
        if seed is None:
            return grading.Formula(run["chosen"]["ax"]["sympy"], run["chosen"]["ay"]["sympy"])
        fx = next(s for s in run["per_seed"]["ax"] if s["seed"] == seed)
        fy = next(s for s in run["per_seed"]["ay"] if s["seed"] == seed)
        return grading.Formula(fx["sympy"], fy["sympy"])

    datasets = [IN_RANGE] + [d for d in OOD_SETS
                             if symreg.subject_table_path("truth", d, args.data_dir).exists()]
    subjects = sorted({r["subject"] for r in runs if r["dataset"] == IN_RANGE})
    rows_out, form_out, verdict_out, ceiling_out = [], [], [], []

    for dataset in datasets:
        truth = readout.load_table(symreg.subject_table_path("truth", dataset, args.data_dir))
        samples = symreg.build_samples(truth)
        if round2:  # the registered cutoffs must be the ones the code uses
            cut = float(samples.edges[:-1][samples.resolved].min())
            assert abs(cut - grading.RESOLVED_CUTOFFS[dataset]) < 1e-5, (dataset, cut)
            assert samples.resolved[np.argmax(samples.resolved):].all(), "resolved bins are not one block"
        sets = row_sets(truth, samples)
        grid = grids(dataset, truth, samples)
        refs = {"full": reference_law(truth, sets["grade"][0], grid["full"]),
                "resolved": reference_law(truth, sets["grade_resolved"][0], grid["resolved"])}

        def grade(subject: str, source: str, formula: grading.Formula, table: pd.DataFrame, meta: dict):
            out = {}
            for name, (rows, edges) in sets.items():
                if len(rows) == 0:
                    continue
                sub = table.iloc[rows]
                pred = formula(sub["x"].to_numpy(), sub["y"].to_numpy())
                r = sub["r"].to_numpy()
                faith = grading.agreement(pred, readout.vec(sub, "hat"), r, edges)
                world = grading.agreement(pred, readout.vec(sub, "fd"), r, edges)
                out[name] = (faith, world)
                rows_out.append({"subject": subject, "kind": kind_of(subject), "dataset": dataset,
                                 "source": source, **meta, "rows": name,
                                 **{f"faith_{k}": v for k, v in faith.items()},
                                 **{f"world_{k}": v for k, v in world.items() if k != "n_rows"}})
            forms = {}
            for gname, radii in grid.items():
                if len(radii) < 3 or not np.isfinite(refs[gname][0]):
                    continue
                res = grading.correctness(formula, *refs[gname], radii=radii)
                forms[gname] = res
                form_out.append({"subject": subject, "kind": kind_of(subject), "dataset": dataset,
                                 "source": source, **meta, "grid": gname, "n_radii": len(radii), **res})
            return out, forms

        # ---- ceilings: the best case for this data set
        newton_rows, newton_form = grade("truth", "newton", grading.NEWTON_FORMULA, truth, {})
        ceiling = {"dataset": dataset, "n_resolved_bins": int(samples.resolved.sum()),
                   "resolved_r_lo": float(samples.edges[:-1][samples.resolved].min()) if samples.resolved.any() else np.nan,
                   "resolved_r_hi": float(samples.edges[1:][samples.resolved].max()) if samples.resolved.any() else np.nan,
                   "p_ref_full": refs["full"][0], "k_ref_full": refs["full"][1],
                   "p_ref_resolved": refs["resolved"][0], "k_ref_resolved": refs["resolved"][1]}
        res_rows, _ = sets["grade_resolved"]
        grade_rows, _ = sets["grade"]
        ceiling["grading_rows"] = int(len(grade_rows))
        ceiling["grading_rows_removed_by_fallback"] = int(len(grade_rows) - len(res_rows))
        ceiling["share_of_grading_rows_removed_by_fallback"] = float(1 - len(res_rows) / len(grade_rows))
        for name, tag in (("grade", "full"), ("grade_resolved", "resolved")):
            ceiling[f"newton_r2_vs_afd_{tag}"] = newton_rows[name][1]["r2"] if name in newton_rows else np.nan
            ceiling[f"newton_correct_{tag}"] = newton_form[tag]["correct"] if tag in newton_form else False
        truth_source = f"in_range:A:{verdict_protocol}"
        truth_run = by_key.get(("truth", IN_RANGE, "A", verdict_protocol))
        if truth_run is not None:
            t_rows, t_form = grade("truth", truth_source, formula_of(truth_run), truth,
                                   {"library": "A", "protocol": verdict_protocol})
            for name, tag in (("grade", "full"), ("grade_resolved", "resolved")):
                ceiling[f"truth_formula_r2_vs_afd_{tag}"] = t_rows[name][1]["r2"] if name in t_rows else np.nan
                ceiling[f"truth_formula_correct_{tag}"] = t_form[tag]["correct"] if tag in t_form else False
        for tag in ("full", "resolved"):
            best_r2 = np.nanmax([ceiling.get(f"newton_r2_vs_afd_{tag}", np.nan),
                                 ceiling.get(f"truth_formula_r2_vs_afd_{tag}", np.nan)])
            ceiling[f"faithfulness_test_informative_{tag}"] = bool(best_r2 >= grading.R2_THRESHOLD)
            ceiling[f"correctness_test_informative_{tag}"] = bool(
                ceiling.get(f"newton_correct_{tag}", False) and ceiling.get(f"truth_formula_correct_{tag}", True))
            # out of range, "correct" is agreement with a_FD, whose best case is the same R^2
            ceiling[f"ood_correctness_test_informative_{tag}"] = ceiling[f"faithfulness_test_informative_{tag}"]
        ceiling_out.append(ceiling)

        # ---- every subject
        for subject in subjects:
            path = symreg.subject_table_path(subject, dataset, args.data_dir)
            if not path.exists():
                continue
            table = readout.load_table(path)
            learned = {}
            for name, (rows, _) in sets.items():
                if len(rows):
                    sub = table.iloc[rows]
                    learned[name] = readout.pooled_r2(readout.vec(sub, "hat"), readout.vec(sub, "fd"))
            if subject != "truth":
                grade(subject, "newton", grading.NEWTON_FORMULA, table, {})

            for (s, d, lib, proto), run in by_key.items():
                if s != subject:
                    continue
                if d == IN_RANGE:
                    source = f"in_range:{lib}:{proto}"
                elif d == dataset:
                    source = f"refit:{lib}:{proto}"
                else:
                    continue
                meta = {"library": lib, "protocol": proto}
                if subject == "truth" and source == truth_source:
                    g_rows = {n: (rows_f, rows_w) for n, (rows_f, rows_w) in t_rows.items()}
                    g_form = t_form
                else:
                    g_rows, g_form = grade(subject, source, formula_of(run), table, meta)
                if d == IN_RANGE and dataset == IN_RANGE and len(run["search_seeds"]) > 1:
                    finished = sorted({r["seed"] for r in run["per_seed"]["ax"]}
                                      & {r["seed"] for r in run["per_seed"]["ay"]})
                    for seed in finished:
                        grade(subject, f"{source}:seed{seed}", formula_of(run, seed), table, meta)

                if "grade" not in g_rows:
                    continue
                faith_all, world = g_rows["grade"]
                diag = g_rows.get("grade_resolved")
                is_learned = bool(learned["grade"] >= grading.R2_THRESHOLD)   # full sample, in both rounds
                if round2:   # round two: faithfulness on the resolved rows
                    if diag is None:
                        continue
                    faith = diag[0]
                    versions = ((True, "resolved", "grade_resolved"),)
                    faith_informative = ceiling["faithfulness_test_informative_resolved"]
                else:        # round one, amendment A3: faithfulness on the full sample, always
                    faith = faith_all
                    versions = ((False, "full", "grade"), (True, "resolved", "grade_resolved"))
                    faith_informative = ceiling["faithfulness_test_informative_full"]
                faithful = bool(faith["r2"] >= grading.R2_THRESHOLD)
                informative_c = {}
                for fallback, tag, name in versions:
                    informative_c[fallback] = (ceiling[f"correctness_test_informative_{tag}"]
                                               if dataset == IN_RANGE
                                               else ceiling[f"ood_correctness_test_informative_{tag}"])
                for fallback, tag, name in versions:
                    have_form = tag in g_form
                    have_rows = name in g_rows
                    correct_form = bool(g_form[tag]["correct"]) if have_form else False
                    world_r2 = g_rows[name][1]["r2"] if have_rows else np.nan
                    correct_data = bool(have_rows and world_r2 >= grading.R2_THRESHOLD)
                    correct = correct_form if dataset == IN_RANGE else correct_data
                    has_verdict = have_form if dataset == IN_RANGE else have_rows
                    # the no-fallback verdict is interpreted unless the ceiling rule marks it uninformative
                    interpreted = True if round2 else ((not fallback) if informative_c[False] else fallback)
                    verdict_out.append({
                        "rules": args.rules,
                        "subject": subject, "kind": kind_of(subject), "dataset": dataset, "source": source,
                        "library": lib, "protocol": proto,
                        "correctness_fallback": "with" if fallback else "without",
                        "interpreted": bool(interpreted),
                        "has_correctness_verdict": bool(has_verdict),
                        "r2_ahat_vs_afd": learned["grade"], "learned": is_learned,
                        "faith_r2": faith["r2"], "faith_r2_relative": faith["r2_relative"],
                        "faith_median_rel_err": faith["median_rel_err"], "faithful": faithful,
                        "world_r2": world_r2,
                        "world_median_rel_err": g_rows[name][1]["median_rel_err"] if have_rows else np.nan,
                        "correct_form": correct_form, "correct_data": correct_data, "correct": correct,
                        "mean_cosine": g_form[tag]["mean_cosine"] if have_form else np.nan,
                        "p": g_form[tag]["p"] if have_form else np.nan,
                        "k": g_form[tag]["k"] if have_form else np.nan,
                        "p_ref": g_form[tag]["p_ref"] if have_form else np.nan,
                        "k_ref": g_form[tag]["k_ref"] if have_form else np.nan,
                        "correct_form_with_relative_p": bool(g_form[tag]["correct_with_relative_p"]) if have_form else False,
                        "faithfulness_test_informative": faith_informative,
                        "faith_r2_all_radii": faith_all["r2"],
                        "correctness_test_informative": informative_c[fallback],
                        "outcome": grading.outcome(is_learned, faithful, correct),
                        "diagnostic_r2_ahat_vs_afd_resolved_rows": learned.get("grade_resolved", np.nan),
                        "diagnostic_faith_r2_resolved_rows": diag[0]["r2"] if diag else np.nan,
                    })

    pd.DataFrame(rows_out).to_csv(args.results_dir / "grades_rows.csv", index=False)
    pd.DataFrame(form_out).to_csv(args.results_dir / "grades_form.csv", index=False)
    pd.DataFrame(ceiling_out).to_csv(args.results_dir / "ceilings.csv", index=False)
    verdicts = pd.DataFrame(verdict_out)
    verdicts.to_csv(args.results_dir / "verdicts.csv", index=False)
    (args.results_dir / "grading_config.json").write_text(json.dumps({
        "r2_threshold": grading.R2_THRESHOLD, "cosine_threshold": grading.COSINE_THRESHOLD,
        "p_window": grading.P_WINDOW, "p_ref_tolerance": grading.P_REF_TOLERANCE,
        "k_tolerance": grading.K_TOLERANCE, "resolved_gap": grading.RESOLVED_GAP,
        "design": design.name,
        "grid_in_range": {"r_range": GRID_R_RANGE, "n_r": grading.GRID_N_R,
                          "n_theta": grading.GRID_N_THETA},
        "grid_out_of_range": "30 log-spaced radii over that set's grading-sample radius range, 72 angles",
        "correct_in_range": "direction, exponent window and strength on the grid",
        "correct_out_of_range": "pooled R^2 >= 0.99 against a_FD on that set's grading sample",
    }, indent=2) + "\n")

    main_v = verdicts[(verdicts.source == f"in_range:A:{verdict_protocol}") & verdicts.interpreted]
    cols = ["subject", "dataset", "correctness_fallback", "learned", "faithful", "correct", "faith_r2",
            "world_r2", "p", "k"]
    print(main_v[cols].round(3).to_string(index=False))
    print(f"wrote grades to {args.results_dir}")


if __name__ == "__main__":
    main()
