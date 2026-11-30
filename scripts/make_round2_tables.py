"""Markdown tables for round two or round three, from the files in results/round2/ or results/round3/.

    .venv/bin/python scripts/make_round2_tables.py > results/round2/tables.md
    .venv/bin/python scripts/make_round2_tables.py --symreg results/round2/pilot/symreg --pilot
    .venv/bin/python scripts/make_round2_tables.py --round 3 > results/round3/tables.md
    .venv/bin/python scripts/make_round2_tables.py --round 3 --symreg results/round3/check/symreg --pilot

Nothing is computed here beyond averaging over seeds and formatting.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from xai_orbits.constants import RESULTS_DIR
from xai_orbits.designs import BASE, BIG

# Set in main() from --round: the data sets, the kind of trained model and its training records.
SETS = list(BASE.sets)
IN_RANGE = BASE.in_range
MODEL_KIND = "noise_free"


def fmt(v, digits=3):
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(v)
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "n/a" if np.isnan(v) else ("inf" if v > 0 else "-inf")
        if v != 0 and (abs(v) >= 1e4 or abs(v) < 1e-3):
            return f"{v:.2e}"
        return f"{v:.{digits}f}"
    return str(v)


def md(df: pd.DataFrame, digits=3) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row[c], digits) for c in cols) + " |")
    return "\n".join(lines)


def section(title: str, body: str) -> None:
    print(f"\n### {title}\n\n{body}\n")


def symreg_tables(d: Path) -> None:
    f = pd.read_csv(d / "formulas.csv")
    cols = ["subject", "kind", "fit_dataset", "component", "selected_seed", "complexity", "loss", "simplified"]
    section("Chosen formulas (search fitted on resolved radii)", md(f.sort_values(["fit_dataset", "kind", "subject", "component"])[cols], 4))

    ceil = pd.read_csv(d / "ceilings.csv")
    keep = ["dataset", "n_resolved_bins", "resolved_r_lo", "share_of_grading_rows_removed_by_fallback",
            "p_ref_resolved", "k_ref_resolved", "newton_r2_vs_afd_resolved", "newton_correct_resolved",
            "truth_formula_r2_vs_afd_resolved", "truth_formula_correct_resolved",
            "faithfulness_test_informative_resolved", "correctness_test_informative_resolved",
            "ood_correctness_test_informative_resolved"]
    section("Ceilings on the resolved rows (best case per data set)",
            md(ceil[[c for c in keep if c in ceil.columns]].set_index("dataset").T.reset_index()
               .rename(columns={"index": "quantity"})))

    v = pd.read_csv(d / "verdicts.csv")
    cols = ["subject", "kind", "r2_ahat_vs_afd", "learned", "diagnostic_r2_ahat_vs_afd_resolved_rows", "faith_r2",
            "faith_r2_all_radii", "faithful", "mean_cosine", "p", "k", "k_ref", "correct", "world_r2", "outcome"]
    inr = v[(v.dataset == IN_RANGE) & v.source.str.startswith("in_range:")]
    section("In range: verdicts (learned on all rows; faithful and correct on resolved rows)",
            md(inr.sort_values(["kind", "subject"])[cols]))

    # each model's failure read against its noisy-truth control
    by = inr.set_index("subject")
    rows = []
    for s in by.index:
        ctrl = f"noisy_{s}"
        if ctrl in by.index:
            m, c = by.loc[s], by.loc[ctrl]
            if bool(m["correct"]):
                reading = "model formula is Correct"
            elif bool(c["correct"]):
                reading = "failure attributed to the model (its noisy-truth control is Correct)"
            else:
                reading = "failure attributed to readout noise (its noisy-truth control fails too)"
            rows.append({"model": s, "model correct": bool(m["correct"]), "model p": m["p"], "model cosine": m["mean_cosine"],
                         "noisy-truth correct": bool(c["correct"]), "noisy-truth p": c["p"],
                         "noisy-truth cosine": c["mean_cosine"], "reading": reading})
    if rows:
        section("Each model against its own noisy-truth control", md(pd.DataFrame(rows)))

    ood = v[(v.dataset != IN_RANGE) & v.kind.isin([MODEL_KIND, "truth"])]
    cols_o = ["subject", "dataset", "source", "r2_ahat_vs_afd", "learned", "faith_r2", "faithful", "world_r2",
              "correct", "correct_form", "p", "faithfulness_test_informative", "correctness_test_informative", "outcome"]
    if len(ood):
        ood = ood.assign(dataset=pd.Categorical(ood["dataset"], SETS, ordered=True))
        section("Out of range: the in-range formula (and the ood_wide refit) on each set",
                md(ood.sort_values(["dataset", "source", "subject"])[cols_o]))

    form = pd.read_csv(d / "grades_form.csv")
    seeds = form[form.source.str.contains(":seed") & (form.dataset == IN_RANGE) & (form.grid == "resolved")]
    if len(seeds):
        section("Search-seed spread: form test of each search seed's formula (resolved grid)",
                md(seeds.sort_values(["kind", "subject", "source"])[["subject", "source", "mean_cosine", "p", "k", "correct"]]))

    rows_ = pd.read_csv(d / "grades_rows.csv")
    newton = rows_[(rows_.source == "newton") & (rows_.rows == "grade_resolved") & (rows_.dataset == IN_RANGE)]
    section("Reference: Newton's law against each subject's a_hat, resolved rows, in range",
            md(newton.sort_values(["kind", "subject"])[["subject", "kind", "faith_r2", "faith_median_rel_err"]]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, default=2, choices=[2, 3])
    parser.add_argument("--root", type=Path, default=None, help="default: results/round<N>")
    parser.add_argument("--symreg", type=Path, default=None)
    parser.add_argument("--pilot", action="store_true", help="only the symbolic-regression tables")
    args = parser.parse_args()
    global SETS, IN_RANGE, MODEL_KIND
    design = BIG if args.round == 3 else BASE
    SETS, IN_RANGE = list(design.sets), design.in_range
    MODEL_KIND = "round3" if args.round == 3 else "noise_free"
    train_glob = "ctx*_seed[789]_r3.json" if args.round == 3 else "ctx*_seed[456]_nf.json"
    if args.root is None:
        args.root = RESULTS_DIR / f"round{args.round}"
    sym = args.symreg or args.root / "symreg"

    print(f"# Round-{'three' if args.round == 3 else 'two'} tables\n\n"
          "Generated by `scripts/make_round2_tables.py`. Do not edit by hand.")
    if not args.pilot:
        rows = []
        for path in sorted((RESULTS_DIR / "training").glob(train_glob)):
            r = json.loads(path.read_text())
            last = r["upstream_in_training_evals"][-1]
            f, g = last["force_probes_in_sample_best_layer"], last["geometry_probes_in_sample_best_layer"]
            rows.append({"model": r["model_id"], "minutes": r["wall_time_seconds"] / 60, "device": r["train_config"]["device"],
                         "steps": r["train_config"]["n_steps"],
                         "noise_scale": r["train_config"]["noise_scale"], "clean test MSE": r["clean_test_mse"],
                         "rollout error (test)": last["rollout_mean_error_test"],
                         "upstream in-sample R2 Fx": f["Fx"]["r2_last"], "upstream in-sample R2 a": g["a"]["r2_last"]})
        section("Training", md(pd.DataFrame(rows), 4))

        acc = pd.read_csv(args.root / "readout" / "accuracy.csv")
        a = acc[acc.rows.isin(["grade", "grade_resolved"]) & acc.kind.isin([MODEL_KIND, "random"])]
        cols = ["subject", "kind", "dataset", "rows", "pos_err_median", "r2_ahat_vs_afd", "median_rel_err_ahat_vs_afd", "snr_median"]
        a = a.assign(dataset=pd.Categorical(a["dataset"], SETS, ordered=True))
        section("Readout accuracy (grade = full grading sample, the 'learned' test; grade_resolved = resolved rows)",
                md(a.sort_values(["dataset", "kind", "subject", "rows"])[cols], 4))

        best = pd.read_csv(args.root / "probes" / "best_layer.csv")
        prim = best[best.primary & (best.pool == IN_RANGE)]
        wide = prim.pivot_table(index=["kind", "context", "seed"], columns="target", values="r2_heldout").reset_index()
        section("Probes: best-layer held-out R2, last token", md(wide, 4))
        sel = pd.read_csv(args.root / "probes" / "selectivity_vs_random_weights.csv")
        section("Probe selectivity: trained minus randomized-weights R2 (rule applies to Fx, Fy, Fmag; threshold 0.10)",
                md(sel.sort_values(["context", "in_rule", "target"], ascending=[True, False, True]), 4))
        inside = json.loads((args.root / "probes" / "inside_view.json").read_text())
        section("Inside view verdict", "```json\n" + json.dumps(inside, indent=2) + "\n```")
        ctrl = prim[(prim.kind == MODEL_KIND) & prim.target.isin(["Fx", "Fy", "Fmag"])]
        section("Descriptive only: force probe against wrong-law, smooth-function and shuffled controls (mean of seeds)",
                md(ctrl.groupby(["context", "target"])[["r2_heldout", "r2_wrong_law_1_over_r", "r2_wrong_law_1_over_r3",
                                                         "r2_smooth_function", "r2_shuffled_labels"]].mean().reset_index(), 4))
    symreg_tables(sym)


if __name__ == "__main__":
    main()
