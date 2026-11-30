"""Exploratory [X3]: how faithful could any formula of position be to a model?

    .venv/bin/python scripts/faithfulness_ceiling.py

The outside view explains a model with a function of the current position
(x, y). A 2-step model sees two positions. Whatever part of its implied
acceleration depends on the previous position cannot be reproduced by any
formula of position, however good the search.

For each subject, two flexible regressors (gradient-boosted trees) are fitted
to the implied acceleration a_hat on the t >= 20 rows of the fit orbits inside
the resolved radii:

  position only    features (x, y)
  full input       features (x, y, x - x_prev, y - y_prev)

and scored by pooled R^2 on the resolved rows of the grading sample, the rows
the Faithful test uses. The first is an estimate of the best faithfulness any
function of position can reach. A fitted regressor has its own error, so both
numbers are lower bounds on their ceilings; the truth control, whose a_hat is
a function of position up to the finite-difference error, shows how tight
the bound is.

Recorded before it was run in PREREGISTRATION.md, section 15. Writes
results/round3/faithfulness_ceiling/ceiling.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from xai_orbits import grading, readout, sampling, symreg
from xai_orbits.constants import DATA_DIR, RESULTS_DIR
from xai_orbits.designs import BIG

SUBJECTS = ["truth",
            "ctx2_seed7_r3", "ctx2_seed8_r3", "ctx2_seed9_r3",
            "noisy_ctx2_seed7_r3", "noisy_ctx2_seed8_r3", "noisy_ctx2_seed9_r3"]
MAX_ITER = 400
SEED = 0


def features(rows: pd.DataFrame, full: bool) -> np.ndarray:
    cols = [rows["x"].to_numpy(), rows["y"].to_numpy()]
    if full:
        cols += [rows["x"].to_numpy() - rows["x_prev"].to_numpy(),
                 rows["y"].to_numpy() - rows["y_prev"].to_numpy()]
    return np.column_stack(cols)


def fitted_r2(train: pd.DataFrame, test: pd.DataFrame, full: bool) -> float:
    pred = np.zeros((len(test), 2))
    for j, target in enumerate(("ax_hat", "ay_hat")):
        model = HistGradientBoostingRegressor(max_iter=MAX_ITER, random_state=SEED)
        model.fit(features(train, full), train[target].to_numpy())
        pred[:, j] = model.predict(features(test, full))
    return readout.pooled_r2(pred, readout.vec(test, "hat"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=BIG.in_range)
    parser.add_argument("--symreg-dir", type=Path, default=RESULTS_DIR / "round3" / "symreg")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "round3" / "faithfulness_ceiling")
    args = parser.parse_args()

    rows_out = []
    for subject in SUBJECTS:
        table = readout.load_table(symreg.subject_table_path(subject, args.dataset, DATA_DIR))
        samples = symreg.build_samples(table)
        r = table["r"].to_numpy()
        resolved = symreg.in_resolved_range(r, samples)
        train_mask = ((table["t"].to_numpy() >= sampling.T_MIN_PRIMARY)
                      & np.isin(table["orbit"].to_numpy(), samples.fit_orbits) & resolved)
        train = table[train_mask]
        test = table.iloc[samples.grade[resolved[samples.grade]]]

        hat = readout.vec(test, "hat")
        x, y = test["x"].to_numpy(), test["y"].to_numpy()
        row = {
            "subject": subject, "kind": symreg.kind_of(subject),
            "n_train_rows": int(len(train)), "n_test_rows": int(len(test)),
            "r2_ahat_vs_afd": readout.pooled_r2(hat, readout.vec(test, "fd")),
            "r2_newton_vs_ahat": readout.pooled_r2(grading.NEWTON_FORMULA(x, y), hat),
        }
        run_path = args.symreg_dir / args.dataset / subject / "run_A_weighted_resolved.json"
        if run_path.exists():
            run = json.loads(run_path.read_text())
            formula = grading.Formula(run["chosen"]["ax"]["sympy"], run["chosen"]["ay"]["sympy"])
            row["r2_chosen_formula_vs_ahat"] = readout.pooled_r2(formula(x, y), hat)
        row["r2_best_function_of_position"] = fitted_r2(train, test, full=False)
        row["r2_best_function_of_full_input"] = fitted_r2(train, test, full=True)
        row["gap_position_cannot_carry"] = row["r2_best_function_of_full_input"] - row["r2_best_function_of_position"]
        rows_out.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_out).to_csv(args.out / "ceiling.csv", index=False)
    (args.out / "config.json").write_text(json.dumps({
        "dataset": args.dataset, "regressor": "sklearn HistGradientBoostingRegressor",
        "max_iter": MAX_ITER, "random_state": SEED, "other_settings": "scikit-learn defaults",
        "train_rows": "t >= 20, fit orbits, resolved radii", "test_rows": "grading sample, resolved radii",
        "features_position": ["x", "y"], "features_full_input": ["x", "y", "x - x_prev", "y - y_prev"],
        "note": "each fitted R^2 is a lower bound on the ceiling for its feature set",
    }, indent=2) + "\n")
    print(f"wrote {args.out / 'ceiling.csv'}")


if __name__ == "__main__":
    main()
