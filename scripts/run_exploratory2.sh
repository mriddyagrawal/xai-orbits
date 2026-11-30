#!/bin/sh
# Exploratory run [X2] (PREREGISTRATION.md, section 14). Changes no registered verdict.
# The three noise-free 2-step models, search fitted on the resolved radii with
# weights 1 / (per-radius-bin variance of the model's implied-acceleration error),
# and the truth control with uniform weights on the same radii.
set -u
PY=.venv/bin/python
OUT=results/exploratory2
RUN="$PY scripts/run_symreg.py --dataset in_range_test --libraries A --results-dir $OUT/symreg"

$RUN --workers 7 --subjects ctx2_seed1_nf ctx2_seed2_nf ctx2_seed3_nf --protocols ivw_resolved &
$RUN --workers 3 --subjects truth --protocols uniform_resolved &
wait

$PY scripts/grade_symreg.py --rules round2 --verdict-protocol uniform_resolved --results-dir $OUT/symreg
$PY scripts/make_round2_tables.py --symreg $OUT/symreg --pilot > $OUT/tables.md
$PY - <<'PYEOF'
# The weights that were used: error variance per radius bin, per model.
import pandas as pd
from xai_orbits import readout, symreg
from xai_orbits.constants import DATA_DIR, RESULTS_DIR
frames = []
for s in ("ctx2_seed1_nf", "ctx2_seed2_nf", "ctx2_seed3_nf"):
    table = readout.load_table(symreg.subject_table_path(s, "in_range_test", DATA_DIR))
    samples = symreg.build_samples(table)
    var = symreg.error_variance_by_bin(table, samples)
    fitted = var["resolved"]
    var["weight"] = (1.0 / var["error_variance"]).where(fitted)
    var["weight"] = var["weight"] / var.loc[fitted, "weight"].mean()
    var.insert(0, "subject", s)
    frames.append(var)
pd.concat(frames, ignore_index=True).to_csv(RESULTS_DIR / "exploratory2" / "error_variance_by_bin.csv", index=False)
PYEOF
$PY - <<'PYEOF'
# Descriptive diagnostic, added after seeing the results: under the weights each search used,
# what loss would Newton's law itself have had on the fit rows, against the formula returned?
# Newton's law is used here for diagnosis only. It never enters the weights.
import json
import numpy as np
import pandas as pd
from xai_orbits import grading, readout, symreg
from xai_orbits.constants import DATA_DIR, RESULTS_DIR
out = RESULTS_DIR / "exploratory2"
rows_out = []
for subject, proto in (("truth", "uniform_resolved"), ("ctx2_seed1_nf", "ivw_resolved"),
                       ("ctx2_seed2_nf", "ivw_resolved"), ("ctx2_seed3_nf", "ivw_resolved")):
    table = readout.load_table(symreg.subject_table_path(subject, "in_range_test", DATA_DIR))
    samples = symreg.build_samples(table)
    rows = samples.fit[symreg.in_resolved_range(table["r"].to_numpy()[samples.fit], samples)]
    sub = table.iloc[rows]
    x, y = sub["x"].to_numpy(), sub["y"].to_numpy()
    w = (np.ones(len(rows)) if proto == "uniform_resolved"
         else symreg.inverse_error_variance_weights(table, samples, rows))
    target, newton = readout.vec(sub, "hat"), grading.NEWTON_FORMULA(x, y)
    run = json.loads((out / "symreg" / "in_range_test" / subject / f"run_A_{proto}.json").read_text())
    for j, comp in enumerate(symreg.COMPONENTS):
        chosen = grading.make_callable(run["chosen"][comp]["sympy"])(x, y)
        loss_newton = float(np.sum(w * (newton[:, j] - target[:, j]) ** 2) / np.sum(w))
        loss_chosen = float(np.sum(w * (chosen - target[:, j]) ** 2) / np.sum(w))
        rows_out.append({"subject": subject, "weights": "uniform" if proto == "uniform_resolved" else "inverse error variance",
                         "component": comp, "n_fit_rows": len(rows), "loss_of_returned_formula": loss_chosen,
                         "loss_of_newtons_law": loss_newton, "newtons_law_has_lower_loss": bool(loss_newton < loss_chosen),
                         "returned_complexity": run["chosen"][comp]["complexity"]})
pd.DataFrame(rows_out).to_csv(out / "newton_loss_diagnostic.csv", index=False)
print(pd.DataFrame(rows_out).round(5).to_string(index=False))
PYEOF
echo "== exploratory run X2 done =="
