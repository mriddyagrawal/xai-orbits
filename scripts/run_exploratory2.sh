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
echo "== exploratory run X2 done =="
