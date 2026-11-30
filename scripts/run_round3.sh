#!/bin/sh
# Round three, exactly as registered in PREREGISTRATION_ROUND3.md.
#
#   scripts/run_round3.sh data            true orbits only: data sets, cutoffs
#   scripts/run_round3.sh train           three models on CPU in parallel, and the untrained controls
#   scripts/run_round3.sh check [workers] the go rule: truth-control search and its grade (no model)
#   scripts/run_round3.sh run [workers]   readout, probes, searches, grades, tables (only if the go rule is met)
set -eu
STAGE="${1:?stage: data | train | check | run}"
W="${2:-10}"
PY=.venv/bin/python
MODELS="ctx2_seed7_r3 ctx2_seed8_r3 ctx2_seed9_r3"
NOISY="noisy_ctx2_seed7_r3 noisy_ctx2_seed8_r3 noisy_ctx2_seed9_r3"
SEARCH="$PY scripts/run_symreg.py --libraries A --protocols weighted_resolved --workers $W"

case "$STAGE" in
data)
  $PY scripts/make_data.py --design big
  # no checkpoint exists yet, so this reads out the true orbits only
  $PY scripts/run_readout.py --design big --contexts 2 --seeds 7 --tag _r3 --out results/round3/true_orbits
  ;;
train)
  printf "7\n8\n9\n" | xargs -P 3 -I{} $PY scripts/train.py --context 2 --seed {} --noise-scale 0 \
    --n-steps 60001 --tag _r3 --threads 1 --device cpu --data-dir data/big_train
  for s in 7 8 9; do $PY scripts/train.py --context 2 --seed $s --random-init; done
  ;;
check)
  $SEARCH --dataset big_in_range --subjects truth --results-dir results/round3/check/symreg
  $PY scripts/grade_symreg.py --rules round3 --results-dir results/round3/check/symreg
  $PY scripts/make_round2_tables.py --round 3 --symreg results/round3/check/symreg --pilot > results/round3/check/tables.md
  ;;
run)
  $PY scripts/run_readout.py --design big --contexts 2 --seeds 7 8 9 --tag _r3 --include-random --out results/round3/readout
  $PY scripts/run_probes.py --design big --contexts 2 --seeds 7 8 9 --tag _r3 --include-random --workers "$W" \
    --out results/round3/probes
  rm -f results/round3/probes/reproduction_check.json results/round3/probes/upstream_in_training.csv
  $SEARCH --dataset big_in_range --subjects truth $MODELS $NOISY ctx2_rand7 --results-dir results/round3/symreg
  $SEARCH --dataset big_ood_wide --subjects ctx2_seed7_r3 --results-dir results/round3/symreg
  $PY scripts/grade_symreg.py --rules round3 --results-dir results/round3/symreg
  $PY scripts/make_round2_tables.py --round 3 > results/round3/tables.md
  ;;
*) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
echo "== round three, stage $STAGE: done =="
