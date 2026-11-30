#!/bin/sh
# Run every symbolic-regression search of the experiment, in priority order.
# Usage: scripts/run_all_symreg.sh [workers]
#
# Phase 3 follows the conditional rule of PREREGISTRATION.md section 10:
# if the file outputs/phase3_choice contains "resolved", the out-of-range
# refits are replaced by a resolved-range refit of the truth control and the
# six trained models. Default: the out-of-range refits.
set -u
W="${1:-10}"
PY=.venv/bin/python
RUN="$PY scripts/run_symreg.py --libraries A --workers $W"

echo "== phase 1: truth control and the six trained models, in range =="
$RUN --dataset in_range_test --subjects truth trained

echo "== phase 2: randomized-weights and noisy-truth controls (seed 1) =="
$RUN --dataset in_range_test --subjects ctx2_rand1 ctx100_rand1 noisy_ctx2_seed1 noisy_ctx100_seed1

if [ "$(cat outputs/phase3_choice 2>/dev/null)" = "resolved" ]; then
  echo "== phase 3: resolved-range refit (conditional swap) =="
  $RUN --dataset in_range_test --subjects truth trained --protocols weighted_resolved
else
  echo "== phase 3: out-of-range refits, seed-1 models =="
  for d in ood_wide ood_tight ood_ecc; do
    $RUN --dataset $d --subjects ctx2_seed1 ctx100_seed1
  done
fi

# Phase 4 (noisy-truth controls for seeds 2 and 3) was planned "only if time
# is left" and was not run. To run it:
#   $RUN --dataset in_range_test --subjects noisy_ctx2_seed2 noisy_ctx2_seed3 noisy_ctx100_seed2 noisy_ctx100_seed3
echo "== all phases done =="
