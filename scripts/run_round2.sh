#!/bin/sh
# Round two, exactly as registered in PREREGISTRATION_ROUND2.md.
# NOT RUN: the pilot did not meet the go rule (PREREGISTRATION_ROUND2.md, section 12).
# Kept as the record of what would have been run.
# Usage: scripts/run_round2.sh [workers]      (run only if the pilot's go rule is met)
set -eu
W="${1:-10}"
PY=.venv/bin/python

echo "== 1. train six models without input noise (seeds 4-6, CPU, one thread each) =="
printf "2 4\n2 5\n2 6\n100 4\n100 5\n100 6\n" | \
  xargs -P 6 -L 1 sh -c '.venv/bin/python scripts/train.py --context $0 --seed $1 --noise-scale 0 --tag _nf --threads 1'

echo "== 2. untrained (randomized-weights) controls =="
for c in 2 100; do for s in 4 5 6; do $PY scripts/train.py --context $c --seed $s --random-init; done; done

echo "== 3. readout: models, randomized weights, truth and noisy-truth controls =="
$PY scripts/run_readout.py --seeds 4 5 6 --tag _nf --include-random --out results/round2/readout

echo "== 4. probes on trained and randomized-weights models =="
$PY scripts/run_probes.py --seeds 4 5 6 --tag _nf --include-random --workers "$W" --out results/round2/probes
rm -f results/round2/probes/reproduction_check.json results/round2/probes/upstream_in_training.csv

echo "== 5. searches (library A, fitted on resolved radii) =="
RUN="$PY scripts/run_symreg.py --libraries A --protocols weighted_resolved --workers $W --results-dir results/round2/symreg"
$RUN --dataset in_range_test --subjects truth \
  ctx2_seed4_nf ctx2_seed5_nf ctx2_seed6_nf ctx100_seed4_nf ctx100_seed5_nf ctx100_seed6_nf \
  noisy_ctx2_seed4_nf noisy_ctx2_seed5_nf noisy_ctx2_seed6_nf \
  noisy_ctx100_seed4_nf noisy_ctx100_seed5_nf noisy_ctx100_seed6_nf \
  ctx2_rand4 ctx100_rand4
$RUN --dataset ood_wide --subjects ctx2_seed4_nf ctx100_seed4_nf

echo "== 6. grade under the round-two rules =="
$PY scripts/grade_symreg.py --rules round2 --results-dir results/round2/symreg
$PY scripts/make_round2_tables.py > results/round2/tables.md
echo "== round two done =="
