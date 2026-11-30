# Reproducing the results

Every command is run from the repository root. Times are for an Apple M1 Max
(8 performance + 2 efficiency cores).

Expect small numerical differences on another machine: orbit integration and
training are deterministic for a fixed platform and library build, not across
them. `MANIFEST.md` has the hashes of the files the committed results came
from.

## 0. Environment (about 5 minutes, mostly Julia)

```bash
git clone --recurse-submodules <this repo> xai-orbits
cd xai-orbits
git submodule status          # third_party/newton-kepler must be at d1e37bd
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt     # exact transitive versions: env/freeze.txt
.venv/bin/pip install --no-deps -e .
.venv/bin/python scripts/smoke_pysr.py        # downloads Julia 1.13 and SymbolicRegression.jl
.venv/bin/pytest                              # data-dependent tests are skipped until step 2
```

The Julia package versions that were used are in `env/julia_Manifest.toml`.

## 1. Synthetic check of the search tool (about 15 minutes)

No orbit or model is involved. This is the benchmark that decided the search
protocol in the pre-registration.

```bash
.venv/bin/python scripts/pysr_synthetic.py --grid --workers 8
```

Writes `results/pysr_synthetic/`.

## 2. Data (about 2 minutes)

```bash
.venv/bin/python scripts/make_data.py
.venv/bin/pytest tests/test_data.py
```

Writes `data/train/` (upstream generator, 20,000 orbits) and the four test
sets, and `results/data_summary.json`.

## 3. Timing run (about 3 minutes)

```bash
.venv/bin/python scripts/time_training.py --steps 300 --devices cpu mps --threads 1
```

## 4. Train the six models and save the untrained controls (about 20 minutes in parallel)

```bash
printf "2 1\n2 2\n2 3\n100 1\n100 2\n100 3\n" | \
  xargs -P 6 -L 1 sh -c '.venv/bin/python scripts/train.py --context $0 --seed $1 --threads 1'

for c in 2 100; do for s in 1 2 3; do
  .venv/bin/python scripts/train.py --context $c --seed $s --random-init
done; done
```

Writes `checkpoints/` and `results/training/`.

## 5. Readout (under a minute)

```bash
.venv/bin/python scripts/run_readout.py
```

Writes `data/readout/` and `results/readout/`.

## 6. Probes and the reproduction check (about 2 minutes)

```bash
.venv/bin/python scripts/run_probes.py --workers 10
```

Writes `results/probes/`, including `reproduction_check.json`.

## 7. Symbolic regression, in range (about 40 minutes on 10 workers)

```bash
.venv/bin/python scripts/run_symreg.py --dataset in_range_test --libraries A --workers 10 \
  --subjects truth trained
.venv/bin/python scripts/run_symreg.py --dataset in_range_test --libraries A --workers 10 \
  --subjects ctx2_rand1 ctx100_rand1 noisy_ctx2_seed1 noisy_ctx100_seed1
```

Each search is serial and deterministic; the script runs many of them at once
and can be stopped and restarted. Writes `results/symreg/in_range_test/`.

## 8. Out of range (about 7 minutes)

Grading the in-range formulas on the out-of-range sets needs no search; it
happens in step 10. The refit that was run:

```bash
.venv/bin/python scripts/run_symreg.py --dataset ood_wide --libraries A --workers 10 \
  --subjects ctx2_seed1 ctx100_seed1
```

(`scripts/run_all_symreg.sh` runs steps 7 and 8 with refits on all three
out-of-range sets, as first planned. The refits on ood_tight and ood_ecc were
cancelled for time.)

## 9. Exploratory addition: 2-step models without input noise (about 25 minutes)

Added after the main results were known (`PREREGISTRATION.md` section 13).

```bash
for s in 1 2 3; do
  .venv/bin/python scripts/train.py --context 2 --seed $s --noise-scale 0 --device mps --tag _nf &
done; wait
.venv/bin/python scripts/run_readout.py --contexts 2 --tag _nf --out results/noise_free/readout
.venv/bin/python scripts/run_symreg.py --dataset in_range_test --libraries A --workers 10 \
  --subjects ctx2_seed1_nf ctx2_seed2_nf ctx2_seed3_nf
```

These three models were trained on the GPU (MPS), unlike the six main models,
because the CPU was busy. MPS training is not guaranteed to be bit-identical
between runs.

## 10. Round-two pilot (about 10 minutes)

Registered in `PREREGISTRATION_ROUND2.md`. The pilot did not meet the go rule,
so round two itself (`scripts/run_round2.sh`) was not run.

```bash
.venv/bin/python scripts/run_symreg.py --dataset in_range_test --libraries A --workers 10 \
  --subjects truth ctx2_seed1_nf ctx2_seed2_nf ctx2_seed3_nf \
  --protocols weighted_resolved --results-dir results/round2/pilot/symreg
.venv/bin/python scripts/grade_symreg.py --rules round2 --results-dir results/round2/pilot/symreg
.venv/bin/python scripts/make_round2_tables.py --symreg results/round2/pilot/symreg --pilot \
  > results/round2/pilot/tables.md
```

## 11. Second exploratory run [X2] (about 12 minutes)

Recorded in `PREREGISTRATION.md`, section 14, before it was run.

```bash
sh scripts/run_exploratory2.sh
```

Writes `results/exploratory2/`.

## 12. Round three: orbits twice the size, 200 snapshots (about 1.5 hours)

Registered in `PREREGISTRATION_ROUND3.md` before any of its models was trained.
The stages, in order:

```bash
.venv/bin/python scripts/design_scan.py   # true orbits only: why twice the size
sh scripts/run_round3.sh data             # data sets and resolved-radius cutoffs (true orbits only)
sh scripts/run_round3.sh train            # three models, 60,001 steps each, CPU, in parallel (about 40 min)
sh scripts/run_round3.sh check            # the go rule: truth-control search and its grade
sh scripts/run_round3.sh run              # only if the go rule is met: readout, probes, searches, grades
```

`data` writes `data/big_*` and `results/round3/{data_summary.json,true_orbits/}`.
`check` writes `results/round3/check/`. `run` writes
`results/round3/{readout,probes,symreg}/` and `results/round3/tables.md`.

Exploratory additions after round three [X3] (about 10 minutes), recorded in
`PREREGISTRATION.md`, section 15:

```bash
.venv/bin/python scripts/run_symreg.py --dataset big_in_range --libraries A --protocols weighted_resolved \
  --subjects truth ctx2_rand7 ctx2_rand8 ctx2_rand9 --results-dir results/round3/untrained/symreg
.venv/bin/python scripts/grade_symreg.py --rules round3 --results-dir results/round3/untrained/symreg
.venv/bin/python scripts/make_round2_tables.py --round 3 --symreg results/round3/untrained/symreg --pilot \
  > results/round3/untrained/tables.md
.venv/bin/python scripts/faithfulness_ceiling.py
```

## 13. Grade everything, update the manifest, draw the figures

```bash
.venv/bin/python scripts/grade_symreg.py
.venv/bin/python scripts/make_tables.py > results/tables.md
.venv/bin/python scripts/update_manifest.py
.venv/bin/python scripts/make_figures.py
```

Writes `results/symreg/{formulas,grades_rows,grades_form,ceilings,verdicts}.csv`,
`MANIFEST.md` and `figures/`.
