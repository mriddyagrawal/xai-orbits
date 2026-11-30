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

## 7. Symbolic regression, in range (about 45 minutes on 10 workers)

```bash
.venv/bin/python scripts/run_symreg.py --dataset in_range_test --libraries A --workers 10 \
  --subjects truth trained
.venv/bin/python scripts/run_symreg.py --dataset in_range_test --libraries A --workers 10 \
  --subjects ctx2_rand1 ctx100_rand1 noisy_ctx2_seed1 noisy_ctx100_seed1
```

Each search is serial and deterministic; the script runs many of them at once
and can be stopped and restarted. Writes `results/symreg/in_range_test/`.

## 8. Out of range

The exact commands for this step depend on the conditional rule in
`PREREGISTRATION.md` section 10 and are listed in `RESULTS.md` under
"What was run".

## 9. Grade everything, update the manifest, draw the figures

```bash
.venv/bin/python scripts/grade_symreg.py
.venv/bin/python scripts/update_manifest.py
.venv/bin/python scripts/make_figures.py
```

Writes `results/symreg/{formulas,grades_rows,grades_form,ceilings,verdicts}.csv`,
`MANIFEST.md` and `figures/`.
