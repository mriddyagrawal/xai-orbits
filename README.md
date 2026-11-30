# xai-orbits

Experiment for Section 5 of the CSC 475 capstone paper *"In Search of the AI
Physicist: What Explainable AI Needs to Discover Physics, and Where It Fails"*
(Mridul Agrawal, Furman University).

## What this is

Liu, Sanborn, Ganguli & Tolias (2026, [arXiv 2602.06923](https://arxiv.org/abs/2602.06923))
train small transformers to predict the next point of a 2D Kepler orbit. With a
context of 2 time steps, linear probes find gravitational force inside the
model ("Newtonian"). With a context of 100, probes find ellipse parameters
instead ("Keplerian"). Their probes worked because they knew what to look for.

This repository holds each trained model fixed and changes only the
explanation method:

- **Inside view:** linear probes on activations, scored on held-out orbits,
  with control targets.
- **Outside view:** symbolic regression on the acceleration each model's
  predictions imply, with no target formula named.

Because the true law is known, every explanation is graded twice: against the
model (faithfulness) and against Newton (correctness), in the training range
and out of it.

Hypotheses and pass/fail thresholds are fixed in
[`PREREGISTRATION.md`](PREREGISTRATION.md) before any results exist. The
write-up to read first is [`RESULTS_2.0.md`](RESULTS_2.0.md);
[`RESULTS.md`](RESULTS.md) is the full record behind it. A second test was
pre-registered in [`PREREGISTRATION_ROUND2.md`](PREREGISTRATION_ROUND2.md),
piloted, and dropped under its own go rule. A third,
[`PREREGISTRATION_ROUND3.md`](PREREGISTRATION_ROUND3.md), was run in full: the
same question on orbits twice the size with 200 snapshots each.

## Layout

| Path | Contents |
|------|----------|
| `src/xai_orbits/` | Library code: data, training wrapper, readout, probes, symbolic regression, grading, figures |
| `scripts/` | Command-line entry points, one per stage |
| `tests/` | pytest suite |
| `results/` | Small result tables (CSV/JSON) and PySR hall-of-fame files, committed |
| `figures/` | PNG figures, committed |
| `env/freeze.txt` | Exact package versions used |
| `third_party/newton-kepler/` | Upstream code as a git submodule, pinned, never edited |
| `data/`, `checkpoints/` | Generated locally, not in git; hashes in `MANIFEST.md` |

## Setup

```bash
git clone --recurse-submodules <this repo>
cd xai-orbits
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps -e .
.venv/bin/python scripts/smoke_pysr.py   # first run downloads Julia
.venv/bin/pytest
```

The exact commands that regenerate every result, in order, are in
[`REPRODUCE.md`](REPRODUCE.md).

## Upstream code

The upstream repository (<https://github.com/KindXiaoming/newton-kepler>) has no
license file, so none of it is copied here. It is a submodule pinned to commit
`d1e37bd3597ae507b1726e10d9b40ff942606ab3` and is imported from
`src/xai_orbits/upstream.py`. Where its behaviour had to change, the function
is reimplemented in this repository with a note saying why.
