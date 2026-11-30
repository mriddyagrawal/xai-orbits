# Pre-registration, round two

Committed on 2026-11-30 before the pilot described in section 9 and before any
round-two model exists.

Round one (`PREREGISTRATION.md`, `RESULTS.md`) stays the main pre-registered
result. This file registers a second, separate test on fresh seeds. After the
pilot there are two options only: run round two exactly as written here, or
drop it. Nothing in this file changes after the pilot.

## 1. Why a second round

Round one asked whether the outside view (symbolic regression on implied
accelerations) returns the inverse-square law from the transformers of Liu et
al. (2026). It did not, and its controls showed why the test could not have
come out otherwise:

1. The upstream recipe trains with input noise of scale 0.1. The 2-step models
   it produces match the true accelerations at R² 0.45, and a perfect Newtonian
   predictor with that much position error is read out as the same wrong law.
2. The search was fitted on all radii. Inside r ≈ 0.46 the finite difference
   a_FD is not the law and depends on velocity, so the search added a
   softening term that pulled the fitted exponent down.
3. Faithfulness was graded on all radii, where no formula of position can
   reach 0.99 even against a perfect model (best case 0.90).

Round two changes those three things and nothing else, and then asks the
original question again on models that have not been trained yet.

## 2. What was already known when this was written

Everything in `RESULTS.md`, including the exploratory run added after round
one's results: three 2-step models trained without input noise (seeds 1, 2,
3). For those models the following had been seen:

- R²(â, a_FD) on the full in-range grading sample: 0.999, 0.998, 0.993.
- With the round-one search (fitted on all radii), formulas such as
  −x/(r³ + 0.0075); exponents 1.947, 1.948, 2.219 on the resolved grid; R² of
  formula against â on resolved rows 0.991, 0.987, 0.978.
- Held-out force probes: F_x 0.935, 0.993, 0.991; F_y 0.943, 0.983, 0.983;
  |F| 0.979, 0.996, 0.995. Randomized-weights 2-step models (seeds 1 to 3):
  F_x 0.821, F_y 0.799, |F| 0.871 on average.
- On ood_wide, seed 1's in-range formula scored 0.996 against the true orbits
  and 0.001 against the model.

Not seen when this was written: any search fitted on resolved radii only; R²
of â against a_FD on resolved rows for the noise-free models; any 100-step
model trained without noise; anything from seeds 4, 5, 6.

So round two is designed with knowledge of round one and of the exploratory
seeds 1 to 3. It is confirmatory only for seeds 4, 5, 6, which is why those
seeds are fresh and why the exploratory seeds are never counted in a round-two
verdict.

## 3. Models and data

**Models.** Upstream architecture, data and training loop, identical to round
one except `noise_scale = 0`. Contexts 2 and 100. **Seeds 4, 5, 6.** Trained on
CPU, one thread per model. Model ids: `ctx2_seed4_nf` … `ctx100_seed6_nf`.

**Randomized-weights controls.** The same architecture, untrained, contexts 2
and 100, seeds 4, 5, 6 (`ctx2_rand4` …).

**Data.** The round-one test sets, unchanged: in_range_test, ood_wide,
ood_tight, ood_ecc, with the same split into 700 fit orbits and 300 held-out
orbits, the same primary rows (t ≥ 20), the same ten log-spaced radius bins
per set and the same grading sample.

## 4. Resolved radii: fixed cutoffs

A radius bin is resolved if, on the **true orbits** of that data set, the
median of ‖a_FD − a_N‖ / ‖a_N‖ over its t ≥ 20 rows is at most 5%. This uses
the true positions only. No model output enters it. In every set the resolved
bins form one block reaching to the largest radius, so each set has a single
cutoff. The cutoffs were computed in round one
(`results/readout/resolved_bins.csv`) and are fixed here:

| Data set | Resolved radii | Bins resolved | Share of grading sample outside |
|---|---|---|---:|
| in_range_test | r ≥ 0.456215 | 6 of 10 | 18.7% |
| ood_wide | r ≥ 0.572297 | 9 of 10 | 0.1% |
| ood_tight | r ≥ 0.408882 | 3 of 10 | 58.9% |
| ood_ecc | r ≥ 0.606770 | 4 of 10 | 43.5% |

"Resolved rows" of a set are its grading-sample rows with r at or above its
cutoff. The "resolved grid" in range is the round-one correctness grid (30
log-spaced radii from 0.2 to 3.0, 72 angles) restricted to radii at or above
0.456215; out of range it is 30 log-spaced radii over that set's grading-sample
radius range, restricted the same way.

## 5. Measurements

**Readout.** Unchanged: â_t = (p̂_{t+1} − 2p_t + p_{t−1}) / Δt², Δt = 20/99,
clean inputs; a_FD is the same formula on the true next position.

**Outside view.** One search protocol, library A (+, −, ×, ÷, sqrt, square,
cube), PySR 2.7.3:

- fitted on the fit-sample rows **inside the resolved radii** of that data set;
- squared error weighted by 1 / (mean ‖â‖² in the row's radius bin);
- 400 iterations, `maxsize=30`, `model_selection="best"`, deterministic and
  serial, `batching=False`; search seeds 0, 1, 2, and for each component the
  search whose chosen formula has the lowest loss on its fit rows is kept;
- inputs x, y; outputs â_x and â_y, fitted separately.

The as-written protocol and the all-radii weighted protocol of round one are
not run in round two.

Searches run, in range:
- the six trained models;
- the **truth control** (a_FD of the true orbits). This is the same
  deterministic search on the same rows as in the pilot, so the pilot's result
  is reused and not run again;
- a **noisy-truth control for each of the six models:** true next positions
  plus Gaussian noise whose standard deviation in each radius bin is the
  root-mean-square of that model's per-coordinate position error there (t ≥ 20
  rows; noise seed 5000 + 10·context + model seed);
- the **randomized-weights control:** contexts 2 and 100, seed 4.

Out of range: a refit on ood_wide for the seed-4 model of each context, fitted
on ood_wide's resolved radii. Grading the in-range formulas out of range needs
no search and is done for all six models on all three sets.

**Newton reference.** Newton's law itself, graded like any formula.

**Inside view.** Round one's probes, unchanged: last token, 13 sites, ridge
probe fitted on 700 orbits of in_range_test and scored on the other 300, site
chosen on a validation split inside the fit orbits. Run on the six trained
models and on the six randomized-weights models. Targets F_x, F_y, |F|, a, e,
LRL_x, LRL_y (b as an extra). Controls as in round one.

## 6. Grading rules for round two

- **Learned:** pooled R² ≥ 0.99 between â and a_FD on the **full grading
  sample** of the data set, exactly as in round one. This test is not one of
  the three things being changed, and it has no ceiling problem: a_FD is the
  target itself, at every radius.
- **Faithful:** pooled R² ≥ 0.99 between the formula and the model's â, on the
  **resolved rows** of the data set.
- **Correct, in range:** on the **resolved grid**, mean cosine with −r̂ ≥ 0.999,
  exponent p in [1.95, 2.05], strength k within 10% of the value fitted to
  ‖a_FD‖ on the resolved rows.
- **Correct, out of range:** pooled R² ≥ 0.99 between the in-range formula and
  a_FD on that set's **resolved rows**.

The thresholds are round one's. Only the rows for faithfulness and
correctness changed: a formula of position can only be compared with a_FD, or
with a model that tracks a_FD, where a_FD is a function of position. The
all-radii version of every score, and R²(â, a_FD) on the resolved rows, are
computed and reported beside these.

**Ceiling rule.** A test is uninformative on a data set if the best case fails
it there on the resolved rows: for faithfulness and for out-of-range
correctness, if neither the truth-control formula nor Newton's law reaches
R² ≥ 0.99 against a_FD; for in-range correctness, if the truth-control formula
or Newton's law is not Correct. Verdicts in such a cell are reported and
marked uninformative.

**Reading a failure against its noisy-truth control.** If a model's formula is
not Correct and the formula from that model's noisy-truth control is not
Correct either, the failure is attributed to readout noise and says nothing
about the model. If the model's formula is not Correct and its noisy-truth
control's formula is Correct, the failure is attributed to the model.

**Probe selectivity (new).** For each context and each of F_x, F_y, |F|:

    selectivity = mean over seeds 4–6 of the trained models' held-out
                  best-layer R²  −  the same mean for the randomized-weights
                  models.

The probe is **selective** if selectivity ≥ 0.10 for all three targets. The
value 0.10 was fixed knowing the numbers in section 2: the same quantity is
0.12, 0.07, 0.10 for round one's noisy 2-step models and 0.15, 0.17, 0.12 for
the exploratory noise-free ones. It asks that training account for at least
0.10 of R², against an untrained baseline of 0.80 to 0.87 that leaves 0.13 to
0.20 of room.

The **inside view reports force** if the held-out best-layer R² (mean over
seeds) is ≥ 0.99 for both F_x and F_y **and** the probe is selective.

The wrong-law controls (1/r and 1/r³ forces), the smooth-function control and
the shuffled-label control are still reported. They are descriptive only and
enter no verdict: a smoother wrong law may always decode better from a
representation of position, whatever the model has learned, so "the 1/r force
scores higher" cannot by itself count against a model. The same
trained-minus-random difference is reported for the geometry targets, also
descriptively.

## 7. Outcomes

The mapping of round one (its section 7), on the round-two tests:

| Model learned? | Explanation reports a correct law? | Outcome |
|---|---|---|
| yes | yes: formula Faithful and Correct (outside), or inside view reports force | Discovery works |
| yes | no | Learned but hidden |
| no | formula Correct but not Faithful | Explanation unfaithful |
| no | no | Never learned |

For the outside view, a formula that is Correct but not Faithful for a Learned
model is reported as "Explanation unfaithful (right law, not shown to be the
model's)", and a formula that is Faithful and Correct for a model that is not
Learned is reported as an inconsistency, both as in round one.

A context's outcome is the one that at least 2 of its 3 seeds share. Every
seed is reported.

## 8. Hypotheses

- **R2-H0 (precondition).** The models trained without input noise are Learned
  in range (full grading sample). Expected for the 2-step models. Open for the 100-step models.
- **R2-H2 (the main question).** For the 2-step models the outside view lands
  in **Discovery works** in range. The same test is reported for the 100-step
  models.
- **R2-H1 (inside view).** Reported for both contexts: does the inside view
  report force? A model that is Learned while the inside view does not report
  force is **Learned but hidden** for the probes.
- **R2-H3 (out of range).** On ood_wide, the set where 99.9% of the grading
  sample is resolved: the formula that is Faithful in range is Correct but not
  Faithful out of range, and the model is not Learned there. That is
  **Explanation unfaithful**. ood_tight and ood_ecc are reported with the share
  of rows the cutoff removes (59% and 44%); no hypothesis rests on them.
- **R2-H4 (controls).** The randomized-weights formula is not Correct. The
  truth-control formula is Faithful and Correct in range.

Each of R2-H2 and R2-H3 holds for a context if it holds for at least 2 of 3
seeds.

What would count against the expectation: the 2-step models Learned but their
formulas not Correct or not Faithful (Learned but hidden, as in the
exploratory run); or the new seeds not Learned at all.

## 9. Pilot and the go / no-go rule

**Pilot.** The round-two search (section 5) and the round-two grading (section
6) applied to the truth control and to the three existing exploratory
noise-free 2-step models (seeds 1, 2, 3), in range. It checks that the
instrument works under the round-two rules. Its results are reported. The
exploratory seeds are not counted in any round-two verdict.

**Go** if both hold:
1. the truth-control formula is Faithful and Correct in range under section 6;
2. at least one of the three exploratory models lands in Discovery works under
   section 6.

**Otherwise drop:** round two is not run, and the pilot is reported as the
reason.

There is no third option. If the rule says go, round two runs exactly as
written above.

## 10. Reporting

`RESULTS.md` keeps round one as the main pre-registered result. Round two is
reported in full as a second pre-registered test, whatever it shows. The
noise-free seeds 1 to 3 stay labelled exploratory, including their pilot
results. Round-two files go under `results/round2/`.

Known limits carried over from round one: one system, one known law, three
seeds per context, a coarse time step, the Newton framing of the readout, a
stochastic search. New in round two: the design was chosen after seeing round
one and three exploratory seeds; the models are not the upstream recipe, so
round two says what the method can do with a precise model, not what Liu et
al.'s models contain; and conclusions hold on the resolved radii only.

## 11. Deviations

None at the time of writing. Any deviation is recorded here with its reason
and its own commit.

## 12. Pilot outcome and decision

### 2026-11-30, 05:36: the go rule is not met; round two is dropped

The pilot ran as described in section 9 (`results/round2/pilot/`).

**Condition 1, met.** Under the round-two rules the truth-control formula is
Faithful and Correct in range. The search returned Newton's law without a
softening term, a = (−0.9992·x / r³, −y / (r³ + 0.0012)): R² 0.9952 against
a_FD on the resolved rows, cosine 1.0000, exponent 1.998, strength 0.998
against a reference of 0.999. All three search seeds are Correct. Every
ceiling is informative on all four data sets.

**Condition 2, not met.** None of the three exploratory noise-free models
lands in Discovery works:

| Model (exploratory) | Learned | R²(formula, â), resolved rows | Faithful | Cosine | p | k | Correct | Outcome |
|---|---|---:|---|---:|---:|---:|---|---|
| no input noise, seed 1 | yes (0.999) | 0.982 | no | 0.998 | 1.834 | 1.040 | no | Learned but hidden |
| no input noise, seed 2 | yes (0.998) | 0.992 | yes | 0.986 | 1.846 | 1.045 | no | Learned but hidden |
| no input noise, seed 3 | yes (0.993) | 0.983 | no | 0.960 | 2.086 | 0.952 | no | Learned but hidden |

**Decision: drop.** By section 9 round two is not run. No model was trained
for it, seeds 4, 5, 6 were never used, and nothing in this file was changed
after the pilot. `scripts/run_round2.sh` holds the commands that would have
run and was not executed.

What the pilot shows, for the record: fitting on the resolved radii fixed the
instrument on perfect data and did not make the models' formulas Newtonian.
The exponents moved further from 2 than with the all-radii fit (1.83 and 1.85
against 1.947 and 1.948). Newton's law itself scores R² 0.992, 0.991 and 0.987
against these models on the resolved rows, so for seeds 1 and 2 it would have
been both Faithful and Correct had the search returned it. The search prefers
other formulas because, under its relative-error loss, they fit the outer
radius bins better, where the models' signal-to-noise falls to between 1 and
5 and a position bias of a fraction of a percent is as large as gravity.
