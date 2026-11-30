# Pre-registration, round three

Committed on 2026-11-30 before any round-three model was trained and before
any search or probe was run on the round-three data.

Round one (`PREREGISTRATION.md`, `RESULTS.md`) stays the main pre-registered
result. Round two (`PREREGISTRATION_ROUND2.md`) was piloted and dropped under
its own go rule. This file registers a third, separate test on new data and
new seeds. After the check in section 9 there are two options only: run round
three exactly as written here, or drop it. Nothing in this file changes after
that check except the log in section 13.

## 1. Why a third round

Every earlier run left the same obstacle in place. With the upstream orbits
(semi-major axis 0.5 to 2) and the upstream snapshot spacing, the acceleration
that a perfect next-step predictor implies, a_FD, is not Newton's law near the
sun: on the in-range grading sample a_FD matches −r/r³ at R² 0.72, and 4 of 10
radius bins fail the 5% rule. Round two worked around this by fitting and
grading on the resolved radii only.

Round three removes most of the obstacle at its source. At a fixed snapshot
spacing Δt the finite-difference error scales as Δt²/r³, so larger orbits are
sampled more finely. Round three makes two changes to the data and one to the
training:

1. **Orbits twice the size.** Semi-major axis 1 to 4 for training (0.5 to 2
   upstream). Eccentricity range, GM and the integrator are unchanged.
2. **200 snapshots per orbit** at the same nominal spacing (0.2), so each orbit
   is followed for 40 time units instead of 20. This does not change the
   finite-difference error. It keeps the larger, slower orbits covered: the
   median orbit is followed for 1.7 periods (0.84 with 100 snapshots).
3. **Three times as many training steps** (60,001), for the reason in
   section 2.

The explanation methods and the grading rules are those of round two.

## 2. What was known when this was written

Everything in `RESULTS.md` and `RESULTS_2.0.md`, including the exploratory
runs [X], [P] and [X2]. In particular, for the three exploratory 2-step models
trained without input noise on the upstream orbits (seeds 1, 2, 3):

- clean test MSE 4.8e-6, 7.7e-6, 2.1e-5; R²(â, a_FD) on the full grading
  sample 0.999, 0.998, 0.993;
- "Learned but hidden" under all three searches tried: fitted on all radii
  [X], on resolved radii with relative-error weights [P], and on resolved
  radii with inverse-error-variance weights [X2];
- their training loss was still falling when training stopped: its median fell
  by about 20% per 2,500 steps over the last 7,500 of 20,001 steps;
- at the outer edge of the upstream orbits (r from 2.5 to 3.5) the best
  model's implied-acceleration error has standard deviation 0.10, about as
  large as gravity there (1/r² ≈ 0.11).

**The design scan** (`scripts/design_scan.py`, `results/round3/design_scan.csv`;
true orbits only, 400 orbits per setting, rows with t ≥ 20):

| Semi-major axis | Rows with a_FD within 5% of Newton | within 1% | Position MSE at which R²(â, a_FD) falls to 0.99 |
|---|---:|---:|---:|
| 0.5 to 2 (upstream) | 94.2% | 77.8% | 2.9e-5 |
| 1 to 4 (round three) | 99.2% | 96.5% | 2.4e-6 |
| 1.5 to 6 | 99.9% | 98.9% | 4.8e-7 |
| 2 to 8 | 99.99% | 99.7% | 1.3e-7 |

The last column assumes a position error that is the same at every radius and
uses all rows, not the grading sample, so it is a guide and not the test. It
shows the cost of larger orbits: the acceleration signal in the positions
scales as Δt²/r², so it shrinks as the finite-difference error does. Twice the
size was chosen as the largest size at which the required precision is within
reach of longer training. The best exploratory model is a factor of 2 short of
the 2.4e-6 mark, on smaller orbits and with a third of the steps.

**The round-three data sets, true orbits only**
(`results/round3/true_orbits/`): the cutoffs in section 4, and R² of a_FD
against −r/r³ on the in-range grading sample: 0.972 on all rows, 0.9991 on the
resolved rows (0.716 and 0.9952 on the upstream orbits).

**A timing run** of 401 training steps (seed 99) was made on the new training
set to estimate wall time (0.036 s per step on one CPU thread). The model was
discarded and its losses were not read.

**Not seen when this was written:** any model trained on the round-three
data; any readout, search or probe on the round-three data, including the
truth control and including probes of untrained models; anything from seeds
7, 8, 9.

The design was chosen knowing all of the above. Round three is confirmatory
for seeds 7, 8, 9 only.

## 3. Models and data

**Training data.** 20,000 orbits, semi-major axis uniform on [1, 4],
eccentricity uniform on [0, 0.8], angle uniform on [0, 2π), 200 snapshots,
nominal spacing 0.2 (`data/big_train`, chunk seeds 201 and 202). Each orbit
comes from upstream's integrator. Upstream's sampling loop fixes the
semi-major axis range in its body, so that loop is reimplemented
(`xai_orbits.data.save_custom_train_set`) and the files are written in
upstream's layout. As upstream does, the first 10,000 orbits are trained on.

**Snapshot spacing.** Upstream samples with `linspace(0, 200·0.2, 200)`, so
saved snapshots are **Δt = 40/199 = 0.201005** apart. The readout uses this
value.

**Models.** Upstream architecture (2 layers, width 32, one head) and upstream
training loop, called unchanged. Context 2. `noise_scale = 0`. **60,001
steps**: learning rate 1e-3, multiplied by 0.1 at step 30,000 by upstream's
loop. Batch of 6,400 windows, as before. CPU, one thread per model.
**Seeds 7, 8, 9.** Model ids `ctx2_seed7_r3`, `ctx2_seed8_r3`,
`ctx2_seed9_r3`. Nothing about the recipe is tuned on round-three data.

There is no 100-step model in round three.

**Randomized-weights controls.** The same architecture, untrained, seeds 7,
8, 9 (`ctx2_rand7` …).

**Test sets.** 1,000 orbits each, 200 snapshots, fresh seeds:

| Set | Seed | Semi-major axis | Eccentricity |
|---|---:|---|---|
| big_in_range | 301 | 1 to 4 | 0 to 0.8 |
| big_ood_wide | 302 | 4 to 7 | 0 to 0.8 |
| big_ood_tight | 303 | 0.6 to 1 | 0 to 0.8 |
| big_ood_ecc | 304 | 1 to 4 | 0.8 to 0.95 |

These are the round-one sets with every semi-major axis doubled. Splits and
samples are built as before: 700 fit orbits and 300 held-out orbits (split
seed 0), primary rows t ≥ 20, ten log-spaced radius bins per set, up to 500
rows per bin. In range that gives 4,176 fit rows and 3,934 grading rows.

## 4. Resolved radii: fixed cutoffs

The round-two rule, unchanged: a radius bin is resolved if, on the **true
orbits** of that set, the median of ‖a_FD − a_N‖ / ‖a_N‖ over its t ≥ 20 rows
is at most 5%. No model output enters it. In every set the resolved bins form
one block reaching to the largest radius. The cutoffs
(`results/round3/true_orbits/resolved_bins.csv`) are fixed here:

| Data set | Resolved radii | Bins resolved | Share of grading sample outside | Share of all t ≥ 20 rows outside |
|---|---|---|---:|---:|
| big_in_range | r ≥ 0.622864 | 7 of 10 | 11.0% | 0.7% |
| big_ood_wide | all radii (r ≥ 2.729834) | 10 of 10 | 0% | 0% |
| big_ood_tight | r ≥ 0.482142 | 5 of 10 | 36.5% | 6.6% |
| big_ood_ecc | r ≥ 0.708302 | 5 of 10 | 33.0% | 3.5% |

Larger orbits did not remove the unresolved radii entirely. Eccentric orbits
still pass close to the sun, and the grading sample takes equal numbers of
rows from each radius bin, so the inner bins weigh more in it than in the
data.

"Resolved rows" of a set are its grading-sample rows with r at or above its
cutoff (3,500 rows in range). The "resolved grid" in range is 30 log-spaced
radii from 0.4 to 6.0 and 72 angles (round one's grid with radii doubled),
restricted to radii at or above 0.622864, which keeps 25 of the 30 radii. Out
of range it is 30 log-spaced radii over that set's grading-sample radius
range, restricted the same way.

## 5. Measurements

**Readout.** â_t = (p̂_{t+1} − 2p_t + p_{t−1}) / Δt² with Δt = 40/199, clean
inputs; a_FD is the same formula on the true next position.

**Outside view.** Round two's search, unchanged. Library A (+, −, ×, ÷, sqrt,
square, cube), PySR 2.7.3:

- fitted on the fit-sample rows inside the resolved radii of that data set;
- squared error weighted by 1 / (mean ‖â‖² in the row's radius bin);
- 400 iterations, `maxsize=30`, `model_selection="best"`, deterministic and
  serial, `batching=False`; search seeds 0, 1, 2, and for each component the
  search whose chosen formula has the lowest loss on its fit rows is kept;
- inputs x, y; outputs â_x and â_y, fitted separately.

No other search protocol is run in round three.

Searches run, in range (big_in_range):
- the three trained models;
- the **truth control** (a_FD of the true orbits);
- a **noisy-truth control for each model:** true next positions plus Gaussian
  noise whose standard deviation in each radius bin is the root-mean-square of
  that model's per-coordinate position error there (t ≥ 20 rows; noise seed
  5000 + 10·2 + model seed);
- the **randomized-weights control**, seed 7.

Out of range: a refit on big_ood_wide for the seed-7 model. Grading the
in-range formulas out of range needs no search and is done for all three
models on all three sets.

**Newton reference.** Newton's law itself, graded like any formula.

**Inside view.** The probes of rounds one and two, unchanged: last token, 13
sites, ridge probe fitted on the 700 fit orbits of big_in_range and scored on
the other 300, site chosen on a validation split inside the fit orbits. Run on
the three trained models and the three randomized-weights models. Targets
F_x, F_y, |F|; the geometry targets and the controls are reported as before.

## 6. Grading rules

Round two's rules and round one's thresholds, on the round-three sets.

- **Learned:** pooled R² ≥ 0.99 between â and a_FD on the **full grading
  sample** of the data set. Reported separately for the in-range set and for
  each out-of-range set.
- **Faithful:** pooled R² ≥ 0.99 between the formula and the model's â, on the
  **resolved rows** of the data set.
- **Correct, in range:** on the **resolved grid**, mean cosine with −r̂ ≥ 0.999,
  exponent p in [1.95, 2.05], strength k within 10% of the value fitted to
  ‖a_FD‖ on the resolved rows.
- **Correct, out of range:** pooled R² ≥ 0.99 between the in-range formula and
  a_FD on that set's **resolved rows**.

The all-radii version of every score, and R²(â, a_FD) on the resolved rows,
are computed and reported beside these.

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

**Probe selectivity.** For each of F_x, F_y, |F|:

    selectivity = mean over seeds 7–9 of the trained models' held-out
                  best-layer R²  −  the same mean for the randomized-weights
                  models.

The probe is **selective** if selectivity ≥ 0.10 for all three targets. The
**inside view reports force** if the held-out best-layer R² (mean over seeds)
is ≥ 0.99 for both F_x and F_y **and** the probe is selective.

The threshold 0.10 is round two's. It was set against an untrained baseline of
0.80 to 0.87 on the upstream orbits. The baseline on the larger orbits has not
been measured. **Ceiling rule for the inside view (new):** if the
randomized-weights mean R² is above 0.90 for any of the three targets, a
selectivity of 0.10 cannot be reached for it, and the inside-view verdict is
reported and marked uninformative.

The wrong-law controls (1/r and 1/r³ forces), the smooth-function control and
the shuffled-label control are reported and enter no verdict, as in round two.

## 7. Outcomes

The mapping of round one (its section 7), on the round-three tests:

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

The outcome is the one that at least 2 of the 3 seeds share. Every seed is
reported.

## 8. Hypotheses

- **R3-H0 (precondition).** The models are Learned in range. **Open.** The
  scan in section 2 says larger orbits demand a more precise model, and it is
  not known whether three times the steps is enough.
- **R3-H2 (the main question).** The outside view lands in **Discovery works**
  in range. The exploratory evidence so far points the other way ("Learned
  but hidden" three times). Round three tests whether removing most of the
  finite-difference error changes that.
- **R3-H1 (inside view).** Does the inside view report force? A model that is
  Learned while the inside view does not report force is **Learned but
  hidden** for the probes.
- **R3-H3 (out of range).** On big_ood_wide, where every radius is resolved:
  the formula that is Faithful in range is Correct but not Faithful out of
  range, and the model is not Learned there. That is **Explanation
  unfaithful**. big_ood_tight and big_ood_ecc are reported with the share of
  rows the cutoff removes (37% and 33%); no hypothesis rests on them.
- **R3-H4 (controls).** The randomized-weights formula is not Correct. The
  truth-control formula is Faithful and Correct in range.

R3-H2 and R3-H3 hold if they hold for at least 2 of 3 seeds.

Either of these would count against the expectation that larger orbits make
discovery work: the models are not Learned (the cost the scan predicts), or
they are Learned and their formulas are still not Correct or not Faithful
(Learned but hidden, now on registered seeds).

## 9. The check and the go / no-go rule

**Check.** The round-three search and grading applied to the truth control on
big_in_range. It uses true orbits only and asks whether the instrument can
return the law from the new data when the law is all there is.

**Go** if the truth-control formula is Faithful and Correct in range under
section 6. **Otherwise drop:** no round-three model is read out, probed or
searched, and the check is reported as the reason.

There is no third option. If the rule says go, round three runs exactly as
written above.

**No model enters the go rule.** In round two the rule also asked that an
existing exploratory model land in Discovery works, and the round was dropped
when none did. Here the rule is narrower on purpose. If the three models are
not Learned, that is the answer to R3-H0. If they are Learned and hidden, that
is the answer to R3-H2 on registered seeds, which no earlier run provides.
Both are results worth having, so neither stops the round.

**Order of work.** To save wall time the three models are trained while the
check runs. Their checkpoints are not read out, probed or searched until the
outcome of the check is logged in section 13. If the round is dropped they are
reported as trained and unused.

## 10. Reporting

`RESULTS.md` keeps round one as the main pre-registered result.
`RESULTS_2.0.md` reports round three in full under its own label [R3],
whatever it shows. Round-three files go under `results/round3/`. The commands
are in `scripts/run_round3.sh`.

## 11. Known limits

Carried over: one system, one known law, three seeds, the Newton framing of
the readout, a stochastic search. Specific to round three:

- The design was chosen after seeing round one, the round-two pilot and three
  exploratory runs.
- The models are further from the upstream recipe than before: no input
  noise, three times the steps, orbits twice the size and twice as long. Round
  three says what the methods can do with a precise model on finely sampled
  orbits. It does not say what the models of Liu et al. contain.
- Only the 2-step context is tested, so the comparison between a "Newtonian"
  and a "Keplerian" model is not part of this round.
- Conclusions about the formulas hold on the resolved radii (r ≥ 0.62 in
  range).
- With 200 snapshots at this spacing, about 19% of the training orbits (those
  with semi-major axis above 3.43) are followed for less than one period, and
  none for less than 0.8 of one.

## 12. Deviations

None at the time of writing. Any deviation is recorded here with its reason
and its own commit.

## 13. Outcome of the check and decision

### 2026-11-30, 08:35: the go rule is met; round three runs as written

The check ran as described in section 9 (`results/round3/check/`), on the true
orbits of big_in_range only.

The search returned Newton's law with a small softening term,
a = (−x / (r³ + 0.0022), −y / (r³ + 0.0014)). Under section 6 it is **Faithful**
(R² 0.9991 against a_FD on the resolved rows) and **Correct** (cosine 1.0000,
exponent 1.998, strength 0.998 against a reference of 0.999). All three search
seeds are Correct. Newton's law itself scores 0.9991 on the same rows. Every
ceiling is informative on all four data sets.

**Decision: go.** Round three runs exactly as written above. When this was
logged the three models were still training. No checkpoint, training loss or
probe of a round-three model had been read.
