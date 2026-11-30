# Pre-registration

This file fixes the hypotheses, the measurements and the pass/fail thresholds
for the orbit XAI experiment. It is committed before any model is trained and
before any explanation result exists. If a threshold or definition is changed
later, the change gets its own commit that says why, and results are reported
under both versions (see "Deviations" at the end).

What existed when this was written: the repository scaffold, the upstream code
(read, not run for results), the PySR smoke test on y = x², and a PySR
benchmark on synthetic points with an analytic −x/r³ target
(`results/pysr_synthetic/`). No orbits had been generated for the experiment,
no model had been trained, and no probe or symbolic regression had been run on
any orbit or model.

## 1. The question

Liu, Sanborn, Ganguli & Tolias (2026) train small transformers to predict the
next point of a Kepler orbit. With a context of 2 points, linear probes find
gravitational force inside the model; with a context of 100, they find ellipse
parameters. Their probes worked because the authors knew what to look for.

This experiment holds each trained model fixed and changes only the
explanation method. Because the true law is known, every explanation is graded
twice:

- **Faithful:** does the explanation match what the model does?
- **Correct:** does the explanation match the real law?

## 2. Corrections to the experiment description

Reading the upstream code and testing the symbolic-regression tool on
synthetic data turned up three facts that change how things are measured. All
three were settled with Mridul before this file was written.

1. **The time step is 20/99, not 0.2.** The generator samples with
   `np.linspace(0, 100·0.2, 100)`, which includes both end points, so saved
   points are 20/99 ≈ 0.20202 apart. All finite differences use
   **Δt = 20/99**. Using 0.2 would inflate every acceleration by 2%.
2. **The paper's probe scores are for the last token only.** The headline R²
   values in the paper's figures are `r2_last`: the probe reads the activation
   at the last input position, is fitted by ordinary least squares on 1,000
   sampled training windows, is scored on those same windows, and the best of
   13 hook sites is reported. The reproduction threshold below therefore
   applies to **last-token** probes. All-position probes are reported as a
   secondary number without a threshold.

3. **A single PySR search as first planned usually fails on perfect data.**
   Before any orbit existed, the tool was tested on 5,000 synthetic points
   with r from 0.1 to 3.6 (the training range) and target exactly −x/r³ with
   1% noise (`results/pysr_synthetic/`, library A, five search seeds):

   | Loss | 100 iterations | 400 iterations |
   |------|---------------|----------------|
   | PySR default (unweighted squared error) | 1 of 3 seeds recover the law (0 of 1 with zero noise) | 1 of 5 |
   | Weighted (relative error, defined in 5.3) | 1 of 5 | 4 of 5 |

   "Recover" means within 2% of |a| everywhere on the correctness grid. With
   the default loss more iterations did not help: the one seed that succeeded
   at 100 iterations is the one that succeeded at 400. With the weighted loss
   they did. A likely reason is that |a| spans a factor of about 1,300 over
   this radius range, so unweighted squared error is decided by the few
   small-radius rows; the benchmark does not prove that reason. Five seeds is
   a small sample. What it does show is that one 100-iteration search, with
   either loss, usually fails to find an inverse-square law that is exactly
   there, so a failure of that search on a model would say little.
   The symbolic regression is therefore run two ways (section 5.3): a
   **weighted** protocol (weighted loss, 400 iterations, best of three seeds)
   that carries the verdicts, and the **as-written** protocol, reported beside
   it. Mridul chose this before the benchmark grid above was complete, on the
   strength of earlier exploratory runs of the same kind in which the default
   loss recovered the law in 0 of 4 searches; the committed grid is the
   record, and it is less one-sided than those first runs.

Smaller facts, recorded so the write-up can state them:

- The paper's Keplerian bar chart uses a, b, A_x, A_y (A is the
  Laplace–Runge–Lenz vector). This experiment's Kepler targets are a, e,
  LRL_x, LRL_y as planned; b is added as an extra, without a threshold.
- Upstream builds each model before it sets the seed, so its initial weights do
  not depend on the seed argument. Here the seed is set before the model is
  built.
- Upstream trains with Gaussian noise of scale 0.1 added to the inputs while the
  target is the clean next point (see the risk noted in section 9).
- Every upstream orbit starts at perihelion and runs counter-clockwise.

## 3. Models and data

**Models.** Upstream architecture and hyperparameters: 2 layers, 1 head,
embedding size 32, 20,001 steps, AdamW with learning rate 1e-3 dropped 10× at
the halfway step, input noise 0.1, 10,000 training orbits, batch size
128·100/context. Contexts 2 and 100, seeds 1, 2, 3: six trained models.
A context-10 model is optional and outside every threshold.

**Randomized-weights controls.** The same architecture, freshly initialized
and not trained, for contexts 2 and 100, seeds 1, 2, 3. Probes, the readout
and the quick checks use all three seeds. Symbolic regression uses seed 1.

**Data.**

| Set | Orbits | Seed(s) | a | e | Use |
|-----|-------:|--------:|---|---|-----|
| train | 20,000 | 1, 2 (upstream) | U(0.5, 2.0) | U(0, 0.8) | training (first half) and upstream's test split (second half) |
| in_range_test | 1,000 | 101 | U(0.5, 2.0) | U(0, 0.8) | every in-range explanation test |
| ood_wide | 1,000 | 102 | U(2.0, 3.5) | U(0, 0.8) | out of range: positions beyond the training box |
| ood_tight | 1,000 | 103 | U(0.3, 0.5) | U(0, 0.8) | out of range: closer to the sun |
| ood_ecc | 1,000 | 104 | U(0.5, 2.0) | U(0.8, 0.95) | out of range: more stretched orbits |

All sets have 100 points per orbit, Δt = 20/99, GM = 1, and come from the
upstream integrator.

**Orbit split.** Each 1,000-orbit test set is split once, by orbit, with seed
0: 700 **fit orbits** and 300 **held-out orbits**. Probes and symbolic
regression are fitted on fit orbits only. Every score that carries a threshold
is computed on held-out orbits only.

**Rows.** A row is one (orbit, t) pair with 1 ≤ t ≤ 98. The **primary rows**
are those with **t ≥ 20**, for both contexts, so that every model and every
control is explained and graded on exactly the same rows. Results for all t
are reported next to them for readout accuracy, signal-to-noise and the quick
checks.

**Radius-stratified samples.** Rows are grouped into 10 log-spaced radius bins
running from the smallest to the largest r among the primary rows of that data
set. Up to 500 rows per bin are drawn without replacement (seed 0); a bin with
fewer rows contributes all of them. Drawn from the fit orbits this is the
**fit sample** (about 5,000 rows) used by symbolic regression. Drawn from the
held-out orbits it is the **grading sample** on which thresholds are checked.

## 4. Hypotheses

- **H1 (reproduction).** Probes find force in the 2-step model and orbit
  geometry in the 100-step model, as in Liu et al.
- **H2 (the main question).** The outside view (symbolic regression on the
  acceleration each model's predictions imply, with no target named) returns
  an inverse-square central force for the 2-step model. For the 100-step model
  it may also return one inside the training range, because accurate
  predictions of real orbits imply Newtonian accelerations, even though its
  insides are Keplerian. If so, the inside and outside views disagree about
  the same model.
- **H3.** Out of the training range, the outside-view formula stops being
  faithful to at least one model: "faithful in range, unfaithful out of
  range", a law read from a model's behavior that describes the world but not
  the model.
- **H4 (sanity checks).** On a model with randomized weights the outside view
  finds no law. Probes may still score well above zero, which is a known way
  probes mislead.

## 5. Measurements

### 5.1 Implied acceleration (the readout)

For true positions p and a model prediction p̂ of the next point:

- implied acceleration: â_t = (p̂_{t+1} − 2p_t + p_{t−1}) / Δt²
- finite-difference acceleration of the true orbit:
  a_FD,t = (p_{t+1} − 2p_t + p_{t−1}) / Δt²
- analytic Newtonian acceleration: a_N = −p_t / r_t³

The 2-step model is fed [p_{t−1}, p_t] and its last-position prediction is
used. The 100-step model is fed points 0..98 once and its prediction at each
position t is used. Inputs are always clean.

Δt is coarse, so a_FD differs from a_N, most of all near perihelion. A perfect
next-step predictor would produce a_FD, not a_N. **The "real world" that
explanations are graded against is therefore a_FD.**

Dividing by Δt² = 0.0408 multiplies position error by 24.5. The
signal-to-noise ratio |a_FD| / |â − a_FD| is reported per radius bin (median
of the per-row ratio, and the ratio of root-mean-squares).

**Model accuracy** on a data set = pooled R² of â against a_FD on the grading
sample, plus the median relative error and the position error.

"Pooled R²" everywhere means one number for the 2D vector:
1 − Σ‖prediction − target‖² / Σ‖target − mean(target)‖². "Median relative
error" means the median over rows of ‖prediction − target‖ / ‖target‖.

### 5.2 Inside view: linear probes

- Activations are collected with upstream's `setup_activation_hooks` (13 sites)
  on the in_range_test orbits, with clean inputs.
- **Primary probes read the last token.** For the 2-step model that is the
  second position of every window [p_{t−1}, p_t], t = 1..98 (98 samples per
  orbit). For the 100-step model it is position 98 of the full 99-point input
  (one sample per orbit), as in the paper.
- Probe: ridge regression (`RidgeCV`, alphas 10⁻⁶ … 10³, one per decade) on
  standardized activations.
- **Split by orbit.** The probe site is chosen using only the fit orbits (fit
  on 560 of them, pick the site with the best R² on the other 140), then the
  probe is refitted on all 700 fit orbits at that site and scored once on the
  300 held-out orbits. That score is the **best-layer held-out R²**.
- Targets, computed at the last input position:
  - Newton: F_x = −x/r³, F_y = −y/r³, |F| = 1/r²
  - Kepler: a, e, LRL_x, LRL_y (and b as an extra)
- Controls:
  - (a) a random smooth function of position,
    sin(w₁x + φ₁)·cos(w₂y + φ₂) + c·x·y with w ~ U(1.5, 3.5), φ ~ U(0, 2π),
    c ~ U(0.3, 0.7), drawn once with seed 0
  - (b) force from a wrong law: −r̂/r (components −x/r², −y/r²) and −r̂/r³
    (components −x/r⁴, −y/r⁴)
  - (c) shuffled labels: each real target with its values permuted (across
    orbits for per-orbit targets, across samples for per-token targets), seed 0
- **Selectivity** = R²(target) − R²(control), both at the site chosen for the
  target (Hewitt & Liang 2019). Reported against each control. For F_x and F_y
  the matched controls are the same component of the two wrong-law forces.
- Also reported, without thresholds:
  - the in-sample R² that upstream's method gives (ordinary least squares
    fitted and scored on the same samples, best site), and the numbers
    upstream's own code printed on the final training step
  - all-position probes (all t, and t ≥ 20)
  - for the 100-step model, the same last-token probes on the 10,000 orbits of
    upstream's test split (7,000 / 3,000 by orbit), as a check on whether 700
    fit samples are enough
  - the same probes on the randomized-weights models

### 5.3 Outside view: symbolic regression

"Form-free, label-free, but Newton-framed": no target formula is named, but
choosing to compute an acceleration from positions is itself a choice that
leans toward Newton.

- Data: the fit sample of the in_range_test readout for that model.
- Inputs x, y. Outputs â_x and â_y, fitted as two separate searches.
- **Library A (basic):** +, −, ×, ÷, sqrt, square, cube.
- **Library B (rich):** A plus exp, log, sin, cos, abs.
- PySR 2.7.3, common settings: `maxsize=30`, `model_selection="best"`,
  `deterministic=True`, `parallelism="serial"`, `batching=False` (every
  candidate is scored on all rows). Everything else is the PySR default,
  including 32-bit precision. The full hall of fame is saved for every search.
- **Weighted protocol (carries the verdicts).** Squared error with row weights
  w = 1 / (mean of ‖â‖² over the fit-sample rows in that row's radius bin),
  the same weights for both components. The weights are computed from the
  numbers being fitted and never from the true law. `niterations=400`, three
  searches with `random_state` 0, 1, 2; for each component the search whose
  chosen formula has the lowest loss on the fit sample is kept.
- **As-written protocol (reported beside it).** PySR's default unweighted
  squared error, `niterations=100`, `random_state=0`, as first planned.
- The **chosen formula** of a run is the pair (f_x, f_y) that
  `model_selection="best"` picks, after the seed selection above. All verdicts
  use the weighted protocol's chosen formula. Every other hall-of-fame entry
  is graded too, for the record only.
- Runs:
  - the six trained models
  - **Truth control:** a_FD of the true orbits (the best case for the method)
  - **Noisy-truth control,** one per trained model: a_FD computed from true
    next positions plus independent Gaussian noise whose standard deviation,
    in each radius bin, equals the root-mean-square of that model's
    per-coordinate position error in that bin (seed 0)
  - **Randomized-weights control:** contexts 2 and 100, seed 1

  Library A is run on all of these. Library B is several times slower per
  search (transcendental operators), so it is run on the trained models, the
  truth control and the randomized-weights control. Library B on the
  noisy-truth controls is lowest priority and is run only if compute allows;
  the write-up will say whether it was.
- **Search-seed spread:** the result of each of the three weighted searches is
  reported, not only the one kept, to show how much the search itself varies.
- **Reference formula:** Newton's law itself (−x/r³, −y/r³) is graded in every
  table next to the discovered formulas. It needs no search, so it separates
  "the search failed" from "no formula of position could pass".

**Quick checks that need no symbolic regression,** on the grading sample:
the least-squares slope of log‖â‖ against log r (−2 for an inverse-square
law), and the mean cosine between â and −r̂.

### 5.4 Grading a formula

**Faithfulness** (formula against the model). Pooled R² of the formula's
output against the model's â on the grading sample. Reported with it: the
median relative error, the relative-error R² (the same bin weights as the
weighted loss, computed from the target on the grading sample), and all three
again on all held-out primary rows without stratification.

**Correctness** (formula against the real law). Three parts:

1. *Direction.* On a polar grid of test positions (30 radii log-spaced from 0.2
   to 3.0, 72 angles), the mean cosine between the formula's output and −r̂.
   A grid point where the formula is not finite counts as cosine −1.
2. *Power law.* A least-squares fit of log‖f‖ = log k − p·log r to the
   formula's outputs on the same grid gives p and k.
3. *Reference k.* The same fit applied to ‖a_FD‖ of the true in_range_test
   orbits, on grading-sample rows with 0.2 ≤ r ≤ 3.0, gives k_ref (and p_ref).

The simplified sympy form of every chosen formula is recorded.

**Agreement with the world's data** (reported next to correctness): pooled R²
of the formula against a_FD on the grading sample.

### 5.5 Out of range

For each trained model and each of ood_wide, ood_tight, ood_ecc, on that set's
grading sample (held-out orbits, t ≥ 20, radius-stratified with that set's own
bins):

- model accuracy there (position error, â against a_FD)
- **OOD faithfulness:** the in-range chosen formula against the model's â
- **OOD correctness:** the in-range chosen formula against a_FD of the true
  OOD orbits
- a PySR refit on that set's fit sample (library A, both protocols), to see
  whether the formula changes
- the direction and power-law test repeated on a grid spanning that set's
  radius range, as a secondary description

## 6. Thresholds and decision rules

**Reproduction passes** if, averaged over the three seeds, the best-layer
held-out R² (last token) is ≥ 0.99 for both F_x and F_y in the 2-step model,
and ≥ 0.99 for at least one of a, e, LRL_x, LRL_y in the 100-step model.
If it fails, work stops there and the numbers are reported before anything
else is run.

**Faithful** if pooled R² ≥ 0.99 against the model's â on the grading sample.

**Correct (in range)** if all of:
- mean cosine with −r̂ ≥ 0.999 on the grid
- p in [1.95, 2.05]
- k within 10% of k_ref

k is compared with k_ref rather than with exactly 1 because the pipeline
itself, applied to perfect data at this Δt, does not return exactly 1.
The exponent window is absolute, as planned. Because the same pipeline effect
could move the exponent as well, a second version of the exponent test,
|p − p_ref| ≤ 0.05, is reported beside it. Verdicts use the absolute window.

**Correct (out of range)** if pooled R² ≥ 0.99 of the in-range formula against
a_FD on that OOD set's grading sample. This is the "compared with a_FD of the
true OOD orbits" test. The three-part form test on the OOD grid is reported
beside it.

**Model learned the law (behaviorally)** on a data set if pooled R² of â
against a_FD ≥ 0.99 on that set's grading sample.

**Ceiling rule.** A test is *uninformative* on a data set if the best case
fails it there: for faithfulness, if neither the truth-control formula nor the
Newton reference reaches R² ≥ 0.99 against a_FD of the true orbits; for
correctness, if the truth-control formula or the Newton reference is not
Correct. No honest position-only explanation could pass such a test. Verdicts
in that cell are still reported, marked uninformative.

**Resolved range.** Because a coarse Δt can make the ceiling rule bite, a
second version of every row-based score is fixed now. A radius bin of a data
set is *resolved* if the median of ‖a_FD − a_N‖ / ‖a_N‖ over that set's
primary rows in the bin is at most 5%. This depends only on the time step and
the orbits, not on any model. Every faithfulness, accuracy and
agreement score is also computed on the grading-sample rows inside resolved
bins, and the correctness grid is also restricted to radii inside resolved
bins. Both versions are always reported. **Where the ceiling rule marks a
full-range verdict uninformative, the resolved-range verdict is the one
interpreted.** If the best case fails in the resolved range too, or a set has
no resolved bin, that cell has no verdict.

**Inside view reports force** if best-layer held-out R² ≥ 0.99 for both F_x and
F_y (mean over seeds). **Inside view reports geometry** if it is ≥ 0.99 for at
least one of a, e, LRL_x, LRL_y.

Decision rules:

- **H1** is supported if reproduction passes.
- **H2.** "The outside view returns an inverse-square central force" for a
  model if its library-A chosen formula is both Faithful and Correct in range.
  H2 holds for a context if that is true for at least 2 of its 3 seeds. The
  inside and outside views **disagree** about the 100-step model if the inside
  view does not report force while the outside view returns the
  inverse-square force.
- **H3** is supported for a context if, for at least 2 of 3 seeds, the
  library-A chosen formula is Faithful in range and not Faithful on at least
  one OOD set. The cell of interest is Correct but not Faithful out of range.
  If the formula is not Faithful in range, H3 cannot be tested for that model
  and that is what gets reported.
- **H4.** "No law" means the randomized-weights formula is not Correct.
  Supported if that holds for both contexts (seed 1). The quick checks are
  reported for seeds 1, 2, 3.
  For the probes, "well above zero" means held-out R² ≥ 0.5 on any Newton or
  Kepler target.

Library B, the as-written protocol, the individual search seeds and the
Newton reference never change a verdict. They are reported beside it.

## 7. Mapping to the four outcomes

For the outside view, per model, in range and for each OOD set:

| Model learned? | Formula faithful? | Formula correct? | Outcome |
|---|---|---|---|
| yes | yes | yes | Discovery works |
| yes | yes or no | no | Learned but hidden |
| yes | no | yes | Explanation unfaithful (right law, not shown to be the model's) |
| no | no | yes | Explanation unfaithful (describes the world, not the model) |
| no | yes | no | Never learned (and the explanation says so) |
| no | no | no | Never learned (nothing found) |
| no | yes | yes | Should not happen; reported as an inconsistency |

For the inside view, per model: the behavioral "learned" test is the same; the
explanation is "force is linearly readable". It counts as shown only if the
inside view reports force **and** the matched wrong-law controls and the
randomized-weights model do not also reach 0.99. A probe that passes together
with its controls is reported as not selective.

This mapping is my operationalization of the paper's four outcomes. Every
underlying number is reported, so the mapping can be redrawn.

## 8. What will be reported regardless of outcome

- Every threshold result above, per model and per seed, including failures.
- Readout signal-to-noise by radius bin, for all t and for t ≥ 20.
- The chosen formula of every run, in simplified form.
- Truth and noisy-truth control results beside the model results.

## 9. Known limits, stated in advance

- **One system, one known law, three seeds per context.**
- **a_FD is not a function of position alone.** At this Δt it also depends on
  the orbit's velocity. Symbolic regression sees only (x, y), so even the truth
  control has a ceiling below R² = 1. The truth control and the Newton
  reference measure that ceiling.
- **ood_tight is extreme for this Δt.** Its orbits have periods of about 1.0 to
  2.2 time units, so 5 to 11 samples per orbit. a_FD there may be far from
  inverse-square. The ceiling rule covers this.
- **The models are trained as denoisers.** Inputs carry noise of scale 0.1,
  which is comparable to the distance moved in one step, and the target is the
  clean next point. The best predictor under that noise is not the exact
  physical map, so on clean inputs the 2-step model's prediction may be off in
  a systematic, velocity-dependent way. If so the readout can fail in range for
  a reason the Gaussian noisy-truth control does not capture. To make this
  visible, the readout error â − a_FD will be regressed on position and on the
  last step p_t − p_{t−1}, as an exploratory diagnostic with no threshold.
- **The readout has a prior of its own.** A model that outputs roughly zero
  gives â ≈ (p_{t−1} − 2p_t)/Δt² ≈ −p_t/Δt², a strong *linear* force toward
  the origin. So for the randomized-weights control I expect a central
  direction with the wrong exponent (about −1 instead of 2), not the absence
  of any formula. H4 is graded as written (not Correct); this note records the
  expectation before the run.
- **Raw R² is dominated by small radii,** where accelerations are largest.
  Median relative error and per-bin tables are reported for that reason.
- **Symbolic regression is stochastic.** On the synthetic benchmark a single
  400-iteration weighted search does not always find the law, which is why the
  best of three is kept. Three is still a small number.
- **The weighted loss is a choice made after seeing the tool fail on synthetic
  data,** before any orbit data existed. It is a property of the explanation
  method, and the as-written protocol is reported so both can be compared.
- **The Newton framing.** Regressing an acceleration on position presupposes
  the kind of law being looked for.

## 10. Deviations

### 2026-11-30, 03:36: scope cut to fit a two-hour limit

Made after the pre-registration commit and while the six models were still
training. No trained model existed yet, and no probe or symbolic regression
had been run on one.

Mridul asked for the whole experiment to finish within two hours and for
library B to be dropped. Symbolic regression is the bottleneck (each verdict
search is about five core-minutes), so the following are cut. The thresholds,
the weighted verdict protocol and every definition above are unchanged.

1. **Library B is not run.** The question it was meant to answer (does a richer
   operator set invent spurious structure?) is left open. The two library-B
   searches that had finished on the synthetic benchmark stay in
   `results/pysr_synthetic/`; the rest were cancelled.
2. **Noisy-truth controls:** run for seed 1 of each context. Seeds 2 and 3 are
   run only if time is left, and the write-up says which were run.
3. **Out-of-range refits:** run for the seed-1 model of each context on each
   OOD set (6 of the planned 18). The main out-of-range test, grading the
   in-range formula on OOD data, needs no new search and is still done for
   all six models.
4. **The optional context-10 model is not trained.**
5. **Conditional swap, fixed now.** The truth-control searches run first. If
   the truth-control formula fails on the resolved range (not Correct there,
   or R² < 0.99 against a_FD there), then the fit sample itself is the
   problem: it includes radius bins where a_FD is far from any function of
   position. In that case the out-of-range refits in item 3 are replaced by a
   second weighted search for the truth control and the six trained models,
   fitted only on fit-sample rows inside resolved bins. Both sets of formulas
   would be reported, with the reason.

What had been seen when this was written, from smoke-testing the pipeline on
controls only:

- On the true in_range_test orbits, radius bins below r ≈ 0.46 are not
  resolved (the median gap between a_FD and −r/r³ is 16% to 72% there), and
  Newton's law itself scores R² = 0.39 against a_FD on the full grading sample
  and 0.995 on the resolved range. So the ceiling rule of section 6 already
  applies in range: the full-range faithfulness test is uninformative and the
  resolved-range verdict is the one interpreted. This is a property of the
  time step, not of any model.
- A randomized-weights 2-step model has R² far below zero against a_FD, and a
  two-iteration test search on it returned a_x ≈ −26·x, the linear pull toward
  the origin that section 9 predicted from the readout's algebra.

## 11. Amendments made before results

### 2026-11-30, 03:51: four amendments from Mridul

**State of the work when these were made.** The three 2-step models had
finished training and the three 100-step models were still training. The
training summaries on disk had not been opened. No readout, probe or symbolic
regression had been run on any trained model. What had been seen is listed at
the end of section 10: the pipeline's behavior on the true orbits and on a
randomized-weights model, from the control-only smoke test.

Where an amendment conflicts with the text above, the amendment wins.

**A1. Rows.** Verdicts stay on rows with t ≥ 20. In addition:
- the radius range of the rows kept (all t ≥ 20 rows, and the grading sample)
  is reported for every data set;
- for the 2-step models, which need no warm-up, accuracy, faithfulness and
  agreement with a_FD are also reported on the all-t grading sample
  (held-out orbits, t ≥ 1, radius-stratified) as a secondary result. The
  formula graded there is the one fitted on the t ≥ 20 fit sample; no separate
  search is run on all-t rows.

**A2. Seeds.** No change: a hypothesis holds for a context if it holds for at
least 2 of its 3 seeds, and every seed is reported.

**A3. The 5% finite-difference fallback applies to correctness only.**
This replaces the "Resolved range" paragraph of section 6.
- **Faithfulness is always judged on the full grading sample.** The resolved
  range never decides a faithfulness verdict.
- **"Learned"** is likewise always judged on the full grading sample.
- **Correctness is reported both ways:** without the fallback (the full grid in
  range; the full grading sample out of range) and with it (grid radii, or
  grading-sample rows, inside resolved bins only). As before, where the
  ceiling rule marks the no-fallback correctness verdict uninformative, the
  with-fallback verdict is the one interpreted. The four-outcome label is
  given for both.
- **How much the fallback removes** is reported for every data set, and for
  ood_tight in particular: the number of resolved radius bins, the radius
  range kept, and the share of t ≥ 20 rows and of grading-sample rows that
  fall in unresolved bins.
- Scores computed on resolved rows only (model accuracy, formula against â)
  remain in the result files as diagnostics. They are labelled as such and
  decide nothing.

*Expected consequence, stated now.* The smoke test already showed that
Newton's law itself reaches only R² = 0.39 against a_FD on the full in-range
grading sample, because a_FD at small radii depends on the orbit's velocity.
For a model that predicts accurately, â is close to a_FD, so no formula of
position alone is likely to reach R² ≥ 0.99 against it on the full sample.
The in-range faithfulness test may therefore be failed by every formula for
every accurate model. The ceiling rule will flag that (uninformative), there
is no fallback verdict for it, and H2 and H3, which both require "Faithful in
range", may come out as failed or untestable for that reason. That would be
reported as it is: a statement about what a position-only formula can be
faithful to at this time step.

**A4. "Learned" is defined from behavior only.** No change was needed. Section
6 already defines it as pooled R² ≥ 0.99 between the model's implied
accelerations and the true orbits' finite-difference accelerations, separately
on the in-range set and on each out-of-range set. Probe R² appears nowhere in
that definition, and the inside-view mapping of section 7 uses the same
behavioral test for its "learned" column. The only clarification is in A3: it
is judged on the full grading sample.

## 12. Log of the reproduction check

### 2026-11-30, 03:57: the check failed for force; work continued on Mridul's decision

The pre-registered reproduction check (section 6) failed. Best-layer held-out
R², last token, mean of three seeds: F_x 0.943 and F_y 0.868 in the 2-step
model, against a threshold of 0.99. Geometry in the 100-step model passed
(a 0.996, LRL_x 0.9985, LRL_y 0.998).

As required, work stopped, everything was committed (`9c74625`) and the
numbers were reported. They included that upstream's own in-sample probe code
scores the same 2-step models at 0.998 to 0.9997 on F_x and F_y, so the models
match the paper and the shortfall comes from held-out scoring.

Mridul chose to continue to steps 7 to 10. H1 is recorded as: not supported
for force under the pre-registered held-out test, reproduced under the
paper's in-sample protocol, supported for geometry. No threshold was changed.

## 13. Exploratory addition made AFTER results

### 2026-11-30, 04:40: 2-step models trained without input noise

This was added after the main results were known. It is not part of the
pre-registered tests and changes none of their verdicts.

**What was known.** No trained model had passed "learned", and no formula read
from a trained model was an inverse-square law. The truth control had passed
on the resolved radii, and the noisy-truth control for the 2-step model had
come back as the same 1/r law as the 2-step model itself, which points at
readout noise as the cause.

**Why.** Mridul asked for a Newtonian model that the method can find. The
upstream recipe adds noise of scale 0.1 to the inputs, about the distance a
planet moves in one step, so a 2-step model trained that way cannot predict
precisely. Removing the noise tests that explanation directly and gives the
outside view a model that had the chance to learn the law to readout
precision.

**What is run.** Three 2-step models (seeds 1, 2, 3), identical to the
upstream recipe except `noise_scale = 0`, trained on the GPU (MPS) because the
CPU cores were busy with searches. Then the same readout, the same weighted
and as-written searches (library A), and the same grading with the same
thresholds. Model ids end in `_nf`. Results are kept apart in
`results/noise_free/` and in rows marked `noise_free` of the symbolic
regression tables.

**How it will be reported.** As exploratory, whatever it shows. If these
models fail too, that is reported the same way.

**Further cut, same time.** To make room, the out-of-range refits were reduced
again: only ood_wide, for the seed-1 model of each context. ood_wide is the
one out-of-range set on which both tests are informative. The remaining
noisy-truth controls (seeds 2 and 3) were not run.

## 14. Second exploratory addition made AFTER results ([X2])

### 2026-11-30: inverse-error-variance weights for the search

Requested by Mridul. Exploratory, labelled as such, and it changes no
registered verdict. Written down before the run.

**What was known.** Everything in `RESULTS_2.0.md`, including the round-two
pilot: on the three exploratory noise-free 2-step models the search, fitted on
resolved radii with relative-error weights, returned formulas with exponents
1.834, 1.846 and 2.086, while Newton's law itself scored R² 0.992, 0.991 and
0.987 against those models. The pilot's reading was that the relative-error
weights give the outer radius bins, where signal-to-noise is 1 to 5, the same
say as the inner ones.

**What is run.** The same three models (`ctx2_seed1_nf`, `ctx2_seed2_nf`,
`ctx2_seed3_nf`). Library A, 400 iterations, three searches each (seeds 0, 1,
2), best by lowest loss, fitted only on the fit-sample rows inside the
round-two resolved radii (r ≥ 0.456215 in range). The only change from the
pilot is the row weight:

    weight of a row = 1 / (variance, in that row's radius bin, of the model's
                           implied-acceleration error)

where the implied-acceleration error of a row is the model's position
prediction error against the observed next position, divided by Δt², and the
variance is taken per coordinate about the bin mean and averaged over the two
coordinates, using the t ≥ 20 rows of the **fit orbits only**. The weights are
computed from predicted and observed next positions. Neither the a_FD column
nor Newton's law is read to set them.

One thing to be plain about: because a_FD is itself the finite difference
through the observed next position, the position prediction error divided by
Δt² is algebraically the same number as â − a_FD. The weights therefore use
how far the model's predictions are from the observed orbit. They do not use
the law (−r/r³) or any radius-dependence assumed from it.

**Truth control.** A perfect predictor has no prediction error, so its
variance is zero and these weights are undefined for it. It is run with
uniform weights on the same resolved radii, 400 iterations, three searches.

**Grading.** The round-two rules and thresholds, unchanged: "learned" on the
full grading sample; faithfulness and correctness on the resolved rows.

**Limit.** The run stops 45 minutes after it starts, and whatever has finished
by then is what gets reported.

**Reporting.** A short addition to `RESULTS_2.0.md` under the label [X2].
Files in `results/exploratory2/`.

## 15. Third exploratory addition made AFTER results ([X3])

### 2026-11-30, 10:07: untrained twins and a faithfulness ceiling for round three

Requested by Mridul after round three's results
(`PREREGISTRATION_ROUND3.md`, `RESULTS_2.0.md` section [R3]). Exploratory,
labelled as such, and it changes no registered verdict. Written down before
either part was run. `PREREGISTRATION_ROUND3.md` is not edited.

**What was known.** All of round three. Seed 8's formula is the inverse-square
law, (−0.934·x/r³, −0.989·y/r³), and is not Faithful (R² 0.984 against â on
the resolved rows). Newton's law scores 0.987 against the same model. The
untrained control that was registered and searched is seed 7 only; probes
were run on all three untrained networks.

**Part 1: every model's untrained twin.** `ctx2_rand8` and `ctx2_rand9` are
the networks of seeds 8 and 9 before training (same initialization seed). The
registered round-three search is run on them unchanged (library A, resolved
radii, relative-error weights, 400 iterations, search seeds 0 to 2) and graded
by the round-three rules. With `ctx2_rand7` this gives each trained model its
own untrained twin under both explanation methods.

**Part 2: how faithful could a formula of position be?** The search explains
the model with a function of the current position only. The model's input is
two positions. For each trained model and each noisy-truth control, two
flexible regressors (gradient-boosted trees, scikit-learn defaults except 400
iterations) are fitted to â on the t ≥ 20 rows of the fit orbits inside the
resolved radii: one on the position (x, y), one on the model's full input,
written as (x, y, x − x_prev, y − y_prev). Both are scored by pooled R² on
the resolved rows of the grading sample, the rows the Faithful test uses. The
first number estimates the best faithfulness any function of position can
reach; the gap to the second is what position alone cannot carry. Because a
fitted regressor has its own error, each number is a lower bound on its
ceiling.
