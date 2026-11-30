# Results 2.0: the orbit XAI experiment (draft for Section 5)

This is the version to adapt for the paper. It is shorter than
[`RESULTS.md`](RESULTS.md), organised around what the experiment showed, and
adds three things that file does not have: where each model-and-method pairing
sits on the paper's Table 2, a plain statement of what is solid, weak and
lost, and what the results mean for citing Liu et al. as an example.

`RESULTS.md` remains the full record up to the [X2] run. Every number here
comes from the files in `results/`. Round three [R3] was added later the same
day and is reported in this file only.

**Six kinds of evidence, labelled throughout.**

| Label | What it is | Weight |
|---|---|---|
| **[R1]** | Round one: pre-registered before any model existed ([`PREREGISTRATION.md`](PREREGISTRATION.md)). The main result. | Confirmatory |
| **[X]** | Exploratory: three 2-step models trained without input noise, added after round one's results were known. | Suggestive only |
| **[P]** | Round-two pilot: a second test was pre-registered ([`PREREGISTRATION_ROUND2.md`](PREREGISTRATION_ROUND2.md)), piloted on the exploratory models, and dropped under its own go rule. No round-two model was trained. | Suggestive only |
| **[X2]** | Second exploratory run, after everything above was known: the same noise-free models, with the search weighted by each model's own error variance (`PREREGISTRATION.md`, section 14). | Suggestive only |
| **[R3]** | Round three: pre-registered before any of its models was trained ([`PREREGISTRATION_ROUND3.md`](PREREGISTRATION_ROUND3.md)). Orbits twice the size, 200 snapshots, 2-step models without input noise, seeds 7 to 9. | Confirmatory for those seeds; the design was chosen after seeing everything above |
| **[X3]** | Third exploratory run, after round three's results: the untrained twins of the round-three models, and an estimate of how faithful any formula of position could be (`PREREGISTRATION.md`, section 15). | Suggestive only |

## The result in one paragraph

We held each trained model fixed and changed only the explanation method. No
model trained by the upstream recipe landed in "Discovery works". Linear
probes, the method that found the result in Liu et al., do not single out the
inverse-square law: a force law that does not exist is decoded better than the
one that does, and an untrained network scores as high on orbit geometry as a
trained one. Symbolic regression on what the models predict returns no
inverse-square law either, and a control shows that this is the fault of the
measurement, not necessarily of the models. When the training noise is
removed, the 2-step model does follow the law (R² 0.99), and the search still
does not return it. A third, registered round made every orbit twice the size
so that the finite-difference error would go away. It did go away from the
instrument, all three new models followed the law, and the outcome was still
"Learned but hidden": one seed's search returned the inverse-square law and
could not be shown to be the model's, and two returned other formulas. So the
experiment did not demonstrate discovery. It located where discovery fails, at
the explanation stage and at a stage the two-stage framework does not name:
the measurement both grades depend on.

## 5.1 Setup

**System.** A planet around a fixed sun in 2D, GM = 1. Orbits come from the
generator of Liu et al. (2026): 100 points per orbit, starting at perihelion.
Saved points are Δt = 20/99 ≈ 0.202 apart. (The upstream code samples with an
end-point-inclusive `linspace`, so the spacing is not the nominal 0.2.)

**Models.** Upstream's transformer (2 layers, 1 head, width 32, about 26,000
parameters), trained by upstream's own loop for 20,001 steps to predict the
next point, with Gaussian noise of scale 0.1 added to the inputs. Context
lengths 2 and 100, three seeds each. Six untrained copies serve as controls.

**Data.**

| Set | Orbits | a | e | Radii of rows used | Use |
|---|---:|---|---|---|---|
| train (upstream) | 20,000 | 0.5–2.0 | 0–0.8 | 0.10–3.57 | training |
| in_range_test | 1,000 | 0.5–2.0 | 0–0.8 | 0.12–3.49 | all in-range tests |
| ood_wide | 1,000 | 2.0–3.5 | 0–0.8 | 0.44–6.16 | beyond the training box |
| ood_tight | 1,000 | 0.3–0.5 | 0–0.8 | 0.07–0.89 | closer to the sun |
| ood_ecc | 1,000 | 0.5–2.0 | 0.8–0.95 | 0.04–3.85 | more stretched orbits |

Each test set is split once by orbit: 700 orbits to fit explanations, 300
held-out orbits to grade them. Verdicts use rows with t ≥ 20 so both contexts
are graded on identical rows.

**These are the paper's models.** Upstream's own probe code, run on the final
training step, reports R² 0.998 to 1.000 for force in the 2-step models and
0.997 to 0.998 for the semi-major axis in the 100-step models, matching the
paper.

## 5.2 Explanation methods

**Inside view: linear probes.** Activations at the last input token, 13 sites.
A ridge probe is fitted on 700 orbits and scored on 300 others; the site is
chosen on a validation split inside the fit orbits. Targets: force
(F_x, F_y, |F|) and orbit geometry (a, e, and the Laplace–Runge–Lenz vector).
Controls: forces from two wrong laws (1/r and 1/r³), a random smooth function
of position, shuffled labels, and the same probes on untrained networks.

**Outside view: symbolic regression on implied accelerations.** From the two
latest true positions and the model's predicted next position, the
acceleration the prediction implies is
â_t = (p̂_{t+1} − 2p_t + p_{t−1}) / Δt². PySR then searches for
â_x = f_x(x, y) and â_y = f_y(x, y) from +, −, ×, ÷, sqrt, square, cube. No
target formula is named. This is form-free and label-free but Newton-framed:
computing an acceleration from positions already presupposes the kind of law
being sought.

**Two search protocols.** The *as-written* protocol is the one first planned:
PySR's default loss, 100 iterations, one search. The *weighted* protocol
carries the verdicts: squared error weighted so every radius bin counts
equally in relative terms, 400 iterations, best of three searches. It was
adopted before any orbit existed, after a synthetic test in which the default
loss recovered an exact −x/r³ for 1 of 5 search seeds and the weighted loss
for 4 of 5 (`results/pysr_synthetic/`).

**Controls for the outside view,** through the same pipeline: the true orbits
themselves (*truth control*); true next positions plus noise matched to a
model's position error (*noisy truth*); an untrained model
(*randomized weights*); and Newton's law graded like any discovered formula.

## 5.3 Grading

Every explanation is graded against the model and against the world.

- **The world is a_FD:** the same finite difference applied to the true next
  position. A perfect predictor returns a_FD, not the analytic −r/r³.
- **Learned** (behavior only; no probe enters it): R² ≥ 0.99 between â and
  a_FD.
- **Faithful:** R² ≥ 0.99 between the formula and the model's â.
- **Correct,** in range: the formula points along −r̂ (mean cosine ≥ 0.999),
  falls as r^−p with p in [1.95, 2.05], and has strength k within 10% of the
  value fitted to a_FD. Out of range: R² ≥ 0.99 between the in-range formula
  and a_FD of the out-of-range orbits.
- A hypothesis holds for a context if it holds for 2 of its 3 seeds.

**Two limits of the measurement, both found by the controls.**

1. *The time step.* Inside r ≈ 0.46 the finite difference is not the law and
   depends on velocity, which a formula of position cannot follow. On the
   in-range grading sample Newton's law itself scores only R² 0.39 against
   a_FD on all radii, and 0.995 on the radii where the time step resolves the
   law (a_FD within 5% of −r/r³).
2. *The amplification.* Dividing by Δt² multiplies position error by 24.5.

| Set | Radii the time step resolves | Share of grading sample outside them |
|---|---|---:|
| in_range_test | r ≥ 0.46 | 18.7% |
| ood_wide | r ≥ 0.57 | 0.1% |
| ood_tight | r ≥ 0.41 | 58.9% |
| ood_ecc | r ≥ 0.61 | 43.5% |

Under the amended pre-registration, this 5% rule is applied to correctness
only and reported both ways; "learned" and "faithful" use all radii. A test is
marked *uninformative* on a set when the best case (the truth control or
Newton's law) fails it there.

## 5.4 Results

### The inside view is not selective [R1]

Best-layer held-out R², mean of three seeds (range over seeds):

| Model | F_x | F_y | a | LRL_x |
|---|---|---|---|---|
| 2-step, trained | 0.943 (0.914–0.982) | 0.868 (0.788–0.941) | 0.876 | 0.956 |
| 100-step, trained | 0.816 (0.783–0.871) | 0.768 (0.695–0.845) | 0.996 | 0.999 |
| 2-step, untrained | 0.821 | 0.799 | 0.914 | 0.985 |
| 100-step, untrained | 0.743 | 0.600 | 0.992 | 0.997 |

- **The reproduction check failed for force.** The registered bar was 0.99 for
  F_x and F_y in the 2-step model; held out they reach 0.943 and 0.868.
  Geometry in the 100-step model passes (a 0.996). The direction of the
  paper's finding holds (force reads better from the 2-step model, geometry
  from the 100-step model); its size does not.
- **The gap is the scoring protocol.** For the 2-step models, F_x is 0.998 to
  0.999 under upstream's in-sample protocol on 1,000 windows, 0.970 to 0.985
  in-sample on 98,000 windows, and 0.914 to 0.982 held out by orbit.
- **A wrong law decodes better than the right one.** At the same site, the
  1/r force scores 0.997 against 0.943 for the true 1/r² force (F_x, 2-step),
  in every model and every seed. Selectivity against that control is negative:
  −0.05 and −0.12 for F_x and F_y in the 2-step models, −0.16 and −0.19 in the
  100-step models. A smoother function of position is easier to read out, so
  this says the probe is reading position, not that the model holds a 1/r law.
- **Untrained networks score high.** An untrained 100-step network gives
  a = 0.992 against 0.996 for the trained one. The "Keplerian" reading cannot
  be told apart from what a random network gives when handed 99 points of an
  orbit.

### Behaviorally, no upstream-recipe model learned the law to the bar [R1]

R²(â, a_FD) on the grading sample; the bar is 0.99:

| Model | in range | ood_wide | ood_tight | ood_ecc |
|---|---:|---:|---:|---:|
| 2-step (3 seeds) | 0.45, 0.45, 0.47 | about −1350 | 0.68–0.69 | 0.25–0.31 |
| 100-step (3 seeds) | 0.968, 0.968, 0.965 | about −2300 | 0.87–0.97 | 0.85–0.87 |

The 2-step models, the ones the probes call Newtonian, are far from the bar.
Their median position error is 0.067, which after amplification is 1.7 times
the acceleration being measured. The readout's signal falls below its noise
beyond r ≈ 0.7 for the 2-step models and r ≈ 1.8 for the 100-step models
(figure 5). Beyond the training box both contexts collapse: the implied
acceleration grows with radius (figure 3).

### The outside view works on perfect data and not on these models [R1]

Weighted search, in range. Cosine, p and k on the radii the time step
resolves:

| Subject | a_x found | Learned | R²(formula, â) | Cosine | p | k | Correct |
|---|---|---|---:|---:|---:|---:|---|
| truth control | −x / (r³ + 0.0076) | yes | 0.896 | 1.000 | 1.972 | 0.987 | **yes** |
| 2-step, seed 1 | −1.208·x / r² | no | 0.440 | 1.000 | 1.000 | 1.218 | no |
| 2-step, seed 2 | −x / (r² − 0.0116) | no | 0.412 | 0.994 | 1.010 | 1.200 | no |
| 2-step, seed 3 | −x / (0.744·x² + y²) | no | 0.438 | 0.999 | 1.009 | 1.125 | no |
| 100-step, seed 1 | −x / (r² + 0.243)³ | no | 0.877 | 0.728 | 2.036 | 0.799 | no |
| 100-step, seed 2 | −0.145·x − 0.823·x / (r² + 0.084)² | no | 0.879 | 0.999 | 1.278 | 1.115 | no |
| 100-step, seed 3 | −0.189·x − 0.806·x / (r² + 0.083)² | no | 0.873 | 0.982 | 1.030 | 1.266 | no |
| noisy truth, 2-step error level | −1.395·x / r² | no | 0.434 | 0.994 | 1.010 | 1.207 | no |
| noisy truth, 100-step error level | −x / (r⁴ + 0.036) | no | 0.706 | 0.943 | 1.706 | 1.046 | no |
| untrained 2-step | −24.24·x − … | no | 0.993 | 0.991 | −0.878 | 27.5 | no |
| untrained 100-step | −26.71·x + … | no | 0.984 | 0.990 | −0.946 | 27.0 | no |

- **The method finds the law when the law is there.** From the true orbits it
  returns a softened inverse-square central force, Correct on the resolved
  radii.
- **For the models it does not.** The 2-step models read out as a central force
  that falls as 1/r, in all three seeds and all nine searches. The 100-step
  models give steeper forms with a weak linear term and no consistent
  exponent. The hypothesis that the outside view returns an inverse-square law
  (H2) is not supported, and the predicted disagreement between the inside and
  outside views of the 100-step model did not occur.
- **The noisy-truth control fails the same way.** A predictor that follows
  Newton's law exactly, given the 2-step model's position error, reads out
  with exponent 1.01 and strength 1.21. The 2-step model reads out with 1.00
  and 1.22. So this experiment cannot tell "the model did not learn the law"
  from "it learned it and the readout lost it". The 1/r form is what the
  search settles on when most radius bins are noise.
- **The faithfulness test could not be passed in range.** On all radii the best
  case reaches 0.90, so every in-range faithfulness verdict is "no" and
  uninformative. H3, which needs a formula that is faithful in range, could
  not be tested as registered.
- **The search as first planned fails on perfect data.** It returns
  −2.26·x/r², an exponent of 1.0, for the true orbits and an exponent-1 form
  for every other subject. Its failure on a model would have meant nothing.
- **An untrained network reads out as a clean law.** A model that outputs
  roughly nothing implies â ≈ −p/Δt², a linear pull toward the origin of
  strength 1/Δt² = 24.5. The formula is faithful to the untrained 2-step model
  (0.993, above the bar) and central (cosine 0.99). Only the exponent test,
  which uses the known law, rejects it.

### Out of range, the in-range formulas describe neither model nor world well [R1]

- **ood_wide is the clean case:** the time step resolves the law almost
  everywhere and both tests are informative. The truth-control formula
  transfers perfectly (R² 0.999 against the true orbits). Every model formula
  scores about zero against its own model there (−0.002 to 0.057) and no
  better than 0.58 against the world.
- **Refitted on its own out-of-range behavior, a model gets a different law.**
  For the 2-step model, seed 1, on ood_wide the refit is a polynomial that
  grows with radius: faithful to the model (0.97) and nothing like gravity
  (R² below −1000 against the true orbits).
- **"Correct but unfaithful" appeared once, weakly:** the 100-step seed-1
  formula scores 0.992 against the true ood_tight orbits and 0.73 against the
  model, on a radius range so narrow (0.41 to 0.89) that the test is weak.

### Without training noise, the 2-step model follows the law, and it stays hidden [X]

Added after round one's results, to test the reading that training noise is
what defeats the readout. Same architecture, data, readout and grading;
`noise_scale = 0`; three seeds.

| 2-step model | Median position error | R²(â, a_FD) in range | Learned |
|---|---:|---:|---|
| upstream recipe, 3 seeds | 0.067 | 0.45, 0.45, 0.47 | no |
| no input noise, 3 seeds | 0.002–0.004 | **0.999, 0.998, 0.993** | **yes** |

Weighted search on these models (all-radii fit, as in round one):

| Model | a_x found | Cosine | p (1.95–2.05) | k | Correct | Outcome |
|---|---|---:|---:|---:|---|---|
| no noise, seed 1 | −x / (r³ + 0.0075) | 0.999 | 1.947 | 1.024 | no | Learned but hidden |
| no noise, seed 2 | −x / (r³ + 0.0075) | 0.995 | 1.948 | 0.970 | no | Learned but hidden |
| no noise, seed 3 | −1.241·x / (r² + 0.125)² − 0.039·y | 0.953 | 2.219 | 0.974 | no | Learned but hidden |

- For seeds 1 and 2 the x-component is the truth control's formula to three
  digits, and the exponent misses the registered window by 0.003 and 0.002.
  By the thresholds as registered none is Correct. No threshold was moved.
- **Out of range, one seed shows H3's pattern cleanly.** On ood_wide, seed 1's
  in-range formula scores 0.996 against the true orbits and 0.001 against the
  model, which abandons the law outside its training box. That is "Explanation
  unfaithful": the formula keeps describing the world after the model has
  stopped following it.
- **The probes improve and stay unselective.** Held-out F_x is 0.935, 0.993,
  0.991 and F_y 0.943, 0.983, 0.983. The 1/r control still scores higher
  (0.996 to 1.000).

### A second registered test was piloted and dropped [P]

Round two would have trained fresh noise-free models (seeds 4 to 6) and fitted
the search, and graded faithfulness, only on the radii the time step
resolves. Its pre-registration fixed a go rule: go only if the truth control
passes and at least one exploratory model lands in "Discovery works".

| Pilot subject | a_x found | Learned | Faithful (R²) | p | Correct | Outcome |
|---|---|---|---|---:|---|---|
| truth control | −0.9992·x / r³ | yes | yes (0.995) | 1.998 | yes | **Discovery works** |
| no noise, seed 1 | x·(0.062 − 0.853 / (r² − 0.147)) | yes | no (0.982) | 1.834 | no | Learned but hidden |
| no noise, seed 2 | (rational form) | yes | yes (0.992) | 1.846 | no | Learned but hidden |
| no noise, seed 3 | −1.508·x / (r² + 0.21)² − 0.039·y | yes | no (0.983) | 2.086 | no | Learned but hidden |

The first condition was met and the second was not, so round two was not run.

- **The instrument is fixed on perfect data.** Fitted only where the time step
  resolves the law, the search returns Newton's law itself with no softening
  term, in all three searches, and it is Faithful and Correct on all four
  data sets. Under these rules "Discovery works" is reachable.
- **The models' formulas moved away from Newton.** Exponents went from 1.947
  and 1.948 to 1.834 and 1.846. The radii that were removed are where these
  models' signal-to-noise is highest (roughly 20 to 75); in the outer bins
  that remained it is 1 to 5.
- **The law is in the behavior and the search does not return it.** Newton's
  law itself scores R² 0.992 and 0.991 against seeds 1 and 2 on the resolved
  rows. Had the search returned it, both would be "Discovery works". The
  search's loss weighs every radius bin equally, and in the outer bins a
  position bias of about 0.25% is as large as gravity; formulas that fit that
  bias beat Newton's law slightly on the search's own loss.

So "Learned but hidden" was found twice, under two search protocols, with a
cause that belongs to the explanation method. A third weighting follows.

### Weighting by the model's own error does not surface the law either [X2]

Exploratory, run after everything above was known, and it changes no
registered verdict. The pilot suggested that relative-error weights give the
noisy outer radii too much say. This run replaces them with a
statistically motivated weight and changes nothing else: same three
noise-free models, library A, 400 iterations, best of three searches, fitted
on the resolved radii, graded by the round-two rules.

**The weights.** Each row is weighted by 1 / (variance, in its radius bin, of
the model's implied-acceleration error), where that error is the model's
position prediction error against the observed next position, divided by
Δt², taken over the fit orbits only. Newton's law is not used. (That error is
algebraically â − a_FD, since a_FD is built from the observed next position.)
The truth control has no prediction error, so it is run with uniform weights.
These weights turn out nearly flat: 0.15 to 1.9 across the resolved bins,
against 0.01 to 3.3 for the pilot's relative-error weights.

| Subject | Weights | Faithful (R²) | Cosine | p (1.95–2.05) | k | Correct | Outcome | p in the pilot |
|---|---|---|---:|---:|---:|---|---|---:|
| truth control | uniform | yes (0.995) | 0.997 | 2.037 | 0.985 | **no** | best case fails | 1.998 (Correct) |
| no noise, seed 1 | error variance | yes (0.992) | 1.000 | 2.118 | 0.985 | no | Learned but hidden | 1.834 |
| no noise, seed 2 | error variance | yes (0.991) | 0.999 | 2.072 | 0.986 | no | Learned but hidden | 1.846 |
| no noise, seed 3 | error variance | no (0.989) | 0.948 | 2.107 | 0.954 | no | Learned but hidden | 2.086 |

All 24 searches finished in 12 minutes; the 45-minute limit cut nothing.

- **The outcome does not change.** All three models are Learned and none of
  their formulas is Correct. Two are now Faithful. The exponents overshoot
  (2.07 to 2.12) where under relative-error weights they undershot.
- **Uniform weights break the instrument that relative-error weights had
  fixed.** On the true orbits the search returns rational forms such as
  −y / (0.442·(r² + 0.644)² − 0.226), not Newton's law, and fails the
  direction test (0.997 against 0.999). By the ceiling rule the correctness
  test is therefore uninformative in this run.
- **Here the failure is in the search, not in the loss.** Under the weights
  each search actually used, Newton's law has a *lower* loss than the formula
  the search returned, in 6 of 8 components (diagnostic computed after seeing
  the results; Newton's law is used only to diagnose):

  | Subject | Component | Loss of the returned formula | Loss of Newton's law | Newton's law is the better fit |
  |---|---|---:|---:|---|
  | truth control | a_x | 0.00657 | 0.00641 | yes |
  | truth control | a_y | 0.00554 | 0.00519 | yes |
  | no noise, seed 1 | a_x | 0.00519 | 0.00470 | yes |
  | no noise, seed 1 | a_y | 0.00459 | 0.00431 | yes |
  | no noise, seed 2 | a_x | 0.00539 | 0.00479 | yes |
  | no noise, seed 2 | a_y | 0.00402 | 0.00402 | the search returned it: −0.9998·y / r³ |
  | no noise, seed 3 | a_x | 0.00560 | 0.00978 | no |
  | no noise, seed 3 | a_y | 0.00588 | 0.00556 | yes |

  The search stopped at formulas that are both worse and more complicated than
  the law. One search of 24 found the law exactly.
- **Why, most likely.** With nearly flat weights the loss is again decided by
  the inner radii, where accelerations are largest, as with PySR's default
  loss. The synthetic benchmark had already shown that under such a loss a
  400-iteration search finds an exact inverse-square law for 1 seed in 5.
  Relative-error weights make the law easier to *find* (4 in 5) and, on a
  model with a small bias at large radii, harder to *prefer*.
- **So the law can be hidden in two different ways.** With relative-error
  weights the loss itself prefers another formula [P]. With error-variance
  weights the loss prefers the law and the search does not reach it [X2].
  Both are properties of the explanation method. Neither is a property of
  the model, which follows the law at R² 0.99 in all cases.
- The returned rational forms have poles inside r < 0.46. They mean nothing
  outside the radii they were fitted on.

Files: `results/exploratory2/` (formulas, verdicts, the weights per bin, and
the loss diagnostic).

### Larger orbits remove the finite-difference error, and the law stays hidden [R3]

Registered before any of its models was trained. The idea was Mridul's: make
every orbit larger, so that the same snapshot spacing samples it more finely
and the finite-difference error goes away at its source, instead of being
worked around with a radius cutoff.

**What changed.** Semi-major axis 1 to 4 (upstream: 0.5 to 2) and 200
snapshots per orbit at the same spacing (Δt = 40/199), so each orbit is
followed for twice as long. The models are 2-step, trained without input
noise for 60,001 steps (three times as many), seeds 7, 8, 9. The search and
the grading rules are round two's, unchanged. There is no 100-step model in
this round.

**What was known beforehand.** A scan of true orbits
(`results/round3/design_scan.csv`) showed both sides of the trade. With
spacing Δt the finite-difference error scales as Δt²/r³ and the acceleration
signal in the positions as Δt²/r². Doubling the orbits takes the share of rows
whose a_FD is within 5% of Newton's law from 94.2% to 99.2%, and it tightens
the position error a model may have by about 12 times. Twice the size was
chosen as the largest size at which that precision looked reachable.

**The instrument is fixed.** On the new data the truth control returns
a = (−x / (r³ + 0.0022), −y / (r³ + 0.0014)): Faithful (R² 0.999) and Correct
(exponent 1.998), with all three search seeds Correct. Newton's law matches
a_FD at 0.999 on the resolved rows (0.995 before). The resolved-radius cutoff
now removes 0.7% of the rows (3.0% before) and 11% of the radius-balanced
grading sample (19% before). This was the registered go rule, and it was met.

**The models learned.** Clean test MSE 2.5e-6, 4.3e-6, 7.0e-6. R² of â against
a_FD on the full grading sample: **0.995, 0.992, 0.994**. All three pass the
0.99 bar, so R3-H0 holds.

**The formulas, in range** (Faithful and Correct are graded on the resolved
rows, r ≥ 0.62):

| Subject | Learned | Faithful (R² against â) | Direction | Exponent p | Strength k | Correct | Outcome |
|---|---|---|---:|---:|---:|---|---|
| truth control | n/a | yes (0.999) | 1.000 | 1.998 | 0.998 | yes | Discovery works |
| seed 7 | yes (0.995) | no (0.972) | 0.971 | 1.705 | 0.907 | no | Learned but hidden |
| seed 8 | yes (0.992) | no (0.984) | 1.000 | 2.000 | 0.961 | yes | Explanation unfaithful (right law, not shown to be the model's) |
| seed 9 | yes (0.994) | no (0.910) | 0.554 | 2.402 | 0.840 | no | Learned but hidden |
| untrained, seed 7 | no | yes (0.999) | 0.982 | −0.97 | 25.2 | no | Never learned |

By the 2-of-3 rule the outcome is **Learned but hidden**. R3-H2 (Discovery
works) is not supported.

- **Seed 8 returned the law.** Its formula is (−0.934·x/r³, −0.989·y/r³), an
  exact inverse-square form in both components with the strength 4% low. This
  is the first time in the experiment that a search on a trained model's
  predictions returned the law in both components. It fails only the
  faithfulness bar, 0.984 against 0.99.
- **Seeds 7 and 9 returned other formulas.** Seed 7 got softened rational
  forms with small linear terms. Seed 9 got
  a_x = 0.010·x − 1.002·x / (x² + 0.976·y²)², with a different form for a_y.
  Beyond r ≈ 3.5 its small linear terms outweigh its attractive term and the
  formula points away from the sun, which is why its direction score is 0.55.

**Why it stayed hidden: the two errors traded places.** Figure 6 shows it. At
a given radius nothing changed: the finite-difference gap is the same function
of r for both orbit sizes, and so is the readout's signal-to-noise. What
changed is where the rows are. Ninety percent of them moved from radii 0.53
to 2.58 out to radii 1.09 to 5.30. That is away from where the finite
difference is wrong, and into the region where a model's position error is as
large as gravity:

| | Upstream orbits [X] | Round three [R3] |
|---|---:|---:|
| Rows (t ≥ 20) where a_FD is not within 5% of Newton's law | 6.1% | 0.7% |
| Rows in radius bins where the readout's median signal-to-noise is below 3 | 6.5% | 58% |
| Signal-to-noise in the outermost bin | 1.3 | 0.4 |

Three numbers say what this did to the test:

- **The models match the world less well where the formulas are graded.**
  "Learned" is scored on the full grading sample, which the inner radii
  dominate. On the resolved rows the same models match a_FD at 0.993, 0.986
  and 0.984.
- **For two seeds the law itself would have failed the faithfulness bar.**
  Newton's law scores 0.992, 0.987 and 0.981 against the three models on the
  resolved rows. Whatever the search returned for seeds 8 and 9, "Discovery
  works" was out of reach. For seed 7 the law would have passed, and the
  search did not return it.
- **The noise alone is enough to hide the law.** The noisy-truth controls are
  perfect Newtonian predictors with each model's position error added. None
  of their formulas is Correct (exponents 2.09, 2.09, 2.13; direction 0.995,
  0.995, 0.993). By the registered rule the failures of seeds 7 and 9 are
  attributed to readout noise and say nothing about the models.

One exploratory detail fits the same reading. The share of each model's
readout error that is a systematic term in position or in the last step is
11% for seed 7, 0.6% for seed 8 and 23% for seed 9. Seed 9's is a bias of
0.08% of the position. In acceleration units that is a term of about 0.02·r,
the same kind of term as the 0.010·x in its formula. The model with the least
systematic error is the one whose search returned the law.

**The inside view cannot be scored on these orbits.** Held-out probe R² for
the trained models: F_x 0.998, F_y 0.998, |F| 0.9995, above the 0.99 bar. For
untrained networks: 0.972, 0.977, 0.987. Training adds 0.03, 0.02 and 0.01
against a threshold of 0.10, so the probe is not selective, and by the
registered ceiling rule the test is uninformative: once an untrained network
scores above 0.90 no model could pass it. The 1/r force that does not exist is
decoded at 0.9999. On the larger orbits force is a smooth function of position
that a random network's activations already carry (the untrained baseline on
the upstream orbits was 0.80 to 0.87).

**Out of range no model is Learned.** R² of â against a_FD: below −50,000 on
the wider orbits, where the models do not extrapolate at all; 0.961 to 0.972
on the tighter orbits; 0.848 to 0.911 on the more eccentric ones. Seed 8's
in-range formula is Correct on all three sets (0.998, 0.995, 0.994 against
a_FD) and not Faithful on any (−0.009, 0.989, 0.914): "Explanation unfaithful
(describes the world, not the model)". That is the pattern R3-H3 predicted,
in one seed of three. The formulas of seeds 7 and 9 fail both tests out of
range, and seed 7's diverges.

**Round-three hypotheses.**

| | Hypothesis | Result |
|---|---|---|
| R3-H0 | The models are Learned in range | **Supported.** 0.995, 0.992, 0.994. |
| R3-H2 | The outside view lands in Discovery works | **Not supported.** No seed. Two are Learned but hidden; one has the right law, not shown to be the model's. |
| R3-H1 | The inside view reports force | **No, and the test is uninformative.** Force R² is 0.998, but untrained networks score 0.97 to 0.99. |
| R3-H3 | On the wider orbits the in-range formula is Correct but not Faithful | **Not supported by the 2-of-3 rule.** The pattern appears for seed 8 only, and no formula was Faithful in range. |
| R3-H4 | Untrained formula not Correct; truth control Faithful and Correct | **Supported.** |

Nothing in the registered protocol was changed after the check, and no
threshold was moved. Files: `results/round3/` (`tables.md` has every table),
`figures/fig6_round3_larger_orbits.png`.

### Why the formulas are unfaithful, and what an untrained network yields [X3]

Exploratory, run after round three's results and recorded before it was run.
It changes no registered verdict.

**How faithful could a formula of position be?** The search explains a model
with a function of the current position. The 2-step model sees two positions.
Two flexible regressors were fitted to each model's implied acceleration, one
on the position and one on the model's full input, and scored on the rows the
Faithful test uses. R² against â:

| Model | Newton's law | Best function of position | Best function of the full input | The search's formula |
|---|---:|---:|---:|---:|
| seed 7 | 0.992 | 0.993 | 0.994 | 0.972 |
| seed 8 | 0.988 | 0.986 | 0.994 | 0.984 |
| seed 9 | 0.981 | 0.990 | 0.993 | 0.910 |

The three seeds are unfaithful for three different reasons:

- **Seed 8: the explanation sees less than the model does.** With position
  alone nothing reaches 0.99, and Newton's law is the best description found
  (0.988). With the model's full input a regressor reaches 0.994. About 0.6%
  of the variance in what this model does depends on the previous position,
  and no formula of position can carry it. The Faithful bar was out of reach
  for this model before the search began.
- **Seed 7: a faithful formula exists and the search did not return it.**
  Newton's law would have passed (0.992). The search minimises an error that
  gives every radius bin the same say; faithfulness is scored by raw R².
- **Seed 9: the model has a systematic error of its own.** The most faithful
  function of position (0.990) is not Newton's law (0.981). For this model a
  faithful formula and a correct one are different formulas.

The regressors are lower bounds on these ceilings. On the truth control they
reach 0.998 and 0.996 where Newton's law reaches 0.999, so the slack is about
0.002 to 0.004. For the three noisy-truth controls, whose error is independent
of everything, the full input adds nothing (−0.002 to −0.003), which is the
check that the gain for seed 8 (+0.008) is not an artefact of the extra
inputs.

**Each model's untrained twin.** `ctx2_rand7`, `ctx2_rand8` and `ctx2_rand9`
are the same networks before training. Both explanation methods were applied
to them unchanged:

| Network | Learned | Search: Faithful | Search: formula | Search: Correct | Probe F_x / F_y / \|F\| |
|---|---|---|---|---|---|
| seed 7, untrained | no | yes (0.999) | ≈ −25·r (p −0.97) | no | 0.982 / 0.982 / 0.991 |
| seed 8, untrained | no | yes (0.999) | ≈ −25·r (p −0.97) | no | 0.960 / 0.970 / 0.981 |
| seed 9, untrained | no | yes (0.998) | ≈ −24·r (p −0.98) | no | 0.975 / 0.980 / 0.989 |
| seed 8, trained | yes | no (0.984) | −0.93·x/r³, −0.99·y/r³ | yes | 0.997 / 0.998 / 0.999 |

- **The search returns a clean, faithful law from a network that learned
  nothing.** It is a linear restoring force of strength 24 to 25, which is
  1/Δt² = 24.75. The readout subtracts 2p_t − p_{t−1} from the prediction, so a
  network whose output barely depends on its input is read as the force −p/Δt².
  The formula describes the untrained network almost perfectly. Only the grade
  against the known law rejects it.
- **The probes report force in the untrained networks at 0.96 to 0.99**, and a
  1/r force that does not exist at 0.997 to 0.999.

So on these orbits faithfulness alone cannot tell a law from a readout
artefact, and a probe score alone cannot tell a trained model from an
untrained one. Seed 8 is the mirror image: the right law, graded unfaithful
for a reason no formula of position could have fixed.

Files: `results/round3/faithfulness_ceiling/`, `results/round3/untrained/`.

## 5.5 What it means for the four outcomes

### Where the four pairings sit on Table 2

Table 2 has two axes: did the model learn the law, and did the explanation
report a correct law. In range, by the registered thresholds [R1]:

| Pairing | Model learned? | Explanation reports a correct law? | Cell |
|---|---|---|---|
| 2-step × probes | no (0.45) | no (F_x 0.94, F_y 0.87; bar 0.99) | Never learned |
| 2-step × symbolic regression | no (0.45) | no (a 1/r force) | Never learned |
| 100-step × probes | no (0.97) | no for force (F_x 0.82) | Never learned |
| 100-step × symbolic regression | no (0.97) | no (exponents 2.04, 1.28, 1.03) | Never learned |

Round three adds two registered pairings on the larger orbits [R3]:

| Pairing | Model learned? | Explanation reports a correct law? | Cell |
|---|---|---|---|
| 2-step, no input noise × symbolic regression | yes (0.995, 0.992, 0.994) | no for 2 of 3 seeds; yes for seed 8, but not shown faithful | Learned but hidden |
| 2-step, no input noise × probes | yes | not scorable: force at 0.998, untrained networks at 0.97 to 0.99 | none (test uninformative) |

Two of the round-one pairings sit near a border, and the paper should say so:

- **2-step × probes becomes "Explanation unfaithful" if scored the paper's
  way.** In-sample the probe reports force at 0.999, for a model whose
  behavior matches Newtonian accelerations at 0.45 and whose probe prefers a
  wrong law.
- **100-step × symbolic regression is closest to "Learned but hidden".** Its
  behavior is at 0.97, and on the resolved radii Newton's law fits its implied
  accelerations about as well as the formula the search chose (0.88–0.90
  against 0.90–0.92).

### What filled each cell

| Cell | What we expected there | What landed there | Evidence |
|---|---|---|---|
| Discovery works | 2-step × symbolic regression | only the truth control (true orbits) | [R1] on ood_wide; [P] and [R3] on all sets |
| Learned but hidden | 100-step × probes | the 2-step models without input noise × symbolic regression: three exploratory seeds under three weightings of the search, then two of three registered seeds on larger orbits | [X], [P], [X2]; **[R3]** |
| Explanation unfaithful | in-range formula used out of range | seed 8 of round three on all three out-of-range sets, and in range in the weaker sense (right law, not shown to be the model's); noise-free seed 1 on ood_wide; 2-step × probes under the paper's protocol | **[R3]**, one seed; [X]; [R1] |
| Never learned | untrained controls | the untrained controls and all four main pairings | [R1], [R3] |

The picture the design aimed for did appear, but in the controls and in the
models trained without input noise, not in the paper's own models. With round
three, "Learned but hidden" no longer rests on exploratory runs alone.

### A stage the framework does not name

The paper's two stages are "did the model learn the law" and "did the
explanation report it". Here a third thing failed first: the measurement both
grades depend on. The readout turns a position error of 0.02 to 0.07 into an
acceleration error as large as the force at most radii, and the time step
makes the "true" acceleration depend on velocity near the sun. The "learned"
row of Table 2 is therefore the weak axis for the upstream models. "Never
learned" is the registered verdict for the 2-step model; it is not an
established fact about the model, because a model that had learned Newton
exactly, with this much position error, would land in the same cell.

### What is solid, weak and lost

**Solid. These can be stated plainly.**
- Held out, the force probe is below the bar, and it is not selective: a wrong
  law decodes better and untrained networks score high. [R1], all seeds.
- The readout manufactures a clean, faithful, central force from an untrained
  network; only grading against the known law rejects it. [R1]
- The explanation method has priors: the search as first planned returns a 1/r
  form even from the true orbits. [R1]
- A model can follow the law at R² 0.99 while the search returns something
  else. [X], [P], [X2]: three seeds, three weightings. Under one weighting the
  loss prefers another formula; under another the loss prefers the law and
  the search misses it. [R3]: the same on registered seeds, with larger
  orbits.
- The finite-difference error and the readout noise are one trade-off. Larger
  orbits repaired the instrument (the truth control is clean) and moved the
  data to where a model's own error is as large as gravity. [R3]
- On the larger orbits the probe cannot tell a trained model from an untrained
  one: force is decoded at 0.998 from one and 0.97 to 0.99 from the other.
  [R3]
- An untrained network yields a faithful formula (0.999) from the search and
  a force probe at 0.96 to 0.99. Only grading against the known law rejects
  the first, and only the untrained baseline exposes the second. [R1], [R3],
  [X3]
- Each null comes with a control that says why.

**Weak. These need their caveats.**
- Round one's tests of H2 and H3 could not have been passed. They are
  uninformative nulls, not evidence about the models.
- Everything about the noise-free models is post hoc, on three seeds, and the
  one clean "Explanation unfaithful" case is a single seed.
- Library B, the noisy-truth controls for seeds 2 and 3, and most
  out-of-range refits were cut for time. The 100-step context was never
  trained without noise.
- Round two was dropped at its pilot. Round three is the second confirmatory
  result, but its design was chosen after seeing everything before it, and it
  tests one context on three seeds.
- Seed 8 of round three is one seed. Its formula is the law, and the reason it
  is not "Discovery works" is a faithfulness score of 0.984 against a bar of
  0.99 that the law itself (0.987) could not have met for that model. An
  exploratory check suggests no formula of position could have met it: part
  of what the model does depends on the previous position. [X3]
- The models of round three are further from the upstream recipe than any
  before: no input noise, three times the steps, larger and longer orbits.

**Lost.**
- No trained model in "Discovery works", in any round.
- The predicted disagreement between the inside and outside views of the
  100-step model.
- A reproduction of Liu et al.'s force result under held-out scoring.

### Two cautions for the paper

1. **Do not present Section 5 as a demonstration that the pipeline works.** It
   is a test that located where it fails.
2. **Liu et al. as the example in the "Discovery works" cell needs a
   qualifier.** This experiment does not confirm that placement: held out,
   their force probe is below 0.99 and not selective, and the 2-step model's
   behavior is not Newtonian to the bar. It does not refute it either, since
   the "learned" axis is the weak one. A phrasing that survives both: Liu et
   al. report discovery by probing; under held-out scoring with controls the
   same models do not meet that standard here.

### Hypotheses

| | Hypothesis | Result |
|---|---|---|
| H1 | Probes find force in the 2-step model and geometry in the 100-step model | **Mixed.** Geometry passes (a 0.996). Force fails held out (F_x 0.943, F_y 0.868 against 0.99) and reproduces only under the paper's in-sample protocol. |
| H2 | The outside view returns an inverse-square force for the 2-step model | **Not supported.** A 1/r force in all three seeds; the noisy-truth control fails the same way. |
| H3 | Out of range the formula stops being faithful | **Not testable as registered.** No formula was faithful in range, and none could be. The pattern appears in one exploratory seed. |
| H4 | Untrained weights: no law from the outside view; probes may still score high | **Supported as registered, with a twist.** The formula is not Correct, but it is a clean law made by the readout. Probes on untrained models score 0.82 for F_x and 0.99 for a. |

## Caveats

- One physical system and one known law. Nothing here says how these methods
  behave when the law is unknown, which is the case that matters.
- Three seeds per context, one architecture at upstream's size.
- A coarse time step and a readout that amplifies error 24.5 times. Most of
  what could not be graded traces to these.
- The Newton framing: regressing an acceleration on position presupposes the
  kind of law being sought, and the untrained control shows it is not neutral.
  It also hides from the explanation whatever the model does with its second
  input, the previous position. [X3]
- Raw R² is dominated by small radii, for the probes' force targets and for
  the faithfulness test alike.
- Symbolic regression is a stochastic search; verdicts use the best of three.
- "Learned" and "Faithful" are scored on different rows (all radii, and the
  resolved radii). In round three a model can pass the first at 0.992 and
  match the world at 0.986 on the second, which caps how faithful any correct
  formula can be.
- The weighted loss was adopted after seeing PySR's default fail on synthetic
  data, before any orbit existed.

## Deviations, in brief

Recorded with dates and reasons in `PREREGISTRATION.md` (sections 10 to 14),
`PREREGISTRATION_ROUND2.md` (section 12) and `PREREGISTRATION_ROUND3.md`
(sections 12 and 13):

1. Time step 20/99, last-token probes and the weighted search protocol were
   settled before round one's pre-registration.
2. Library B was not run. Noisy-truth controls ran for seed 1 of each context
   only. Out-of-range refits ran only on ood_wide for the seed-1 models. The
   optional context-10 model was not trained.
3. Four amendments were made before results: rows, seeds, the 5% rule applied
   to correctness only, and "learned" confirmed as behavior-only.
4. The reproduction check failed for force and work continued on Mridul's
   decision. No threshold was changed at any point.
5. The noise-free models were added after results and are exploratory.
6. Round two was pre-registered, piloted and dropped under its go rule.
   A second exploratory run [X2] followed it (`PREREGISTRATION.md`,
   section 14).
7. One search crashed the Julia backend; the affected searches were rerun in
   separate processes. Searches are deterministic.
8. Round three was pre-registered and run as written
   (`PREREGISTRATION_ROUND3.md`); its go rule, a check of the truth control,
   was met and logged before any model was read out. It has no deviations.
   Unlike round two, no model enters its go rule.

## Files

| File | Contents |
|---|---|
| [`RESULTS.md`](RESULTS.md) | the full record, with every table the numbers above come from |
| `results/tables.md` | all round-one and exploratory tables |
| `results/round2/pilot/tables.md` | the round-two pilot tables |
| `results/exploratory2/` | the [X2] run: formulas, verdicts, weights per bin, loss diagnostic |
| `results/round3/` | round three [R3]: design scan, true-orbit cutoffs, the check, readout, probes, formulas, verdicts, `tables.md` |
| `results/round3/faithfulness_ceiling/`, `results/round3/untrained/` | the [X3] run: faithfulness ceilings, and the search on the untrained twins |
| `figures/` | figures 1 to 6 (figure 6 is round three) |
| [`REPRODUCE.md`](REPRODUCE.md) | the commands, in order |
