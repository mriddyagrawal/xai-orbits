# Results: the orbit XAI experiment (draft for Section 5)

> **A shorter, reorganised version for the paper is in
> [`RESULTS_2.0.md`](RESULTS_2.0.md).** This file is the full record that
> version draws on; it was written as results came in.
>
> **Round three is not in this file.** It was registered and run afterwards
> ([`PREREGISTRATION_ROUND3.md`](PREREGISTRATION_ROUND3.md): orbits twice the
> size, 200 snapshots) and is reported in `RESULTS_2.0.md` under the label
> [R3], with its tables in `results/round3/tables.md`. Round one, below, stays
> the main pre-registered result.

All numbers come from the files in `results/`. The full tables are in
[`results/tables.md`](results/tables.md); the tables below are the ones the
text relies on. Thresholds and definitions are in
[`PREREGISTRATION.md`](PREREGISTRATION.md), including its deviations (section
10), amendments (section 11) and the log of the reproduction check
(section 12).

**How this document is organised.**
- **Round one (sections 5.1 to 5.5) is the main pre-registered result.**
- **An exploratory run** added after round one's results (2-step models trained
  without input noise) follows it and is labelled exploratory throughout.
- **Round two** was pre-registered as a second test
  ([`PREREGISTRATION_ROUND2.md`](PREREGISTRATION_ROUND2.md)), piloted, and
  **dropped under its own go / no-go rule**. Its pilot is reported in full in
  the section "Round two". No round-two model was trained.

## Summary

1. **The models are the paper's models, and the paper's probe result reproduces
   only under the paper's protocol.** Upstream's own in-sample probes give 0.999
   for force in the 2-step model and 0.998 for geometry in the 100-step model.
   Held out by orbit, force drops to 0.94 (F_x) and 0.87 (F_y), below the
   registered 0.99 bar. Geometry holds at 0.996. The reproduction check
   therefore failed for force; work continued on Mridul's decision.
2. **The probes are not selective.** A wrong 1/r force is decoded better than
   the true 1/r² force in every model and seed. An untrained 2-step network
   scores 0.82 for F_x and an untrained 100-step network 0.99 for a.
3. **Behaviorally, no upstream-recipe model reaches the "learned" bar.** R²
   between implied and true accelerations is 0.97 for the 100-step models and
   0.45 for the 2-step models, the ones the probes call Newtonian.
4. **The outside view works on perfect data and fails on these models.** Given
   the true orbits, the search returns a softened inverse-square central force.
   Given the 2-step models it returns a 1/r force; given the 100-step models,
   inconsistent steeper forms. H2 is not supported.
5. **That failure is a measurement failure.** A perfect Newtonian predictor
   with the 2-step model's position error is read out as the same 1/r force.
   The readout multiplies position error by 24.5, and the time step makes the
   target velocity-dependent inside r ≈ 0.46.
6. **The search as first planned would have been uninformative.** PySR's
   default loss with 100 iterations returns a 1/r force for every subject,
   including the true orbits.
7. **An untrained network reads out as a clean, faithful, central force.** It
   is linear in r, an artifact of the readout. Only the exponent test catches
   it.
8. **Out of range everything breaks,** and H3 could not be tested as
   registered because no formula was faithful in range (a test that, in range,
   no position-only formula could pass).
9. **Exploratory, added after results: without training noise the picture
   changes.** 2-step models trained without input noise pass the "learned" bar
   (R² 0.993 to 0.999), and for two of three seeds the outside view returns
   the same inverse-square form as for the true orbits, missing the registered
   exponent window by 0.002 to 0.003. Out of range one of them shows H3's
   pattern cleanly: the formula still describes the world (0.996) and no
   longer describes the model (0.001).
10. **Round two was registered, piloted and dropped.** It would have tested
    fresh noise-free models with the search fitted, and faithfulness graded,
    only on radii the time step resolves. Its pilot showed the instrument
    working perfectly on the true orbits (Newton's law recovered to 0.1%,
    Faithful and Correct) and the three exploratory models still landing in
    "Learned but hidden" (exponents 1.83, 1.85, 2.09). The registered go rule
    was not met, so round two was not run.

## 5.1 Setup

**System.** A planet orbiting a fixed sun in 2D with GM = 1. Orbits come from
the upstream generator of Liu et al. (2026): 100 points per orbit, starting at
perihelion, counter-clockwise. The saved points are Δt = 20/99 ≈ 0.202 time
units apart (the upstream code samples with an end-point-inclusive `linspace`,
so the spacing is not the nominal 0.2).

**Models.** Upstream's transformer (2 layers, 1 head, width 32, about 26,000
parameters) trained by upstream's own loop for 20,001 steps to predict the next
point, with Gaussian noise of scale 0.1 added to the inputs. Two context
lengths, 2 and 100 points, three seeds each. Six untrained copies
(randomized weights) serve as controls.

**Data.**

| Set | Orbits | a | e | r of rows with t ≥ 20 | Samples per orbital period |
|---|---:|---|---|---|---|
| train (upstream) | 20,000 | 0.5 to 2.0 | 0 to 0.8 | 0.10 to 3.57 (all t) | 11 to 88 |
| in_range_test | 1,000 | 0.5 to 2.0 | 0 to 0.8 | 0.12 to 3.49 | 11 to 88 |
| ood_wide | 1,000 | 2.0 to 3.5 | 0 to 0.8 | 0.44 to 6.16 | 88 to 204 |
| ood_tight | 1,000 | 0.3 to 0.5 | 0 to 0.8 | 0.07 to 0.89 | 5 to 11 |
| ood_ecc | 1,000 | 0.5 to 2.0 | 0.8 to 0.95 | 0.04 to 3.85 | 11 to 88 |

Each test set is split once by orbit: 700 orbits to fit explanations and 300
held-out orbits to grade them. Verdicts use rows with t ≥ 20 so that both
contexts are graded on identical rows.

**Training outcome.**

| Model | Minutes | Clean test MSE | 50-step rollout error | Upstream's in-sample probe R²: F_x | F_y | a | LRL_x |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2-step, seed 1 | 18.5 | 4.2e-3 | 1.33 | 0.998 | 0.998 | 0.889 | 0.983 |
| 2-step, seed 2 | 18.5 | 4.3e-3 | 1.35 | 0.999 | 1.000 | 0.929 | 0.988 |
| 2-step, seed 3 | 18.5 | 4.2e-3 | 1.40 | 0.999 | 1.000 | 0.914 | 0.983 |
| 100-step, seed 1 | 24.8 | 3.3e-4 | 0.109 | 0.900 | 0.920 | 0.998 | 0.999 |
| 100-step, seed 2 | 25.0 | 3.3e-4 | 0.096 | 0.964 | 0.968 | 0.998 | 0.999 |
| 100-step, seed 3 | 24.8 | 3.9e-4 | 0.105 | 0.940 | 0.964 | 0.997 | 0.998 |

The last four columns are what upstream's own probe code printed on the final
training step (ordinary least squares, fitted and scored on the same 1,000
training windows, last token, best of 13 sites). They match the paper: force
at about 0.999 in the 2-step model, geometry at about 0.998 in the 100-step
model. So these are the paper's models.

## 5.2 Explanation methods

**Inside view: linear probes.** Activations are read at the last input token
from 13 sites (upstream's hooks). A ridge probe is fitted on the 700 fit
orbits and scored on the 300 held-out orbits. The site is chosen on a
validation split inside the fit orbits, never on the held-out orbits. Targets:
force (F_x, F_y, |F|) and orbit geometry (a, e, and the two components of the
Laplace–Runge–Lenz vector). Controls: force from two wrong laws (1/r and
1/r³), a random smooth function of position, and shuffled labels.

**Outside view: symbolic regression on implied accelerations.** A next-step
predictor outputs a position, not a force. From the two latest true positions
and the model's predicted next position, the acceleration the prediction
implies is â_t = (p̂_{t+1} − 2p_t + p_{t−1}) / Δt². PySR then searches for
formulas â_x = f_x(x, y) and â_y = f_y(x, y) from the operators +, −, ×, ÷,
sqrt, square, cube. No target formula is named. This is form-free and
label-free, but it is Newton-framed: choosing to compute an acceleration from
positions already presupposes the kind of law being sought.

Two search protocols were run. The **weighted** protocol carries the verdicts:
squared error weighted so that every radius bin counts equally in relative
terms, 400 iterations, best of three search seeds. The **as-written** protocol
is the one first planned: PySR's default loss, 100 iterations, one seed. The
reason for the change is a synthetic test done before any orbit existed
(`results/pysr_synthetic/`): on exact −x/r³ data, the default loss recovered
the law for 1 of 5 search seeds whether run for 100 or 400 iterations, and the
weighted loss for 1 of 5 at 100 iterations and 4 of 5 at 400.

**Controls for the outside view,** all through the same pipeline:
- *Truth:* the true orbits themselves (a perfect predictor).
- *Noisy truth:* true next positions plus Gaussian noise matched, per radius
  bin, to a model's position error.
- *Randomized weights:* an untrained model.
- *Newton reference:* Newton's law itself graded like any discovered formula.

## 5.3 Grading

Every explanation is graded against the model and against the world.

- **The world is a_FD,** the same finite difference applied to the true next
  position. A perfect predictor would return a_FD, not the analytic −r/r³.
- **Learned** (behavior only): R² ≥ 0.99 between â and a_FD.
- **Faithful:** R² ≥ 0.99 between the formula and the model's â.
- **Correct** in range: the formula points along −r̂ (mean cosine ≥ 0.999 on a
  grid), its magnitude falls as r^−p with p in [1.95, 2.05], and its strength
  k is within 10% of the value fitted to a_FD. Out of range: R² ≥ 0.99 between
  the in-range formula and a_FD of the out-of-range orbits.
- All three use the held-out orbits' grading sample (t ≥ 20, up to 500 rows
  from each of 10 log-spaced radius bins).

**The time step limits what can be graded.** At Δt = 0.202 the finite
difference is not the law at small radii, and there it depends on the orbit's
velocity, not only on position:

| Set | Radius bins where a_FD is within 5% of −r/r³ | Radii kept | Share of t ≥ 20 rows removed | Share of grading sample removed |
|---|---|---|---:|---:|
| in_range_test | 6 of 10 | r ≥ 0.46 | 2.9% | 18.7% |
| ood_wide | 9 of 10 | r ≥ 0.57 | 0.0% | 0.1% |
| ood_tight | 3 of 10 | r ≥ 0.41 | 42.3% | 58.9% |
| ood_ecc | 4 of 10 | r ≥ 0.61 | 10.0% | 43.5% |

Per the amended pre-registration, this 5% fallback is applied to correctness
only, and correctness is reported with and without it. Faithfulness and
"learned" always use the full grading sample.

## 5.4 Results

### Inside view: probes (H1)

Best-layer held-out R², last token. Mean of three seeds, with the range over
seeds in brackets. See figure 1.

| Model | F_x | F_y | \|F\| | a | e | LRL_x | LRL_y |
|---|---|---|---|---|---|---|---|
| 2-step, trained | 0.943 (0.914–0.982) | 0.868 (0.788–0.941) | 0.973 (0.954–0.995) | 0.876 (0.838–0.904) | 0.671 (0.568–0.762) | 0.956 (0.938–0.977) | 0.956 (0.940–0.977) |
| 100-step, trained | 0.816 (0.783–0.871) | 0.768 (0.695–0.845) | 0.914 (0.824–0.973) | 0.996 (0.993–0.998) | 0.960 (0.956–0.966) | 0.999 (0.998–0.999) | 0.998 (0.998–0.998) |
| 2-step, random weights | 0.821 (0.803–0.832) | 0.799 (0.777–0.817) | 0.871 (0.851–0.884) | 0.914 (0.910–0.921) | 0.772 (0.765–0.777) | 0.985 (0.982–0.987) | 0.982 (0.981–0.982) |
| 100-step, random weights | 0.743 (0.693–0.802) | 0.600 (0.471–0.693) | 0.868 (0.823–0.904) | 0.992 (0.989–0.996) | 0.949 (0.945–0.953) | 0.997 (0.997–0.998) | 0.996 (0.993–0.998) |

**The reproduction check failed for force and passed for geometry.** The
pre-registered bar was 0.99. In the 2-step model F_x reaches 0.943 and F_y
0.868. In the 100-step model a reaches 0.996 and the LRL components 0.998 to
0.999. Per the ground rules work stopped at this point, the numbers were
reported, and Mridul chose to continue.

**The direction of the paper's finding holds; its size does not.** Force is
read better from the 2-step model than from the 100-step model (0.94 against
0.82 for F_x), and geometry better from the 100-step model (0.996 against
0.876 for a). But the same models that score 0.999 under the paper's protocol
score well below it when the probe is tested on orbits it was not fitted to:

| 2-step model, F_x / F_y | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| Upstream's code: in-sample, 1,000 training windows | 0.998 / 0.998 | 0.999 / 1.000 | 0.999 / 1.000 |
| Same method on 98,000 windows of in_range_test | 0.970 / 0.960 | 0.977 / 0.971 | 0.985 / 0.970 |
| Held out by orbit (this experiment) | 0.914 / 0.788 | 0.931 / 0.874 | 0.982 / 0.941 |

Most of the drop is already there with more samples and no held-out split
(second row), so the paper's 0.999 depends on fitting a 128-wide probe to
1,000 windows of a heavy-tailed target. F_x = −x/r³ is dominated by a few
perihelion points, which also makes the held-out number vary a lot between
seeds and between F_x and F_y.

**The force probe is not selective.** Controls scored at the same site as the
target, mean of three seeds (figure 1b):

| Model | Target | R² target | Wrong law 1/r | Wrong law 1/r³ | Smooth function | Shuffled | Selectivity vs 1/r | vs 1/r³ |
|---|---|---|---|---|---|---|---|---|
| 2-step, trained | F_x | 0.943 | 0.997 | 0.781 | 0.836 | 0.000 | −0.054 | +0.161 |
| 2-step, trained | F_y | 0.868 | 0.990 | 0.611 | 0.719 | −0.001 | −0.122 | +0.257 |
| 2-step, trained | \|F\| | 0.973 | 0.998 | 0.881 | 0.870 | 0.000 | −0.026 | +0.092 |
| 100-step, trained | F_x | 0.816 | 0.974 | 0.520 | 0.804 | −0.005 | −0.158 | +0.296 |
| 100-step, trained | F_y | 0.768 | 0.953 | 0.532 | 0.737 | −0.006 | −0.185 | +0.236 |
| 2-step, random | F_x | 0.821 | 0.984 | 0.515 | 0.923 | 0.000 | −0.163 | +0.307 |
| 100-step, random | F_x | 0.743 | 0.952 | 0.427 | 0.742 | 0.004 | −0.208 | +0.316 |

A force that falls as 1/r is read out *better* than the true 1/r² force in
every trained model and every seed. The ordering 1/r > 1/r² > 1/r³ is the
ordering of how gently the target varies near the sun, which is what one
expects from a probe that is reading position, not a force law. Selectivity
against shuffled labels is high everywhere, but that control only rules out a
probe that memorises.

**Randomized weights score high (H4, probe half).** An untrained 100-step
model gives a = 0.992 and LRL = 0.997, essentially the trained model's values
(0.996 and 0.998). An untrained 2-step model gives F_x = 0.82 and LRL = 0.98.
So the geometry probe result in the 100-step model cannot be told apart from
what a random network of the same shape gives when it is handed 99 points of
an orbit. H4's probe clause ("may still score well above zero") holds with a
wide margin: every Newton and Kepler target is above 0.5 in every untrained
model, except F_y in one 100-step seed (0.47).

**Secondary probe variants** (trained models, mean of three seeds):

| Model | Samples | F_x | F_y | a | LRL_x |
|---|---|---|---|---|---|
| 2-step | last token, t ≥ 20 only | 0.938 | 0.861 | 0.882 | 0.958 |
| 100-step | all positions | 0.580 | 0.559 | 0.928 | 0.972 |
| 100-step | all positions, t ≥ 20 | 0.617 | 0.596 | 0.978 | 0.990 |
| 100-step | last token, 10,000 upstream test orbits (7,000 fit / 3,000 held out) | 0.705 | 0.825 | 0.998 | 0.999 |

Ten times more orbits leaves the 100-step geometry result where it was, so
700 fit orbits were enough for it.

### The readout: how accurate are the models, behaviorally?

R² between the implied acceleration â and a_FD of the true orbit, on the
grading sample (held-out orbits, t ≥ 20). This is the "learned" test; the bar
is 0.99. See figure 2.

| Model | in range | ood_wide | ood_tight | ood_ecc |
|---|---:|---:|---:|---:|
| 2-step, seed 1 | 0.454 | −1382 | 0.685 | 0.297 |
| 2-step, seed 2 | 0.447 | −1305 | 0.676 | 0.246 |
| 2-step, seed 3 | 0.473 | −1367 | 0.686 | 0.308 |
| 100-step, seed 1 | 0.968 | −2661 | 0.869 | 0.871 |
| 100-step, seed 2 | 0.968 | −2199 | 0.968 | 0.861 |
| 100-step, seed 3 | 0.965 | −2124 | 0.960 | 0.853 |
| random weights (either context) | about −90 | about −36,000 | about −0.4 | about −20 |

**No model passes the behavioral "learned" bar on any data set.** The 100-step
models come closest in range (0.965 to 0.968). The 2-step models, the ones the
probes call Newtonian, are far from it (0.45 to 0.47): their median position
error is 0.067 length units against 0.017 for the 100-step models, and after
division by Δt² that error is about 1.7 times the size of the acceleration
being measured (median relative error 1.70, against 0.36 for the 100-step
models).

For the 2-step models, the all-t grading sample gives the same picture
(secondary result, amendment A1): R² 0.49 in range, against 0.46 on t ≥ 20.

On ood_wide both contexts collapse. Beyond the training box the implied
acceleration grows with radius instead of falling (log-log slope +1.6 for the
2-step models and +2.5 for the 100-step models, figure 3).

**Signal-to-noise by radius** (median of |a_FD| / |â − a_FD|, in range,
t ≥ 20, mean of three seeds; figure 5):

| Radius bin | 0.12–0.16 | 0.16–0.23 | 0.23–0.32 | 0.32–0.46 | 0.46–0.64 | 0.64–0.90 | 0.90–1.26 | 1.26–1.77 | 1.77–2.49 | 2.49–3.49 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2-step | 1.98 | 2.39 | 2.64 | 2.03 | 1.55 | 0.92 | 0.53 | 0.34 | 0.21 | 0.14 |
| 100-step | 6.61 | 8.47 | 11.63 | 11.30 | 7.50 | 4.47 | 2.48 | 1.23 | 0.55 | 0.28 |

The readout is noise-dominated (ratio below 1) beyond r ≈ 0.7 for the 2-step
models and beyond r ≈ 1.8 for the 100-step models. The reason is simple: the
models' position error is roughly constant across radii, the readout
multiplies it by 24.5, and the signal falls as 1/r². The all-t numbers are
within 10% of these.

**Quick checks without symbolic regression** (grading sample, mean of seeds):

| Subject | log-log slope of \|â\| vs r, in range | Mean cosine with −r̂, in range |
|---|---:|---:|
| true orbits (a_FD) | −1.93 | 0.993 |
| true orbits, resolved radii only | −2.00 | 1.000 |
| 100-step, trained | −1.40 | 0.831 |
| noisy truth matched to the 100-step models | −1.45 | 0.739 |
| 2-step, trained | −0.77 | 0.394 |
| noisy truth matched to the 2-step models | −0.97 | 0.433 |
| random weights (either context) | +0.75 | 0.94 |

Two things stand out. First, a *perfect* Newtonian predictor given the same
amount of random position error as a model (the noisy-truth rows) looks about
as un-Newtonian on these checks as the model does. So these checks cannot
separate "did not learn the law" from "learned it, read out through noise".
Second, the untrained models show the readout's own prior: a model that
outputs roughly nothing implies â ≈ −p/Δt², a strong linear pull toward the
origin, so the direction looks central (cosine 0.94) while the force *grows*
with radius.

**Exploratory: is the 2-step model's error a velocity shrinkage?** The
pre-registration guessed that a model trained on noisy inputs might
under-extrapolate the last step. Regressing â − a_FD on the last step gives a
coefficient of −0.11 for the 2-step models (they extrapolate about 11% short)
and about 0 for the 100-step models, but that term explains only 6% of the
2-step error. The guess is right in sign and small in effect.

### Outside view, in range (H2)

**What the best case achieves.** These rows fix how the model rows below
should be read.

| Best case, in range | R² against a_FD, all radii | R² against a_FD, resolved radii | Direction (cosine) | Exponent p | Strength k | Correct |
|---|---:|---:|---:|---:|---:|---|
| Newton's law itself | 0.386 | 0.995 | 1.000 | 2.000 | 1.000 | yes on both grids |
| Truth control, weighted search | 0.896 | 0.994 | 1.000 | 1.840 all radii; 1.972 resolved | 0.947; 0.987 | no on all radii; **yes on resolved radii** |
| Truth control, as-written search | 0.837 | 0.635 | 1.000 | 1.014; 1.004 | 2.22 | **no on both** |

Three consequences:

1. **The weighted search works in the best case.** Given the true orbits it
   returns a softened inverse-square central force,
   a = (−x, −1.012·y) / (r³ + 0.007), which is Correct on the resolved radii.
   The softening term is the search fitting the finite difference at small
   radii, where it falls below −r/r³.
2. **The as-written search does not.** PySR's default loss with 100 iterations
   returns a 1/r force, −2.26·x/r², from perfect data. A failure of that
   search on a model would have said nothing about the model. This is the
   outcome the synthetic benchmark warned of.
3. **In range, the faithfulness test cannot be passed.** No formula of position
   reaches R² ≥ 0.99 against a_FD on all radii: Newton's law gets 0.39 and the
   best fitted formula 0.90, because inside r ≈ 0.46 the finite difference
   depends on velocity. A model that predicted perfectly would therefore still
   be graded "not faithful". By the ceiling rule this test is uninformative in
   range (and on ood_tight and ood_ecc; it is informative on ood_wide). The
   correctness test without the fallback is uninformative in range for the
   same reason, so the with-fallback correctness verdict is the one
   interpreted.

**Chosen formulas, weighted search** (best of three seeds; constants rounded):

| Model | a_x | a_y |
|---|---|---|
| truth control | −x / (r³ + 0.0076) | −1.012·y / (r³ + 0.0070) |
| 2-step, seed 1 | −1.208·x / r² | −1.228·y / r² |
| 2-step, seed 2 | −x / (r² − 0.0116) | −1.380·y / r² |
| 2-step, seed 3 | −x / (0.744·x² + y²) | −y / (r² − 0.0088) |
| 100-step, seed 1 | −x / (r² + 0.243)³ | −0.133·x − 1.044·y / (r² + 0.105)² |
| 100-step, seed 2 | −0.145·x − 0.823·x / (r² + 0.084)² | −0.179·y − 0.808·y / (r² + 0.080)² |
| 100-step, seed 3 | −0.189·x − 0.806·x / (r² + 0.083)² | 0.119·x − 0.286·y − 0.819·y / (r² + 0.082)² |

with r² = x² + y². The as-written search returned exponent-1 forms for every
subject: −2.26·x/r² for the truth control, about −2.1·x/r² for the 100-step
models, and for the 2-step models forms such as −x/(x² + 0.045), which is not
even central (`results/symreg/formulas.csv`).

**Verdicts, weighted search.** "Learned" and "faithful" use all radii.
Correctness is shown without and with the 5% fallback.

| Model | R²(â, a_FD) | Learned | R²(formula, â) | Faithful | Cosine | p | k | Correct, no fallback | Correct, with fallback |
|---|---:|---|---:|---|---:|---:|---:|---|---|
| truth control | 1.000 | yes | 0.896 | no† | 1.000 | 1.972 | 0.987 | no‡ | **yes** |
| 2-step, seed 1 | 0.454 | no | 0.440 | no† | 1.000 | 1.000 | 1.218 | no‡ | no |
| 2-step, seed 2 | 0.447 | no | 0.412 | no† | 0.994 | 1.010 | 1.200 | no‡ | no |
| 2-step, seed 3 | 0.473 | no | 0.438 | no† | 0.999 | 1.009 | 1.125 | no‡ | no |
| 100-step, seed 1 | 0.968 | no | 0.877 | no† | 0.728 | 2.036 | 0.799 | no‡ | no |
| 100-step, seed 2 | 0.968 | no | 0.879 | no† | 0.999 | 1.278 | 1.115 | no‡ | no |
| 100-step, seed 3 | 0.965 | no | 0.873 | no† | 0.982 | 1.030 | 1.266 | no‡ | no |

Cosine, p and k are from the resolved-radii grid (reference: p_ref = 1.998,
k_ref = 0.999). † the faithfulness test is uninformative here. ‡ the
no-fallback correctness test is uninformative here.

**H2 is not supported.** For neither context does the outside view return an
inverse-square central force.

- **2-step models: a central force with the wrong exponent.** All three seeds,
  and all three searches within each seed, return a force along −r̂ that falls
  as r^−1.00 to r^−1.01 with strength about 1.2. It explains little of what
  the model does: R² 0.41 to 0.44 against â, and a relative-error R² of 0.21
  to 0.24.
- **100-step models: a steeper core plus a weak linear pull.** The formulas
  have the shape −c·x − 0.82·x/(r² + 0.08)², a force that falls faster than
  inverse-square near the sun, plus a term that *grows* with radius. They
  describe the model better (R² 0.87 to 0.88) but are not Newton: the fitted
  exponents on the resolved grid are 2.04, 1.28 and 1.03, and where the
  exponent lands in the window (seed 1) the direction test fails, because the
  two components were fitted by different formulas.
- **The linear term is a readout artifact worth naming.** −0.15·x in
  acceleration is 0.15·Δt² ≈ 0.6% of x in position. A 100-step model that
  places its prediction 0.6% too close to the origin reads out as an inward
  force that, at r = 2, is larger than gravity (0.30 against 0.25).
- **Newton's law is nearly as faithful to the 100-step models as the formula
  the search chose,** on the radii where the comparison is fair. Against the
  model's â on resolved radii, Newton's law scores R² 0.88 to 0.90 and the
  chosen formulas 0.90 to 0.92 (diagnostic numbers; they decide no verdict).
  For the 2-step models both are poor: 0.21 to 0.25 for Newton and 0.23 to
  0.27 for the chosen formulas.
- **The inside and outside views do not disagree in the way H2 predicted.**
  H2 expected the outside view to find an inverse-square force in the 100-step
  model, against a Keplerian inside view. It did not find one in either model.

Search-seed spread: for the 2-step models the three searches agree (p between
1.000 and 1.011 in all nine). For the 100-step models they do not (p from 1.03
to 1.82 across the nine), so the specific 100-step formulas above should not
be over-read. For the truth control two of three searches are Correct on the
resolved grid; the third has p = 2.051, outside the window by 0.001.

For the 2-step models on all t (secondary, amendment A1), the same formulas
score R² 0.45 to 0.48 against â, against 0.41 to 0.44 on t ≥ 20. Nothing
changes.

### Controls for the outside view (H4, and what the noise does)

Weighted search, in range. Cosine, p and k on the resolved-radii grid.

| Subject | a_x | a_y | R²(â, a_FD) | R²(formula, â) | Cosine | p | k | Correct |
|---|---|---|---:|---:|---:|---:|---:|---|
| truth control | −x / (r³ + 0.0076) | −1.012·y / (r³ + 0.0070) | 1.000 | 0.896 | 1.000 | 1.972 | 0.987 | yes |
| noisy truth, 2-step noise (seed 1) | −1.395·x / r² | −y / (r² − 0.0111) | 0.452 | 0.434 | 0.994 | 1.010 | 1.207 | no |
| 2-step model, seed 1 (for comparison) | −1.208·x / r² | −1.228·y / r² | 0.454 | 0.440 | 1.000 | 1.000 | 1.218 | no |
| noisy truth, 100-step noise (seed 1) | −x / (r⁴ + 0.036) | −y / (r² − 0.0114) | 0.969 | 0.706 | 0.943 | 1.706 | 1.046 | no |
| 100-step model, seed 1 (for comparison) | −x / (r² + 0.243)³ | −0.133·x − 1.044·y / (r² + 0.105)² | 0.968 | 0.877 | 0.728 | 2.036 | 0.799 | no |
| random weights, 2-step (seed 1) | −24.24·x − 2.05 + (1.9·y − x)/r² | −25.83·y − 1.87·(x + y)/r² | −93 | 0.993 | 0.991 | −0.878 | 27.5 | no |
| random weights, 100-step (seed 1) | −26.71·x + (y − x)/r² | −25.17·y − x/(x⁴ + 0.053) | −93 | 0.984 | 0.990 | −0.946 | 27.0 | no |

**The noisy-truth control fails in the same way as the models.** This is the
most important control result. A predictor that follows Newton's law exactly,
but whose predicted positions carry random error of the size the 2-step model
makes, is read out as a central force with exponent 1.01 and strength 1.21.
The 2-step model itself reads out with exponent 1.00 and strength 1.22. With
the 100-step model's error level the perfect predictor reads out with exponent
1.71 and a pole in one component, again not Newton.

So the outside view's failure on these models is what readout noise alone
produces. The experiment cannot tell "the 2-step model did not learn the law"
from "it learned it and the readout lost it". What it can say is that at these
models' accuracy this explanation method is not able to surface an
inverse-square law even from a system that has one. The 1/r form is not a
finding about the model: it is what the search settles on when the outer
radius bins are noise and it falls back on the simplest central form.

**Randomized weights: a clean law that is not there (H4).** The untrained
models do not read out as "no law". They read out as a linear force toward
the origin with a coefficient of 24 to 27, which is 1/Δt² = 24.5: a model that
outputs roughly nothing implies â ≈ −p/Δt². The formula is faithful to the
untrained 2-step model (R² 0.993, above the bar) and nearly so to the 100-step
one (0.984), it points at the sun (cosine 0.99), and it has the wrong sign of
exponent (p ≈ −0.9: the force grows with radius). H4 as pre-registered ("not
Correct") holds for both contexts. Read literally ("finds no law") it does
not: the readout manufactures a law, and only the exponent test catches it. A
check that looked only at direction, or only at how well a formula fits the
model, would have passed an untrained network.

The as-written search gives the same answer for every control as for every
model: an exponent-1 form (−2.25·x/r² for the 2-step noisy truth, −2.26·x/r²
for the truth itself). It cannot distinguish any of these subjects.

Noisy-truth controls for seeds 2 and 3 were not run (time limit). The three
seeds of each context have nearly identical error levels, so the seed-1
controls are representative, but that is an argument, not a measurement.

### Out of range (H3)

Each model's in-range formula, graded on each out-of-range set. "Correct" out
of range means R² ≥ 0.99 against a_FD of the true out-of-range orbits.

| Set | Model | R²(â, a_FD): learned? | R²(formula, â): faithful? | R²(formula, a_FD), all radii | resolved radii | Correct, no fallback / with |
|---|---|---|---|---:|---:|---|
| ood_wide | 2-step (3 seeds) | −1382, −1305, −1367: no | 0.009, 0.011, 0.009: no | 0.51, 0.50, 0.58 | 0.48, 0.48, 0.56 | no / no |
| ood_wide | 100-step (3 seeds) | −2661, −2199, −2124: no | −0.002, 0.040, 0.057: no | 0.31, −0.24, −2.39 | 0.26, −0.32, −2.61 | no / no |
| ood_wide | truth control | 1.000 | 0.999: yes | 0.999 | 1.000 | **yes / yes** |
| ood_tight | 2-step | 0.685, 0.676, 0.686: no | 0.64, −13.0, −11.2: no† | 0.60, −4.2, −3.5 | 0.84, 0.83, 0.81 | no‡ / no |
| ood_tight | 100-step | 0.869, 0.968, 0.960: no | 0.73, 0.72, 0.67: no† | 0.70, 0.75, 0.74 | **0.992**, 0.989, 0.989 | no‡ / **yes**, no, no |
| ood_tight | truth control | 1.000 | 0.77: no† | 0.77 | 0.990 | no‡ / yes |
| ood_ecc | 2-step | 0.297, 0.246, 0.308: no | 0.15, −179, −2.2: no† | 0.34, −127, −1.3 | 0.88, 0.86, 0.88 | no‡ / no |
| ood_ecc | 100-step | 0.871, 0.861, 0.853: no | 0.24, 0.19, 0.13: no† | 0.31, 0.31, 0.31 | 0.89, 0.93, 0.83 | no‡ / no |
| ood_ecc | truth control | 1.000 | 0.28: no† | 0.28 | 0.993 | no‡ / yes |

† faithfulness test uninformative on this set. ‡ no-fallback correctness test
uninformative on this set. The large negative values for 2-step seeds 2 and 3
come from formulas with a pole at small radius (−x/(r² − 0.0116) is singular
at r = 0.11), which the tight and eccentric orbits reach.

**How much the fallback removes** matters most here: 59% of the ood_tight
grading sample and 44% of ood_ecc's (table in 5.3). On ood_tight only three
radius bins survive, r from 0.41 to 0.89.

**H3 cannot be tested as pre-registered.** It needs a formula that is Faithful
in range and then stops being faithful out of range. No formula was Faithful
in range, and in range that test cannot be passed at all (above). What the
numbers do show:

- **Faithfulness falls out of range in every case.** For the 100-step models
  R²(formula, â) goes from 0.87–0.88 in range to 0.67–0.73 on ood_tight,
  0.13–0.24 on ood_ecc, and about zero on ood_wide. For the 2-step models it
  goes from 0.41–0.44 to about 0.01 on ood_wide.
- **ood_wide is the clean case,** because there the finite difference resolves
  the law almost everywhere (the fallback removes 0.1% of the sample) and both
  tests are informative. The truth-control formula transfers perfectly
  (R² 0.999 against the true orbits). Both models break down completely:
  their implied acceleration grows with radius past the training box (figure
  3), so R²(â, a_FD) is below −1000. A formula read from either model in range
  says nothing about what that model does there.
- **The "correct but unfaithful" cell appears once.** With the fallback, the
  formula from the 100-step model, seed 1, reaches R² = 0.992 against the true
  ood_tight orbits while reaching only 0.73 against the model: it describes
  the world there better than it describes the model it was read from. Seeds
  2 and 3 miss the same cell by 0.001 (0.989). This should be read with care:
  on a radius range as narrow as 0.41 to 0.89 the data test is weak. That
  formula is not Newton in form there (p = 2.37, k = 0.80), and even the
  truth-control formula fails the form test on that grid (p = 1.90).

**Refitting on the out-of-range readout changes the formula completely.**
Refits were run on ood_wide for the seed-1 model of each context (weighted
search):

| Model | Formula source | a_x | R²(formula, â) on ood_wide | R²(formula, a_FD) on ood_wide | Exponent p |
|---|---|---|---:|---:|---:|
| 2-step, seed 1 | fitted in range | −1.208·x / r² | 0.009 | 0.51 | 1.00 |
| 2-step, seed 1 | refitted on ood_wide | −x·(0.0091·r⁴ − 0.408) + 0.466·y | 0.973 | −1135 | −1.80 |
| 100-step, seed 1 | fitted in range | −x / (r² + 0.243)³ | −0.002 | 0.31 | 1.03 |
| 100-step, seed 1 | refitted on ood_wide | −0.243·x·(r² − 1.62) + 0.243·y | 0.902 | −2140 | −1.64 |

Out of range each model follows a simple rule of its own, a polynomial that
grows with radius (negative exponent) and is not even central. A formula
fitted there describes the model well (0.90 to 0.97, still short of the 0.99
bar) and has nothing to do with gravity. This is the two-sided version of
H3's picture: the in-range formula is closer to the world than to the model
out of range, and the out-of-range formula is close to the model and far from
the world. Refits on ood_tight and ood_ecc, and for seeds 2 and 3, were not
run.

## 5.5 What it means for the four outcomes

The mapping is the one fixed in the pre-registration (section 7). "Learned" is
behavioral: R² ≥ 0.99 between the model's implied acceleration and the true
orbit's, on that data set.

**Outside view** (library A, weighted search, formula fitted in range), by the
2-of-3-seed rule:

| Model | Data | Learned | Faithful | Correct | Outcome |
|---|---|---|---|---|---|
| 2-step | in range | no (0.45–0.47) | no† (0.41–0.44) | no (p ≈ 1.0) | Never learned |
| 2-step | ood_wide | no (below −1000) | no (0.01) | no | Never learned |
| 2-step | ood_tight | no (0.68–0.69) | no† | no | Never learned |
| 2-step | ood_ecc | no (0.25–0.31) | no† | no | Never learned |
| 100-step | in range | no (0.965–0.968) | no† (0.87–0.88) | no | Never learned |
| 100-step | ood_wide | no (below −2000) | no (about 0) | no | Never learned |
| 100-step | ood_tight | no (0.87–0.97) | no† (0.67–0.73) | no for 2 seeds, yes for 1 | Never learned (seed 1: Explanation unfaithful) |
| 100-step | ood_ecc | no (0.85–0.87) | no† (0.13–0.24) | no | Never learned |
| truth control | in range | yes | no† (0.90) | yes, with the fallback | (best case: correct, cannot be shown faithful) |
| truth control | ood_wide | yes | yes (0.999) | yes | Discovery works |

† the faithfulness test is uninformative on that set: no formula of position
could pass it there even for a perfect model.

**Inside view** (held-out last-token probes, in range; probes were not run out
of range):

| Model | Learned (behavior) | Probe reports force (≥ 0.99)? | Selective? | Outcome |
|---|---|---|---|---|
| 2-step | no (0.45–0.47) | no: F_x 0.943, F_y 0.868 | no: the 1/r control scores 0.98–1.00 | Never learned, by the pre-registered test |
| 2-step, under the paper's in-sample protocol | no | yes: 0.998–1.000 | no | Explanation unfaithful |
| 100-step | no (0.965–0.968) | no: F_x 0.816 (geometry: a 0.996) | no: random weights give a 0.992 | Never learned for force; geometry readable but not selective |

What these tables say, in plain terms:

1. **Every model cell is "Never learned" under the thresholds as registered.**
   That is the verdict, and it should be reported as such. But the label
   over-reads the evidence for the 100-step model, whose implied accelerations
   match the true ones at R² 0.97, and it rests on a bar (0.99 after a 24.5×
   amplification of position error) that turned out to be very hard to reach.
   With a bar of 0.95 the 100-step models in range would count as learned and
   their outcome would be **Learned but hidden**: behavior close to the law, no
   inverse-square formula recovered. This is a sensitivity note, not a changed
   verdict.
2. **"Discovery works" appears only for the truth control.** The method finds
   an inverse-square central force when it is given a perfect predictor, with
   the weighted search, on radii where the time step resolves the law. It is
   Faithful as well as Correct only on ood_wide, where almost all radii are
   resolved.
3. **The stage that failed is not the one the framework expected.** The paper's
   two stages are "did the model learn the law" and "did the explanation
   report it". Here a third thing failed first: the *measurement* that both
   grades depend on. The readout turns a position error of 0.02 to 0.07 into an
   acceleration error as large as the force at most radii, and the time step
   makes the "true" acceleration velocity-dependent at small radii. The
   noisy-truth control shows that a model which *had* learned Newton exactly,
   with this much position error, would land in the same cell.
4. **The inside view, scored the paper's way, lands in "Explanation
   unfaithful".** In-sample probes say the 2-step model is Newtonian (0.999).
   Held out, the same probes score 0.87 to 0.94, a wrong 1/r law is decoded
   better than the right one, an untrained network scores 0.82, and the
   model's behavior matches Newtonian accelerations at R² 0.45. The probe is
   reporting something about position that a force law happens to be a
   function of.
5. **The outside view manufactures laws from nothing.** An untrained network
   reads out as a faithful, central, linear force. Faithfulness and direction
   alone would have certified it. Only grading against the known law caught
   it, which is the paper's argument for using physics as a test bed.
6. **"Correct but unfaithful" showed up once, weakly.** One 100-step formula
   describes the true ood_tight orbits (R² 0.992) better than it describes the
   model it came from (0.73). On a radius range that narrow the test is weak,
   so this is an illustration of the cell, not evidence for H3.

## Exploratory addition, after results: a 2-step model trained without input noise

**Status.** This was added after the results above were known, at Mridul's
request for a Newtonian model the method could find (`PREREGISTRATION.md`
section 13). It is not a pre-registered test. Same architecture, data,
readout, searches, grading and thresholds; the only change is
`noise_scale = 0` in training. Three seeds, trained on the GPU. Files:
`results/noise_free/` and the `noise_free` rows of `results/symreg/`.

**Why try it.** The upstream recipe adds noise of scale 0.1 to the inputs,
about the distance a planet moves in one step. A 2-step model trained that way
cannot predict precisely, and the noisy-truth control showed that this much
position error is enough to defeat the readout.

**Behavior: these models pass the "learned" bar.**

| 2-step model | Clean test MSE | Median position error | R²(â, a_FD) in range | Median relative error | Median signal-to-noise |
|---|---:|---:|---:|---:|---:|
| upstream recipe (noise 0.1), 3 seeds | 4.2e-3 | 0.067 | 0.45, 0.45, 0.47 | 1.70 | 0.59 |
| no input noise, seed 1 | 4.8e-6 | 0.0022 | **0.999** | 0.040 | 24.7 |
| no input noise, seed 2 | 7.7e-6 | 0.0026 | **0.998** | 0.054 | 18.4 |
| no input noise, seed 3 | 2.1e-5 | 0.0044 | **0.993** | 0.096 | 10.4 |

Signal-to-noise is above 1 in every radius bin (1.3 in the outermost).

**Outside view: an inverse-square central force comes back, and narrowly
misses the registered test.** Weighted search, chosen formulas:

| Model | a_x | a_y |
|---|---|---|
| truth control (for comparison) | −x / (r³ + 0.0076) | −1.012·y / (r³ + 0.0070) |
| no input noise, seed 1 | −x / (r³ + 0.0075) | −1.133·y / (r² + 0.0255)^(3/2) |
| no input noise, seed 2 | −x / (r³ + 0.0075) | −0.019·x − y / (r² + 0.0194)^(3/2) |
| no input noise, seed 3 | −1.241·x / (r² + 0.125)² − 0.039·y | (a longer rational form) |

For seeds 1 and 2 the x-component is the truth control's formula to three
digits. Graded with the registered thresholds (correctness with the fallback,
which is the interpreted version in range):

| Model | Learned | R²(formula, â), all radii | Faithful | Cosine (≥ 0.999) | p (1.95–2.05) | k (within 10% of 0.999) | Correct | R²(formula, a_FD), resolved | Outcome |
|---|---|---:|---|---:|---:|---:|---|---:|---|
| truth control | yes | 0.896 | no† | 1.000 | 1.972 | 0.987 | **yes** | 0.994 | — |
| no input noise, seed 1 | **yes** | 0.899 | no† | 0.999 | **1.947** | 1.024 | **no** | 0.994 | Learned but hidden |
| no input noise, seed 2 | **yes** | 0.899 | no† | 0.995 | **1.948** | 0.970 | **no** | 0.991 | Learned but hidden |
| no input noise, seed 3 | **yes** | 0.896 | no† | 0.953 | 2.219 | 0.974 | no | 0.983 | Learned but hidden |

† uninformative in range, as for every subject.

Stated plainly:

- **By the thresholds as registered, none of the three formulas is Correct,**
  so the outcome for all three is "Learned but hidden". Seeds 1 and 2 miss the
  exponent window by 0.003 and 0.002 (seed 2 also misses the direction bar,
  0.995 against 0.999). Seed 3 is not close. No threshold was moved.
- **In substance, the search did recover the law from seeds 1 and 2:** a
  central force with exponent 1.95, strength within 3% of the reference, and
  an x-component identical to the best case's. The softening term that the
  search adds to fit the finite difference at small radii is what pulls the
  fitted exponent just under the window. The truth control's formula carries
  the same term and lands at 1.972.
- **On the radii where the comparison is fair, these formulas are faithful.**
  R²(formula, â) on resolved radii is 0.991, 0.987 and 0.978, and Newton's law
  itself scores 0.992, 0.991 and 0.987 against these models (0.21 to 0.25
  against the upstream-recipe 2-step models). These are diagnostic numbers;
  under amendment A3 they decide no verdict.
- **The as-written search fails here too.** It returns −2.1·x/r² to −2.3·y/r²
  (exponent 1.00) for all three models, exactly as it did for the truth
  control.

So the chain of evidence is: remove the training noise, and the same
architecture becomes behaviorally Newtonian in range; give that model to the
same outside view, and the inverse-square form appears. That supports the
reading of the main result as a measurement failure and not as evidence that a
2-step transformer cannot hold the law. It is one post-hoc comparison with
three seeds, and one of the three did not yield the form.

**Out of range, this is where H3's pattern shows up.** The noise-free models
are Newtonian only inside the training box. On ood_wide (the set where both
tests are informative):

| Model | R²(â, a_FD) on ood_wide | R²(in-range formula, â) | R²(in-range formula, a_FD) | Correct | Outcome |
|---|---:|---:|---:|---|---|
| no input noise, seed 1 | −1215 | 0.001 | **0.996** | yes | **Explanation unfaithful (describes the world, not the model)** |
| no input noise, seed 2 | −1001 | 0.001 | 0.988 | no (by 0.002) | Never learned |
| no input noise, seed 3 | −817 | −0.003 | −1.08 | no | Never learned |

For seed 1 the formula read from the model in range is a correct description
of the true ood_wide orbits (0.996; direction 0.999, exponent 1.97, strength
1.03) and says nothing about what the model does there (0.001). The model
follows the law in range and abandons it outside; the formula keeps describing
the world. That is "faithful in range, unfaithful out of range" as H3 meant
it, in one seed, with the caveat that "faithful in range" holds only on the
resolved radii (0.991), which the registered faithfulness test does not use.
With the fallback the same cell appears for seed 1 on ood_tight (0.991 against
a_FD, 0.76 against the model) and ood_ecc (0.994 against 0.29).

**Inside view on the noise-free models.** Held-out force probes: F_x 0.935,
0.993, 0.991 and F_y 0.943, 0.983, 0.983 (means 0.973 and 0.970, against 0.943
and 0.868 for the upstream recipe). Two of three seeds clear 0.99 for F_x and
none for F_y. The wrong-law 1/r control still scores higher than the true law
in every seed (0.996 to 1.000). So a model that is Newtonian in behavior gives
a somewhat better force probe, and the probe is still not selective for the
inverse-square law.

## Round two: registered, piloted, dropped

**Status.** A second pre-registered test,
[`PREREGISTRATION_ROUND2.md`](PREREGISTRATION_ROUND2.md), committed before its
pilot. After the pilot the only options were to run it as written or to drop
it. The registered go rule was not met and it was dropped. Seeds 4, 5 and 6
were never used and no round-two model exists. What follows is the pilot,
which ran on the truth control and on the three *exploratory* noise-free
models; those models stay exploratory here too.

**What round two would have changed.** Three things, each aimed at a
measurement problem round one exposed: models trained without input noise;
the search fitted only on radii where the time step resolves the law; and
faithfulness graded on those radii as well. "Learned" stayed on the full
grading sample. Thresholds were unchanged. The cutoffs were fixed in advance
from the true orbits alone (r ≥ 0.456 in range, 0.572 on ood_wide, 0.409 on
ood_tight, 0.607 on ood_ecc). It also added a probe selectivity rule (trained
minus randomized-weights R² ≥ 0.10 for F_x, F_y and |F|) and a noisy-truth
control for every model; neither was reached.

**Go rule.** Go only if (1) the truth-control formula is Faithful and Correct
under the round-two rules, and (2) at least one of the three exploratory
models lands in Discovery works.

**Pilot result.** Search fitted on resolved radii, in range:

| Subject | a_x | a_y |
|---|---|---|
| truth control | −0.9992·x / r³ | −y / (r³ + 0.0012) |
| no input noise, seed 1 | x·(0.062 − 0.853 / (r² − 0.147)) | (a two-term rational form) |
| no input noise, seed 2 | (a rational form with a small y term) | −0.030·x − 1.007·y / r³ − 4.5e-6·y⁹ |
| no input noise, seed 3 | −1.508·x / (r² + 0.2125)² − 0.039·y | (a longer form) |

| Subject | Learned (all rows) | R²(formula, â), resolved rows | Faithful | Cosine | p | k (ref 0.999) | Correct | Outcome |
|---|---|---:|---|---:|---:|---:|---|---|
| truth control | yes | 0.995 | **yes** | 1.000 | 1.998 | 0.998 | **yes** | **Discovery works** |
| no input noise, seed 1 | yes (0.999) | 0.982 | no | 0.998 | 1.834 | 1.040 | no | Learned but hidden |
| no input noise, seed 2 | yes (0.998) | 0.992 | yes | 0.986 | 1.846 | 1.045 | no | Learned but hidden |
| no input noise, seed 3 | yes (0.993) | 0.983 | no | 0.960 | 2.086 | 0.952 | no | Learned but hidden |

Condition 1 is met. Condition 2 is not: no exploratory model lands in
Discovery works. **Round two was therefore dropped.**

**What the pilot shows.**

- **The instrument is fixed on perfect data.** Fitted only where the time step
  resolves the law, the search returns Newton's law itself, with no softening
  term, in all three search seeds (exponents 2.000, 1.998, 2.000). It is
  Faithful and Correct in range, and the same formula is Faithful and Correct
  on all three out-of-range sets (R² 0.994 to 0.999 against the true orbits on
  their resolved rows). Every ceiling is informative on every set. Under these
  rules, "Discovery works" is reachable.
- **The models' formulas moved away from Newton, not toward it.** With the
  all-radii fit the exploratory seeds 1 and 2 gave exponents 1.947 and 1.948.
  With the resolved-radii fit they give 1.834 and 1.846. The small radii that
  were removed are where these models' signal-to-noise is highest (roughly 20
  to 75).
  What remains includes the outer bins, where it falls to between 1 and 5.
- **The law is in the behavior and the search does not return it.** Newton's
  law itself, graded as a formula, scores R² 0.992, 0.991 and 0.987 against
  these three models on the resolved rows. For seeds 1 and 2 that is above the
  0.99 bar, so Newton's law would have been both Faithful and Correct had the
  search returned it. The search prefers other formulas because its
  relative-error loss gives the outer radius bins equal weight, and there the
  models carry a small systematic bias (terms like 0.06·x, a position bias of
  about 0.25%) that is as large as gravity. On the search's own loss the
  chosen formulas beat Newton's law by a little (relative R² 0.936 against
  0.934 for seed 1, 0.973 against 0.938 for seed 2).
- **So "Learned but hidden" is the accurate label, and the pilot says why.**
  The model follows the law to R² 0.99; the explanation method reports a
  different formula because of how it weighs error across radii. That is a
  property of the explanation method, which is the paper's second stage.

**What this does not show.** It is a pilot on three exploratory seeds, with
one search protocol. It does not show that no explanation method would
recover the law from these models, and it says nothing about the 100-step
context without noise, which was never trained.

## Hypotheses

| | Hypothesis | Result |
|---|---|---|
| H1 | Probes find force in the 2-step model and geometry in the 100-step model | **Mixed.** Geometry passes (a 0.996, LRL 0.998). Force fails the held-out bar (F_x 0.943, F_y 0.868 against 0.99), though it reproduces under the paper's in-sample protocol (0.999). The ordering between the two models is as the paper says. |
| H2 | The outside view returns an inverse-square central force for the 2-step model, and perhaps for the 100-step model | **Not supported.** 2-step: a 1/r central force in all three seeds. 100-step: no consistent form; exponents 2.04, 1.28, 1.03. The predicted inside/outside disagreement did not occur. The noisy-truth control fails the same way, so this says more about the readout than about the models. |
| H3 | Out of range the formula stops being faithful to at least one model | **Not testable as registered.** No formula was Faithful in range, and that test could not have been passed. Faithfulness does fall out of range in every case, to about zero on ood_wide. |
| H4 | Randomized weights: the outside view finds no law; probes may still score high | **Supported as registered, with a twist.** The formula is not Correct (exponent −0.9), but it is a clean, faithful, central force created by the readout itself. Probes on untrained models score 0.82 for F_x and 0.99 for a. |

## Caveats

- **One physical system, one known law.** Nothing here says how these methods
  behave when the law is not known in advance, which is the case that matters.
- **Three seeds per context,** and one architecture, at upstream's size.
- **The time step is coarse.** At Δt = 0.202 the finite difference is not the
  law inside r ≈ 0.46 and depends there on velocity as well as position. The
  outside view was given position only. Much of what could not be graded
  traces back to this, not to the models.
- **The readout amplifies error 24.5 times.** With these models that puts the
  signal below the noise over most of the radius range (figure 5).
- **The Newton framing.** Computing an acceleration from positions, and
  regressing it on position, is a choice that already has Newton's kind of law
  in it. The randomized-weights control shows the framing is not neutral: a
  model that predicts nothing reads out as a linear central force.
- **Raw R² is dominated by small radii,** where accelerations are hundreds of
  times larger. The faithfulness and "learned" verdicts inherit that. Median
  relative errors and per-radius tables are in `results/tables.md`.
- **Probe R² on a heavy-tailed target is unstable.** F_x = −x/r³ takes its
  variance from a few perihelion samples, which is why held-out force R²
  ranges from 0.79 to 0.98 across seeds and components.
- **Symbolic regression is a stochastic search.** Verdicts use the best of
  three searches; on the synthetic benchmark one such search fails about one
  time in five. The three seeds' formulas are in `results/symreg/`.
- **The weighted loss was chosen after seeing PySR's default fail on synthetic
  data,** before any orbit existed. The as-written protocol was also run and is
  reported.

## Deviations from the pre-registration

All are recorded, with dates and reasons, in `PREREGISTRATION.md` sections 10
to 12. In short:

1. **Time step 20/99, last-token probes, and a weighted search protocol** were
   settled before the pre-registration was written (its section 2).
2. **Library B was not run** (Mridul's decision, two-hour limit). Whether a
   richer operator set invents spurious structure is not answered here.
3. **Noisy-truth controls** were run for seed 1 of each context only. Seeds 2
   and 3 were not run.
4. **Out-of-range refits** were run only on ood_wide, for the seed-1 model of
   each context (2 of the planned 18). Grading the in-range formula out of
   range was done for all six models on all three sets.
5. **The optional context-10 model was not trained.**
6. **Four amendments before results** (section 11): the radius range of rows
   kept is reported and the 2-step models are also graded on all t; the 5%
   finite-difference fallback applies to correctness only; "learned" was
   confirmed to be behavior-only.
7. **The reproduction check failed for force** and work continued on Mridul's
   decision (section 12). No threshold was changed at any point.
8. **One exploratory addition after results** (section 13): 2-step models
   trained without input noise. It is reported separately and changes no
   pre-registered verdict.
9. **Round two** has its own pre-registration and was dropped under its go
   rule after the pilot (`PREREGISTRATION_ROUND2.md`, section 12).
10. **One search crashed the backend** (Julia, "Illegal instruction") during the
   control searches and took the queued searches with it. The runner was
   changed to give every search its own process and the missing searches were
   rerun; all 32 control searches then completed. Searches are deterministic,
   so the rerun does not change what a search returns.

## What was run

Commands, in order, are in [`REPRODUCE.md`](REPRODUCE.md). The searches were
launched with `scripts/run_symreg.py` on 10 workers, with library A and both
protocols:

1. in range: the truth control and the six trained models;
2. in range: the randomized-weights control and the noisy-truth control, seed
   1 of each context;
3. on ood_wide: a refit for the seed-1 model of each context. (The conditional
   swap of section 10, item 5, was not triggered: the truth-control formula
   passed on the resolved range.)
4. exploratory, after results: the three 2-step models trained without input
   noise, in range;
5. round-two pilot: the truth control and the same three exploratory models,
   in range, with the search fitted on resolved radii only
   (`--protocols weighted_resolved`).

The script `scripts/run_all_symreg.sh` runs items 1 to 3 as first planned
(refits on all three out-of-range sets); the refits on ood_tight and ood_ecc
were cancelled for time.

Every search is serial and deterministic (`deterministic=True`,
`parallelism="serial"`, fixed `random_state`); ten ran at a time in separate
processes.

## Files

| File | Contents |
|---|---|
| `results/tables.md` | every table, generated from the files below |
| `results/data_summary.json` | data sets: ranges, seeds, hashes |
| `results/training/` | per-model config, losses, wall time, upstream's in-training probe scores |
| `results/probes/` | per-site and best-layer probe scores, reproduction check |
| `results/readout/` | accuracy, signal-to-noise, resolved bins, rows summary, quick checks |
| `results/symreg/<set>/<subject>/` | chosen formulas and the full hall of fame of every search |
| `results/symreg/*.csv` | formulas, grades, ceilings, verdicts |
| `results/pysr_synthetic/` | the synthetic benchmark of the search tool |
| `results/noise_free/` | readout and probes of the exploratory 2-step models trained without input noise |
| `results/round2/pilot/` | the round-two pilot: formulas, grades, verdicts and tables |
| `figures/` | figures 1 to 5 |
| `MANIFEST.md` | SHA-256 of the data, checkpoints and readout tables |
