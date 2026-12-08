# PersonalizationGain

**How much does a personalization gain move if you measure it on a different
episode?** This repo answers that question and reproduces the results of
*How Precise Is a Personalization Gain? Episode Repeatability in Wearable
Activity Recognition* (NeurIPS 2026 Workshop on Continual Learning in the Era
of Foundation Models and Embodied Agents, CL4FMAgents). The installable
package is `repgain`.

Cohort-average personalization gains are routinely reported as evidence that
a per-user adapter works, and per-user gains drive decisions about whether to
keep, update or withdraw an adapter. How precisely a single held-out episode
measures that per-user gain is usually not reported. On MotionSense, scoring
one fixed adapter on two episodes of the same user and activity gives an
episode repeatability scale of sigma = .120 in accuracy units, against a
median activity-level gain magnitude of .065; positive-gain status changes
between the two episodes in 23% (15/66) of eligible cells.

![Left: 24 participants' personalization gains sorted against the cohort mean and two scenario reference scales; most gains are smaller than both. Right: the same user-activity gain measured on two separate episodes by one fixed adapter, scattered against the diagonal, colored by activity.](assets/overview.png)

*(a) Each participant's gain under the standard design. The cohort mean
(+.045, dashed) is positive, while 17 and 22 of 24 gains lie within the
paper's two six-activity scenario reference scales, ±.087 (uncorrelated
triplets) and ±.124 (no further averaging), derived from the measured
three-activity repeatability. These are descriptive reference scales for
comparing magnitudes, not individual significance thresholds: a gain inside
them does not show that a user did not benefit, and a gain outside them does
not show that one did. (b) The same (user, activity) gain, measured by one
fixed adapter on two different held-out episodes; a perfectly repeatable
measurement would sit on the diagonal. Positive-gain status, (gain > 0),
changes in 15 of 66 cells where at least one gain is nonzero; 6 of those have
strictly opposite signs (shaded quadrants). Regenerate with `make figures`.*

`repgain` is the diagnostic that catches this, packaged so any
personalization study can run it on its own results:

```python
from repgain import RepeatabilityCheck

check = RepeatabilityCheck(n_boot=2000, seed=0)
report = check.run(df)   # columns: subject, episode, gain [, group]
print(report.summary())
report.plot()
```

`df` needs two measurements of the same (subject, group) cell's gain, taken
from one **fixed** adapter scored on two separate episodes. If you only have
raw scores under two conditions, pass `condition` + `score` columns instead
of `gain` and `RepeatabilityCheck` derives it for you.

## What this measures, concretely

In MotionSense, three of the six activities are recorded three times per
participant (the other three twice). For each of those three activities we
hold out two recordings, fit one adapter on the remaining thirteen trials,
and score that same fixed adapter on each held-out recording separately. This
gives two measurements of the same (user, activity) gain. The root-mean-square
scale of their difference is the *episode repeatability* reported in the
paper: `sigma = sqrt(mean((gain_1 - gain_2)^2) / 2)`.

No mean difference is subtracted. Reading sigma as a single-episode error
standard deviation additionally assumes equal variances, no systematic shift
and uncorrelated episode errors. The paired recordings come from one session,
so sigma combines recording-to-recording variation with finite-window
estimation variation; variation across days or remounted devices is not
measured.

## Repository layout

```
assets/              static copies of figures/*.png, committed only so they
                     render on GitHub -- regenerate with `make figures` and
                     `cp figures/{overview,repeatability}.png assets/`,
                     never hand-edit
src/repgain/        installable package: the estimator, the bootstrap, the adapter
experiments/        Stage 1 (needs raw MotionSense data): feature extraction,
                     backbone + per-user adapter fitting -> small cached CSVs in results/
analysis/            Stage 2 (CPU only, reads only the cached CSVs in results/):
                     covariance check, stratified repeatability, bootstrap,
                     Figure 1(b) correction, paper macros
paper/               claims.yaml (every reported number -> script -> expected
                     value) and make_figures.py, which regenerates figures/
results/              committed, small, frozen Stage 1 outputs (and the Stage 2
                     outputs they regenerate, gitignored so `make figures`
                     always proves it can reproduce them)
tests/               unit tests for src/repgain, and test_claims.py
```

## Reproducing the paper

```bash
make setup     # uv-managed virtualenv + locked dependencies
make test      # unit tests for src/repgain
make figures   # regenerate figures/ and results/generated_macros.json
               # from the committed results/ cache -- CPU, a few seconds,
               # no dataset download required
make full      # Stage 1: clone MotionSense, extract features, fit the
               # backbone + adapters, refresh results/ -- needs network access
               # and a few minutes on CPU (no GPU is used anywhere)
```

`make test` also runs `tests/test_claims.py`, which recomputes every macro in
`paper/claims.yaml` from the committed cache and checks it against the value
actually printed in the paper.

`make figures` also regenerates the paper's actual Figure 1, bit-for-bit:

<img src="assets/repeatability.png" alt="Figure 1 from the paper: episode variation vs. gain magnitude, and per-user gains against episode-repeatability reference scales" width="520">

*(a) |episode gain difference| vs. |activity-level gain|, over the 72 (user,
activity) cells with a repeated episode. (b) Per-user gains against the two
scenario reference scales, ±.087 and ±.124, derived from the measured
three-activity repeatability (sigma_3 = .063).*

## Data

The analysis uses one public dataset, [MotionSense](https://github.com/mmalekzadeh/motion-sense)
(MIT License, included at `experiments/MOTIONSENSE_LICENSE.txt`). Raw
recordings are not redistributed here; `make full` fetches them. The
committed files under `results/` are small, deterministic, aggregated
feature/outcome tables (per-window features, per-user gains, per-design
summaries) derived from that data under its MIT terms, not the recordings
themselves.

## Citation

See `CITATION.cff`.

## License

Code is MIT licensed (`LICENSE`). This is independent of the MotionSense
dataset's own MIT license noted above.
