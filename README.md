# A/B Test Analysis — Statistics from Scratch

A complete A/B test workflow — design, sample-size calculation,
analysis, validity checks, and a ship/no-ship decision — with all
statistics implemented from scratch (stdlib `math` + numpy, no scipy).

## Problem

Decide whether a product change (here, a checkout-page redesign)
actually improves conversion, how long the test must run to detect a
meaningful effect, and how to avoid the classic pitfalls: underpowered
tests, sample-ratio mismatch, and "peeking" at results early.

## Approach

- **Statistics from scratch** (`src/stats.py`): normal CDF via
  `math.erf`, inverse CDF via Acklam's approximation polished by
  Newton steps, pooled two-proportion z-test, Wald CI for the
  difference, delta-method CI for relative lift, power and
  sample-size formulas, and a chi-square sample-ratio-mismatch check.
- **Simulated experiment** (`src/experiment.py`, synthetic and
  seeded): baseline conversion 10%, true effect +0.8 percentage
  points (known only to the simulator). Sample size is pre-computed
  from the minimum detectable effect at α = 0.05, power = 0.80, then
  the experiment is simulated and analysed end-to-end.
- **Peeking simulation:** 2,000 A/A tests (no true effect) checked
  either once at the end or at 10 equally spaced peeks, stopping at
  the first "significant" result.

## How to run

```bash
pip install -r requirements.txt
python3 train.py                          # writes results.json
python3 -m unittest discover -s tests
```

(`train.py` runs the analysis pipeline; nothing is trained.)

## Results (actual run, seed 42 — see `results.json`)

- **Design:** detecting +0.8pp on a 10% baseline at 80% power needs
  **22,855 users per group** (~5.7 days at 4,000/group/day). Halving
  the MDE roughly quadruples the requirement: 0.2pp needs 356,335
  per group.
- **Observed:** control 9.96% vs treatment 10.72% conversion —
  difference **+0.761pp** (95% CI [0.203, 1.320]pp), relative lift
  **+7.64%** (95% CI [1.98%, 13.62%]), z = 2.673, **p = 0.0075**.
  SRM check passed (p = 1.0, exactly balanced by construction).
- **Decision:** SHIP — statistically significant positive effect,
  with the CI excluding trivial effects.
- **Peeking:** false-positive rate was 3.95% with a single end-of-test
  check but **17.65%** when peeking 10 times — over 3× the nominal
  α = 5%. Don't peek (or use sequential-testing methods).

## Limitations

- The experiment is simulated with a known, constant true effect;
  real tests face novelty effects, day-of-week seasonality,
  interference between users, and metric/data-quality issues.
- Normal-approximation formulas assume large samples and independent
  users; clustered or ratio metrics need delta-method/cluster-robust
  variance estimates.
- Fixed-horizon frequentist analysis only: no sequential monitoring,
  Bayesian decision rules, CUPED variance reduction, or multiple-
  comparison correction across metrics/segments.
