"""Simulated experiment + decision report.

Scenario (synthetic, seeded): a checkout-page redesign is tested
against the current page.  Baseline conversion is 10%; the redesign's
true effect in the simulation is +0.8 percentage points.  The module
runs the full workflow an analyst would: pre-register sample size from
an MDE, simulate the experiment, check SRM, run the z-test, and turn
the numbers into a ship / no-ship decision with the caveats that
matter (power actually achieved, CI width vs. practical significance).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .stats import (
    achieved_power,
    required_sample_size_per_group,
    sample_ratio_mismatch,
    two_proportion_z_test,
)


@dataclass
class ExperimentConfig:
    baseline_rate: float = 0.10
    true_effect: float = 0.008          # +0.8pp, known only to the simulator
    minimum_detectable_effect: float = 0.008
    alpha: float = 0.05
    target_power: float = 0.80
    daily_traffic_per_group: int = 4000
    seed: int = 42


def simulate_experiment(config: ExperimentConfig) -> dict:
    rng = np.random.default_rng(config.seed)
    n_per_group = required_sample_size_per_group(
        config.baseline_rate,
        config.minimum_detectable_effect,
        alpha=config.alpha,
        power=config.target_power,
    )
    control = rng.binomial(1, config.baseline_rate, size=n_per_group)
    treatment = rng.binomial(
        1, config.baseline_rate + config.true_effect, size=n_per_group
    )
    return {
        "n_per_group_planned": n_per_group,
        "control_n": int(len(control)),
        "treatment_n": int(len(treatment)),
        "control_successes": int(control.sum()),
        "treatment_successes": int(treatment.sum()),
        "planned_duration_days": round(
            n_per_group / config.daily_traffic_per_group, 1
        ),
    }


def analyse(config: ExperimentConfig, sim: dict) -> dict:
    result = two_proportion_z_test(
        sim["control_successes"],
        sim["control_n"],
        sim["treatment_successes"],
        sim["treatment_n"],
        alpha=config.alpha,
    )
    srm = sample_ratio_mismatch(sim["control_n"], sim["treatment_n"])
    power_at_true_effect = achieved_power(
        config.baseline_rate, config.true_effect, sim["n_per_group_planned"],
        alpha=config.alpha,
    )

    if srm["p_value"] < 0.001:
        decision = "INVALID - sample ratio mismatch; investigate randomisation"
    elif result.significant and result.absolute_difference > 0:
        decision = "SHIP - statistically significant positive effect"
    elif result.significant:
        decision = "DO NOT SHIP - statistically significant negative effect"
    else:
        decision = "INCONCLUSIVE - not significant; do not ship on this evidence"

    return {
        "control_rate": round(result.control_rate, 4),
        "treatment_rate": round(result.treatment_rate, 4),
        "absolute_difference_pp": round(result.absolute_difference * 100, 3),
        "relative_lift_pct": round(result.relative_lift * 100, 2),
        "ci_difference_pp": [round(v * 100, 3) for v in result.ci_difference],
        "ci_relative_lift_pct": [
            round(v * 100, 2) for v in result.ci_relative_lift
        ],
        "z_statistic": round(result.z_statistic, 3),
        "p_value": round(result.p_value, 5),
        "significant_at_alpha": bool(result.significant),
        "srm_chi_square": round(srm["chi_square"], 4),
        "srm_p_value": round(srm["p_value"], 4),
        "power_at_true_effect": round(power_at_true_effect, 3),
        "decision": decision,
    }


def false_positive_rate_under_peeking(
    n_simulations: int = 2000,
    n_per_group: int = 20000,
    baseline_rate: float = 0.10,
    peeks: int = 10,
    alpha: float = 0.05,
    seed: int = 123,
) -> dict:
    """Why you must not peek: simulate A/A tests checked repeatedly.

    With no true effect, a single end-of-test check rejects ~alpha of
    the time; checking at `peeks` equally spaced points and stopping
    at the first 'significant' result inflates the false-positive
    rate several-fold.  Vectorised with cumulative binomial draws.
    """
    rng = np.random.default_rng(seed)
    chunk = n_per_group // peeks
    # increments[sim, peek, group]
    increments = rng.binomial(
        chunk, baseline_rate, size=(n_simulations, peeks, 2)
    )
    cumulative = np.cumsum(increments, axis=1)
    ns = chunk * np.arange(1, peeks + 1)
    p_c = cumulative[:, :, 0] / ns
    p_t = cumulative[:, :, 1] / ns
    pooled = (cumulative[:, :, 0] + cumulative[:, :, 1]) / (2 * ns)
    se = np.sqrt(pooled * (1 - pooled) * 2 / ns)
    z = np.abs(p_t - p_c) / se
    from .stats import norm_ppf

    z_crit = norm_ppf(1 - alpha / 2)
    ever_significant = (z > z_crit).any(axis=1)
    final_significant = z[:, -1] > z_crit
    return {
        "n_simulations": n_simulations,
        "peeks": peeks,
        "alpha": alpha,
        "false_positive_rate_single_check": round(float(final_significant.mean()), 4),
        "false_positive_rate_with_peeking": round(float(ever_significant.mean()), 4),
    }
