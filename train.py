"""Run the simulated A/B experiment end-to-end; write results.json.

(Named train.py for consistency with the other portfolio projects;
here it runs the analysis pipeline rather than training a model.)
"""
from __future__ import annotations

import json
from pathlib import Path

from src.experiment import (
    ExperimentConfig,
    analyse,
    false_positive_rate_under_peeking,
    simulate_experiment,
)
from src.stats import required_sample_size_per_group


def main() -> dict:
    config = ExperimentConfig()
    sim = simulate_experiment(config)
    analysis = analyse(config, sim)
    peeking = false_positive_rate_under_peeking()

    # Sample-size table: how required n explodes as the MDE shrinks.
    sample_size_table = {
        f"mde_{mde_pp}pp": required_sample_size_per_group(
            config.baseline_rate, mde_pp / 100
        )
        for mde_pp in (0.2, 0.5, 0.8, 1.0, 2.0)
    }

    results = {
        "scenario": (
            "synthetic checkout redesign test; baseline conversion 10%, "
            "true effect +0.8pp known only to the simulator (seed=42)"
        ),
        "design": {
            "baseline_rate": config.baseline_rate,
            "minimum_detectable_effect_pp": config.minimum_detectable_effect * 100,
            "alpha": config.alpha,
            "target_power": config.target_power,
            "n_per_group_planned": sim["n_per_group_planned"],
            "planned_duration_days_at_4000_per_group_per_day": sim[
                "planned_duration_days"
            ],
        },
        "observed": {
            "control_n": sim["control_n"],
            "treatment_n": sim["treatment_n"],
            "control_conversions": sim["control_successes"],
            "treatment_conversions": sim["treatment_successes"],
        },
        "analysis": analysis,
        "sample_size_per_group_by_mde": sample_size_table,
        "peeking_simulation": peeking,
    }
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
