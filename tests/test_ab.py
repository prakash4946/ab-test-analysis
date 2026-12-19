import math
import unittest

from src.experiment import ExperimentConfig, analyse, simulate_experiment
from src.stats import (
    achieved_power,
    norm_cdf,
    norm_ppf,
    required_sample_size_per_group,
    sample_ratio_mismatch,
    two_proportion_z_test,
)


class TestNormalFunctions(unittest.TestCase):
    def test_cdf_known_values(self):
        self.assertAlmostEqual(norm_cdf(0.0), 0.5, places=10)
        self.assertAlmostEqual(norm_cdf(1.959964), 0.975, places=5)

    def test_ppf_inverts_cdf(self):
        for p in (0.01, 0.1, 0.5, 0.9, 0.975, 0.999):
            self.assertAlmostEqual(norm_cdf(norm_ppf(p)), p, places=6)

    def test_ppf_known_value(self):
        self.assertAlmostEqual(norm_ppf(0.975), 1.959964, places=5)


class TestZTest(unittest.TestCase):
    def test_no_difference_gives_p_one(self):
        r = two_proportion_z_test(100, 1000, 100, 1000)
        self.assertAlmostEqual(r.z_statistic, 0.0, places=10)
        self.assertAlmostEqual(r.p_value, 1.0, places=10)
        self.assertFalse(r.significant)

    def test_large_difference_is_significant(self):
        r = two_proportion_z_test(1000, 10000, 1200, 10000)
        self.assertTrue(r.significant)
        self.assertGreater(r.ci_difference[0], 0)
        self.assertAlmostEqual(r.relative_lift, 0.20, places=10)

    def test_ci_contains_point_estimate(self):
        r = two_proportion_z_test(523, 5000, 571, 5000)
        self.assertLessEqual(r.ci_difference[0], r.absolute_difference)
        self.assertGreaterEqual(r.ci_difference[1], r.absolute_difference)


class TestPowerAndSampleSize(unittest.TestCase):
    def test_smaller_mde_needs_more_samples(self):
        n_small = required_sample_size_per_group(0.10, 0.002)
        n_large = required_sample_size_per_group(0.10, 0.02)
        self.assertGreater(n_small, n_large)

    def test_sample_size_achieves_target_power(self):
        n = required_sample_size_per_group(0.10, 0.008, power=0.80)
        self.assertAlmostEqual(achieved_power(0.10, 0.008, n), 0.80, delta=0.02)

    def test_more_power_needs_more_samples(self):
        self.assertGreater(
            required_sample_size_per_group(0.10, 0.01, power=0.9),
            required_sample_size_per_group(0.10, 0.01, power=0.8),
        )


class TestSRMAndPipeline(unittest.TestCase):
    def test_balanced_split_passes_srm(self):
        self.assertGreater(sample_ratio_mismatch(10000, 10050)["p_value"], 0.001)

    def test_skewed_split_fails_srm(self):
        self.assertLess(sample_ratio_mismatch(10000, 8000)["p_value"], 0.001)

    def test_simulated_pipeline_produces_decision(self):
        config = ExperimentConfig()
        analysis = analyse(config, simulate_experiment(config))
        self.assertIn("decision", analysis)
        self.assertTrue(0.0 <= analysis["p_value"] <= 1.0)
        self.assertFalse(math.isnan(analysis["relative_lift_pct"]))


if __name__ == "__main__":
    unittest.main()
