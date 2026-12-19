"""Core statistics implemented from scratch (no scipy).

Normal CDF via math.erf; inverse normal CDF via Acklam's rational
approximation (|error| < 1.15e-9).  On top of those: two-proportion
z-test, confidence intervals for the difference and relative lift,
power and sample-size calculations, and a sample-ratio-mismatch
(SRM) chi-square check.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Inverse standard-normal CDF (Acklam's approximation)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285984469534e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    p_low, p_high = 0.02425, 1 - 0.02425
    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    elif p > p_high:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
              ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    else:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    # Two Newton steps against the exact (erf-based) CDF polish the
    # rational approximation to near machine precision.
    for _ in range(2):
        pdf = math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
        x -= (norm_cdf(x) - p) / pdf
    return x


@dataclass
class ProportionTestResult:
    control_rate: float
    treatment_rate: float
    absolute_difference: float
    relative_lift: float
    z_statistic: float
    p_value: float                # two-sided
    ci_difference: tuple[float, float]
    ci_relative_lift: tuple[float, float]
    alpha: float

    @property
    def significant(self) -> bool:
        return self.p_value < self.alpha


def two_proportion_z_test(
    control_successes: int,
    control_n: int,
    treatment_successes: int,
    treatment_n: int,
    alpha: float = 0.05,
) -> ProportionTestResult:
    """Pooled two-proportion z-test with Wald CIs.

    The CI for the difference uses the *unpooled* standard error
    (standard practice); the z statistic uses the pooled SE under H0.
    Relative-lift CI uses the delta method on log(rate ratio).
    """
    if min(control_n, treatment_n) <= 0:
        raise ValueError("sample sizes must be positive")
    p_c = control_successes / control_n
    p_t = treatment_successes / treatment_n
    pooled = (control_successes + treatment_successes) / (control_n + treatment_n)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / control_n + 1 / treatment_n))
    diff = p_t - p_c
    z = diff / se_pooled if se_pooled > 0 else 0.0
    p_value = 2 * (1 - norm_cdf(abs(z)))

    se_diff = math.sqrt(
        p_c * (1 - p_c) / control_n + p_t * (1 - p_t) / treatment_n
    )
    z_crit = norm_ppf(1 - alpha / 2)
    ci_diff = (diff - z_crit * se_diff, diff + z_crit * se_diff)

    # Delta method for log(p_t / p_c).
    if p_c > 0 and p_t > 0:
        se_log_ratio = math.sqrt(
            (1 - p_t) / (treatment_n * p_t) + (1 - p_c) / (control_n * p_c)
        )
        log_ratio = math.log(p_t / p_c)
        ci_lift = (
            math.exp(log_ratio - z_crit * se_log_ratio) - 1,
            math.exp(log_ratio + z_crit * se_log_ratio) - 1,
        )
        lift = p_t / p_c - 1
    else:
        ci_lift, lift = (float("nan"), float("nan")), float("nan")

    return ProportionTestResult(
        control_rate=p_c,
        treatment_rate=p_t,
        absolute_difference=diff,
        relative_lift=lift,
        z_statistic=z,
        p_value=p_value,
        ci_difference=ci_diff,
        ci_relative_lift=ci_lift,
        alpha=alpha,
    )


def required_sample_size_per_group(
    baseline_rate: float,
    minimum_detectable_effect: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Per-group n to detect an absolute MDE (normal approximation)."""
    p1 = baseline_rate
    p2 = baseline_rate + minimum_detectable_effect
    if not (0 < p1 < 1 and 0 < p2 < 1):
        raise ValueError("rates must be in (0, 1)")
    p_bar = (p1 + p2) / 2
    z_alpha = norm_ppf(1 - alpha / 2)
    z_beta = norm_ppf(power)
    numerator = (
        z_alpha * math.sqrt(2 * p_bar * (1 - p_bar))
        + z_beta * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    ) ** 2
    return math.ceil(numerator / minimum_detectable_effect**2)


def achieved_power(
    baseline_rate: float,
    effect: float,
    n_per_group: int,
    alpha: float = 0.05,
) -> float:
    """Power of a two-sided test at a given per-group sample size."""
    p1, p2 = baseline_rate, baseline_rate + effect
    p_bar = (p1 + p2) / 2
    se_null = math.sqrt(2 * p_bar * (1 - p_bar) / n_per_group)
    se_alt = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n_per_group)
    z_alpha = norm_ppf(1 - alpha / 2)
    return float(norm_cdf((abs(effect) - z_alpha * se_null) / se_alt))


def sample_ratio_mismatch(
    control_n: int, treatment_n: int, expected_treatment_share: float = 0.5
) -> dict[str, float]:
    """Chi-square SRM check: is the observed split compatible with design?

    For 1 df, the chi-square survival function is 2*(1 - Phi(sqrt(x))).
    A tiny p-value (< 0.001 is a common alarm threshold) suggests a
    randomisation/logging bug, and results should not be trusted.
    """
    total = control_n + treatment_n
    exp_t = total * expected_treatment_share
    exp_c = total - exp_t
    chi2 = (treatment_n - exp_t) ** 2 / exp_t + (control_n - exp_c) ** 2 / exp_c
    p_value = 2 * (1 - norm_cdf(math.sqrt(chi2)))
    return {"chi_square": chi2, "p_value": p_value}
