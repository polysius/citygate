"""Statistics for a two-arm online experiment: power, assignment, SRM check and analysis.

Ported from two-stage-recsys src/stats.rs. The formulas follow statsmodels and scipy, so the golden
values in the tests are the ones statsmodels produced for the source repo.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

NORMAL = stats.norm


def normal_upper_quantile(tail: float) -> float:
    """Critical value z such that P(Z > z) = ``tail``."""
    return float(NORMAL.isf(tail))


# --- Power and sample size ---------------------------------------------------------------------


def two_sided_power(effect_size: float, n_per_arm: float, alpha: float) -> float:
    """Power of a two-sided z-test for two equal arms (statsmodels ``NormalIndPower``, ratio 1).

    ``effect_size`` is Cohen's h. With equal arms the effective sample size is ``n_per_arm / 2``.
    """
    critical = normal_upper_quantile(alpha / 2.0)
    shift = effect_size * math.sqrt(n_per_arm / 2.0)
    # Upper tail plus the (tiny) lower tail, exactly as statsmodels adds them.
    return float(NORMAL.sf(critical - shift) + NORMAL.cdf(-critical - shift))


def solve_increasing(power_at: Callable[[float], float], target: float) -> float:
    """The smallest ``x >= 0`` where the increasing function ``power_at`` reaches ``target``.

    Bracket by doubling, then bisect. Power is increasing in both sample size and effect size, which
    is why a plain bisection is enough.
    """
    low, high = 0.0, 1.0
    while power_at(high) < target:
        low, high = high, high * 2.0
    for _ in range(200):
        middle = (low + high) / 2.0
        if power_at(middle) < target:
            low = middle
        else:
            high = middle
    return high


def cohens_h(p1: float, p2: float) -> float:
    return 2.0 * (math.asin(math.sqrt(p1)) - math.asin(math.sqrt(p2)))


def sample_size_per_arm(baseline: float, absolute_lift: float, alpha: float, power: float) -> int:
    """Users needed in each arm to detect ``baseline`` to ``baseline + absolute_lift``."""
    effect = abs(cohens_h(baseline + absolute_lift, baseline))
    return math.ceil(solve_increasing(lambda n: two_sided_power(effect, n, alpha), power))


def minimum_detectable_lift(baseline: float, n_per_arm: int, alpha: float, power: float) -> float:
    """Smallest absolute lift over ``baseline`` that ``n_per_arm`` users per arm can detect."""
    effect = solve_increasing(lambda h: two_sided_power(h, float(n_per_arm), alpha), power)
    # Invert Cohen's h = 2*asin(sqrt(p2)) - 2*asin(sqrt(p1)) for p2.
    angle = math.asin(math.sqrt(baseline)) + effect / 2.0
    if angle > math.pi / 2.0:
        raise ValueError("this sample size cannot detect any lift above the baseline")
    return math.sin(angle) ** 2 - baseline


# --- Assignment and sample ratio mismatch ------------------------------------------------------


def assign_arms(n_users: int, treatment_share: float, seed: int) -> np.ndarray:
    """Random assignment: True means the treatment arm. Exact share, random who."""
    n_treated = round(n_users * treatment_share)  # Python rounds half to even
    in_treatment = np.zeros(n_users, dtype=bool)
    in_treatment[np.random.default_rng(seed).permutation(n_users)[:n_treated]] = True
    return in_treatment


def sample_ratio_mismatch_p_value(n_control: int, n_treatment: int, treatment_share: float) -> float:
    """Chi-square test that the observed arm sizes match the planned split.

    A tiny p-value (the usual alarm is below 0.001) means assignment or logging is broken and the
    experiment result cannot be trusted.
    """
    total = n_control + n_treatment
    expected_control = total * (1.0 - treatment_share)
    expected_treatment = total * treatment_share
    statistic = (n_control - expected_control) ** 2 / expected_control + (
        n_treatment - expected_treatment
    ) ** 2 / expected_treatment
    return float(stats.chi2.sf(statistic, df=1))  # two arms leave one degree of freedom


# --- Comparing success rates -------------------------------------------------------------------


@dataclass(frozen=True)
class ProportionResult:
    rate_control: float
    rate_treatment: float
    difference: float
    difference_ci: tuple[float, float]
    relative_lift: float
    relative_lift_ci: tuple[float, float]
    p_value: float


def compare_proportions(control: Sequence[bool], treatment: Sequence[bool], alpha: float) -> ProportionResult:
    """Difference (Newcombe interval) and ratio of two success rates, with a pooled z-test.

    The relative lift is NaN when either arm has no successes, since the ratio interval is undefined there.
    """
    hits_c, hits_t = int(np.sum(control)), int(np.sum(treatment))
    n_c, n_t = len(control), len(treatment)
    rate_c, rate_t = hits_c / n_c, hits_t / n_t
    if hits_c > 0 and hits_t > 0:
        # The interval is for treatment / control, so subtract 1 to get a relative lift.
        ratio_low, ratio_high = ratio_score_interval(hits_t, n_t, hits_c, n_c, alpha)
        relative_lift, relative_ci = rate_t / rate_c - 1.0, (ratio_low - 1.0, ratio_high - 1.0)
    else:
        relative_lift, relative_ci = math.nan, (math.nan, math.nan)
    return ProportionResult(
        rate_control=rate_c,
        rate_treatment=rate_t,
        difference=rate_t - rate_c,
        difference_ci=newcombe_difference_interval(hits_t, n_t, hits_c, n_c, alpha),
        relative_lift=relative_lift,
        relative_lift_ci=relative_ci,
        p_value=two_proportion_p_value(hits_c, n_c, hits_t, n_t),
    )


def wilson_interval(hits: int, n: int, alpha: float) -> tuple[float, float]:
    """Wilson score interval for one proportion, clipped to [0, 1]."""
    rate = hits / n
    z = normal_upper_quantile(alpha / 2.0)
    denominator = 1.0 + z * z / n
    center = (rate + z * z / (2.0 * n)) / denominator
    half_width = z * math.sqrt(rate * (1.0 - rate) / n + z * z / (4.0 * n * n)) / denominator
    return max(center - half_width, 0.0), min(center + half_width, 1.0)


def newcombe_difference_interval(hits_1: int, n_1: int, hits_2: int, n_2: int, alpha: float) -> tuple[float, float]:
    """Newcombe hybrid score interval for ``p1 - p2``, built from the two Wilson intervals."""
    rate_1, rate_2 = hits_1 / n_1, hits_2 / n_2
    low_1, high_1 = wilson_interval(hits_1, n_1, alpha)
    low_2, high_2 = wilson_interval(hits_2, n_2, alpha)
    distance_down = math.hypot(rate_1 - low_1, high_2 - rate_2)
    distance_up = math.hypot(rate_2 - low_2, high_1 - rate_1)
    difference = rate_1 - rate_2
    return difference - distance_down, difference + distance_up


def ratio_score_interval(hits_1: int, n_1: int, hits_2: int, n_2: int, alpha: float) -> tuple[float, float]:
    """Score interval for the risk ratio ``p1 / p2`` (Koopman, in Nam's 1995 cubic form).

    This is what statsmodels runs for ``compare="ratio", method="score"``: the limits are roots of a
    cubic in the restricted MLE of ``p2``, so no root finding on the p-value is needed. It uses the
    Miettinen-Nurminen ``n / (n - 1)`` variance correction, which statsmodels turns on by default.
    """
    # Names follow Nam: sample 0 is the denominator arm.
    x0, x1 = float(hits_2), float(hits_1)
    n0, n1 = float(n_2), float(n_1)
    x, n = x0 + x1, n0 + n1
    z = normal_upper_quantile(alpha / 2.0) ** 2 * n / (n - 1.0)
    # Equation 6 in Nam (1995): a1 p^3 + a2 p^2 + a3 p + a4 = 0.
    a1 = n0 * (n0 * n * x1 + n1 * (n0 + x1) * z)
    a2 = -n0 * (n0 * n1 * x + 2.0 * n * x0 * x1 + n1 * (n0 + x0 + 2.0 * x1) * z)
    a3 = 2.0 * n0 * n1 * x0 * x + n * x0 * x0 * x1 + n0 * n1 * x * z
    a4 = -n1 * x0 * x0 * x

    # The two smallest roots give the limits; the larger of them is the lower limit.
    roots = real_cubic_roots_ascending(a1, a2, a3, a4)

    def ratio_at(p: float) -> float:
        return (1.0 - (n1 - x1) * (1.0 - p) / (x0 + n1 - n * p)) / p

    return ratio_at(roots[1]), ratio_at(roots[0])


def real_cubic_roots_ascending(a: float, b: float, c: float, d: float) -> list[float]:
    """Real roots of ``a p^3 + b p^2 + c p + d`` in ascending order, assuming all three are real.

    The trigonometric method gives the roots, then Newton steps on the original polynomial remove the
    rounding error that the large coefficients above would otherwise leave behind.
    """
    b, c, d = b / a, c / a, d / a
    # Depressed form t^3 + p t + q.
    p = c - b * b / 3.0
    q = 2.0 * b**3 / 27.0 - b * c / 3.0 + d
    radius = math.sqrt(max(-p / 3.0, 0.0))
    cosine = min(max(-q / (2.0 * radius**3), -1.0), 1.0) if radius > 0.0 else 0.0
    angle = math.acos(cosine) / 3.0
    roots = []
    for k in range(3):
        t = 2.0 * radius * math.cos(angle - 2.0 * math.pi * k / 3.0)
        roots.append(polish_cubic_root(t - b / 3.0, b, c, d))
    return sorted(roots)


def polish_cubic_root(p: float, b: float, c: float, d: float) -> float:
    """A few Newton steps on the monic cubic ``p^3 + b p^2 + c p + d``."""
    for _ in range(5):
        value = ((p + b) * p + c) * p + d
        slope = (3.0 * p + 2.0 * b) * p + c
        if slope == 0.0:
            break
        p -= value / slope
    return p


def two_proportion_p_value(hits_c: int, n_c: int, hits_t: int, n_t: int) -> float:
    """Two-sided pooled z-test. Returns 1.0 when both arms have the same all-or-nothing outcome."""
    pooled = (hits_c + hits_t) / (n_c + n_t)
    variance = pooled * (1.0 - pooled) * (1.0 / n_c + 1.0 / n_t)
    if variance == 0.0:
        return 1.0
    z = (hits_t / n_t - hits_c / n_c) / math.sqrt(variance)
    return float(2.0 * NORMAL.sf(abs(z)))


# --- Comparing means ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MeanResult:
    mean_control: float
    mean_treatment: float
    difference: float
    difference_ci: tuple[float, float]
    p_value: float


def compare_means(control: Sequence[float], treatment: Sequence[float], alpha: float) -> MeanResult:
    """Welch's t-test, which does not assume equal variance in the two arms."""
    control, treatment = np.asarray(control, dtype=float), np.asarray(treatment, dtype=float)
    difference = treatment.mean() - control.mean()
    # Variance of each arm's mean; their sum is the squared standard error of the difference.
    spread_c = control.var(ddof=1) / len(control)
    spread_t = treatment.var(ddof=1) / len(treatment)
    standard_error = math.sqrt(spread_c + spread_t)
    # Welch-Satterthwaite degrees of freedom.
    degrees_of_freedom = (spread_c + spread_t) ** 2 / (
        spread_c**2 / (len(control) - 1) + spread_t**2 / (len(treatment) - 1)
    )
    critical = stats.t.isf(alpha / 2.0, degrees_of_freedom)
    return MeanResult(
        mean_control=float(control.mean()),
        mean_treatment=float(treatment.mean()),
        difference=float(difference),
        difference_ci=(float(difference - critical * standard_error), float(difference + critical * standard_error)),
        p_value=float(2.0 * stats.t.sf(abs(difference / standard_error), degrees_of_freedom)),
    )


# --- Repeated random assignment ----------------------------------------------------------------


@dataclass(frozen=True)
class RepeatResult:
    significant_share: float
    mean_difference: float
    difference_sd: float


def repeat_experiment(
    outcome_control: Sequence[bool],
    outcome_treatment: Sequence[bool],
    treatment_share: float,
    alpha: float,
    n_repeats: int,
    seed: int,
) -> RepeatResult:
    """Re-run the random assignment many times on the same users.

    Each user has an outcome under both recommenders. Replay lets us read either one, but a real user
    sees only the arm they are assigned to, so each repeat reads one outcome per user. Passing the same
    sequence for both arms gives an A/A test, whose significant share should be close to ``alpha``.
    """
    control, treatment = np.asarray(outcome_control, dtype=bool), np.asarray(outcome_treatment, dtype=bool)
    differences, significant = [], 0
    for repeat in range(n_repeats):
        in_treatment = assign_arms(len(control), treatment_share, seed + repeat)
        hits_c, n_c = int(control[~in_treatment].sum()), int((~in_treatment).sum())
        hits_t, n_t = int(treatment[in_treatment].sum()), int(in_treatment.sum())
        differences.append(hits_t / n_t - hits_c / n_c)
        significant += two_proportion_p_value(hits_c, n_c, hits_t, n_t) < alpha
    return RepeatResult(
        significant_share=significant / n_repeats,
        mean_difference=float(np.mean(differences)),
        difference_sd=float(np.std(differences, ddof=1)),
    )
