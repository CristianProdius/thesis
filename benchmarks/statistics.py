"""
Statistical analysis utilities for thesis evidence artifacts.

Provides pass-rate confidence intervals (Wilson score), paired ablation
deltas with confidence intervals, effect sizes (Cohen's d), and aggregate
token/cost/latency summaries.  Uses only the Python standard library
(math, statistics) — no NumPy or SciPy required.
"""

from __future__ import annotations

import math
import statistics as stats
from dataclasses import dataclass, field
from typing import Sequence


# ---------------------------------------------------------------------------
# Confidence interval for a proportion (Wilson score)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProportionCI:
    """Confidence interval for a proportion (pass rate)."""

    n: int
    successes: int
    proportion: float
    lower: float
    upper: float
    confidence: float


def wilson_score_interval(
    successes: int,
    n: int,
    confidence: float = 0.95,
) -> ProportionCI:
    """Compute the Wilson score confidence interval for a proportion.

    The Wilson interval is preferred over the normal approximation (Wald)
    because it behaves well for small *n* and extreme proportions.

    Parameters
    ----------
    successes : int
        Number of successes (e.g. passed scenarios).
    n : int
        Total number of trials.
    confidence : float
        Confidence level (default 0.95 for a 95 % CI).

    Returns
    -------
    ProportionCI
        Named result with lower/upper bounds and metadata.
    """
    if n == 0:
        return ProportionCI(
            n=0, successes=0, proportion=0.0,
            lower=0.0, upper=0.0, confidence=confidence,
        )

    p_hat = successes / n
    # z for two-tailed normal (use inverse-error-function approximation)
    z = _z_score(confidence)
    z2 = z * z

    denom = 1 + z2 / n
    centre = p_hat + z2 / (2 * n)
    spread = z * math.sqrt((p_hat * (1 - p_hat) + z2 / (4 * n)) / n)

    lower = max(0.0, (centre - spread) / denom)
    upper = min(1.0, (centre + spread) / denom)

    return ProportionCI(
        n=n,
        successes=successes,
        proportion=p_hat,
        lower=lower,
        upper=upper,
        confidence=confidence,
    )


def _z_score(confidence: float) -> float:
    """Return the z-score for a symmetric two-tailed confidence level.

    Uses a rational approximation to the inverse normal CDF
    (Abramowitz & Stegun 26.2.23) accurate to ~4.5 × 10⁻⁴.
    """
    alpha = 1 - confidence
    p = 1 - alpha / 2  # upper tail probability

    # Rational approximation (Abramowitz & Stegun 26.2.23)
    t = math.sqrt(-2 * math.log(1 - p))
    c0, c1, c2 = 2.515517, 0.802853, 0.010328
    d1, d2, d3 = 1.432788, 0.189269, 0.001308
    z = t - (c0 + c1 * t + c2 * t * t) / (1 + d1 * t + d2 * t * t + d3 * t * t * t)
    return z


# ---------------------------------------------------------------------------
# Paired ablation deltas with confidence interval
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairedDelta:
    """Result of a paired comparison between two ablation configurations."""

    config_a: str
    config_b: str
    metric: str
    n_pairs: int
    mean_delta: float
    std_delta: float
    ci_lower: float
    ci_upper: float
    cohens_d: float
    confidence: float


def paired_ablation_delta(
    values_a: Sequence[float],
    values_b: Sequence[float],
    config_a: str = "baseline",
    config_b: str = "treatment",
    metric: str = "pass",
    confidence: float = 0.95,
) -> PairedDelta:
    """Compute a paired-difference CI and effect size for two matched samples.

    Each element in *values_a* and *values_b* corresponds to the same
    scenario measured under two configurations (e.g. baseline vs treatment).

    Parameters
    ----------
    values_a, values_b : sequences of float
        Matched measurements (must be same length).
    config_a, config_b : str
        Labels for the two configurations.
    metric : str
        Name of the metric being compared.
    confidence : float
        Confidence level for the CI (default 0.95).

    Returns
    -------
    PairedDelta
    """
    if len(values_a) != len(values_b):
        raise ValueError(
            f"Mismatched lengths: {len(values_a)} vs {len(values_b)}"
        )

    n = len(values_a)
    if n == 0:
        return PairedDelta(
            config_a=config_a, config_b=config_b, metric=metric,
            n_pairs=0, mean_delta=0.0, std_delta=0.0,
            ci_lower=0.0, ci_upper=0.0, cohens_d=0.0,
            confidence=confidence,
        )

    deltas = [b - a for a, b in zip(values_a, values_b)]
    mean_d = stats.mean(deltas)
    std_d = stats.stdev(deltas) if n > 1 else 0.0

    if n > 1 and std_d > 0:
        z = _z_score(confidence)
        se = std_d / math.sqrt(n)
        ci_lower = mean_d - z * se
        ci_upper = mean_d + z * se
        d = mean_d / std_d
    else:
        ci_lower = mean_d
        ci_upper = mean_d
        d = 0.0

    return PairedDelta(
        config_a=config_a,
        config_b=config_b,
        metric=metric,
        n_pairs=n,
        mean_delta=mean_d,
        std_delta=std_d,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        cohens_d=d,
        confidence=confidence,
    )


# ---------------------------------------------------------------------------
# Cohen's d  (standalone)
# ---------------------------------------------------------------------------


def cohens_d(group_a: Sequence[float], group_b: Sequence[float]) -> float:
    """Compute Cohen's d effect size between two independent groups.

    Uses the pooled standard deviation as the denominator.
    Returns 0.0 when both groups have zero variance or are empty.
    """
    n_a, n_b = len(group_a), len(group_b)
    if n_a == 0 or n_b == 0:
        return 0.0

    mean_a = stats.mean(group_a)
    mean_b = stats.mean(group_b)

    if n_a < 2 and n_b < 2:
        return 0.0

    var_a = stats.variance(group_a) if n_a > 1 else 0.0
    var_b = stats.variance(group_b) if n_b > 1 else 0.0

    # Pooled standard deviation
    pooled_var = ((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2)
    pooled_sd = math.sqrt(pooled_var)

    if pooled_sd == 0:
        return 0.0

    return (mean_b - mean_a) / pooled_sd


# ---------------------------------------------------------------------------
# Aggregate summaries
# ---------------------------------------------------------------------------


@dataclass
class AggregateSummary:
    """Descriptive statistics for a numeric metric across results."""

    metric: str
    count: int
    mean: float
    median: float
    stdev: float
    minimum: float
    maximum: float
    p25: float
    p75: float

    def to_dict(self) -> dict[str, object]:
        return {
            "metric": self.metric,
            "count": self.count,
            "mean": round(self.mean, 6),
            "median": round(self.median, 6),
            "stdev": round(self.stdev, 6),
            "min": round(self.minimum, 6),
            "max": round(self.maximum, 6),
            "p25": round(self.p25, 6),
            "p75": round(self.p75, 6),
        }


def _percentile(data: list[float], p: float) -> float:
    """Linear-interpolation percentile (compatible with Python 3.12+)."""
    if not data:
        return 0.0
    n = len(data)
    if n == 1:
        return data[0]
    k = (n - 1) * p / 100.0
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return data[int(k)]
    return data[f] * (c - k) + data[c] * (k - f)


def summarize_metric(values: Sequence[float], metric: str = "value") -> AggregateSummary:
    """Compute descriptive statistics for a sequence of numeric values."""
    if not values:
        return AggregateSummary(
            metric=metric, count=0,
            mean=0.0, median=0.0, stdev=0.0,
            minimum=0.0, maximum=0.0, p25=0.0, p75=0.0,
        )

    vs = list(values)
    n = len(vs)
    m = stats.mean(vs)
    med = stats.median(vs)
    sd = stats.stdev(vs) if n > 1 else 0.0
    sorted_vs = sorted(vs)

    return AggregateSummary(
        metric=metric,
        count=n,
        mean=m,
        median=med,
        stdev=sd,
        minimum=min(vs),
        maximum=max(vs),
        p25=_percentile(sorted_vs, 25),
        p75=_percentile(sorted_vs, 75),
    )


# ---------------------------------------------------------------------------
# Result-level extractors  (work on list[dict] from results.json)
# ---------------------------------------------------------------------------


def extract_execution_times(results: list[dict]) -> list[float]:
    """Extract execution_time from a list of result dicts."""
    return [r["execution_time"] for r in results if "execution_time" in r]


def extract_total_tokens(results: list[dict]) -> list[float]:
    """Sum input+output tokens per result from usage.model_usage."""
    totals: list[float] = []
    for r in results:
        usage = r.get("usage", {})
        model_usage = usage.get("model_usage", {})
        total = 0
        for model_stats in model_usage.values():
            total += model_stats.get("total_input_tokens", 0)
            total += model_stats.get("total_output_tokens", 0)
        totals.append(float(total))
    return totals


def extract_pass_vector(results: list[dict]) -> list[float]:
    """Return 1.0 for pass, 0.0 otherwise, for each result."""
    return [1.0 if r.get("verdict") == "pass" else 0.0 for r in results]


@dataclass
class CategorySummary:
    """Per-category statistics bundle."""

    category: str
    pass_rate_ci: ProportionCI
    execution_time: AggregateSummary
    total_tokens: AggregateSummary

    def to_dict(self) -> dict[str, object]:
        return {
            "category": self.category,
            "n": self.pass_rate_ci.n,
            "pass_rate": round(self.pass_rate_ci.proportion, 4),
            "pass_rate_ci_lower": round(self.pass_rate_ci.lower, 4),
            "pass_rate_ci_upper": round(self.pass_rate_ci.upper, 4),
            "execution_time": self.execution_time.to_dict(),
            "total_tokens": self.total_tokens.to_dict(),
        }


def summarize_by_category(
    results: list[dict],
    confidence: float = 0.95,
) -> list[CategorySummary]:
    """Group results by scenario category and compute per-group statistics."""
    groups: dict[str, list[dict]] = {}
    for r in results:
        cat = r.get("scenario", {}).get("category", "unknown")
        groups.setdefault(cat, []).append(r)

    summaries: list[CategorySummary] = []
    for cat in sorted(groups):
        group = groups[cat]
        n = len(group)
        passed = sum(1 for r in group if r.get("verdict") == "pass")
        ci = wilson_score_interval(passed, n, confidence)
        et = summarize_metric(extract_execution_times(group), "execution_time")
        tt = summarize_metric(extract_total_tokens(group), "total_tokens")
        summaries.append(CategorySummary(
            category=cat, pass_rate_ci=ci, execution_time=et, total_tokens=tt,
        ))
    return summaries


# ---------------------------------------------------------------------------
# Full analysis entry point
# ---------------------------------------------------------------------------


@dataclass
class StatisticalReport:
    """Complete statistical analysis of an evaluation run."""

    overall_pass_rate: ProportionCI
    category_summaries: list[CategorySummary] = field(default_factory=list)
    execution_time_summary: AggregateSummary = field(
        default_factory=lambda: summarize_metric([], "execution_time")
    )
    token_summary: AggregateSummary = field(
        default_factory=lambda: summarize_metric([], "total_tokens")
    )
    paired_deltas: list[PairedDelta] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "overall_pass_rate": {
                "n": self.overall_pass_rate.n,
                "proportion": round(self.overall_pass_rate.proportion, 4),
                "ci_lower": round(self.overall_pass_rate.lower, 4),
                "ci_upper": round(self.overall_pass_rate.upper, 4),
                "confidence": self.overall_pass_rate.confidence,
            },
            "by_category": [s.to_dict() for s in self.category_summaries],
            "execution_time": self.execution_time_summary.to_dict(),
            "tokens": self.token_summary.to_dict(),
            "paired_deltas": [
                {
                    "config_a": d.config_a,
                    "config_b": d.config_b,
                    "metric": d.metric,
                    "n_pairs": d.n_pairs,
                    "mean_delta": round(d.mean_delta, 6),
                    "ci_lower": round(d.ci_lower, 6),
                    "ci_upper": round(d.ci_upper, 6),
                    "cohens_d": round(d.cohens_d, 4),
                }
                for d in self.paired_deltas
            ],
        }


def analyze_results(
    results: list[dict],
    confidence: float = 0.95,
) -> StatisticalReport:
    """Run a full statistical analysis on a list of result dicts.

    This is the main entry point.  It accepts the ``results`` list from a
    parsed ``results.json`` file.
    """
    n = len(results)
    passed = sum(1 for r in results if r.get("verdict") == "pass")

    overall_ci = wilson_score_interval(passed, n, confidence)
    cats = summarize_by_category(results, confidence)
    et = summarize_metric(extract_execution_times(results), "execution_time")
    tt = summarize_metric(extract_total_tokens(results), "total_tokens")

    # Paired ablation deltas (if ablation configs present)
    paired: list[PairedDelta] = []
    ablation_groups: dict[str, list[dict]] = {}
    for r in results:
        abl = r.get("ablation")
        if abl is not None:
            name = abl.get("config_name", "unknown")
            ablation_groups.setdefault(name, []).append(r)

    if "baseline_dspy" in ablation_groups:
        baseline_results = ablation_groups["baseline_dspy"]
        baseline_by_scenario = {
            r["scenario"]["scenario_id"]: r for r in baseline_results
        }
        for config_name, group in sorted(ablation_groups.items()):
            if config_name == "baseline_dspy":
                continue
            # Match by scenario_id
            paired_a: list[float] = []
            paired_b: list[float] = []
            for r in group:
                sid = r["scenario"]["scenario_id"]
                if sid in baseline_by_scenario:
                    paired_a.append(
                        1.0 if baseline_by_scenario[sid].get("verdict") == "pass" else 0.0
                    )
                    paired_b.append(
                        1.0 if r.get("verdict") == "pass" else 0.0
                    )
            if paired_a:
                paired.append(paired_ablation_delta(
                    paired_a, paired_b,
                    config_a="baseline_dspy",
                    config_b=config_name,
                    metric="pass_rate",
                    confidence=confidence,
                ))

    return StatisticalReport(
        overall_pass_rate=overall_ci,
        category_summaries=cats,
        execution_time_summary=et,
        token_summary=tt,
        paired_deltas=paired,
    )
