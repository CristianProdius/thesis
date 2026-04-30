"""Tests for benchmarks.statistics module."""

from __future__ import annotations

import pytest

from benchmarks.statistics import (
    analyze_results,
    cohens_d,
    paired_ablation_delta,
    summarize_by_category,
    summarize_metric,
    wilson_score_interval,
)


# ---------------------------------------------------------------------------
# Wilson score confidence interval
# ---------------------------------------------------------------------------


class TestWilsonScoreInterval:
    def test_basic_ci(self) -> None:
        ci = wilson_score_interval(successes=8, n=10)
        assert ci.n == 10
        assert ci.successes == 8
        assert ci.confidence == 0.95
        assert 0.0 <= ci.lower <= ci.proportion <= ci.upper <= 1.0

    def test_all_pass(self) -> None:
        ci = wilson_score_interval(successes=10, n=10)
        assert ci.proportion == 1.0
        assert ci.upper == 1.0
        assert ci.lower > 0.5  # Wilson never gives 1.0 lower for n=10

    def test_all_fail(self) -> None:
        ci = wilson_score_interval(successes=0, n=10)
        assert ci.proportion == 0.0
        assert ci.lower == 0.0
        assert ci.upper < 0.5

    def test_empty_input(self) -> None:
        ci = wilson_score_interval(successes=0, n=0)
        assert ci.n == 0
        assert ci.proportion == 0.0
        assert ci.lower == 0.0
        assert ci.upper == 0.0

    def test_single_trial_pass(self) -> None:
        ci = wilson_score_interval(successes=1, n=1)
        assert ci.proportion == 1.0
        assert ci.lower > 0.0
        assert ci.upper == 1.0

    def test_single_trial_fail(self) -> None:
        ci = wilson_score_interval(successes=0, n=1)
        assert ci.proportion == 0.0
        assert ci.lower == 0.0
        assert ci.upper < 1.0

    def test_large_sample(self) -> None:
        ci = wilson_score_interval(successes=950, n=1000)
        assert abs(ci.proportion - 0.95) < 1e-9
        # CI should be narrow for large n
        assert ci.upper - ci.lower < 0.05

    def test_90_confidence(self) -> None:
        ci_95 = wilson_score_interval(successes=50, n=100, confidence=0.95)
        ci_90 = wilson_score_interval(successes=50, n=100, confidence=0.90)
        # 90% CI should be narrower than 95%
        assert (ci_90.upper - ci_90.lower) < (ci_95.upper - ci_95.lower)

    def test_deterministic(self) -> None:
        ci_a = wilson_score_interval(successes=7, n=10)
        ci_b = wilson_score_interval(successes=7, n=10)
        assert ci_a == ci_b


# ---------------------------------------------------------------------------
# Paired ablation delta
# ---------------------------------------------------------------------------


class TestPairedAblationDelta:
    def test_identical_values(self) -> None:
        result = paired_ablation_delta(
            [1.0, 0.0, 1.0], [1.0, 0.0, 1.0],
            config_a="a", config_b="b",
        )
        assert result.mean_delta == 0.0
        assert result.n_pairs == 3

    def test_positive_improvement(self) -> None:
        result = paired_ablation_delta(
            [0.0, 0.0, 0.0], [1.0, 1.0, 1.0],
            config_a="baseline", config_b="treatment",
        )
        assert result.mean_delta == 1.0
        assert result.n_pairs == 3

    def test_empty_input(self) -> None:
        result = paired_ablation_delta([], [])
        assert result.n_pairs == 0
        assert result.mean_delta == 0.0
        assert result.cohens_d == 0.0

    def test_mismatched_lengths(self) -> None:
        with pytest.raises(ValueError, match="Mismatched lengths"):
            paired_ablation_delta([1.0], [1.0, 2.0])

    def test_ci_contains_mean(self) -> None:
        result = paired_ablation_delta(
            [0.0, 0.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 1.0, 1.0],
        )
        assert result.ci_lower <= result.mean_delta <= result.ci_upper

    def test_single_pair(self) -> None:
        result = paired_ablation_delta([0.0], [1.0])
        assert result.n_pairs == 1
        assert result.mean_delta == 1.0
        # With n=1, CI should collapse to the point estimate
        assert result.ci_lower == result.ci_upper == 1.0

    def test_deterministic(self) -> None:
        a = paired_ablation_delta([0.0, 1.0], [1.0, 1.0])
        b = paired_ablation_delta([0.0, 1.0], [1.0, 1.0])
        assert a == b


# ---------------------------------------------------------------------------
# Cohen's d
# ---------------------------------------------------------------------------


class TestCohensD:
    def test_identical_groups(self) -> None:
        assert cohens_d([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0

    def test_zero_variance_groups(self) -> None:
        # Both groups constant → pooled SD = 0 → d undefined, returns 0.0
        d = cohens_d([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])
        assert d == 0.0

    def test_empty_group(self) -> None:
        assert cohens_d([], [1.0, 2.0]) == 0.0
        assert cohens_d([1.0], []) == 0.0

    def test_single_element_groups(self) -> None:
        assert cohens_d([1.0], [2.0]) == 0.0  # no variance estimable

    def test_zero_variance(self) -> None:
        assert cohens_d([5.0, 5.0], [5.0, 5.0]) == 0.0

    def test_sign_direction(self) -> None:
        # Need within-group variance for a meaningful estimate
        d = cohens_d([0.0, 1.0, 0.5], [2.0, 3.0, 2.5])
        assert d > 0  # group_b > group_a → positive

    def test_known_effect(self) -> None:
        # groups with mean diff 1.0 and pooled SD 1.0 → d ≈ 1.0
        a = [0.0, 1.0, 2.0]
        b = [1.0, 2.0, 3.0]
        d = cohens_d(a, b)
        assert abs(d - 1.0) < 0.01


# ---------------------------------------------------------------------------
# Aggregate summaries
# ---------------------------------------------------------------------------


class TestSummarizeMetric:
    def test_basic(self) -> None:
        s = summarize_metric([1.0, 2.0, 3.0, 4.0, 5.0], "latency")
        assert s.metric == "latency"
        assert s.count == 5
        assert s.mean == 3.0
        assert s.median == 3.0
        assert s.minimum == 1.0
        assert s.maximum == 5.0

    def test_empty(self) -> None:
        s = summarize_metric([], "empty")
        assert s.count == 0
        assert s.mean == 0.0
        assert s.stdev == 0.0

    def test_single_value(self) -> None:
        s = summarize_metric([42.0], "single")
        assert s.count == 1
        assert s.mean == 42.0
        assert s.stdev == 0.0

    def test_percentiles(self) -> None:
        s = summarize_metric(list(range(1, 101)), "range")
        # For 1..100, p25≈25.75, p75≈75.25
        assert 24 < s.p25 < 27
        assert 74 < s.p75 < 77

    def test_to_dict(self) -> None:
        s = summarize_metric([1.0, 2.0], "test")
        d = s.to_dict()
        assert d["metric"] == "test"
        assert d["count"] == 2
        assert "mean" in d
        assert "min" in d
        assert "max" in d

    def test_deterministic(self) -> None:
        a = summarize_metric([3.0, 1.0, 2.0], "t")
        b = summarize_metric([3.0, 1.0, 2.0], "t")
        assert a.to_dict() == b.to_dict()


# ---------------------------------------------------------------------------
# Category-level analysis
# ---------------------------------------------------------------------------


def _make_result(
    scenario_id: str = "test",
    category: str = "baseline",
    verdict: str = "pass",
    execution_time: float = 0.001,
    tokens: int = 150,
    ablation: dict | None = None,
) -> dict:
    r: dict = {
        "scenario": {
            "scenario_id": scenario_id,
            "title": scenario_id,
            "category": category,
        },
        "verdict": verdict,
        "execution_time": execution_time,
        "usage": {
            "model_usage": {
                "fake-model": {
                    "total_input_tokens": tokens // 2,
                    "total_output_tokens": tokens - tokens // 2,
                }
            }
        },
    }
    if ablation is not None:
        r["ablation"] = ablation
    return r


class TestSummarizeByCategory:
    def test_groups_by_category(self) -> None:
        results = [
            _make_result(category="baseline"),
            _make_result(category="baseline", verdict="fail"),
            _make_result(category="folding"),
        ]
        cats = summarize_by_category(results)
        assert len(cats) == 2
        names = {c.category for c in cats}
        assert names == {"baseline", "folding"}

    def test_pass_rate_per_category(self) -> None:
        results = [
            _make_result(category="baseline", verdict="pass"),
            _make_result(category="baseline", verdict="fail"),
        ]
        cats = summarize_by_category(results)
        cat = cats[0]
        assert cat.pass_rate_ci.proportion == 0.5

    def test_empty(self) -> None:
        cats = summarize_by_category([])
        assert cats == []


# ---------------------------------------------------------------------------
# Full analysis (analyze_results)
# ---------------------------------------------------------------------------


class TestAnalyzeResults:
    def test_basic_analysis(self) -> None:
        results = [
            _make_result(verdict="pass"),
            _make_result(verdict="pass"),
            _make_result(verdict="fail"),
        ]
        report = analyze_results(results)
        assert report.overall_pass_rate.n == 3
        assert report.overall_pass_rate.successes == 2
        assert len(report.category_summaries) == 1
        assert report.execution_time_summary.count == 3

    def test_empty_results(self) -> None:
        report = analyze_results([])
        assert report.overall_pass_rate.n == 0
        assert report.category_summaries == []
        assert report.paired_deltas == []

    def test_with_ablation(self) -> None:
        results = [
            _make_result(
                scenario_id="s1", verdict="fail",
                ablation={"config_name": "baseline_dspy"},
            ),
            _make_result(
                scenario_id="s1", verdict="pass",
                ablation={"config_name": "folding_only"},
            ),
        ]
        report = analyze_results(results)
        assert len(report.paired_deltas) == 1
        delta = report.paired_deltas[0]
        assert delta.config_a == "baseline_dspy"
        assert delta.config_b == "folding_only"
        assert delta.mean_delta == 1.0  # 0→1

    def test_to_dict(self) -> None:
        results = [_make_result()]
        report = analyze_results(results)
        d = report.to_dict()
        assert "overall_pass_rate" in d
        assert "by_category" in d
        assert "execution_time" in d
        assert "tokens" in d
        assert "paired_deltas" in d

    def test_deterministic(self) -> None:
        results = [_make_result(verdict="pass"), _make_result(verdict="fail")]
        a = analyze_results(results)
        b = analyze_results(results)
        assert a.to_dict() == b.to_dict()
