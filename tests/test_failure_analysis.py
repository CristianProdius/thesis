"""Tests for benchmarks.failure_analysis — failure classification and summary."""

from __future__ import annotations

import pytest

from benchmarks.eval_models import (
    EvalMode,
    EvalResult,
    FailureAnalysisRecord,
    FailureCategory,
    FoldingRecord,
    MemoryRecord,
    ScenarioCategory,
    ScenarioDefinition,
    TraceSummary,
    Verdict,
)
from benchmarks.failure_analysis import (
    attach_failure_analysis,
    classify_failure,
    generate_failure_summary_md,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_result(
    *,
    verdict: Verdict = Verdict.FAIL,
    category: ScenarioCategory = ScenarioCategory.BASELINE,
    tags: tuple[str, ...] = (),
    trace_steps: list[str] | None = None,
    trace_notes: str = "",
    notes: str = "",
    folding: FoldingRecord | None = None,
    memory: MemoryRecord | None = None,
    failure_analysis: FailureAnalysisRecord | None = None,
    scenario_id: str = "test-scenario",
    title: str = "Test Scenario",
) -> EvalResult:
    return EvalResult(
        scenario=ScenarioDefinition(
            scenario_id=scenario_id,
            title=title,
            category=category,
            tags=tags,
        ),
        run_id="test-run",
        mode=EvalMode.OFFLINE,
        verdict=verdict,
        execution_time=0.01,
        trace=TraceSummary(
            steps=trace_steps or [],
            notes=trace_notes,
        ),
        notes=notes,
        folding=folding,
        memory=memory,
        failure_analysis=failure_analysis,
    )


# ---------------------------------------------------------------------------
# classify_failure — pass returns None
# ---------------------------------------------------------------------------

class TestClassifyPassResult:
    def test_pass_returns_none(self):
        result = _make_result(verdict=Verdict.PASS)
        assert classify_failure(result) is None


# ---------------------------------------------------------------------------
# classify_failure — each category
# ---------------------------------------------------------------------------

class TestClassifyValidationError:
    def test_from_trace_step(self):
        r = _make_result(trace_steps=["ERROR: ValidationError: bad field"])
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.VALIDATION_ERROR

    def test_from_notes(self):
        r = _make_result(notes="schema validation failed")
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.VALIDATION_ERROR

    def test_from_malformed_tag(self):
        r = _make_result(tags=("malformed",))
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.VALIDATION_ERROR


class TestClassifyProviderError:
    def test_from_trace_notes(self):
        r = _make_result(trace_notes="provider error: 503 service unavailable")
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.PROVIDER_ERROR

    def test_from_timeout_note(self):
        r = _make_result(notes="Request timeout after 30s")
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.PROVIDER_ERROR

    def test_from_rate_limit(self):
        r = _make_result(trace_steps=["rate limit exceeded"])
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.PROVIDER_ERROR


class TestClassifyToolMisuse:
    def test_from_tag(self):
        r = _make_result(
            category=ScenarioCategory.TOOL_AGENT,
            tags=("invalid-tool",),
        )
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.TOOL_MISUSE

    def test_from_trace_step(self):
        r = _make_result(trace_steps=["Tool call to unknown_tool failed"])
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.TOOL_MISUSE

    def test_from_policy_tag(self):
        r = _make_result(tags=("policy",))
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.TOOL_MISUSE


class TestClassifyMemoryPollution:
    def test_from_stale_tag(self):
        r = _make_result(
            category=ScenarioCategory.MEMORY,
            tags=("stale",),
        )
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.MEMORY_POLLUTION

    def test_from_contradiction_trace(self):
        r = _make_result(trace_steps=["Contradiction detected in memory"])
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.MEMORY_POLLUTION

    def test_from_conflicting_notes(self):
        r = _make_result(notes="Conflicting memory entries returned")
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.MEMORY_POLLUTION


class TestClassifyBadRetrieval:
    def test_from_retrieval_tag(self):
        r = _make_result(tags=("retrieval-comparison",))
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.BAD_RETRIEVAL

    def test_from_zero_retrievals_in_memory_scenario(self):
        r = _make_result(
            category=ScenarioCategory.MEMORY,
            memory=MemoryRecord(memories_retrieved=0),
        )
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.BAD_RETRIEVAL

    def test_zero_retrievals_non_memory_category_is_not_bad_retrieval(self):
        """Zero retrievals in a non-memory scenario should not auto-classify as bad_retrieval."""
        r = _make_result(
            category=ScenarioCategory.BASELINE,
            memory=MemoryRecord(memories_retrieved=0),
        )
        fa = classify_failure(r)
        assert fa is not None
        # Should fall through to unknown, not bad_retrieval
        assert fa.category == FailureCategory.UNKNOWN


class TestClassifyOverCompression:
    def test_from_compression_trace(self):
        r = _make_result(trace_steps=["Over compression detected"])
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.OVER_COMPRESSION

    def test_from_folding_tag(self):
        r = _make_result(tags=("folding",))
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.OVER_COMPRESSION

    def test_from_high_compression_ratio(self):
        r = _make_result(
            folding=FoldingRecord(compression_ratio=0.1),
        )
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.OVER_COMPRESSION
        assert "0.10" in fa.evidence


class TestClassifyLostInMiddle:
    def test_from_position_middle_tag(self):
        r = _make_result(tags=("position-middle",))
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.LOST_IN_MIDDLE

    def test_from_position_sensitive_tag(self):
        r = _make_result(tags=("position-sensitive",))
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.LOST_IN_MIDDLE

    def test_from_degradation_trace(self):
        r = _make_result(trace_steps=["Middle-position degradation observed"])
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.LOST_IN_MIDDLE


class TestClassifyUnknown:
    def test_no_signals(self):
        r = _make_result()
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.UNKNOWN

    def test_error_verdict_no_signals(self):
        r = _make_result(verdict=Verdict.ERROR)
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.UNKNOWN


# ---------------------------------------------------------------------------
# classify_failure — priority ordering
# ---------------------------------------------------------------------------

class TestClassifyPriority:
    def test_validation_beats_tool_misuse(self):
        """Validation should win when both signals are present."""
        r = _make_result(
            tags=("invalid-tool",),
            notes="ValidationError: missing field",
        )
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.VALIDATION_ERROR

    def test_provider_beats_lost_in_middle(self):
        r = _make_result(
            tags=("position-middle",),
            notes="provider error",
        )
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.PROVIDER_ERROR

    def test_tool_misuse_beats_bad_retrieval(self):
        r = _make_result(
            tags=("invalid-tool", "retrieval"),
        )
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == FailureCategory.TOOL_MISUSE


# ---------------------------------------------------------------------------
# classify_failure — FailureAnalysisRecord structure
# ---------------------------------------------------------------------------

class TestRecordStructure:
    def test_has_evidence(self):
        r = _make_result(notes="timeout")
        fa = classify_failure(r)
        assert fa is not None
        assert fa.evidence  # non-empty

    def test_has_mitigation(self):
        r = _make_result(notes="timeout")
        fa = classify_failure(r)
        assert fa is not None
        assert fa.suggested_mitigation  # non-empty

    def test_serializes_to_dict(self):
        r = _make_result(tags=("stale",))
        fa = classify_failure(r)
        assert fa is not None
        d = fa.to_dict()
        assert d["category"] == "memory_pollution"
        assert isinstance(d["evidence"], str)
        assert isinstance(d["suggested_mitigation"], str)


# ---------------------------------------------------------------------------
# attach_failure_analysis
# ---------------------------------------------------------------------------

class TestAttachFailureAnalysis:
    def test_attaches_to_failed(self):
        results = [
            _make_result(verdict=Verdict.FAIL),
            _make_result(verdict=Verdict.PASS),
        ]
        count = attach_failure_analysis(results)
        assert count == 1
        assert results[0].failure_analysis is not None
        assert results[1].failure_analysis is None

    def test_attaches_to_error(self):
        results = [_make_result(verdict=Verdict.ERROR)]
        count = attach_failure_analysis(results)
        assert count == 1
        assert results[0].failure_analysis is not None

    def test_does_not_overwrite_existing(self):
        existing = FailureAnalysisRecord(
            category=FailureCategory.PROVIDER_ERROR,
            evidence="manual",
        )
        results = [_make_result(verdict=Verdict.FAIL, failure_analysis=existing)]
        count = attach_failure_analysis(results)
        assert count == 0
        assert results[0].failure_analysis is existing

    def test_returns_count(self):
        results = [
            _make_result(verdict=Verdict.FAIL),
            _make_result(verdict=Verdict.FAIL, tags=("stale",)),
            _make_result(verdict=Verdict.PASS),
            _make_result(verdict=Verdict.ERROR, notes="timeout"),
        ]
        count = attach_failure_analysis(results)
        assert count == 3

    def test_empty_list(self):
        assert attach_failure_analysis([]) == 0


# ---------------------------------------------------------------------------
# generate_failure_summary_md
# ---------------------------------------------------------------------------

class TestGenerateFailureSummaryMd:
    def test_no_failures_returns_empty(self):
        results = [_make_result(verdict=Verdict.PASS)]
        assert generate_failure_summary_md(results) == ""

    def test_produces_markdown_tables(self):
        results = [
            _make_result(
                verdict=Verdict.FAIL,
                tags=("stale",),
                title="Stale Memory Test",
                scenario_id="mem-stale",
            ),
            _make_result(
                verdict=Verdict.FAIL,
                notes="timeout",
                title="Timeout Test",
                scenario_id="timeout-test",
            ),
        ]
        attach_failure_analysis(results)
        md = generate_failure_summary_md(results)
        assert "## Failure Analysis" in md
        assert "### Category Distribution" in md
        assert "### Failure Details" in md
        assert "memory_pollution" in md
        assert "provider_error" in md
        assert "Stale Memory Test" in md
        assert "Timeout Test" in md

    def test_category_counts(self):
        results = [
            _make_result(verdict=Verdict.FAIL, tags=("stale",), scenario_id="s1"),
            _make_result(verdict=Verdict.FAIL, tags=("contradiction",), scenario_id="s2"),
            _make_result(verdict=Verdict.FAIL, notes="timeout", scenario_id="s3"),
        ]
        attach_failure_analysis(results)
        md = generate_failure_summary_md(results)
        # Two memory_pollution, one provider_error
        assert md.count("memory_pollution") >= 3  # header + 2 detail rows
        assert md.count("provider_error") >= 2  # header + 1 detail row

    def test_results_without_analysis_skipped(self):
        results = [
            _make_result(verdict=Verdict.FAIL),  # no analysis attached
            _make_result(verdict=Verdict.PASS),
        ]
        md = generate_failure_summary_md(results)
        assert md == ""


# ---------------------------------------------------------------------------
# Integration: classify every FailureCategory
# ---------------------------------------------------------------------------

class TestAllCategoriesCovered:
    """Ensure every FailureCategory can be produced by classify_failure."""

    _CATEGORY_INPUTS = {
        FailureCategory.LOST_IN_MIDDLE: dict(tags=("position-middle",)),
        FailureCategory.BAD_RETRIEVAL: dict(tags=("retrieval-comparison",)),
        FailureCategory.OVER_COMPRESSION: dict(tags=("folding",)),
        FailureCategory.MEMORY_POLLUTION: dict(tags=("stale",)),
        FailureCategory.TOOL_MISUSE: dict(tags=("invalid-tool",)),
        FailureCategory.PROVIDER_ERROR: dict(notes="provider error"),
        FailureCategory.VALIDATION_ERROR: dict(notes="ValidationError"),
        FailureCategory.UNKNOWN: dict(),  # no signals
    }

    @pytest.mark.parametrize(
        "expected_cat",
        list(FailureCategory),
        ids=[c.value for c in FailureCategory],
    )
    def test_category_reachable(self, expected_cat: FailureCategory):
        kwargs = self._CATEGORY_INPUTS[expected_cat]
        r = _make_result(verdict=Verdict.FAIL, **kwargs)
        fa = classify_failure(r)
        assert fa is not None
        assert fa.category == expected_cat


# ---------------------------------------------------------------------------
# Integration: eval_runner summary includes failure tables
# ---------------------------------------------------------------------------

class TestEvalRunnerIntegration:
    def test_summary_md_includes_failure_section(self):
        from benchmarks.eval_models import EvalRunSummary, RunMetadata

        meta = RunMetadata(
            run_id="test",
            mode=EvalMode.OFFLINE,
            timestamp="2026-01-01T00:00:00Z",
            git_sha="abc1234",
            git_dirty=False,
            python_version="3.12.0",
            platform="test",
        )
        results = [
            _make_result(verdict=Verdict.FAIL, notes="timeout"),
        ]
        attach_failure_analysis(results)
        summary = EvalRunSummary(metadata=meta, results=results)

        from benchmarks.eval_runner import generate_summary_md

        md = generate_summary_md(summary)
        assert "## Failure Analysis" in md
        assert "provider_error" in md

    def test_summary_md_no_failure_section_when_all_pass(self):
        from benchmarks.eval_models import EvalRunSummary, RunMetadata

        meta = RunMetadata(
            run_id="test",
            mode=EvalMode.OFFLINE,
            timestamp="2026-01-01T00:00:00Z",
            git_sha="abc1234",
            git_dirty=False,
            python_version="3.12.0",
            platform="test",
        )
        results = [_make_result(verdict=Verdict.PASS)]
        summary = EvalRunSummary(metadata=meta, results=results)

        from benchmarks.eval_runner import generate_summary_md

        md = generate_summary_md(summary)
        assert "## Failure Analysis" not in md


# ---------------------------------------------------------------------------
# No live provider guarantees
# ---------------------------------------------------------------------------

class TestNoLiveProvider:
    def test_classify_does_not_import_providers(self):
        """Verify failure_analysis module itself doesn't import live provider SDKs."""
        import importlib
        import benchmarks.failure_analysis as fa_mod

        # Check the module's own source — it should not import provider SDKs.
        source = importlib.util.find_spec("benchmarks.failure_analysis")
        assert source is not None
        src_path = source.origin
        assert src_path is not None
        with open(src_path) as f:
            code = f.read()
        for sdk in ("import openai", "import anthropic", "import openrouter"):
            assert sdk not in code, f"failure_analysis.py imports live SDK: {sdk}"
        # Also verify the module has no provider-related attributes
        assert not hasattr(fa_mod, "openai")
        assert not hasattr(fa_mod, "anthropic")

    def test_attach_does_not_call_external(self):
        results = [_make_result(verdict=Verdict.FAIL) for _ in range(10)]
        attach_failure_analysis(results)
        # All classified without network
        assert all(r.failure_analysis is not None for r in results)
