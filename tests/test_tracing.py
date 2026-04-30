"""
Tests for benchmarks.tracing.

Covers:
- SpanKind enum values
- Span creation and serialization
- TraceRecord creation, serialization (JSON, JSONL)
- TraceCollection creation and serialization
- Span ordering and parent-child relationships
- Duration and cost fields
- build_trace_from_result with various EvalResult configurations
- build_traces_from_results batch construction
- export_traces file output (JSON and JSONL)
- Deterministic span/trace ID generation
- Viewer static files existence
- Offline guarantees (no live provider, no network)
- Integration with eval_runner --traces flag
"""

from __future__ import annotations

import json
import time
from pathlib import Path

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
    UsageRecord,
    Verdict,
)
from benchmarks.tracing import (
    Span,
    SpanKind,
    TraceCollection,
    TraceRecord,
    build_trace_from_result,
    build_traces_from_results,
    export_traces,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_scenario(
    scenario_id: str = "test-scenario",
    title: str = "Test Scenario",
    category: ScenarioCategory = ScenarioCategory.BASELINE,
) -> ScenarioDefinition:
    return ScenarioDefinition(
        scenario_id=scenario_id,
        title=title,
        category=category,
        description="Test scenario",
        tags=("test",),
    )


def _make_result(
    scenario_id: str = "test-scenario",
    verdict: Verdict = Verdict.PASS,
    execution_time: float = 0.05,
    folding: FoldingRecord | None = None,
    memory: MemoryRecord | None = None,
    usage: UsageRecord | None = None,
    failure_analysis: FailureAnalysisRecord | None = None,
    trace_steps: list[str] | None = None,
) -> EvalResult:
    return EvalResult(
        scenario=_make_scenario(scenario_id=scenario_id),
        run_id="test-run",
        mode=EvalMode.OFFLINE,
        verdict=verdict,
        execution_time=execution_time,
        usage=usage or UsageRecord(model_usage={
            "fake-model": {
                "total_calls": 1,
                "total_input_tokens": 100,
                "total_output_tokens": 50,
            }
        }),
        folding=folding,
        memory=memory,
        trace=TraceSummary(steps=trace_steps or ["Step 1", "Step 2"]),
        notes="",
        timestamp="2026-04-30T12:00:00+00:00",
        failure_analysis=failure_analysis,
    )


# ---------------------------------------------------------------------------
# SpanKind tests
# ---------------------------------------------------------------------------


class TestSpanKind:
    def test_all_expected_kinds_exist(self):
        expected = {
            "scenario_root", "retrieval", "folding", "executor",
            "tool_call", "memory_write", "memory_read",
            "cost_estimate", "failure_classification",
        }
        actual = {k.value for k in SpanKind}
        assert expected == actual

    def test_span_kind_is_string_enum(self):
        assert isinstance(SpanKind.RETRIEVAL.value, str)
        assert SpanKind.EXECUTOR == "executor"


# ---------------------------------------------------------------------------
# Span tests
# ---------------------------------------------------------------------------


class TestSpan:
    def test_basic_creation(self):
        span = Span(
            span_id="abc123",
            name="test:span",
            kind=SpanKind.RETRIEVAL,
            start_time=1000.0,
            end_time=1001.0,
            duration_ms=1000.0,
        )
        assert span.span_id == "abc123"
        assert span.kind == SpanKind.RETRIEVAL
        assert span.duration_ms == 1000.0
        assert span.status == "ok"
        assert span.parent_span_id is None

    def test_to_dict_serializes_kind_as_string(self):
        span = Span(
            span_id="s1",
            name="test",
            kind=SpanKind.FOLDING,
            start_time=0.0,
            end_time=0.1,
            duration_ms=100.0,
        )
        d = span.to_dict()
        assert d["kind"] == "folding"
        assert isinstance(d["kind"], str)

    def test_to_dict_includes_all_fields(self):
        span = Span(
            span_id="s1",
            name="test",
            kind=SpanKind.EXECUTOR,
            start_time=0.0,
            end_time=0.1,
            duration_ms=100.0,
            attributes={"key": "val"},
            parent_span_id="parent",
            status="error",
        )
        d = span.to_dict()
        assert d["span_id"] == "s1"
        assert d["name"] == "test"
        assert d["attributes"] == {"key": "val"}
        assert d["parent_span_id"] == "parent"
        assert d["status"] == "error"

    def test_to_dict_json_serializable(self):
        span = Span(
            span_id="s1",
            name="test",
            kind=SpanKind.COST_ESTIMATE,
            start_time=0.0,
            end_time=0.1,
            duration_ms=100.0,
            attributes={"cost": 0.01, "nested": [1, 2]},
        )
        text = json.dumps(span.to_dict())
        parsed = json.loads(text)
        assert parsed["attributes"]["cost"] == 0.01

    def test_span_with_empty_attributes(self):
        span = Span(
            span_id="s1",
            name="test",
            kind=SpanKind.RETRIEVAL,
            start_time=0.0,
            end_time=0.0,
            duration_ms=0.0,
        )
        assert span.attributes == {}
        assert span.to_dict()["attributes"] == {}


# ---------------------------------------------------------------------------
# TraceRecord tests
# ---------------------------------------------------------------------------


class TestTraceRecord:
    def test_basic_creation(self):
        trace = TraceRecord(
            trace_id="t1",
            run_id="run1",
            scenario_id="sc1",
            scenario_title="Test",
            category="baseline",
            verdict="pass",
            total_duration_ms=50.0,
            span_count=0,
        )
        assert trace.trace_id == "t1"
        assert trace.spans == []
        assert trace.span_count == 0

    def test_to_dict_structure(self):
        span = Span(
            span_id="s1", name="root", kind=SpanKind.SCENARIO_ROOT,
            start_time=0.0, end_time=0.05, duration_ms=50.0,
        )
        trace = TraceRecord(
            trace_id="t1", run_id="run1", scenario_id="sc1",
            scenario_title="Test", category="baseline", verdict="pass",
            total_duration_ms=50.0, spans=[span], span_count=1,
            metadata={"timestamp": "2026-04-30"},
        )
        d = trace.to_dict()
        assert d["trace_id"] == "t1"
        assert d["span_count"] == 1
        assert len(d["spans"]) == 1
        assert d["spans"][0]["kind"] == "scenario_root"
        assert d["metadata"]["timestamp"] == "2026-04-30"

    def test_to_json(self):
        trace = TraceRecord(
            trace_id="t1", run_id="run1", scenario_id="sc1",
            scenario_title="Test", category="baseline", verdict="pass",
            total_duration_ms=50.0, span_count=0,
        )
        text = trace.to_json(indent=2)
        parsed = json.loads(text)
        assert parsed["trace_id"] == "t1"

    def test_to_jsonl_line_compact(self):
        trace = TraceRecord(
            trace_id="t1", run_id="run1", scenario_id="sc1",
            scenario_title="Test", category="baseline", verdict="pass",
            total_duration_ms=50.0, span_count=0,
        )
        line = trace.to_jsonl_line()
        assert "\n" not in line
        assert "  " not in line  # compact separators
        parsed = json.loads(line)
        assert parsed["trace_id"] == "t1"


# ---------------------------------------------------------------------------
# TraceCollection tests
# ---------------------------------------------------------------------------


class TestTraceCollection:
    def test_basic_creation(self):
        coll = TraceCollection(run_id="run1")
        assert coll.total_traces == 0
        assert coll.traces == []

    def test_to_dict(self):
        trace = TraceRecord(
            trace_id="t1", run_id="run1", scenario_id="sc1",
            scenario_title="Test", category="baseline", verdict="pass",
            total_duration_ms=50.0, span_count=0,
        )
        coll = TraceCollection(run_id="run1", total_traces=1, traces=[trace])
        d = coll.to_dict()
        assert d["run_id"] == "run1"
        assert d["total_traces"] == 1
        assert len(d["traces"]) == 1

    def test_to_json(self):
        coll = TraceCollection(run_id="run1", total_traces=0)
        text = coll.to_json(indent=2)
        parsed = json.loads(text)
        assert parsed["run_id"] == "run1"

    def test_to_jsonl(self):
        t1 = TraceRecord(
            trace_id="t1", run_id="run1", scenario_id="sc1",
            scenario_title="A", category="baseline", verdict="pass",
            total_duration_ms=10.0, span_count=0,
        )
        t2 = TraceRecord(
            trace_id="t2", run_id="run1", scenario_id="sc2",
            scenario_title="B", category="folding", verdict="fail",
            total_duration_ms=20.0, span_count=0,
        )
        coll = TraceCollection(run_id="run1", total_traces=2, traces=[t1, t2])
        lines = coll.to_jsonl().strip().split("\n")
        assert len(lines) == 2
        assert json.loads(lines[0])["trace_id"] == "t1"
        assert json.loads(lines[1])["trace_id"] == "t2"


# ---------------------------------------------------------------------------
# build_trace_from_result tests
# ---------------------------------------------------------------------------


class TestBuildTraceFromResult:
    def test_basic_result_produces_spans(self):
        result = _make_result()
        trace = build_trace_from_result(result)
        assert trace.scenario_id == "test-scenario"
        assert trace.run_id == "test-run"
        assert trace.verdict == "pass"
        assert trace.span_count > 0
        assert trace.span_count == len(trace.spans)

    def test_root_span_always_present(self):
        result = _make_result()
        trace = build_trace_from_result(result)
        root_spans = [s for s in trace.spans if s.kind == SpanKind.SCENARIO_ROOT]
        assert len(root_spans) == 1
        assert root_spans[0].parent_span_id is None

    def test_retrieval_span_present(self):
        result = _make_result()
        trace = build_trace_from_result(result)
        retrieval = [s for s in trace.spans if s.kind == SpanKind.RETRIEVAL]
        assert len(retrieval) == 1

    def test_executor_span_present(self):
        result = _make_result()
        trace = build_trace_from_result(result)
        executor = [s for s in trace.spans if s.kind == SpanKind.EXECUTOR]
        assert len(executor) == 1

    def test_cost_estimate_span_with_usage(self):
        result = _make_result()
        trace = build_trace_from_result(result)
        cost = [s for s in trace.spans if s.kind == SpanKind.COST_ESTIMATE]
        assert len(cost) == 1
        attrs = cost[0].attributes
        assert "estimated_cost_usd" in attrs
        assert "total_input_tokens" in attrs
        assert attrs["total_input_tokens"] == 100
        assert attrs["total_output_tokens"] == 50

    def test_no_cost_span_without_usage(self):
        result = _make_result(usage=UsageRecord())
        trace = build_trace_from_result(result)
        cost = [s for s in trace.spans if s.kind == SpanKind.COST_ESTIMATE]
        assert len(cost) == 0

    def test_folding_span_when_folding_present(self):
        folding = FoldingRecord(
            sessions_used=2,
            total_original_tokens=5000,
            current_tokens=2000,
            compression_ratio=0.4,
            summaries_count=3,
        )
        result = _make_result(folding=folding)
        trace = build_trace_from_result(result)
        fold_spans = [s for s in trace.spans if s.kind == SpanKind.FOLDING]
        assert len(fold_spans) == 1
        assert fold_spans[0].attributes["compression_ratio"] == 0.4
        assert fold_spans[0].attributes["sessions_used"] == 2

    def test_no_folding_span_without_folding(self):
        result = _make_result(folding=None)
        trace = build_trace_from_result(result)
        fold_spans = [s for s in trace.spans if s.kind == SpanKind.FOLDING]
        assert len(fold_spans) == 0

    def test_memory_read_span_when_memory_present(self):
        memory = MemoryRecord(
            memories_retrieved=5,
            memories_added=2,
            memory_context_tokens=200,
            scope="user=alice",
        )
        result = _make_result(memory=memory)
        trace = build_trace_from_result(result)
        mem_read = [s for s in trace.spans if s.kind == SpanKind.MEMORY_READ]
        assert len(mem_read) == 1
        assert mem_read[0].attributes["memories_retrieved"] == 5

    def test_memory_write_span_when_memories_added(self):
        memory = MemoryRecord(
            memories_retrieved=3,
            memories_added=2,
            memory_context_tokens=120,
            scope="user=alice",
        )
        result = _make_result(memory=memory)
        trace = build_trace_from_result(result)
        mem_write = [s for s in trace.spans if s.kind == SpanKind.MEMORY_WRITE]
        assert len(mem_write) == 1
        assert mem_write[0].attributes["memories_added"] == 2

    def test_no_memory_spans_without_memory(self):
        result = _make_result(memory=None)
        trace = build_trace_from_result(result)
        mem_spans = [s for s in trace.spans if s.kind in (SpanKind.MEMORY_READ, SpanKind.MEMORY_WRITE)]
        assert len(mem_spans) == 0

    def test_failure_classification_span(self):
        fa = FailureAnalysisRecord(
            category=FailureCategory.BAD_RETRIEVAL,
            evidence="Context missing key info",
            suggested_mitigation="Improve retrieval",
        )
        result = _make_result(verdict=Verdict.FAIL, failure_analysis=fa)
        trace = build_trace_from_result(result)
        fail_spans = [s for s in trace.spans if s.kind == SpanKind.FAILURE_CLASSIFICATION]
        assert len(fail_spans) == 1
        assert fail_spans[0].status == "error"
        assert fail_spans[0].attributes["failure_category"] == "bad_retrieval"

    def test_no_failure_span_without_failure_analysis(self):
        result = _make_result(failure_analysis=None)
        trace = build_trace_from_result(result)
        fail_spans = [s for s in trace.spans if s.kind == SpanKind.FAILURE_CLASSIFICATION]
        assert len(fail_spans) == 0

    def test_tool_call_spans_from_trace_steps(self):
        steps = [
            "Scenario: Test",
            "Tool call: read_file executed",
            "Tool invoke: write_file completed",
            "Result received",
        ]
        result = _make_result(trace_steps=steps)
        trace = build_trace_from_result(result)
        tool_spans = [s for s in trace.spans if s.kind == SpanKind.TOOL_CALL]
        assert len(tool_spans) == 2

    def test_no_tool_spans_without_tool_steps(self):
        steps = ["Scenario: Test", "Result received"]
        result = _make_result(trace_steps=steps)
        trace = build_trace_from_result(result)
        tool_spans = [s for s in trace.spans if s.kind == SpanKind.TOOL_CALL]
        assert len(tool_spans) == 0

    def test_all_child_spans_reference_root(self):
        memory = MemoryRecord(memories_retrieved=1, memories_added=1, memory_context_tokens=50)
        folding = FoldingRecord(sessions_used=1, total_original_tokens=100, current_tokens=50)
        result = _make_result(memory=memory, folding=folding)
        trace = build_trace_from_result(result)
        root = [s for s in trace.spans if s.kind == SpanKind.SCENARIO_ROOT][0]
        children = [s for s in trace.spans if s.parent_span_id is not None]
        for child in children:
            assert child.parent_span_id == root.span_id

    def test_total_duration_ms_matches_execution_time(self):
        result = _make_result(execution_time=0.123)
        trace = build_trace_from_result(result)
        assert abs(trace.total_duration_ms - 123.0) < 0.01


# ---------------------------------------------------------------------------
# Span ordering tests
# ---------------------------------------------------------------------------


class TestSpanOrdering:
    def test_root_span_is_first(self):
        result = _make_result()
        trace = build_trace_from_result(result)
        assert trace.spans[0].kind == SpanKind.SCENARIO_ROOT

    def test_spans_have_non_decreasing_start_times(self):
        memory = MemoryRecord(memories_retrieved=3, memories_added=1, memory_context_tokens=100)
        folding = FoldingRecord(sessions_used=2, total_original_tokens=1000, current_tokens=500)
        steps = ["Scenario: Test", "Tool call: tool1 executed"]
        result = _make_result(memory=memory, folding=folding, trace_steps=steps)
        trace = build_trace_from_result(result)
        # Child spans (skip root) should have non-decreasing start times
        children = [s for s in trace.spans if s.parent_span_id is not None]
        for i in range(1, len(children)):
            assert children[i].start_time >= children[i - 1].start_time

    def test_each_span_end_after_start(self):
        result = _make_result()
        trace = build_trace_from_result(result)
        for span in trace.spans:
            assert span.end_time >= span.start_time

    def test_duration_matches_start_end_diff(self):
        result = _make_result()
        trace = build_trace_from_result(result)
        for span in trace.spans:
            expected_ms = (span.end_time - span.start_time) * 1000.0
            assert abs(span.duration_ms - expected_ms) < 0.01


# ---------------------------------------------------------------------------
# Determinism tests
# ---------------------------------------------------------------------------


class TestDeterminism:
    def test_span_ids_are_deterministic(self):
        result = _make_result(scenario_id="det-test")
        trace1 = build_trace_from_result(result)
        trace2 = build_trace_from_result(result)
        ids1 = [s.span_id for s in trace1.spans]
        ids2 = [s.span_id for s in trace2.spans]
        assert ids1 == ids2

    def test_trace_ids_are_deterministic(self):
        result = _make_result(scenario_id="det-test")
        trace1 = build_trace_from_result(result)
        trace2 = build_trace_from_result(result)
        assert trace1.trace_id == trace2.trace_id

    def test_different_scenarios_produce_different_ids(self):
        r1 = _make_result(scenario_id="scenario-a")
        r2 = _make_result(scenario_id="scenario-b")
        t1 = build_trace_from_result(r1)
        t2 = build_trace_from_result(r2)
        assert t1.trace_id != t2.trace_id


# ---------------------------------------------------------------------------
# build_traces_from_results tests
# ---------------------------------------------------------------------------


class TestBuildTracesFromResults:
    def test_builds_collection(self):
        results = [_make_result(scenario_id=f"sc-{i}") for i in range(3)]
        coll = build_traces_from_results(results, "batch-run")
        assert coll.run_id == "batch-run"
        assert coll.total_traces == 3
        assert len(coll.traces) == 3

    def test_empty_results_produce_empty_collection(self):
        coll = build_traces_from_results([], "empty-run")
        assert coll.total_traces == 0
        assert coll.traces == []

    def test_each_trace_has_correct_run_id(self):
        results = [_make_result(scenario_id="sc-1")]
        coll = build_traces_from_results(results, "my-run")
        for trace in coll.traces:
            assert trace.run_id == "test-run"  # from the result's run_id


# ---------------------------------------------------------------------------
# export_traces tests
# ---------------------------------------------------------------------------


class TestExportTraces:
    def test_writes_json_and_jsonl(self, tmp_path: Path):
        result = _make_result()
        trace = build_trace_from_result(result)
        coll = TraceCollection(run_id="export-test", total_traces=1, traces=[trace])
        paths = export_traces(coll, tmp_path)
        assert "traces.json" in paths
        assert "traces.jsonl" in paths
        assert paths["traces.json"].exists()
        assert paths["traces.jsonl"].exists()

    def test_json_file_is_valid(self, tmp_path: Path):
        result = _make_result()
        trace = build_trace_from_result(result)
        coll = TraceCollection(run_id="json-test", total_traces=1, traces=[trace])
        paths = export_traces(coll, tmp_path)
        content = paths["traces.json"].read_text()
        parsed = json.loads(content)
        assert parsed["run_id"] == "json-test"
        assert len(parsed["traces"]) == 1

    def test_jsonl_file_is_valid(self, tmp_path: Path):
        r1 = _make_result(scenario_id="sc-1")
        r2 = _make_result(scenario_id="sc-2")
        t1 = build_trace_from_result(r1)
        t2 = build_trace_from_result(r2)
        coll = TraceCollection(run_id="jsonl-test", total_traces=2, traces=[t1, t2])
        paths = export_traces(coll, tmp_path)
        lines = paths["traces.jsonl"].read_text().strip().split("\n")
        assert len(lines) == 2
        for line in lines:
            parsed = json.loads(line)
            assert "trace_id" in parsed

    def test_creates_output_directory(self, tmp_path: Path):
        nested = tmp_path / "a" / "b" / "c"
        result = _make_result()
        trace = build_trace_from_result(result)
        coll = TraceCollection(run_id="nested-test", total_traces=1, traces=[trace])
        paths = export_traces(coll, nested)
        assert nested.exists()
        assert paths["traces.json"].exists()

    def test_json_has_indentation(self, tmp_path: Path):
        result = _make_result()
        trace = build_trace_from_result(result)
        coll = TraceCollection(run_id="fmt-test", total_traces=1, traces=[trace])
        paths = export_traces(coll, tmp_path)
        content = paths["traces.json"].read_text()
        assert "  " in content  # indented


# ---------------------------------------------------------------------------
# Trace viewer static file tests
# ---------------------------------------------------------------------------


class TestTraceViewerStaticFiles:
    def test_index_html_exists(self):
        viewer_dir = Path(__file__).resolve().parent.parent / "tools" / "trace_viewer"
        index = viewer_dir / "static" / "index.html"
        assert index.exists(), f"Trace viewer index.html not found at {index}"

    def test_index_html_contains_trace_viewer_title(self):
        viewer_dir = Path(__file__).resolve().parent.parent / "tools" / "trace_viewer"
        index = viewer_dir / "static" / "index.html"
        content = index.read_text()
        assert "Trace Viewer" in content

    def test_index_html_has_file_drop_zone(self):
        viewer_dir = Path(__file__).resolve().parent.parent / "tools" / "trace_viewer"
        index = viewer_dir / "static" / "index.html"
        content = index.read_text()
        assert "drop-zone" in content or "file-drop" in content

    def test_index_html_has_waterfall_section(self):
        viewer_dir = Path(__file__).resolve().parent.parent / "tools" / "trace_viewer"
        index = viewer_dir / "static" / "index.html"
        content = index.read_text()
        assert "waterfall" in content.lower()

    def test_viewer_init_module(self):
        viewer_dir = Path(__file__).resolve().parent.parent / "tools" / "trace_viewer"
        init = viewer_dir / "__init__.py"
        assert init.exists()

    def test_index_html_no_external_resources(self):
        """Viewer must be fully self-contained (offline-capable)."""
        viewer_dir = Path(__file__).resolve().parent.parent / "tools" / "trace_viewer"
        index = viewer_dir / "static" / "index.html"
        content = index.read_text()
        # Should not reference external CDN/URLs
        assert "https://" not in content
        assert "http://" not in content


# ---------------------------------------------------------------------------
# Offline guarantee tests
# ---------------------------------------------------------------------------


class TestOfflineGuarantees:
    def test_tracing_module_has_no_network_imports(self):
        """The tracing module must not import networking libraries."""
        import benchmarks.tracing as mod
        source = Path(mod.__file__).read_text()
        banned = ["requests", "httpx", "urllib.request", "aiohttp", "socket"]
        for lib in banned:
            assert f"import {lib}" not in source, f"Found banned import: {lib}"

    def test_tracing_module_has_no_provider_imports(self):
        """The tracing module must not import AI provider SDKs."""
        import benchmarks.tracing as mod
        source = Path(mod.__file__).read_text()
        banned = ["openai", "anthropic", "openrouter"]
        for lib in banned:
            assert f"import {lib}" not in source, f"Found banned import: {lib}"

    def test_build_trace_produces_no_network_calls(self):
        """Building a trace should not require network access."""
        result = _make_result()
        # Should complete instantly without network
        start = time.time()
        trace = build_trace_from_result(result)
        elapsed = time.time() - start
        assert elapsed < 1.0  # well under 1 second
        assert trace.span_count > 0


# ---------------------------------------------------------------------------
# Integration with eval_runner --traces flag
# ---------------------------------------------------------------------------


class TestEvalRunnerIntegration:
    def test_traces_flag_in_parser(self):
        from benchmarks.eval_runner import build_parser
        parser = build_parser()
        args = parser.parse_args(["--traces"])
        assert args.traces is True

    def test_traces_flag_defaults_false(self):
        from benchmarks.eval_runner import build_parser
        parser = build_parser()
        args = parser.parse_args([])
        assert args.traces is False

    def test_traces_flag_compatible_with_tables(self):
        from benchmarks.eval_runner import build_parser
        parser = build_parser()
        args = parser.parse_args(["--traces", "--tables"])
        assert args.traces is True
        assert args.tables is True

    @pytest.mark.asyncio
    async def test_eval_runner_with_traces(self, tmp_path: Path):
        """Full integration: run eval + traces, verify trace artifacts."""
        from benchmarks.eval_runner import run_evaluation, write_artifacts

        summary = await run_evaluation(
            categories={ScenarioCategory.BASELINE},
            run_id="trace-integration-test",
        )
        write_artifacts(tmp_path, summary)

        # Now generate traces
        coll = build_traces_from_results(summary.results, "trace-integration-test")
        export_traces(coll, tmp_path)

        assert (tmp_path / "traces.json").exists()
        assert (tmp_path / "traces.jsonl").exists()

        # Verify content
        parsed = json.loads((tmp_path / "traces.json").read_text())
        assert parsed["total_traces"] == len(summary.results)
        assert parsed["run_id"] == "trace-integration-test"

        # Each trace should have spans
        for trace in parsed["traces"]:
            assert trace["span_count"] > 0
            assert len(trace["spans"]) > 0


# ---------------------------------------------------------------------------
# Full scenario coverage test
# ---------------------------------------------------------------------------


class TestFullScenarioCoverage:
    @pytest.mark.asyncio
    async def test_all_categories_produce_valid_traces(self):
        """All scenario categories should produce valid traces."""
        from benchmarks.eval_runner import run_evaluation

        summary = await run_evaluation(run_id="coverage-test")
        coll = build_traces_from_results(summary.results, "coverage-test")

        assert coll.total_traces == len(summary.results)
        for trace in coll.traces:
            assert trace.span_count > 0
            assert trace.spans[0].kind == SpanKind.SCENARIO_ROOT
            # All traces should be JSON-serializable
            json.dumps(trace.to_dict())

    @pytest.mark.asyncio
    async def test_trace_category_matches_result(self):
        """Trace category field should match the result's scenario category."""
        from benchmarks.eval_runner import run_evaluation

        summary = await run_evaluation(
            categories={ScenarioCategory.BASELINE},
            run_id="cat-test",
        )
        coll = build_traces_from_results(summary.results, "cat-test")
        for trace in coll.traces:
            assert trace.category == "baseline"


# ---------------------------------------------------------------------------
# Metadata propagation tests
# ---------------------------------------------------------------------------


class TestMetadataPropagation:
    def test_metadata_includes_timestamp(self):
        result = _make_result()
        trace = build_trace_from_result(result)
        assert "timestamp" in trace.metadata
        assert trace.metadata["timestamp"] == "2026-04-30T12:00:00+00:00"

    def test_metadata_includes_mode(self):
        result = _make_result()
        trace = build_trace_from_result(result)
        assert trace.metadata["mode"] == "offline"

    def test_metadata_includes_notes(self):
        result = _make_result()
        trace = build_trace_from_result(result)
        assert "notes" in trace.metadata


# ---------------------------------------------------------------------------
# Executor attributes test
# ---------------------------------------------------------------------------


class TestExecutorAttributes:
    def test_executor_span_has_token_counts(self):
        result = _make_result()
        trace = build_trace_from_result(result)
        executor = [s for s in trace.spans if s.kind == SpanKind.EXECUTOR][0]
        assert executor.attributes["total_input_tokens"] == 100
        assert executor.attributes["total_output_tokens"] == 50
        assert executor.attributes["total_calls"] == 1
        assert "fake-model" in executor.attributes["models"]

    def test_executor_span_with_empty_usage(self):
        result = _make_result(usage=UsageRecord())
        trace = build_trace_from_result(result)
        executor = [s for s in trace.spans if s.kind == SpanKind.EXECUTOR][0]
        assert executor.attributes == {}
