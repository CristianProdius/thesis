"""Tests for baseline and long-context evaluation scenarios."""

from __future__ import annotations

import json

from benchmarks.eval_models import (
    EvalMode,
    ScenarioCategory,
    Verdict,
)
from benchmarks.scenarios import (
    ALL_BASELINE_SCENARIOS,
    ALL_LONG_CONTEXT_SCENARIOS,
    ALL_SCENARIOS,
    MULTI_FACT_EXTRACTION,
    MULTI_HOP_REASONING,
    NEEDLE_END,
    NEEDLE_MIDDLE,
    NEEDLE_START,
    SIMPLE_QA,
    ScenarioInput,
    ScenarioRunner,
    _build_needle_context,
    build_all_inputs,
    build_baseline_inputs,
    build_long_context_inputs,
)


# -----------------------------------------------------------------------
# Scenario definition completeness
# -----------------------------------------------------------------------


class TestScenarioDefinitions:
    def test_all_scenarios_count(self) -> None:
        assert len(ALL_SCENARIOS) == 6

    def test_baseline_count(self) -> None:
        assert len(ALL_BASELINE_SCENARIOS) == 3

    def test_long_context_count(self) -> None:
        assert len(ALL_LONG_CONTEXT_SCENARIOS) == 3

    def test_baseline_categories(self) -> None:
        for s in ALL_BASELINE_SCENARIOS:
            assert s.category == ScenarioCategory.BASELINE

    def test_long_context_categories(self) -> None:
        for s in ALL_LONG_CONTEXT_SCENARIOS:
            assert s.category == ScenarioCategory.LONG_CONTEXT

    def test_unique_ids(self) -> None:
        ids = [s.scenario_id for s in ALL_SCENARIOS]
        assert len(ids) == len(set(ids))

    def test_all_have_descriptions(self) -> None:
        for s in ALL_SCENARIOS:
            assert s.description
            assert s.title

    def test_all_have_tags(self) -> None:
        for s in ALL_SCENARIOS:
            assert len(s.tags) > 0

    def test_scenarios_serialize(self) -> None:
        for s in ALL_SCENARIOS:
            d = s.to_dict()
            json.dumps(d)  # must not raise
            assert d["scenario_id"] == s.scenario_id


# -----------------------------------------------------------------------
# Needle context builder
# -----------------------------------------------------------------------


class TestNeedleContextBuilder:
    def test_needle_at_start(self) -> None:
        ctx = _build_needle_context("SECRET", "start", filler_sentences=10)
        assert ctx.startswith("SECRET")

    def test_needle_at_middle(self) -> None:
        ctx = _build_needle_context("SECRET", "middle", filler_sentences=10)
        assert "SECRET" in ctx
        idx = ctx.index("SECRET")
        assert idx > 50  # not at the very start
        assert idx < len(ctx) - 50  # not at the very end

    def test_needle_at_end(self) -> None:
        ctx = _build_needle_context("SECRET", "end", filler_sentences=10)
        assert ctx.endswith("SECRET")

    def test_long_context_is_long(self) -> None:
        ctx = _build_needle_context("SECRET", "start", filler_sentences=200)
        assert len(ctx) > 5000


# -----------------------------------------------------------------------
# Scenario input builders
# -----------------------------------------------------------------------


class TestScenarioInputBuilders:
    def test_baseline_inputs_count(self) -> None:
        inputs = build_baseline_inputs()
        assert len(inputs) == 3

    def test_long_context_inputs_count(self) -> None:
        inputs = build_long_context_inputs()
        assert len(inputs) == 3

    def test_all_inputs_count(self) -> None:
        inputs = build_all_inputs()
        assert len(inputs) == 6

    def test_inputs_carry_run_id(self) -> None:
        inputs = build_all_inputs(run_id="custom-run")
        for inp in inputs:
            assert inp.run_id == "custom-run"

    def test_each_input_has_expected_substring(self) -> None:
        for inp in build_all_inputs():
            assert inp.expected_substring
            assert inp.expected_substring in inp.executor_result


# -----------------------------------------------------------------------
# Scenario runner — baseline scenarios
# -----------------------------------------------------------------------


class TestBaselineScenarioExecution:
    async def test_simple_qa_passes(self) -> None:
        runner = ScenarioRunner()
        inputs = build_baseline_inputs()
        result = await runner.run(inputs[0])  # simple QA

        assert result.scenario == SIMPLE_QA
        assert result.verdict == Verdict.PASS
        assert result.mode == EvalMode.OFFLINE
        assert result.execution_time >= 0
        assert result.trace.steps

    async def test_multi_fact_passes(self) -> None:
        runner = ScenarioRunner()
        inputs = build_baseline_inputs()
        result = await runner.run(inputs[1])

        assert result.scenario == MULTI_FACT_EXTRACTION
        assert result.verdict == Verdict.PASS

    async def test_multi_hop_passes(self) -> None:
        runner = ScenarioRunner()
        inputs = build_baseline_inputs()
        result = await runner.run(inputs[2])

        assert result.scenario == MULTI_HOP_REASONING
        assert result.verdict == Verdict.PASS

    async def test_all_baselines_pass(self) -> None:
        runner = ScenarioRunner()
        for inp in build_baseline_inputs():
            await runner.run(inp)

        assert len(runner.results) == 3
        assert all(r.verdict == Verdict.PASS for r in runner.results)

    async def test_baseline_results_serialize(self) -> None:
        runner = ScenarioRunner()
        for inp in build_baseline_inputs():
            await runner.run(inp)

        for result in runner.results:
            d = result.to_dict()
            line = result.to_jsonl_line()
            json.loads(line)  # must parse
            assert d["verdict"] == "pass"
            assert d["mode"] == "offline"

    async def test_baseline_trace_includes_governance_decisions(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_baseline_inputs()[2])

        assert "Governance policy:" in "\n".join(result.trace.steps)
        assert any(step.startswith("Governance actions:") for step in result.trace.steps)
        assert any(step.startswith("Governance stages:") for step in result.trace.steps)


# -----------------------------------------------------------------------
# Scenario runner — long-context needle scenarios
# -----------------------------------------------------------------------


class TestLongContextScenarioExecution:
    async def test_needle_start_passes(self) -> None:
        runner = ScenarioRunner()
        inputs = build_long_context_inputs()
        result = await runner.run(inputs[0])

        assert result.scenario == NEEDLE_START
        assert result.verdict == Verdict.PASS

    async def test_needle_middle_passes(self) -> None:
        runner = ScenarioRunner()
        inputs = build_long_context_inputs()
        result = await runner.run(inputs[1])

        assert result.scenario == NEEDLE_MIDDLE
        assert result.verdict == Verdict.PASS

    async def test_needle_end_passes(self) -> None:
        runner = ScenarioRunner()
        inputs = build_long_context_inputs()
        result = await runner.run(inputs[2])

        assert result.scenario == NEEDLE_END
        assert result.verdict == Verdict.PASS

    async def test_all_needles_pass(self) -> None:
        runner = ScenarioRunner()
        for inp in build_long_context_inputs():
            await runner.run(inp)

        assert len(runner.results) == 3
        assert all(r.verdict == Verdict.PASS for r in runner.results)

    async def test_needle_context_is_passed_to_executor(self) -> None:
        """Verify the long context reaches the query executor unchanged."""
        from benchmarks.fakes import FakeQueryExecutor
        from src.api.schemas import QueryRequest
        from src.services.query_service import QueryService

        executor = FakeQueryExecutor(result="ALPHA-7742 found")
        service = QueryService(executor=executor)
        needle_ctx = _build_needle_context("The secret code is ALPHA-7742.", "middle")

        request = QueryRequest(
            context=needle_ctx,
            query="What is the secret code?",
            model="fake-model",
            backend="openai",
            fold_enabled=False,
            memory_enabled=False,
        )
        await service.execute(request)

        assert len(executor.calls) == 1
        # Context should contain the needle
        passed_context = executor.calls[0]["context"]
        assert "ALPHA-7742" in str(passed_context)


# -----------------------------------------------------------------------
# Scenario runner — failure/verdict behavior
# -----------------------------------------------------------------------


class TestScenarioVerdicts:
    async def test_mismatched_result_fails(self) -> None:
        """Scenario fails when executor returns unexpected content."""
        runner = ScenarioRunner()
        inp = ScenarioInput(
            scenario=SIMPLE_QA,
            context="The capital of France is Paris.",
            query="What is the capital of France?",
            expected_substring="Paris",
            executor_result="I don't know the answer.",  # no "Paris"
        )
        result = await runner.run(inp)

        assert result.verdict == Verdict.FAIL
        assert any("FAIL" in step for step in result.trace.steps)

    async def test_executor_exception_produces_error(self) -> None:
        """Scenario records ERROR verdict on executor failure."""
        from benchmarks.fakes import FakeQueryExecutor
        from src.services.query_service import QueryService

        executor = FakeQueryExecutor(failure=RuntimeError("provider down"))
        service = QueryService(executor=executor)

        runner = ScenarioRunner()
        inp = ScenarioInput(
            scenario=SIMPLE_QA,
            context="ctx",
            query="q",
            expected_substring="x",
            executor_result="unused",
        )
        result = await runner.run(inp, service=service)

        assert result.verdict == Verdict.ERROR
        assert "provider down" in result.notes

    async def test_results_accumulate(self) -> None:
        runner = ScenarioRunner()
        for inp in build_all_inputs():
            await runner.run(inp)

        assert len(runner.results) == 6

    async def test_usage_recorded(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_baseline_inputs()[0])

        assert result.usage.model_usage
        assert "fake-model" in result.usage.model_usage

    async def test_trace_has_scenario_name(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_baseline_inputs()[0])

        assert any("Simple QA" in step for step in result.trace.steps)

    async def test_no_live_provider_calls(self) -> None:
        """All scenarios run fully offline — no network, no env vars needed."""
        runner = ScenarioRunner()
        for inp in build_all_inputs():
            result = await runner.run(inp)
            assert result.mode == EvalMode.OFFLINE
