"""Tests for folding evaluation scenarios."""

from __future__ import annotations

import json

from benchmarks.eval_models import (
    EvalMode,
    ScenarioCategory,
    Verdict,
)
from benchmarks.scenarios import ScenarioRunner
from benchmarks.scenarios_folding import (
    ALL_FOLDING_SCENARIOS,
    FOLDING_ABOVE_THRESHOLD,
    FOLDING_BELOW_THRESHOLD,
    FOLDING_DISABLED,
    FOLDING_WORKFLOW_CODE,
    build_folding_inputs,
)


# -----------------------------------------------------------------------
# Scenario definition completeness
# -----------------------------------------------------------------------


class TestFoldingScenarioDefinitions:
    def test_all_folding_scenarios_count(self) -> None:
        assert len(ALL_FOLDING_SCENARIOS) == 4

    def test_all_folding_category(self) -> None:
        for s in ALL_FOLDING_SCENARIOS:
            assert s.category == ScenarioCategory.FOLDING

    def test_unique_ids(self) -> None:
        ids = [s.scenario_id for s in ALL_FOLDING_SCENARIOS]
        assert len(ids) == len(set(ids))

    def test_no_overlap_with_baseline_ids(self) -> None:
        from benchmarks.scenarios import ALL_SCENARIOS as BASELINE_ALL

        folding_ids = {s.scenario_id for s in ALL_FOLDING_SCENARIOS}
        baseline_ids = {s.scenario_id for s in BASELINE_ALL}
        assert folding_ids.isdisjoint(baseline_ids)

    def test_all_have_descriptions(self) -> None:
        for s in ALL_FOLDING_SCENARIOS:
            assert s.description
            assert s.title

    def test_all_have_tags(self) -> None:
        for s in ALL_FOLDING_SCENARIOS:
            assert len(s.tags) > 0
            assert "folding" in s.tags

    def test_scenarios_serialize(self) -> None:
        for s in ALL_FOLDING_SCENARIOS:
            d = s.to_dict()
            json.dumps(d)  # must not raise
            assert d["category"] == "folding"


# -----------------------------------------------------------------------
# Folding input builders
# -----------------------------------------------------------------------


class TestFoldingInputBuilders:
    def test_folding_inputs_count(self) -> None:
        inputs = build_folding_inputs()
        assert len(inputs) == 4

    def test_inputs_carry_run_id(self) -> None:
        inputs = build_folding_inputs(run_id="custom-folding-run")
        for inp in inputs:
            assert inp.run_id == "custom-folding-run"

    def test_expected_substring_in_executor_result(self) -> None:
        for inp in build_folding_inputs():
            assert inp.expected_substring in inp.executor_result

    def test_fold_enabled_settings(self) -> None:
        inputs = build_folding_inputs()
        # First input (disabled) should have fold_enabled=False
        assert inputs[0].fold_enabled is False
        # All others should have fold_enabled=True
        for inp in inputs[1:]:
            assert inp.fold_enabled is True

    def test_workflow_code_input(self) -> None:
        inputs = build_folding_inputs()
        workflow_input = inputs[3]  # FOLDING_WORKFLOW_CODE
        assert workflow_input.fold_workflow == "code"


# -----------------------------------------------------------------------
# Folding disabled — no stats emitted
# -----------------------------------------------------------------------


class TestFoldingDisabledExecution:
    async def test_disabled_passes(self) -> None:
        runner = ScenarioRunner()
        inputs = build_folding_inputs()
        result = await runner.run(inputs[0])

        assert result.scenario == FOLDING_DISABLED
        assert result.verdict == Verdict.PASS
        assert result.mode == EvalMode.OFFLINE

    async def test_disabled_no_folding_record(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_folding_inputs()[0])

        assert result.folding is None

    async def test_disabled_trace_mentions_disabled(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_folding_inputs()[0])

        assert any("Folding disabled" in step for step in result.trace.steps)
        assert any("No folding stats" in step for step in result.trace.steps)

    async def test_disabled_serializes(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_folding_inputs()[0])
        d = result.to_dict()
        assert d["folding"] is None
        json.loads(result.to_jsonl_line())  # must not raise


# -----------------------------------------------------------------------
# Folding below threshold — stats present but no compression
# -----------------------------------------------------------------------


class TestFoldingBelowThresholdExecution:
    async def test_below_threshold_passes(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_folding_inputs()[1])

        assert result.scenario == FOLDING_BELOW_THRESHOLD
        assert result.verdict == Verdict.PASS

    async def test_below_threshold_has_folding_record(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_folding_inputs()[1])

        assert result.folding is not None

    async def test_below_threshold_no_compression(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_folding_inputs()[1])

        assert result.folding is not None
        assert result.folding.compression_ratio == 1.0
        assert result.folding.total_original_tokens == result.folding.current_tokens
        assert result.folding.summaries_count == 0

    async def test_below_threshold_trace_shows_stats(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_folding_inputs()[1])

        assert any("Folding stats:" in step for step in result.trace.steps)
        assert any("Folding enabled" in step for step in result.trace.steps)


# -----------------------------------------------------------------------
# Folding above threshold — real compression
# -----------------------------------------------------------------------


class TestFoldingAboveThresholdExecution:
    async def test_above_threshold_passes(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_folding_inputs()[2])

        assert result.scenario == FOLDING_ABOVE_THRESHOLD
        assert result.verdict == Verdict.PASS

    async def test_above_threshold_has_folding_record(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_folding_inputs()[2])

        assert result.folding is not None

    async def test_above_threshold_compression_ratio(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_folding_inputs()[2])

        assert result.folding is not None
        assert result.folding.compression_ratio < 1.0

    async def test_above_threshold_tokens_reduced(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_folding_inputs()[2])

        assert result.folding is not None
        assert result.folding.current_tokens < result.folding.total_original_tokens

    async def test_above_threshold_summaries_count(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_folding_inputs()[2])

        assert result.folding is not None
        assert result.folding.summaries_count > 0

    async def test_above_threshold_sessions(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_folding_inputs()[2])

        assert result.folding is not None
        assert result.folding.sessions_used == 3

    async def test_above_threshold_trace_shows_compression(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_folding_inputs()[2])

        assert any("Folding stats:" in step for step in result.trace.steps)
        # Trace should show token reduction
        assert any("50000" in step and "20000" in step for step in result.trace.steps)


# -----------------------------------------------------------------------
# Workflow-specific folding
# -----------------------------------------------------------------------


class TestFoldingWorkflowExecution:
    async def test_workflow_passes(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_folding_inputs()[3])

        assert result.scenario == FOLDING_WORKFLOW_CODE
        assert result.verdict == Verdict.PASS

    async def test_workflow_has_folding_record(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_folding_inputs()[3])

        assert result.folding is not None
        assert result.folding.compression_ratio < 1.0
        assert result.folding.summaries_count > 0

    async def test_workflow_trace_mentions_code(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_folding_inputs()[3])

        assert any("workflow=code" in step for step in result.trace.steps)


# -----------------------------------------------------------------------
# Folding vs long-context distinction
# -----------------------------------------------------------------------


class TestFoldingVsLongContextDistinction:
    """Ensure folding scenarios are categorically distinct from long-context."""

    def test_folding_scenarios_have_folding_category(self) -> None:
        for s in ALL_FOLDING_SCENARIOS:
            assert s.category == ScenarioCategory.FOLDING

    def test_long_context_scenarios_have_different_category(self) -> None:
        from benchmarks.scenarios import ALL_LONG_CONTEXT_SCENARIOS

        for s in ALL_LONG_CONTEXT_SCENARIOS:
            assert s.category == ScenarioCategory.LONG_CONTEXT
            assert s.category != ScenarioCategory.FOLDING

    async def test_disabled_folding_vs_long_context(self) -> None:
        """Disabled folding behaves like long-context: no folding stats."""
        runner = ScenarioRunner()
        # Run folding-disabled scenario
        fold_result = await runner.run(build_folding_inputs()[0])
        assert fold_result.folding is None  # same as long-context: no folding

        # Run a long-context scenario for comparison
        from benchmarks.scenarios import build_long_context_inputs

        lc_result = await runner.run(build_long_context_inputs()[0])
        assert lc_result.folding is None  # long-context also has no folding

    async def test_above_threshold_differs_from_long_context(self) -> None:
        """Above-threshold folding produces stats that long-context does not."""
        runner = ScenarioRunner()
        fold_result = await runner.run(build_folding_inputs()[2])
        assert fold_result.folding is not None  # folding has stats

        from benchmarks.scenarios import build_long_context_inputs

        lc_result = await runner.run(build_long_context_inputs()[0])
        assert lc_result.folding is None  # long-context does not


# -----------------------------------------------------------------------
# Offline guarantee
# -----------------------------------------------------------------------


class TestFoldingOfflineGuarantee:
    async def test_all_folding_scenarios_offline(self) -> None:
        runner = ScenarioRunner()
        for inp in build_folding_inputs():
            result = await runner.run(inp)
            assert result.mode == EvalMode.OFFLINE

    async def test_all_folding_results_serialize(self) -> None:
        runner = ScenarioRunner()
        for inp in build_folding_inputs():
            result = await runner.run(inp)
            d = result.to_dict()
            json.loads(json.dumps(d))  # round-trip must not raise
            json.loads(result.to_jsonl_line())

    async def test_runner_accumulates_folding_results(self) -> None:
        runner = ScenarioRunner()
        for inp in build_folding_inputs():
            await runner.run(inp)
        assert len(runner.results) == 4
