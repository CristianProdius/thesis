"""Tests for advanced long-context evaluation scenarios."""

from __future__ import annotations

import json

from benchmarks.eval_models import (
    EvalMode,
    ScenarioCategory,
    Verdict,
)
from benchmarks.scenarios import ScenarioRunner
from benchmarks.scenarios_long_context_advanced import (
    AGGREGATION,
    ALL_ADVANCED_LONG_CONTEXT_SCENARIOS,
    CONFLICTING_FACTS,
    MIDDLE_POSITION_DEGRADATION,
    MULTI_HOP_TRACING,
    STRUCTURED_DATA_REASONING,
    build_advanced_long_context_inputs,
)


# -----------------------------------------------------------------------
# Scenario definition completeness
# -----------------------------------------------------------------------


class TestAdvancedLongContextDefinitions:
    def test_scenario_count(self) -> None:
        assert len(ALL_ADVANCED_LONG_CONTEXT_SCENARIOS) == 5

    def test_all_long_context_category(self) -> None:
        for s in ALL_ADVANCED_LONG_CONTEXT_SCENARIOS:
            assert s.category == ScenarioCategory.LONG_CONTEXT

    def test_unique_ids(self) -> None:
        ids = [s.scenario_id for s in ALL_ADVANCED_LONG_CONTEXT_SCENARIOS]
        assert len(ids) == len(set(ids))

    def test_all_have_descriptions(self) -> None:
        for s in ALL_ADVANCED_LONG_CONTEXT_SCENARIOS:
            assert s.description
            assert s.title

    def test_all_have_tags(self) -> None:
        for s in ALL_ADVANCED_LONG_CONTEXT_SCENARIOS:
            assert len(s.tags) > 0

    def test_all_tagged_long_context(self) -> None:
        for s in ALL_ADVANCED_LONG_CONTEXT_SCENARIOS:
            assert "long-context" in s.tags

    def test_research_labels_present(self) -> None:
        """Each scenario carries at least one research-aligned tag."""
        research_tags = {
            "ruler", "longbench-v2", "aggregation",
            "multi-hop", "position-sensitive",
        }
        for s in ALL_ADVANCED_LONG_CONTEXT_SCENARIOS:
            assert research_tags & set(s.tags), (
                f"{s.scenario_id} missing research tag"
            )

    def test_scenarios_serialize(self) -> None:
        for s in ALL_ADVANCED_LONG_CONTEXT_SCENARIOS:
            d = s.to_dict()
            json.dumps(d)  # must not raise
            assert d["scenario_id"] == s.scenario_id


# -----------------------------------------------------------------------
# Input builder
# -----------------------------------------------------------------------


class TestAdvancedLongContextInputBuilder:
    def test_input_count(self) -> None:
        inputs = build_advanced_long_context_inputs()
        assert len(inputs) == 5

    def test_inputs_carry_run_id(self) -> None:
        inputs = build_advanced_long_context_inputs(run_id="custom-run")
        for inp in inputs:
            assert inp.run_id == "custom-run"

    def test_each_input_has_expected_substring(self) -> None:
        for inp in build_advanced_long_context_inputs():
            assert inp.expected_substring
            assert inp.expected_substring in inp.executor_result

    def test_contexts_are_long(self) -> None:
        """Advanced scenarios should use substantial filler."""
        for inp in build_advanced_long_context_inputs():
            ctx = inp.context if isinstance(inp.context, str) else str(inp.context)
            assert len(ctx) > 1000, (
                f"{inp.scenario.scenario_id} context too short ({len(ctx)})"
            )

    def test_no_duplicate_scenario_ids(self) -> None:
        inputs = build_advanced_long_context_inputs()
        ids = [inp.scenario.scenario_id for inp in inputs]
        assert len(ids) == len(set(ids))


# -----------------------------------------------------------------------
# Scenario execution — all pass offline
# -----------------------------------------------------------------------


class TestAdvancedLongContextExecution:
    async def test_multi_hop_tracing_passes(self) -> None:
        runner = ScenarioRunner()
        inputs = build_advanced_long_context_inputs()
        result = await runner.run(inputs[0])

        assert result.scenario == MULTI_HOP_TRACING
        assert result.verdict == Verdict.PASS
        assert result.mode == EvalMode.OFFLINE

    async def test_aggregation_passes(self) -> None:
        runner = ScenarioRunner()
        inputs = build_advanced_long_context_inputs()
        result = await runner.run(inputs[1])

        assert result.scenario == AGGREGATION
        assert result.verdict == Verdict.PASS

    async def test_conflicting_facts_passes(self) -> None:
        runner = ScenarioRunner()
        inputs = build_advanced_long_context_inputs()
        result = await runner.run(inputs[2])

        assert result.scenario == CONFLICTING_FACTS
        assert result.verdict == Verdict.PASS

    async def test_middle_position_degradation_passes(self) -> None:
        runner = ScenarioRunner()
        inputs = build_advanced_long_context_inputs()
        result = await runner.run(inputs[3])

        assert result.scenario == MIDDLE_POSITION_DEGRADATION
        assert result.verdict == Verdict.PASS

    async def test_structured_data_reasoning_passes(self) -> None:
        runner = ScenarioRunner()
        inputs = build_advanced_long_context_inputs()
        result = await runner.run(inputs[4])

        assert result.scenario == STRUCTURED_DATA_REASONING
        assert result.verdict == Verdict.PASS

    async def test_all_advanced_pass(self) -> None:
        runner = ScenarioRunner()
        for inp in build_advanced_long_context_inputs():
            await runner.run(inp)

        assert len(runner.results) == 5
        assert all(r.verdict == Verdict.PASS for r in runner.results)


# -----------------------------------------------------------------------
# Trace notes — each must explain the evaluated mechanism
# -----------------------------------------------------------------------


class TestAdvancedLongContextTraceNotes:
    async def test_traces_have_scenario_title(self) -> None:
        runner = ScenarioRunner()
        for inp in build_advanced_long_context_inputs():
            result = await runner.run(inp)
            assert any(
                inp.scenario.title in step for step in result.trace.steps
            ), f"Trace missing title for {inp.scenario.scenario_id}"

    async def test_traces_record_pass(self) -> None:
        runner = ScenarioRunner()
        for inp in build_advanced_long_context_inputs():
            result = await runner.run(inp)
            assert any(
                "PASS" in step for step in result.trace.steps
            ), f"Trace missing PASS for {inp.scenario.scenario_id}"


# -----------------------------------------------------------------------
# Result serialization
# -----------------------------------------------------------------------


class TestAdvancedLongContextSerialization:
    async def test_results_to_dict(self) -> None:
        runner = ScenarioRunner()
        for inp in build_advanced_long_context_inputs():
            result = await runner.run(inp)
            d = result.to_dict()
            assert d["verdict"] == "pass"
            assert d["mode"] == "offline"
            assert d["scenario"]["category"] == "long_context"

    async def test_results_to_jsonl(self) -> None:
        runner = ScenarioRunner()
        for inp in build_advanced_long_context_inputs():
            result = await runner.run(inp)
            line = result.to_jsonl_line()
            parsed = json.loads(line)
            assert parsed["scenario"]["scenario_id"] == inp.scenario.scenario_id


# -----------------------------------------------------------------------
# Offline guarantee
# -----------------------------------------------------------------------


class TestAdvancedLongContextOfflineGuarantee:
    async def test_all_offline(self) -> None:
        runner = ScenarioRunner()
        for inp in build_advanced_long_context_inputs():
            result = await runner.run(inp)
            assert result.mode == EvalMode.OFFLINE


# -----------------------------------------------------------------------
# Determinism
# -----------------------------------------------------------------------


class TestAdvancedLongContextDeterminism:
    async def test_repeated_runs_same_verdict(self) -> None:
        """Two independent runs produce the same verdicts."""
        inputs = build_advanced_long_context_inputs()
        runner_a = ScenarioRunner(run_id="run-a")
        runner_b = ScenarioRunner(run_id="run-b")
        for inp in inputs:
            a = await runner_a.run(inp)
            b = await runner_b.run(inp)
            assert a.verdict == b.verdict


# -----------------------------------------------------------------------
# Eval runner integration
# -----------------------------------------------------------------------


class TestAdvancedLongContextEvalRunnerIntegration:
    def test_collect_inputs_includes_advanced(self) -> None:
        from benchmarks.eval_runner import collect_inputs

        inputs = collect_inputs(
            categories={ScenarioCategory.LONG_CONTEXT},
            run_id="test-run",
        )
        ids = {inp.scenario.scenario_id for inp in inputs}
        # Must include both needle and advanced scenarios
        assert "long-context-needle-start" in ids
        assert "long-context-multi-hop-tracing" in ids
        assert "long-context-aggregation" in ids
        assert "long-context-conflicting-facts" in ids
        assert "long-context-middle-position-degradation" in ids
        assert "long-context-structured-data-reasoning" in ids

    def test_collect_all_includes_advanced(self) -> None:
        from benchmarks.eval_runner import collect_inputs

        inputs = collect_inputs(categories=None, run_id="test-run")
        ids = {inp.scenario.scenario_id for inp in inputs}
        assert "long-context-multi-hop-tracing" in ids

    def test_no_duplicate_ids_in_collection(self) -> None:
        from benchmarks.eval_runner import collect_inputs

        inputs = collect_inputs(categories=None, run_id="test-run")
        ids = [inp.scenario.scenario_id for inp in inputs]
        assert len(ids) == len(set(ids))

    async def test_full_offline_run_includes_advanced(self) -> None:
        from benchmarks.eval_runner import run_evaluation

        summary = await run_evaluation(
            categories={ScenarioCategory.LONG_CONTEXT},
            run_id="test-adv-lc",
        )
        ids = {r.scenario.scenario_id for r in summary.results}
        assert "long-context-multi-hop-tracing" in ids
        assert len(summary.results) == 8  # 3 needle + 5 advanced
