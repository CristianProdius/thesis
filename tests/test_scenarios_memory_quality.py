"""Tests for memory-quality evaluation scenarios."""

from __future__ import annotations

import json

from benchmarks.eval_models import (
    EvalMode,
    ScenarioCategory,
    Verdict,
)
from benchmarks.scenarios import ScenarioRunner
from benchmarks.scenarios_memory_quality import (
    ALL_MEMORY_QUALITY_SCENARIOS,
    CONTRADICTION_HANDLING,
    CROSS_SESSION_RECALL,
    FULL_CONTEXT_VS_RETRIEVAL,
    PREFERENCE_UPDATE,
    SELECTIVE_FORGETTING,
    STALE_MEMORY,
    build_memory_quality_inputs,
)


# -----------------------------------------------------------------------
# Scenario definition completeness
# -----------------------------------------------------------------------


class TestMemoryQualityDefinitions:
    def test_scenario_count(self) -> None:
        assert len(ALL_MEMORY_QUALITY_SCENARIOS) == 6

    def test_all_memory_category(self) -> None:
        for s in ALL_MEMORY_QUALITY_SCENARIOS:
            assert s.category == ScenarioCategory.MEMORY

    def test_unique_ids(self) -> None:
        ids = [s.scenario_id for s in ALL_MEMORY_QUALITY_SCENARIOS]
        assert len(ids) == len(set(ids))

    def test_all_have_descriptions(self) -> None:
        for s in ALL_MEMORY_QUALITY_SCENARIOS:
            assert s.description
            assert s.title

    def test_all_have_tags(self) -> None:
        for s in ALL_MEMORY_QUALITY_SCENARIOS:
            assert len(s.tags) > 0

    def test_all_tagged_memory_quality(self) -> None:
        for s in ALL_MEMORY_QUALITY_SCENARIOS:
            assert "memory-quality" in s.tags

    def test_all_tagged_mem0(self) -> None:
        """Each scenario carries the mem0 research tag."""
        for s in ALL_MEMORY_QUALITY_SCENARIOS:
            assert "mem0" in s.tags, (
                f"{s.scenario_id} missing mem0 research tag"
            )

    def test_scenarios_serialize(self) -> None:
        for s in ALL_MEMORY_QUALITY_SCENARIOS:
            d = s.to_dict()
            json.dumps(d)  # must not raise
            assert d["scenario_id"] == s.scenario_id

    def test_no_overlap_with_base_memory_ids(self) -> None:
        """Memory-quality IDs must not collide with base memory scenarios."""
        from benchmarks.scenarios_memory import ALL_MEMORY_SCENARIOS

        base_ids = {s.scenario_id for s in ALL_MEMORY_SCENARIOS}
        quality_ids = {s.scenario_id for s in ALL_MEMORY_QUALITY_SCENARIOS}
        assert not base_ids & quality_ids, "ID collision with base memory scenarios"


# -----------------------------------------------------------------------
# Input builder
# -----------------------------------------------------------------------


class TestMemoryQualityInputBuilder:
    def test_input_count(self) -> None:
        inputs = build_memory_quality_inputs()
        assert len(inputs) == 6

    def test_inputs_carry_run_id(self) -> None:
        inputs = build_memory_quality_inputs(run_id="custom-run")
        for inp in inputs:
            assert inp.run_id == "custom-run"

    def test_each_input_has_expected_substring(self) -> None:
        for inp in build_memory_quality_inputs():
            assert inp.expected_substring
            assert inp.expected_substring in inp.executor_result

    def test_all_memory_enabled(self) -> None:
        """All memory-quality scenarios must have memory enabled."""
        for inp in build_memory_quality_inputs():
            assert inp.memory_enabled, (
                f"{inp.scenario.scenario_id} must have memory_enabled=True"
            )

    def test_all_have_user_id(self) -> None:
        """Memory-quality scenarios require user scope."""
        for inp in build_memory_quality_inputs():
            assert inp.user_id is not None, (
                f"{inp.scenario.scenario_id} must have a user_id"
            )

    def test_no_duplicate_scenario_ids(self) -> None:
        inputs = build_memory_quality_inputs()
        ids = [inp.scenario.scenario_id for inp in inputs]
        assert len(ids) == len(set(ids))

    def test_selective_forgetting_zero_retrievals(self) -> None:
        """Selective forgetting scenario must have zero retrieved memories."""
        inputs = build_memory_quality_inputs()
        forgetting = [
            i for i in inputs
            if i.scenario.scenario_id == "memory-quality-selective-forgetting"
        ]
        assert len(forgetting) == 1
        assert forgetting[0].memory_retrieved_count == 0
        assert forgetting[0].memory_context_tokens == 0

    def test_cross_session_has_session_id(self) -> None:
        """Cross-session scenario must have both user_id and session_id."""
        inputs = build_memory_quality_inputs()
        cross = [
            i for i in inputs
            if i.scenario.scenario_id == "memory-quality-cross-session-recall"
        ]
        assert len(cross) == 1
        assert cross[0].user_id is not None
        assert cross[0].session_id is not None


# -----------------------------------------------------------------------
# Scenario execution — all pass offline
# -----------------------------------------------------------------------


class TestMemoryQualityExecution:
    async def test_preference_update_passes(self) -> None:
        runner = ScenarioRunner()
        inputs = build_memory_quality_inputs()
        result = await runner.run(inputs[0])

        assert result.scenario == PREFERENCE_UPDATE
        assert result.verdict == Verdict.PASS
        assert result.mode == EvalMode.OFFLINE

    async def test_contradiction_handling_passes(self) -> None:
        runner = ScenarioRunner()
        inputs = build_memory_quality_inputs()
        result = await runner.run(inputs[1])

        assert result.scenario == CONTRADICTION_HANDLING
        assert result.verdict == Verdict.PASS

    async def test_stale_memory_passes(self) -> None:
        runner = ScenarioRunner()
        inputs = build_memory_quality_inputs()
        result = await runner.run(inputs[2])

        assert result.scenario == STALE_MEMORY
        assert result.verdict == Verdict.PASS

    async def test_selective_forgetting_passes(self) -> None:
        runner = ScenarioRunner()
        inputs = build_memory_quality_inputs()
        result = await runner.run(inputs[3])

        assert result.scenario == SELECTIVE_FORGETTING
        assert result.verdict == Verdict.PASS

    async def test_cross_session_recall_passes(self) -> None:
        runner = ScenarioRunner()
        inputs = build_memory_quality_inputs()
        result = await runner.run(inputs[4])

        assert result.scenario == CROSS_SESSION_RECALL
        assert result.verdict == Verdict.PASS

    async def test_full_context_vs_retrieval_passes(self) -> None:
        runner = ScenarioRunner()
        inputs = build_memory_quality_inputs()
        result = await runner.run(inputs[5])

        assert result.scenario == FULL_CONTEXT_VS_RETRIEVAL
        assert result.verdict == Verdict.PASS

    async def test_all_memory_quality_pass(self) -> None:
        runner = ScenarioRunner()
        for inp in build_memory_quality_inputs():
            await runner.run(inp)

        assert len(runner.results) == 6
        assert all(r.verdict == Verdict.PASS for r in runner.results)


# -----------------------------------------------------------------------
# Trace notes — memory-quality specific
# -----------------------------------------------------------------------


class TestMemoryQualityTraceNotes:
    async def test_traces_have_scenario_title(self) -> None:
        runner = ScenarioRunner()
        for inp in build_memory_quality_inputs():
            result = await runner.run(inp)
            assert any(
                inp.scenario.title in step for step in result.trace.steps
            ), f"Trace missing title for {inp.scenario.scenario_id}"

    async def test_traces_record_pass(self) -> None:
        runner = ScenarioRunner()
        for inp in build_memory_quality_inputs():
            result = await runner.run(inp)
            assert any(
                "PASS" in step for step in result.trace.steps
            ), f"Trace missing PASS for {inp.scenario.scenario_id}"

    async def test_memory_enabled_in_traces(self) -> None:
        """All traces must show memory enabled."""
        runner = ScenarioRunner()
        for inp in build_memory_quality_inputs():
            result = await runner.run(inp)
            assert any(
                "Memory enabled" in step for step in result.trace.steps
            ), f"Trace missing memory-enabled for {inp.scenario.scenario_id}"

    async def test_memory_stats_in_traces(self) -> None:
        """Traces must capture memory stats (retrieved, added, tokens)."""
        runner = ScenarioRunner()
        for inp in build_memory_quality_inputs():
            result = await runner.run(inp)
            assert any(
                "Memory stats" in step or "No memory stats" in step
                for step in result.trace.steps
            ), f"Trace missing memory stats for {inp.scenario.scenario_id}"

    async def test_memory_flow_in_traces(self) -> None:
        """Scenarios with memory stats must show the flow annotation."""
        runner = ScenarioRunner()
        for inp in build_memory_quality_inputs():
            result = await runner.run(inp)
            # All quality scenarios have memory_enabled, but forgetting
            # has 0 retrievals — memory record may or may not be present
            has_memory_flow = any(
                "Memory flow" in step for step in result.trace.steps
            )
            has_no_memory = any(
                "No memory stats" in step for step in result.trace.steps
            )
            assert has_memory_flow or has_no_memory, (
                f"Trace missing flow annotation for {inp.scenario.scenario_id}"
            )


# -----------------------------------------------------------------------
# Memory records — distinguish retrieval success from answer correctness
# -----------------------------------------------------------------------


class TestMemoryQualityRecords:
    async def test_memory_records_present_when_retrieved(self) -> None:
        """Scenarios with positive memory retrieval should have memory records."""
        runner = ScenarioRunner()
        for inp in build_memory_quality_inputs():
            result = await runner.run(inp)
            if inp.memory_retrieved_count > 0:
                assert result.memory is not None, (
                    f"{inp.scenario.scenario_id} should have memory record"
                )
                assert result.memory.memories_retrieved == inp.memory_retrieved_count
                assert result.memory.memory_context_tokens == inp.memory_context_tokens

    async def test_memory_scope_captured(self) -> None:
        """Memory records must capture the correct scope."""
        runner = ScenarioRunner()
        for inp in build_memory_quality_inputs():
            result = await runner.run(inp)
            if result.memory is not None:
                assert result.memory.scope is not None
                if inp.user_id:
                    assert inp.user_id in result.memory.scope


# -----------------------------------------------------------------------
# Result serialization
# -----------------------------------------------------------------------


class TestMemoryQualitySerialization:
    async def test_results_to_dict(self) -> None:
        runner = ScenarioRunner()
        for inp in build_memory_quality_inputs():
            result = await runner.run(inp)
            d = result.to_dict()
            assert d["verdict"] == "pass"
            assert d["mode"] == "offline"
            assert d["scenario"]["category"] == "memory"

    async def test_results_to_jsonl(self) -> None:
        runner = ScenarioRunner()
        for inp in build_memory_quality_inputs():
            result = await runner.run(inp)
            line = result.to_jsonl_line()
            parsed = json.loads(line)
            assert parsed["scenario"]["scenario_id"] == inp.scenario.scenario_id


# -----------------------------------------------------------------------
# Offline guarantee
# -----------------------------------------------------------------------


class TestMemoryQualityOfflineGuarantee:
    async def test_all_offline(self) -> None:
        runner = ScenarioRunner()
        for inp in build_memory_quality_inputs():
            result = await runner.run(inp)
            assert result.mode == EvalMode.OFFLINE

    def test_no_live_provider_imports(self) -> None:
        """The scenario module must not import live provider libraries."""
        import benchmarks.scenarios_memory_quality as mod
        import inspect

        source = inspect.getsource(mod)
        for provider in ("openai", "anthropic", "openrouter", "vllm"):
            assert f"import {provider}" not in source


# -----------------------------------------------------------------------
# Determinism
# -----------------------------------------------------------------------


class TestMemoryQualityDeterminism:
    async def test_repeated_runs_same_verdict(self) -> None:
        """Two independent runs produce the same verdicts."""
        inputs = build_memory_quality_inputs()
        runner_a = ScenarioRunner(run_id="run-a")
        runner_b = ScenarioRunner(run_id="run-b")
        for inp in inputs:
            a = await runner_a.run(inp)
            b = await runner_b.run(inp)
            assert a.verdict == b.verdict


# -----------------------------------------------------------------------
# Eval runner integration
# -----------------------------------------------------------------------


class TestMemoryQualityEvalRunnerIntegration:
    def test_collect_inputs_includes_memory_quality(self) -> None:
        from benchmarks.eval_runner import collect_inputs

        inputs = collect_inputs(
            categories={ScenarioCategory.MEMORY},
            run_id="test-run",
        )
        ids = {inp.scenario.scenario_id for inp in inputs}
        # Must include both base memory and memory-quality scenarios
        assert "memory-disabled" in ids
        assert "memory-quality-preference-update" in ids
        assert "memory-quality-contradiction-handling" in ids
        assert "memory-quality-stale-memory" in ids
        assert "memory-quality-selective-forgetting" in ids
        assert "memory-quality-cross-session-recall" in ids
        assert "memory-quality-full-context-vs-retrieval" in ids

    def test_collect_all_includes_memory_quality(self) -> None:
        from benchmarks.eval_runner import collect_inputs

        inputs = collect_inputs(categories=None, run_id="test-run")
        ids = {inp.scenario.scenario_id for inp in inputs}
        assert "memory-quality-preference-update" in ids

    def test_no_duplicate_ids_in_collection(self) -> None:
        from benchmarks.eval_runner import collect_inputs

        inputs = collect_inputs(categories=None, run_id="test-run")
        ids = [inp.scenario.scenario_id for inp in inputs]
        assert len(ids) == len(set(ids))

    async def test_full_offline_run_includes_memory_quality(self) -> None:
        from benchmarks.eval_runner import run_evaluation

        summary = await run_evaluation(
            categories={ScenarioCategory.MEMORY},
            run_id="test-mem-quality",
        )
        ids = {r.scenario.scenario_id for r in summary.results}
        assert "memory-quality-preference-update" in ids
        # 4 base memory + 6 memory-quality = 10
        assert len(summary.results) == 10
