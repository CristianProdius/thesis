"""Tests for combined folding-memory evaluation scenarios."""

from __future__ import annotations

import json

from benchmarks.eval_models import (
    EvalMode,
    ScenarioCategory,
    Verdict,
)
from benchmarks.fakes import FakeMemoryService, FakeQueryExecutor
from benchmarks.scenarios import ScenarioRunner
from benchmarks.scenarios_combined import (
    ALL_COMBINED_SCENARIOS,
    COMBINED_LONG_CONTEXT,
    COMBINED_MULTI_SESSION,
    build_combined_inputs,
)
from src.api.schemas import FoldingStats
from src.services.query_service import QueryService


# -----------------------------------------------------------------------
# Scenario definition completeness
# -----------------------------------------------------------------------


class TestCombinedScenarioDefinitions:
    def test_all_combined_scenarios_count(self) -> None:
        assert len(ALL_COMBINED_SCENARIOS) == 2

    def test_all_combined_category(self) -> None:
        for s in ALL_COMBINED_SCENARIOS:
            assert s.category == ScenarioCategory.COMBINED

    def test_unique_ids(self) -> None:
        ids = [s.scenario_id for s in ALL_COMBINED_SCENARIOS]
        assert len(ids) == len(set(ids))

    def test_no_overlap_with_other_categories(self) -> None:
        from benchmarks.scenarios import ALL_SCENARIOS as BASELINE_ALL
        from benchmarks.scenarios_folding import ALL_FOLDING_SCENARIOS
        from benchmarks.scenarios_memory import ALL_MEMORY_SCENARIOS

        combined_ids = {s.scenario_id for s in ALL_COMBINED_SCENARIOS}
        other_ids = (
            {s.scenario_id for s in BASELINE_ALL}
            | {s.scenario_id for s in ALL_FOLDING_SCENARIOS}
            | {s.scenario_id for s in ALL_MEMORY_SCENARIOS}
        )
        assert combined_ids.isdisjoint(other_ids)

    def test_all_have_descriptions(self) -> None:
        for s in ALL_COMBINED_SCENARIOS:
            assert s.description
            assert s.title

    def test_all_have_tags(self) -> None:
        for s in ALL_COMBINED_SCENARIOS:
            assert len(s.tags) > 0
            assert "combined" in s.tags
            assert "folding" in s.tags
            assert "memory" in s.tags

    def test_scenarios_serialize(self) -> None:
        for s in ALL_COMBINED_SCENARIOS:
            d = s.to_dict()
            json.dumps(d)  # must not raise
            assert d["category"] == "combined"


# -----------------------------------------------------------------------
# Combined input builders
# -----------------------------------------------------------------------


class TestCombinedInputBuilders:
    def test_combined_inputs_count(self) -> None:
        inputs = build_combined_inputs()
        assert len(inputs) == 2

    def test_inputs_carry_run_id(self) -> None:
        inputs = build_combined_inputs(run_id="custom-combined-run")
        for inp in inputs:
            assert inp.run_id == "custom-combined-run"

    def test_expected_substring_in_executor_result(self) -> None:
        for inp in build_combined_inputs():
            assert inp.expected_substring in inp.executor_result

    def test_all_inputs_have_fold_enabled(self) -> None:
        for inp in build_combined_inputs():
            assert inp.fold_enabled is True

    def test_all_inputs_have_memory_enabled(self) -> None:
        for inp in build_combined_inputs():
            assert inp.memory_enabled is True

    def test_all_inputs_have_folding_stats(self) -> None:
        for inp in build_combined_inputs():
            assert inp.executor_folding_stats is not None

    def test_all_inputs_have_user_id(self) -> None:
        for inp in build_combined_inputs():
            assert inp.user_id is not None

    def test_multi_session_has_session_id(self) -> None:
        inputs = build_combined_inputs()
        assert inputs[1].session_id is not None


# -----------------------------------------------------------------------
# Combined long-context execution — both stats present
# -----------------------------------------------------------------------


class TestCombinedLongContextExecution:
    async def test_long_context_passes(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_combined_inputs()[0])

        assert result.scenario == COMBINED_LONG_CONTEXT
        assert result.verdict == Verdict.PASS
        assert result.mode == EvalMode.OFFLINE

    async def test_long_context_has_folding_record(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_combined_inputs()[0])

        assert result.folding is not None

    async def test_long_context_has_memory_record(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_combined_inputs()[0])

        assert result.memory is not None

    async def test_long_context_folding_stats(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_combined_inputs()[0])

        assert result.folding is not None
        assert result.folding.compression_ratio < 1.0
        assert result.folding.sessions_used == 3
        assert result.folding.summaries_count == 2
        assert result.folding.current_tokens < result.folding.total_original_tokens

    async def test_long_context_memory_stats(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_combined_inputs()[0])

        assert result.memory is not None
        assert result.memory.memories_retrieved == 3
        assert result.memory.memories_added == 1
        assert result.memory.memory_context_tokens == 100
        assert result.memory.scope == "user=user-ops-lead"

    async def test_long_context_trace_mentions_both(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_combined_inputs()[0])

        assert any("Folding enabled" in step for step in result.trace.steps)
        assert any("Memory enabled" in step for step in result.trace.steps)
        assert any("Folding stats:" in step for step in result.trace.steps)
        assert any("Memory stats:" in step for step in result.trace.steps)

    async def test_long_context_trace_shows_context_sources(self) -> None:
        """Trace distinguishes active context (folded) from memory context."""
        runner = ScenarioRunner()
        result = await runner.run(build_combined_inputs()[0])

        # Folding trace shows token compression (active context)
        assert any(
            "45000" in step and "18000" in step for step in result.trace.steps
        )
        # Memory trace shows retrieval stats (memory context)
        assert any(
            "retrieved" in step and "100" in step for step in result.trace.steps
        )

    async def test_long_context_serializes(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_combined_inputs()[0])
        d = result.to_dict()
        assert d["folding"] is not None
        assert d["memory"] is not None
        json.loads(result.to_jsonl_line())  # round-trip must not raise


# -----------------------------------------------------------------------
# Combined multi-session execution
# -----------------------------------------------------------------------


class TestCombinedMultiSessionExecution:
    async def test_multi_session_passes(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_combined_inputs()[1])

        assert result.scenario == COMBINED_MULTI_SESSION
        assert result.verdict == Verdict.PASS

    async def test_multi_session_has_both_records(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_combined_inputs()[1])

        assert result.folding is not None
        assert result.memory is not None

    async def test_multi_session_folding_stats(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_combined_inputs()[1])

        assert result.folding is not None
        assert result.folding.sessions_used == 4
        assert result.folding.summaries_count == 3
        assert result.folding.compression_ratio < 1.0

    async def test_multi_session_memory_stats(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_combined_inputs()[1])

        assert result.memory is not None
        assert result.memory.memories_retrieved == 5
        assert result.memory.memory_context_tokens == 160
        assert result.memory.scope == "user=user-ops-lead"

    async def test_multi_session_trace_shows_both_ids(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_combined_inputs()[1])

        assert any(
            "user_id=user-ops-lead" in step and "session_id=sess-scaling-07" in step
            for step in result.trace.steps
        )

    async def test_multi_session_trace_shows_memory_flow(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_combined_inputs()[1])

        assert any(
            "retrieve-before-execution" in step for step in result.trace.steps
        )
        assert any(
            "store-after-execution" in step for step in result.trace.steps
        )


# -----------------------------------------------------------------------
# Active context vs memory context distinction
# -----------------------------------------------------------------------


class TestContextSourceDistinction:
    """Verify that result output distinguishes active context from memory."""

    async def test_folding_covers_active_context(self) -> None:
        """Folding stats reflect active context compression, not memory tokens."""
        runner = ScenarioRunner()
        result = await runner.run(build_combined_inputs()[0])

        assert result.folding is not None
        assert result.memory is not None
        # Folding tokens represent the active context window
        assert result.folding.total_original_tokens == 45000
        # Memory tokens represent retrieved memory context (separate)
        assert result.memory.memory_context_tokens == 100

    async def test_memory_tokens_separate_from_folding(self) -> None:
        """Memory context tokens are tracked independently of folding tokens."""
        runner = ScenarioRunner()
        result = await runner.run(build_combined_inputs()[1])

        assert result.folding is not None
        assert result.memory is not None
        # These are independently tracked
        assert result.folding.total_original_tokens == 55000
        assert result.memory.memory_context_tokens == 160

    async def test_both_stats_in_dict(self) -> None:
        """to_dict() includes both folding and memory sub-records."""
        runner = ScenarioRunner()
        result = await runner.run(build_combined_inputs()[0])
        d = result.to_dict()

        folding_d = d["folding"]
        memory_d = d["memory"]

        assert folding_d["compression_ratio"] == 0.4
        assert folding_d["summaries_count"] == 2
        assert memory_d["memories_retrieved"] == 3
        assert memory_d["scope"] == "user=user-ops-lead"


# -----------------------------------------------------------------------
# Combined service interaction verification
# -----------------------------------------------------------------------


class TestCombinedServiceInteraction:
    """Verify both memory and folding interact correctly through the service."""

    async def test_memory_service_called_with_combined(self) -> None:
        memory_svc = FakeMemoryService(
            context="remembered: cluster PROD-WEST-3 runs K8s 1.29",
            memories_retrieved=3,
            memory_context_tokens=100,
        )
        executor = FakeQueryExecutor(
            result="The deployment target is cluster PROD-WEST-3.",
            folding_stats=FoldingStats(
                sessions_used=3,
                total_original_tokens=45000,
                current_tokens=18000,
                compression_ratio=0.4,
                summaries_count=2,
            ),
        )
        service = QueryService(executor=executor, memory_service=memory_svc)

        runner = ScenarioRunner()
        result = await runner.run(build_combined_inputs()[0], service=service)

        assert result.verdict == Verdict.PASS
        assert len(memory_svc.retrieve_calls) == 1
        assert len(memory_svc.store_calls) == 1
        assert result.folding is not None
        assert result.memory is not None

    async def test_retrieve_before_execute_with_folding(self) -> None:
        """Memory retrieval happens before execution even when folding is active."""
        memory_svc = FakeMemoryService()
        executor = FakeQueryExecutor(
            result="The deployment target is cluster PROD-WEST-3.",
            folding_stats=FoldingStats(
                sessions_used=3,
                total_original_tokens=45000,
                current_tokens=18000,
                compression_ratio=0.4,
                summaries_count=2,
            ),
        )
        service = QueryService(executor=executor, memory_service=memory_svc)

        runner = ScenarioRunner()
        await runner.run(build_combined_inputs()[0], service=service)

        assert len(memory_svc.retrieve_calls) == 1
        assert memory_svc.retrieve_calls[0]["user_id"] == "user-ops-lead"


# -----------------------------------------------------------------------
# Determinism and offline guarantee
# -----------------------------------------------------------------------


class TestCombinedDeterminism:
    async def test_all_combined_scenarios_offline(self) -> None:
        runner = ScenarioRunner()
        for inp in build_combined_inputs():
            result = await runner.run(inp)
            assert result.mode == EvalMode.OFFLINE

    async def test_all_combined_results_serialize(self) -> None:
        runner = ScenarioRunner()
        for inp in build_combined_inputs():
            result = await runner.run(inp)
            d = result.to_dict()
            json.loads(json.dumps(d))  # round-trip must not raise
            json.loads(result.to_jsonl_line())

    async def test_runner_accumulates_combined_results(self) -> None:
        runner = ScenarioRunner()
        for inp in build_combined_inputs():
            await runner.run(inp)
        assert len(runner.results) == 2

    async def test_deterministic_across_runs(self) -> None:
        """Running the same inputs twice produces identical stats."""
        inputs = build_combined_inputs()
        runner1 = ScenarioRunner()
        runner2 = ScenarioRunner()

        r1 = await runner1.run(inputs[0])
        r2 = await runner2.run(inputs[0])

        assert r1.verdict == r2.verdict
        assert r1.folding is not None and r2.folding is not None
        assert r1.folding.compression_ratio == r2.folding.compression_ratio
        assert r1.folding.summaries_count == r2.folding.summaries_count
        assert r1.memory is not None and r2.memory is not None
        assert r1.memory.memories_retrieved == r2.memory.memories_retrieved
        assert r1.memory.scope == r2.memory.scope
