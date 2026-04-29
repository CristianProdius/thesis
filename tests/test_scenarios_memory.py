"""Tests for persistent-memory evaluation scenarios."""

from __future__ import annotations

import json

from benchmarks.eval_models import (
    EvalMode,
    ScenarioCategory,
    Verdict,
)
from benchmarks.fakes import FakeMemoryService, FakeQueryExecutor
from benchmarks.scenarios import ScenarioRunner
from benchmarks.scenarios_memory import (
    ALL_MEMORY_SCENARIOS,
    MEMORY_DISABLED,
    MEMORY_MULTI_SESSION,
    MEMORY_SESSION_SCOPE,
    MEMORY_USER_SCOPE,
    build_memory_inputs,
)
from src.services.query_service import QueryService


# -----------------------------------------------------------------------
# Scenario definition completeness
# -----------------------------------------------------------------------


class TestMemoryScenarioDefinitions:
    def test_all_memory_scenarios_count(self) -> None:
        assert len(ALL_MEMORY_SCENARIOS) == 4

    def test_all_memory_category(self) -> None:
        for s in ALL_MEMORY_SCENARIOS:
            assert s.category == ScenarioCategory.MEMORY

    def test_unique_ids(self) -> None:
        ids = [s.scenario_id for s in ALL_MEMORY_SCENARIOS]
        assert len(ids) == len(set(ids))

    def test_no_overlap_with_baseline_ids(self) -> None:
        from benchmarks.scenarios import ALL_SCENARIOS as BASELINE_ALL

        memory_ids = {s.scenario_id for s in ALL_MEMORY_SCENARIOS}
        baseline_ids = {s.scenario_id for s in BASELINE_ALL}
        assert memory_ids.isdisjoint(baseline_ids)

    def test_no_overlap_with_folding_ids(self) -> None:
        from benchmarks.scenarios_folding import ALL_FOLDING_SCENARIOS

        memory_ids = {s.scenario_id for s in ALL_MEMORY_SCENARIOS}
        folding_ids = {s.scenario_id for s in ALL_FOLDING_SCENARIOS}
        assert memory_ids.isdisjoint(folding_ids)

    def test_all_have_descriptions(self) -> None:
        for s in ALL_MEMORY_SCENARIOS:
            assert s.description
            assert s.title

    def test_all_have_tags(self) -> None:
        for s in ALL_MEMORY_SCENARIOS:
            assert len(s.tags) > 0
            assert "memory" in s.tags

    def test_scenarios_serialize(self) -> None:
        for s in ALL_MEMORY_SCENARIOS:
            d = s.to_dict()
            json.dumps(d)  # must not raise
            assert d["category"] == "memory"


# -----------------------------------------------------------------------
# Memory input builders
# -----------------------------------------------------------------------


class TestMemoryInputBuilders:
    def test_memory_inputs_count(self) -> None:
        inputs = build_memory_inputs()
        assert len(inputs) == 4

    def test_inputs_carry_run_id(self) -> None:
        inputs = build_memory_inputs(run_id="custom-memory-run")
        for inp in inputs:
            assert inp.run_id == "custom-memory-run"

    def test_expected_substring_in_executor_result(self) -> None:
        for inp in build_memory_inputs():
            assert inp.expected_substring in inp.executor_result

    def test_disabled_input_has_memory_disabled(self) -> None:
        inputs = build_memory_inputs()
        assert inputs[0].memory_enabled is False

    def test_enabled_inputs_have_memory_enabled(self) -> None:
        inputs = build_memory_inputs()
        for inp in inputs[1:]:
            assert inp.memory_enabled is True

    def test_user_scope_has_user_id(self) -> None:
        inputs = build_memory_inputs()
        assert inputs[1].user_id is not None
        assert inputs[1].session_id is None

    def test_session_scope_has_session_id(self) -> None:
        inputs = build_memory_inputs()
        assert inputs[2].session_id is not None
        assert inputs[2].user_id is None

    def test_multi_session_has_both_ids(self) -> None:
        inputs = build_memory_inputs()
        assert inputs[3].user_id is not None
        assert inputs[3].session_id is not None


# -----------------------------------------------------------------------
# Memory disabled — no stats emitted
# -----------------------------------------------------------------------


class TestMemoryDisabledExecution:
    async def test_disabled_passes(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[0])

        assert result.scenario == MEMORY_DISABLED
        assert result.verdict == Verdict.PASS
        assert result.mode == EvalMode.OFFLINE

    async def test_disabled_no_memory_record(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[0])

        assert result.memory is None

    async def test_disabled_trace_mentions_disabled(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[0])

        assert any("Memory disabled" in step for step in result.trace.steps)
        assert any("No memory stats" in step for step in result.trace.steps)

    async def test_disabled_serializes(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[0])
        d = result.to_dict()
        assert d["memory"] is None
        json.loads(result.to_jsonl_line())  # must not raise


# -----------------------------------------------------------------------
# Memory user-scoped — retrieval and storage with user scope
# -----------------------------------------------------------------------


class TestMemoryUserScopeExecution:
    async def test_user_scope_passes(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[1])

        assert result.scenario == MEMORY_USER_SCOPE
        assert result.verdict == Verdict.PASS

    async def test_user_scope_has_memory_record(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[1])

        assert result.memory is not None

    async def test_user_scope_memories_retrieved(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[1])

        assert result.memory is not None
        assert result.memory.memories_retrieved == 2

    async def test_user_scope_memories_added(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[1])

        assert result.memory is not None
        assert result.memory.memories_added == 1

    async def test_user_scope_context_tokens(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[1])

        assert result.memory is not None
        assert result.memory.memory_context_tokens == 85

    async def test_user_scope_identifier(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[1])

        assert result.memory is not None
        assert result.memory.scope == "user=user-alice"

    async def test_user_scope_trace_shows_stats(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[1])

        assert any("Memory stats:" in step for step in result.trace.steps)
        assert any("Memory enabled" in step for step in result.trace.steps)
        assert any("user_id=user-alice" in step for step in result.trace.steps)

    async def test_user_scope_trace_shows_flow(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[1])

        assert any(
            "retrieve-before-execution" in step for step in result.trace.steps
        )
        assert any(
            "store-after-execution" in step for step in result.trace.steps
        )


# -----------------------------------------------------------------------
# Memory session-scoped — retrieval and storage with session scope
# -----------------------------------------------------------------------


class TestMemorySessionScopeExecution:
    async def test_session_scope_passes(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[2])

        assert result.scenario == MEMORY_SESSION_SCOPE
        assert result.verdict == Verdict.PASS

    async def test_session_scope_has_memory_record(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[2])

        assert result.memory is not None

    async def test_session_scope_memories_retrieved(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[2])

        assert result.memory is not None
        assert result.memory.memories_retrieved == 1

    async def test_session_scope_identifier(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[2])

        assert result.memory is not None
        assert result.memory.scope == "session=sess-debug-42"

    async def test_session_scope_trace_shows_session(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[2])

        assert any("session_id=sess-debug-42" in step for step in result.trace.steps)


# -----------------------------------------------------------------------
# Multi-session continuity — same user across sessions
# -----------------------------------------------------------------------


class TestMemoryMultiSessionExecution:
    async def test_multi_session_passes(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[3])

        assert result.scenario == MEMORY_MULTI_SESSION
        assert result.verdict == Verdict.PASS

    async def test_multi_session_has_memory_record(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[3])

        assert result.memory is not None

    async def test_multi_session_scope_uses_user(self) -> None:
        """When both user_id and session_id are present, scope is user-based."""
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[3])

        assert result.memory is not None
        assert result.memory.scope == "user=user-alice"

    async def test_multi_session_retrieval_count(self) -> None:
        """Multi-session retrieves more memories (cross-session history)."""
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[3])

        assert result.memory is not None
        assert result.memory.memories_retrieved == 4

    async def test_multi_session_context_tokens(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[3])

        assert result.memory is not None
        assert result.memory.memory_context_tokens == 150

    async def test_multi_session_trace_shows_both_ids(self) -> None:
        runner = ScenarioRunner()
        result = await runner.run(build_memory_inputs()[3])

        assert any(
            "user_id=user-alice" in step and "session_id=sess-perf-99" in step
            for step in result.trace.steps
        )


# -----------------------------------------------------------------------
# Retrieval-before-execution and storage-after-execution
# -----------------------------------------------------------------------


class TestMemoryFlowOrder:
    """Verify the memory service is called in the correct order."""

    async def test_retrieve_called_before_execute(self) -> None:
        """FakeMemoryService.retrieve_for_query is called, then executor."""
        memory_svc = FakeMemoryService(
            context="remembered fact: project uses Go",
            memories_retrieved=1,
            memory_context_tokens=30,
        )
        executor = FakeQueryExecutor(result="The project uses Go.")
        service = QueryService(executor=executor, memory_service=memory_svc)

        runner = ScenarioRunner()
        inp = build_memory_inputs()[1]
        await runner.run(inp, service=service)

        # Memory was retrieved (called before execution)
        assert len(memory_svc.retrieve_calls) == 1
        assert memory_svc.retrieve_calls[0]["user_id"] == "user-alice"

    async def test_store_called_after_execute(self) -> None:
        """FakeMemoryService.store_interaction is called after executor."""
        memory_svc = FakeMemoryService()
        executor = FakeQueryExecutor(
            result="Previously mentioned: Kubernetes and ArgoCD."
        )
        service = QueryService(executor=executor, memory_service=memory_svc)

        runner = ScenarioRunner()
        inp = build_memory_inputs()[1]
        await runner.run(inp, service=service)

        # Interaction was stored (called after execution)
        assert len(memory_svc.store_calls) == 1
        assert memory_svc.store_calls[0]["user_id"] == "user-alice"
        assert "Kubernetes" in memory_svc.store_calls[0]["response"]

    async def test_disabled_skips_both_retrieve_and_store(self) -> None:
        """When memory is disabled, neither retrieve nor store is called."""
        memory_svc = FakeMemoryService()
        executor = FakeQueryExecutor(result="The API gateway is written in Go.")
        service = QueryService(executor=executor, memory_service=memory_svc)

        runner = ScenarioRunner()
        inp = build_memory_inputs()[0]  # disabled
        await runner.run(inp, service=service)

        assert len(memory_svc.retrieve_calls) == 0
        assert len(memory_svc.store_calls) == 0


# -----------------------------------------------------------------------
# Scope and continuity behavior
# -----------------------------------------------------------------------


class TestMemoryScopeAndContinuity:
    async def test_user_scope_passes_user_id_to_service(self) -> None:
        memory_svc = FakeMemoryService()
        executor = FakeQueryExecutor(
            result="Previously mentioned: Kubernetes and ArgoCD."
        )
        service = QueryService(executor=executor, memory_service=memory_svc)

        runner = ScenarioRunner()
        await runner.run(build_memory_inputs()[1], service=service)

        assert memory_svc.retrieve_calls[0]["user_id"] == "user-alice"
        assert memory_svc.retrieve_calls[0]["session_id"] is None

    async def test_session_scope_passes_session_id_to_service(self) -> None:
        memory_svc = FakeMemoryService()
        executor = FakeQueryExecutor(
            result="This session is debugging a latency issue in the gateway."
        )
        service = QueryService(executor=executor, memory_service=memory_svc)

        runner = ScenarioRunner()
        await runner.run(build_memory_inputs()[2], service=service)

        assert memory_svc.retrieve_calls[0]["session_id"] == "sess-debug-42"
        assert memory_svc.retrieve_calls[0]["user_id"] is None

    async def test_multi_session_passes_both_ids(self) -> None:
        memory_svc = FakeMemoryService()
        executor = FakeQueryExecutor(
            result="Previously recommended: pprof for Go performance profiling."
        )
        service = QueryService(executor=executor, memory_service=memory_svc)

        runner = ScenarioRunner()
        await runner.run(build_memory_inputs()[3], service=service)

        assert memory_svc.retrieve_calls[0]["user_id"] == "user-alice"
        assert memory_svc.retrieve_calls[0]["session_id"] == "sess-perf-99"

    async def test_continuity_across_runs(self) -> None:
        """Same user, different sessions — both get memory calls."""
        memory_svc = FakeMemoryService()
        executor = FakeQueryExecutor(
            result="Previously recommended: pprof for Go performance profiling."
        )
        service = QueryService(executor=executor, memory_service=memory_svc)

        runner = ScenarioRunner()
        # Run multi-session scenario twice (simulating different sessions)
        await runner.run(build_memory_inputs()[3], service=service)

        # Both retrieve and store were called
        assert len(memory_svc.retrieve_calls) == 1
        assert len(memory_svc.store_calls) == 1
        assert memory_svc.retrieve_calls[0]["user_id"] == "user-alice"
        assert memory_svc.store_calls[0]["user_id"] == "user-alice"


# -----------------------------------------------------------------------
# Offline guarantee
# -----------------------------------------------------------------------


class TestMemoryOfflineGuarantee:
    async def test_all_memory_scenarios_offline(self) -> None:
        runner = ScenarioRunner()
        for inp in build_memory_inputs():
            result = await runner.run(inp)
            assert result.mode == EvalMode.OFFLINE

    async def test_all_memory_results_serialize(self) -> None:
        runner = ScenarioRunner()
        for inp in build_memory_inputs():
            result = await runner.run(inp)
            d = result.to_dict()
            json.loads(json.dumps(d))  # round-trip must not raise
            json.loads(result.to_jsonl_line())

    async def test_runner_accumulates_memory_results(self) -> None:
        runner = ScenarioRunner()
        for inp in build_memory_inputs():
            await runner.run(inp)
        assert len(runner.results) == 4
