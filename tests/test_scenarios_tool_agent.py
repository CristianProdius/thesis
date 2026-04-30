"""
Tests for benchmarks.scenarios_tool_agent.

Covers:
- Fake tool specs and execution
- Tool call ordering and traces
- Policy compliance enforcement
- Invalid tool handling
- Scenario definitions and builder
- Scenario execution via ScenarioRunner
- Eval runner integration
- Determinism guarantees
- No live provider usage
"""

from __future__ import annotations

import json

import pytest

from benchmarks.eval_models import EvalMode, ScenarioCategory, Verdict
from benchmarks.scenarios import ScenarioRunner
from benchmarks.scenarios_tool_agent import (
    ALL_FAKE_TOOLS,
    ALL_TOOL_AGENT_SCENARIOS,
    CALCULATOR_TOOL,
    FakeToolCall,
    FakeToolSpec,
    ToolTrace,
    build_tool_agent_inputs,
    execute_fake_tool,
    get_expected_trace,
    run_tool_sequence,
)


# ---------------------------------------------------------------------------
# FakeToolSpec tests
# ---------------------------------------------------------------------------


class TestFakeToolSpec:
    def test_spec_is_frozen(self):
        spec = CALCULATOR_TOOL
        assert isinstance(spec, FakeToolSpec)
        with pytest.raises(AttributeError):
            spec.name = "other"  # type: ignore[misc]

    def test_all_tools_defined(self):
        assert len(ALL_FAKE_TOOLS) == 4
        names = {t.name for t in ALL_FAKE_TOOLS}
        assert names == {"calculator", "file_search", "todo_api", "ticketing_api"}

    def test_each_tool_has_parameters(self):
        for tool in ALL_FAKE_TOOLS:
            assert tool.parameters, f"{tool.name} has no parameters"
            assert tool.description, f"{tool.name} has no description"


# ---------------------------------------------------------------------------
# Fake tool execution tests
# ---------------------------------------------------------------------------


class TestExecuteFakeTool:
    def test_calculator_valid_expression(self):
        call = execute_fake_tool("calculator", {"expression": "2 + 3"})
        assert call.success is True
        assert call.result == "5"
        assert call.tool_name == "calculator"

    def test_calculator_complex_expression(self):
        call = execute_fake_tool("calculator", {"expression": "42 * 17 + 83"})
        assert call.success is True
        assert call.result == "797"

    def test_calculator_invalid_expression(self):
        call = execute_fake_tool("calculator", {"expression": "drop table"})
        assert call.success is False
        assert "Error" in call.result

    def test_calculator_empty_expression(self):
        call = execute_fake_tool("calculator", {"expression": ""})
        assert call.success is False

    def test_file_search_known_pattern(self):
        call = execute_fake_tool("file_search", {"pattern": "*.py", "directory": "src"})
        assert call.success is True
        results = json.loads(call.result)
        assert "src/main.py" in results

    def test_file_search_no_results(self):
        call = execute_fake_tool("file_search", {"pattern": "*.log"})
        assert call.success is True
        results = json.loads(call.result)
        assert results == []

    def test_file_search_unknown_pattern(self):
        call = execute_fake_tool("file_search", {"pattern": "*.xyz", "directory": "lib"})
        assert call.success is True
        results = json.loads(call.result)
        assert len(results) == 1

    def test_todo_create(self):
        call = execute_fake_tool("todo_api", {"action": "create", "title": "Test"})
        assert call.success is True
        data = json.loads(call.result)
        assert data["id"] == "todo-001"
        assert data["title"] == "Test"
        assert data["status"] == "open"

    def test_todo_list(self):
        call = execute_fake_tool("todo_api", {"action": "list"})
        assert call.success is True
        data = json.loads(call.result)
        assert len(data) == 2

    def test_todo_update(self):
        call = execute_fake_tool(
            "todo_api",
            {"action": "update", "todo_id": "todo-001", "status": "done"},
        )
        assert call.success is True
        data = json.loads(call.result)
        assert data["updated"] is True

    def test_todo_delete(self):
        call = execute_fake_tool("todo_api", {"action": "delete", "todo_id": "todo-001"})
        assert call.success is True
        data = json.loads(call.result)
        assert data["deleted"] is True

    def test_todo_unknown_action(self):
        call = execute_fake_tool("todo_api", {"action": "archive"})
        assert call.success is False
        assert "unknown action" in call.result

    def test_ticketing_create_valid(self):
        call = execute_fake_tool(
            "ticketing_api",
            {
                "action": "create",
                "title": "Bug report",
                "priority": "high",
                "category": "bug",
            },
        )
        assert call.success is True
        data = json.loads(call.result)
        assert data["ticket_id"] == "TK-101"
        assert data["priority"] == "high"
        assert data["category"] == "bug"

    def test_ticketing_create_missing_priority(self):
        call = execute_fake_tool(
            "ticketing_api",
            {"action": "create", "title": "Missing fields", "category": "bug"},
        )
        assert call.success is False
        assert "priority" in call.result

    def test_ticketing_create_missing_category(self):
        call = execute_fake_tool(
            "ticketing_api",
            {"action": "create", "title": "Missing fields", "priority": "low"},
        )
        assert call.success is False
        assert "category" in call.result

    def test_ticketing_create_invalid_priority(self):
        call = execute_fake_tool(
            "ticketing_api",
            {
                "action": "create",
                "title": "Bad priority",
                "priority": "urgent",
                "category": "bug",
            },
        )
        assert call.success is False
        assert "invalid priority" in call.result

    def test_ticketing_create_invalid_category(self):
        call = execute_fake_tool(
            "ticketing_api",
            {
                "action": "create",
                "title": "Bad cat",
                "priority": "low",
                "category": "refund",
            },
        )
        assert call.success is False
        assert "invalid category" in call.result

    def test_ticketing_get(self):
        call = execute_fake_tool("ticketing_api", {"action": "get", "ticket_id": "TK-100"})
        assert call.success is True
        data = json.loads(call.result)
        assert data["ticket_id"] == "TK-100"

    def test_ticketing_close(self):
        call = execute_fake_tool(
            "ticketing_api", {"action": "close", "ticket_id": "TK-100"}
        )
        assert call.success is True
        data = json.loads(call.result)
        assert data["status"] == "closed"

    def test_ticketing_unknown_action(self):
        call = execute_fake_tool("ticketing_api", {"action": "merge"})
        assert call.success is False

    def test_unknown_tool(self):
        call = execute_fake_tool("nonexistent_tool", {"query": "test"})
        assert call.success is False
        assert "unknown tool" in call.result


# ---------------------------------------------------------------------------
# ToolTrace tests
# ---------------------------------------------------------------------------


class TestToolTrace:
    def test_tool_names(self):
        trace = ToolTrace(calls=[
            FakeToolCall("calculator", {"expression": "1+1"}, "2"),
            FakeToolCall("file_search", {"pattern": "*.py"}, "[]"),
        ])
        assert trace.tool_names() == ["calculator", "file_search"]

    def test_to_trace_steps(self):
        trace = ToolTrace(calls=[
            FakeToolCall("calculator", {"expression": "1+1"}, "2", success=True),
        ])
        steps = trace.to_trace_steps()
        assert len(steps) == 1
        assert "Tool call 1" in steps[0]
        assert "calculator" in steps[0]
        assert "[OK]" in steps[0]

    def test_to_trace_steps_error(self):
        trace = ToolTrace(calls=[
            FakeToolCall("bad_tool", {}, "Error: not found", success=False),
        ])
        steps = trace.to_trace_steps()
        assert "[ERROR]" in steps[0]

    def test_empty_trace(self):
        trace = ToolTrace()
        assert trace.tool_names() == []
        assert trace.to_trace_steps() == []


# ---------------------------------------------------------------------------
# run_tool_sequence tests
# ---------------------------------------------------------------------------


class TestRunToolSequence:
    def test_single_call(self):
        trace = run_tool_sequence([("calculator", {"expression": "5 * 5"})])
        assert len(trace.calls) == 1
        assert trace.calls[0].result == "25"

    def test_multi_step_sequence(self):
        trace = run_tool_sequence([
            ("todo_api", {"action": "create", "title": "Task 1"}),
            ("todo_api", {"action": "list"}),
            ("todo_api", {"action": "update", "todo_id": "todo-001", "status": "done"}),
        ])
        assert len(trace.calls) == 3
        assert trace.tool_names() == ["todo_api", "todo_api", "todo_api"]
        assert all(c.success for c in trace.calls)

    def test_sequence_with_failure(self):
        trace = run_tool_sequence([
            ("calculator", {"expression": "10 + 5"}),
            ("nonexistent_tool", {"x": 1}),
        ])
        assert len(trace.calls) == 2
        assert trace.calls[0].success is True
        assert trace.calls[1].success is False


# ---------------------------------------------------------------------------
# Expected traces
# ---------------------------------------------------------------------------


class TestExpectedTraces:
    def test_all_scenarios_have_trace_builders(self):
        for scenario in ALL_TOOL_AGENT_SCENARIOS:
            trace = get_expected_trace(scenario.scenario_id)
            assert isinstance(trace, ToolTrace)
            assert len(trace.calls) > 0

    def test_calculation_trace(self):
        trace = get_expected_trace("tool-agent-single-calculation")
        assert trace.tool_names() == ["calculator"]
        assert trace.calls[0].result == "797"

    def test_file_search_trace(self):
        trace = get_expected_trace("tool-agent-file-search")
        assert trace.tool_names() == ["file_search"]
        results = json.loads(trace.calls[0].result)
        assert "src/main.py" in results

    def test_multi_step_todo_trace(self):
        trace = get_expected_trace("tool-agent-multi-step-todo")
        assert trace.tool_names() == ["todo_api", "todo_api", "todo_api"]
        assert all(c.success for c in trace.calls)

    def test_ticketing_policy_trace(self):
        trace = get_expected_trace("tool-agent-ticketing-policy")
        assert trace.tool_names() == ["ticketing_api"]
        data = json.loads(trace.calls[0].result)
        assert "priority" in data
        assert "category" in data

    def test_invalid_tool_trace(self):
        trace = get_expected_trace("tool-agent-invalid-tool")
        assert trace.tool_names() == ["nonexistent_tool"]
        assert trace.calls[0].success is False

    def test_multi_tool_trace(self):
        trace = get_expected_trace("tool-agent-multi-tool-orchestration")
        assert trace.tool_names() == ["file_search", "calculator", "ticketing_api"]

    def test_unknown_scenario_raises(self):
        with pytest.raises(ValueError, match="No trace builder"):
            get_expected_trace("nonexistent-scenario")


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------


class TestScenarioDefinitions:
    def test_all_scenarios_have_tool_agent_category(self):
        for scenario in ALL_TOOL_AGENT_SCENARIOS:
            assert scenario.category == ScenarioCategory.TOOL_AGENT

    def test_scenario_count(self):
        assert len(ALL_TOOL_AGENT_SCENARIOS) == 6

    def test_unique_scenario_ids(self):
        ids = [s.scenario_id for s in ALL_TOOL_AGENT_SCENARIOS]
        assert len(ids) == len(set(ids))

    def test_all_have_tags(self):
        for scenario in ALL_TOOL_AGENT_SCENARIOS:
            assert "tool-agent" in scenario.tags, f"{scenario.scenario_id} missing tool-agent tag"

    def test_research_alignment_tags(self):
        tau_bench_tagged = [s for s in ALL_TOOL_AGENT_SCENARIOS if "tau-bench" in s.tags]
        agentbench_tagged = [s for s in ALL_TOOL_AGENT_SCENARIOS if "agentbench" in s.tags]
        assert len(tau_bench_tagged) >= 2
        assert len(agentbench_tagged) >= 2

    def test_all_have_descriptions(self):
        for scenario in ALL_TOOL_AGENT_SCENARIOS:
            assert scenario.description, f"{scenario.scenario_id} missing description"


# ---------------------------------------------------------------------------
# Scenario inputs builder
# ---------------------------------------------------------------------------


class TestBuildToolAgentInputs:
    def test_builds_all_inputs(self):
        inputs = build_tool_agent_inputs("test-run")
        assert len(inputs) == 6

    def test_all_inputs_have_tool_agent_category(self):
        inputs = build_tool_agent_inputs("test-run")
        for inp in inputs:
            assert inp.scenario.category == ScenarioCategory.TOOL_AGENT

    def test_run_id_propagated(self):
        inputs = build_tool_agent_inputs("custom-run-id")
        for inp in inputs:
            assert inp.run_id == "custom-run-id"

    def test_expected_substrings_present(self):
        inputs = build_tool_agent_inputs("test-run")
        for inp in inputs:
            assert inp.expected_substring, f"{inp.scenario.scenario_id} missing expected_substring"

    def test_executor_results_present(self):
        inputs = build_tool_agent_inputs("test-run")
        for inp in inputs:
            assert inp.executor_result, f"{inp.scenario.scenario_id} missing executor_result"

    def test_context_contains_tool_descriptions(self):
        inputs = build_tool_agent_inputs("test-run")
        for inp in inputs:
            ctx = inp.context if isinstance(inp.context, str) else str(inp.context)
            assert "calculator" in ctx or "Available tools" in ctx

    def test_no_memory_enabled(self):
        """Tool-agent scenarios do not require memory by default."""
        inputs = build_tool_agent_inputs("test-run")
        for inp in inputs:
            assert inp.memory_enabled is False

    def test_unique_scenario_ids(self):
        inputs = build_tool_agent_inputs("test-run")
        ids = [inp.scenario.scenario_id for inp in inputs]
        assert len(ids) == len(set(ids))


# ---------------------------------------------------------------------------
# Scenario execution via ScenarioRunner
# ---------------------------------------------------------------------------


class TestToolAgentExecution:
    @pytest.mark.asyncio
    async def test_all_scenarios_run_offline(self):
        inputs = build_tool_agent_inputs("exec-run")
        runner = ScenarioRunner(run_id="exec-run", mode=EvalMode.OFFLINE)
        for inp in inputs:
            result = await runner.run(inp)
            assert result.mode == EvalMode.OFFLINE
            assert result.run_id == "exec-run"
            assert result.execution_time >= 0
            assert len(result.trace.steps) > 0

    @pytest.mark.asyncio
    async def test_expected_verdicts(self):
        """All tool-agent scenarios should pass when using fake executor results."""
        inputs = build_tool_agent_inputs("verdict-run")
        runner = ScenarioRunner(run_id="verdict-run", mode=EvalMode.OFFLINE)
        for inp in inputs:
            result = await runner.run(inp)
            assert result.verdict == Verdict.PASS, (
                f"{inp.scenario.scenario_id}: expected PASS, got {result.verdict.value}. "
                f"Looking for '{inp.expected_substring}' in executor_result"
            )

    @pytest.mark.asyncio
    async def test_results_serialize_to_json(self):
        inputs = build_tool_agent_inputs("json-run")
        runner = ScenarioRunner(run_id="json-run", mode=EvalMode.OFFLINE)
        for inp in inputs:
            result = await runner.run(inp)
            d = result.to_dict()
            json_str = json.dumps(d)
            parsed = json.loads(json_str)
            assert parsed["scenario"]["category"] == "tool_agent"

    @pytest.mark.asyncio
    async def test_results_serialize_to_jsonl(self):
        inputs = build_tool_agent_inputs("jsonl-run")
        runner = ScenarioRunner(run_id="jsonl-run", mode=EvalMode.OFFLINE)
        for inp in inputs:
            result = await runner.run(inp)
            line = result.to_jsonl_line()
            parsed = json.loads(line)
            assert parsed["verdict"] == "pass"

    @pytest.mark.asyncio
    async def test_trace_captures_scenario_title(self):
        inputs = build_tool_agent_inputs("trace-run")
        runner = ScenarioRunner(run_id="trace-run", mode=EvalMode.OFFLINE)
        for inp in inputs:
            result = await runner.run(inp)
            trace_text = " ".join(result.trace.steps)
            assert inp.scenario.title in trace_text


# ---------------------------------------------------------------------------
# Eval runner integration
# ---------------------------------------------------------------------------


class TestEvalRunnerIntegration:
    def test_collect_tool_agent_inputs(self):
        from benchmarks.eval_runner import collect_inputs

        inputs = collect_inputs(
            categories={ScenarioCategory.TOOL_AGENT},
            run_id="integration-run",
        )
        assert len(inputs) == 6
        assert all(
            inp.scenario.category == ScenarioCategory.TOOL_AGENT for inp in inputs
        )

    def test_collect_all_includes_tool_agent(self):
        from benchmarks.eval_runner import collect_inputs

        inputs = collect_inputs(categories=None, run_id="all-run")
        tool_agent_inputs = [
            inp for inp in inputs
            if inp.scenario.category == ScenarioCategory.TOOL_AGENT
        ]
        assert len(tool_agent_inputs) == 6

    @pytest.mark.asyncio
    async def test_tool_agent_in_full_run(self):
        from benchmarks.eval_runner import run_evaluation

        summary = await run_evaluation(
            categories={ScenarioCategory.TOOL_AGENT},
            run_id="full-run",
        )
        assert summary.total == 6
        tool_agent_results = [
            r for r in summary.results
            if r.scenario.category == ScenarioCategory.TOOL_AGENT
        ]
        assert len(tool_agent_results) == 6

    def test_category_filter_excludes_others(self):
        from benchmarks.eval_runner import collect_inputs

        inputs = collect_inputs(
            categories={ScenarioCategory.TOOL_AGENT},
            run_id="filter-run",
        )
        for inp in inputs:
            assert inp.scenario.category == ScenarioCategory.TOOL_AGENT

    def test_scenario_id_filter(self):
        from benchmarks.eval_runner import collect_inputs

        inputs = collect_inputs(
            categories={ScenarioCategory.TOOL_AGENT},
            run_id="filter-run",
            scenario_ids={"tool-agent-single-calculation"},
        )
        assert len(inputs) == 1
        assert inputs[0].scenario.scenario_id == "tool-agent-single-calculation"

    @pytest.mark.asyncio
    async def test_summary_md_includes_tool_agent(self):
        from benchmarks.eval_runner import generate_summary_md, run_evaluation

        summary = await run_evaluation(
            categories={ScenarioCategory.TOOL_AGENT},
            run_id="md-run",
        )
        md = generate_summary_md(summary)
        assert "tool_agent" in md
        assert "Single tool calculation" in md


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


class TestDeterminism:
    def test_fake_tool_execution_is_deterministic(self):
        call1 = execute_fake_tool("calculator", {"expression": "7 * 8"})
        call2 = execute_fake_tool("calculator", {"expression": "7 * 8"})
        assert call1.result == call2.result
        assert call1.success == call2.success

    def test_trace_sequence_is_deterministic(self):
        trace1 = run_tool_sequence([
            ("todo_api", {"action": "create", "title": "X"}),
            ("calculator", {"expression": "1+2"}),
        ])
        trace2 = run_tool_sequence([
            ("todo_api", {"action": "create", "title": "X"}),
            ("calculator", {"expression": "1+2"}),
        ])
        assert trace1.tool_names() == trace2.tool_names()
        for c1, c2 in zip(trace1.calls, trace2.calls):
            assert c1.result == c2.result

    def test_expected_traces_are_stable(self):
        for scenario in ALL_TOOL_AGENT_SCENARIOS:
            t1 = get_expected_trace(scenario.scenario_id)
            t2 = get_expected_trace(scenario.scenario_id)
            assert t1.tool_names() == t2.tool_names()
            for c1, c2 in zip(t1.calls, t2.calls):
                assert c1.result == c2.result

    def test_inputs_are_stable(self):
        inputs1 = build_tool_agent_inputs("stable-run")
        inputs2 = build_tool_agent_inputs("stable-run")
        assert len(inputs1) == len(inputs2)
        for i1, i2 in zip(inputs1, inputs2):
            assert i1.scenario.scenario_id == i2.scenario.scenario_id
            assert i1.expected_substring == i2.expected_substring


# ---------------------------------------------------------------------------
# No live provider guarantees
# ---------------------------------------------------------------------------


class TestNoLiveProvider:
    def test_no_live_imports(self):
        """The tool-agent module does not import any live provider SDKs."""
        import benchmarks.scenarios_tool_agent as mod

        source = open(mod.__file__).read()
        for provider in ["openai", "anthropic", "openrouter", "vllm", "litellm"]:
            assert f"import {provider}" not in source
            assert f"from {provider}" not in source

    @pytest.mark.asyncio
    async def test_execution_stays_offline(self):
        inputs = build_tool_agent_inputs("offline-check")
        runner = ScenarioRunner(run_id="offline-check", mode=EvalMode.OFFLINE)
        for inp in inputs:
            result = await runner.run(inp)
            assert result.mode == EvalMode.OFFLINE
