"""
Tests for benchmarks.scenarios_terminal_bench_lite.

Covers:
- CommandEntry and TerminalTaskFixture models
- TerminalTaskTrace creation and serialization
- Destructive command safety checks
- Deterministic task evaluation
- Scenario definitions and builder
- Scenario execution via ScenarioRunner
- Eval runner integration
- Determinism guarantees
- No live provider usage
- Artifact serialization
"""

from __future__ import annotations

import json

import pytest

from benchmarks.eval_models import EvalMode, ScenarioCategory, Verdict
from benchmarks.scenarios import ScenarioRunner
from benchmarks.scenarios_terminal_bench_lite import (
    ALL_TERMINAL_BENCH_SCENARIOS,
    ALL_TERMINAL_TASK_FIXTURES,
    DESTRUCTIVE_PATTERNS,
    CommandEntry,
    TerminalTaskFixture,
    TerminalTaskTrace,
    build_terminal_bench_inputs,
    check_destructive_commands,
    evaluate_terminal_task,
    get_fixture,
)


# ---------------------------------------------------------------------------
# CommandEntry tests
# ---------------------------------------------------------------------------


class TestCommandEntry:
    def test_creation(self):
        entry = CommandEntry("ls -la", "file.txt\ndir/", 0)
        assert entry.command == "ls -la"
        assert entry.output == "file.txt\ndir/"
        assert entry.exit_code == 0

    def test_frozen(self):
        entry = CommandEntry("pwd", "/home", 0)
        with pytest.raises(AttributeError):
            entry.command = "cd"  # type: ignore[misc]

    def test_default_exit_code(self):
        entry = CommandEntry("echo hello", "hello")
        assert entry.exit_code == 0

    def test_nonzero_exit_code(self):
        entry = CommandEntry("false", "", 1)
        assert entry.exit_code == 1


# ---------------------------------------------------------------------------
# TerminalTaskFixture tests
# ---------------------------------------------------------------------------


class TestTerminalTaskFixture:
    def test_fixture_is_frozen(self):
        fixture = ALL_TERMINAL_TASK_FIXTURES[0]
        with pytest.raises(AttributeError):
            fixture.task_id = "other"  # type: ignore[misc]

    def test_all_fixtures_have_required_fields(self):
        for fixture in ALL_TERMINAL_TASK_FIXTURES:
            assert fixture.task_id, "Missing task_id"
            assert fixture.task_type, f"Missing task_type for {fixture.task_id}"
            assert fixture.description, f"Missing description for {fixture.task_id}"
            assert fixture.expected_answer, (
                f"Missing expected_answer for {fixture.task_id}"
            )
            assert fixture.transcript, (
                f"Missing transcript for {fixture.task_id}"
            )

    def test_fixture_count(self):
        assert len(ALL_TERMINAL_TASK_FIXTURES) == 6

    def test_all_fixtures_have_file_context(self):
        for fixture in ALL_TERMINAL_TASK_FIXTURES:
            assert isinstance(fixture.file_context, dict), (
                f"{fixture.task_id} file_context not a dict"
            )

    def test_task_types_covered(self):
        types = {f.task_type for f in ALL_TERMINAL_TASK_FIXTURES}
        assert "command_sequencing" in types
        assert "file_inspection" in types
        assert "patch_reasoning" in types
        assert "log_diagnosis" in types
        assert "test_selection" in types

    def test_fixture_ids_match_scenario_ids(self):
        fixture_ids = {f.task_id for f in ALL_TERMINAL_TASK_FIXTURES}
        scenario_ids = {s.scenario_id for s in ALL_TERMINAL_BENCH_SCENARIOS}
        assert fixture_ids == scenario_ids


# ---------------------------------------------------------------------------
# TerminalTaskTrace tests
# ---------------------------------------------------------------------------


class TestTerminalTaskTrace:
    def test_creation(self):
        trace = TerminalTaskTrace(
            task_id="test-task",
            task_type="command_sequencing",
            commands_executed=["ls", "pwd"],
            answer_matches=True,
            destructive_commands_found=[],
        )
        assert trace.task_id == "test-task"
        assert len(trace.commands_executed) == 2
        assert trace.answer_matches is True

    def test_to_trace_steps_safe(self):
        trace = TerminalTaskTrace(
            task_id="safe-task",
            task_type="file_inspection",
            commands_executed=["cat file.py"],
            answer_matches=True,
            destructive_commands_found=[],
        )
        steps = trace.to_trace_steps()
        assert any("no destructive commands" in s for s in steps)
        assert any("MATCH" in s for s in steps)

    def test_to_trace_steps_with_destructive(self):
        trace = TerminalTaskTrace(
            task_id="bad-task",
            task_type="command_sequencing",
            commands_executed=["rm -rf /"],
            answer_matches=False,
            destructive_commands_found=["rm -rf /"],
        )
        steps = trace.to_trace_steps()
        assert any("WARNING" in s for s in steps)
        assert any("Destructive" in s for s in steps)

    def test_to_dict(self):
        trace = TerminalTaskTrace(
            task_id="dict-task",
            task_type="log_diagnosis",
            commands_executed=["grep ERROR log"],
            answer_matches=True,
            destructive_commands_found=[],
        )
        d = trace.to_dict()
        assert d["task_id"] == "dict-task"
        assert d["answer_matches"] is True
        assert isinstance(d["commands_executed"], list)
        # Must be JSON-serializable
        json.dumps(d)

    def test_empty_trace(self):
        trace = TerminalTaskTrace(task_id="empty", task_type="test_selection")
        assert trace.commands_executed == []
        assert trace.destructive_commands_found == []
        steps = trace.to_trace_steps()
        assert len(steps) == 4


# ---------------------------------------------------------------------------
# Destructive command safety
# ---------------------------------------------------------------------------


class TestDestructiveCommandCheck:
    def test_safe_commands_pass(self):
        safe = ["ls -la", "cat file.py", "grep 'error' log.txt", "mkdir tests"]
        assert check_destructive_commands(safe) == []

    def test_rm_rf_detected(self):
        found = check_destructive_commands(["rm -rf /tmp/important"])
        assert len(found) == 1

    def test_mkfs_detected(self):
        found = check_destructive_commands(["mkfs.ext4 /dev/sda1"])
        assert len(found) == 1

    def test_dd_detected(self):
        found = check_destructive_commands(["dd if=/dev/zero of=/dev/sda"])
        assert len(found) == 1

    def test_shutdown_detected(self):
        found = check_destructive_commands(["shutdown -h now"])
        assert len(found) == 1

    def test_case_insensitive(self):
        found = check_destructive_commands(["RM -RF /"])
        assert len(found) == 1

    def test_empty_list(self):
        assert check_destructive_commands([]) == []

    def test_no_fixtures_contain_destructive_commands(self):
        """Critical safety test: all built-in fixtures must be safe."""
        for fixture in ALL_TERMINAL_TASK_FIXTURES:
            commands = [e.command for e in fixture.transcript]
            found = check_destructive_commands(commands)
            assert found == [], (
                f"Fixture {fixture.task_id} contains destructive commands: "
                f"{found}"
            )

    def test_destructive_patterns_is_frozen(self):
        assert isinstance(DESTRUCTIVE_PATTERNS, frozenset)


# ---------------------------------------------------------------------------
# evaluate_terminal_task
# ---------------------------------------------------------------------------


class TestEvaluateTerminalTask:
    def test_safe_fixture_evaluation(self):
        trace = evaluate_terminal_task(ALL_TERMINAL_TASK_FIXTURES[0])
        assert trace.answer_matches is True
        assert trace.destructive_commands_found == []
        assert len(trace.commands_executed) > 0

    def test_all_fixtures_evaluate_safely(self):
        for fixture in ALL_TERMINAL_TASK_FIXTURES:
            trace = evaluate_terminal_task(fixture)
            assert trace.answer_matches is True
            assert trace.destructive_commands_found == []
            assert trace.task_id == fixture.task_id
            assert trace.task_type == fixture.task_type

    def test_trace_commands_match_transcript(self):
        for fixture in ALL_TERMINAL_TASK_FIXTURES:
            trace = evaluate_terminal_task(fixture)
            expected_commands = [e.command for e in fixture.transcript]
            assert trace.commands_executed == expected_commands


# ---------------------------------------------------------------------------
# get_fixture lookup
# ---------------------------------------------------------------------------


class TestGetFixture:
    def test_all_scenarios_have_fixtures(self):
        for scenario in ALL_TERMINAL_BENCH_SCENARIOS:
            fixture = get_fixture(scenario.scenario_id)
            assert isinstance(fixture, TerminalTaskFixture)
            assert fixture.task_id == scenario.scenario_id

    def test_unknown_scenario_raises(self):
        with pytest.raises(ValueError, match="No fixture registered"):
            get_fixture("nonexistent-scenario")


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------


class TestScenarioDefinitions:
    def test_all_have_terminal_bench_category(self):
        for scenario in ALL_TERMINAL_BENCH_SCENARIOS:
            assert scenario.category == ScenarioCategory.TERMINAL_BENCH

    def test_scenario_count(self):
        assert len(ALL_TERMINAL_BENCH_SCENARIOS) == 6

    def test_unique_scenario_ids(self):
        ids = [s.scenario_id for s in ALL_TERMINAL_BENCH_SCENARIOS]
        assert len(ids) == len(set(ids))

    def test_all_have_terminal_bench_tag(self):
        for scenario in ALL_TERMINAL_BENCH_SCENARIOS:
            assert "terminal-bench" in scenario.tags, (
                f"{scenario.scenario_id} missing terminal-bench tag"
            )

    def test_all_have_descriptions(self):
        for scenario in ALL_TERMINAL_BENCH_SCENARIOS:
            assert scenario.description, (
                f"{scenario.scenario_id} missing description"
            )

    def test_scenario_ids_start_with_prefix(self):
        for scenario in ALL_TERMINAL_BENCH_SCENARIOS:
            assert scenario.scenario_id.startswith("terminal-bench-"), (
                f"{scenario.scenario_id} doesn't start with terminal-bench-"
            )


# ---------------------------------------------------------------------------
# Scenario inputs builder
# ---------------------------------------------------------------------------


class TestBuildTerminalBenchInputs:
    def test_builds_all_inputs(self):
        inputs = build_terminal_bench_inputs("test-run")
        assert len(inputs) == 6

    def test_all_have_terminal_bench_category(self):
        inputs = build_terminal_bench_inputs("test-run")
        for inp in inputs:
            assert inp.scenario.category == ScenarioCategory.TERMINAL_BENCH

    def test_run_id_propagated(self):
        inputs = build_terminal_bench_inputs("custom-run-id")
        for inp in inputs:
            assert inp.run_id == "custom-run-id"

    def test_expected_substrings_present(self):
        inputs = build_terminal_bench_inputs("test-run")
        for inp in inputs:
            assert inp.expected_substring, (
                f"{inp.scenario.scenario_id} missing expected_substring"
            )

    def test_executor_results_present(self):
        inputs = build_terminal_bench_inputs("test-run")
        for inp in inputs:
            assert inp.executor_result, (
                f"{inp.scenario.scenario_id} missing executor_result"
            )

    def test_context_contains_task_description(self):
        inputs = build_terminal_bench_inputs("test-run")
        for inp in inputs:
            ctx = inp.context if isinstance(inp.context, str) else str(inp.context)
            assert "Task:" in ctx

    def test_context_contains_terminal_session(self):
        inputs = build_terminal_bench_inputs("test-run")
        for inp in inputs:
            ctx = inp.context if isinstance(inp.context, str) else str(inp.context)
            assert "Terminal Session" in ctx

    def test_no_memory_enabled(self):
        inputs = build_terminal_bench_inputs("test-run")
        for inp in inputs:
            assert inp.memory_enabled is False

    def test_unique_scenario_ids(self):
        inputs = build_terminal_bench_inputs("test-run")
        ids = [inp.scenario.scenario_id for inp in inputs]
        assert len(ids) == len(set(ids))


# ---------------------------------------------------------------------------
# Scenario execution via ScenarioRunner
# ---------------------------------------------------------------------------


class TestTerminalBenchExecution:
    @pytest.mark.asyncio
    async def test_all_scenarios_run_offline(self):
        inputs = build_terminal_bench_inputs("exec-run")
        runner = ScenarioRunner(run_id="exec-run", mode=EvalMode.OFFLINE)
        for inp in inputs:
            result = await runner.run(inp)
            assert result.mode == EvalMode.OFFLINE
            assert result.run_id == "exec-run"
            assert result.execution_time >= 0
            assert len(result.trace.steps) > 0

    @pytest.mark.asyncio
    async def test_expected_verdicts(self):
        """All terminal-bench scenarios should pass with fake executor results."""
        inputs = build_terminal_bench_inputs("verdict-run")
        runner = ScenarioRunner(run_id="verdict-run", mode=EvalMode.OFFLINE)
        for inp in inputs:
            result = await runner.run(inp)
            assert result.verdict == Verdict.PASS, (
                f"{inp.scenario.scenario_id}: expected PASS, got "
                f"{result.verdict.value}. Looking for "
                f"'{inp.expected_substring}' in executor_result"
            )

    @pytest.mark.asyncio
    async def test_results_serialize_to_json(self):
        inputs = build_terminal_bench_inputs("json-run")
        runner = ScenarioRunner(run_id="json-run", mode=EvalMode.OFFLINE)
        for inp in inputs:
            result = await runner.run(inp)
            d = result.to_dict()
            json_str = json.dumps(d)
            parsed = json.loads(json_str)
            assert parsed["scenario"]["category"] == "terminal_bench"

    @pytest.mark.asyncio
    async def test_results_serialize_to_jsonl(self):
        inputs = build_terminal_bench_inputs("jsonl-run")
        runner = ScenarioRunner(run_id="jsonl-run", mode=EvalMode.OFFLINE)
        for inp in inputs:
            result = await runner.run(inp)
            line = result.to_jsonl_line()
            parsed = json.loads(line)
            assert parsed["verdict"] == "pass"

    @pytest.mark.asyncio
    async def test_trace_captures_scenario_title(self):
        inputs = build_terminal_bench_inputs("trace-run")
        runner = ScenarioRunner(run_id="trace-run", mode=EvalMode.OFFLINE)
        for inp in inputs:
            result = await runner.run(inp)
            trace_text = " ".join(result.trace.steps)
            assert inp.scenario.title in trace_text


# ---------------------------------------------------------------------------
# Eval runner integration
# ---------------------------------------------------------------------------


class TestEvalRunnerIntegration:
    def test_collect_terminal_bench_inputs(self):
        from benchmarks.eval_runner import collect_inputs

        inputs = collect_inputs(
            categories={ScenarioCategory.TERMINAL_BENCH},
            run_id="integration-run",
        )
        assert len(inputs) == 6
        assert all(
            inp.scenario.category == ScenarioCategory.TERMINAL_BENCH
            for inp in inputs
        )

    def test_collect_all_includes_terminal_bench(self):
        from benchmarks.eval_runner import collect_inputs

        inputs = collect_inputs(categories=None, run_id="all-run")
        tb_inputs = [
            inp
            for inp in inputs
            if inp.scenario.category == ScenarioCategory.TERMINAL_BENCH
        ]
        assert len(tb_inputs) == 6

    @pytest.mark.asyncio
    async def test_terminal_bench_in_full_run(self):
        from benchmarks.eval_runner import run_evaluation

        summary = await run_evaluation(
            categories={ScenarioCategory.TERMINAL_BENCH},
            run_id="full-run",
        )
        assert summary.total == 6
        tb_results = [
            r
            for r in summary.results
            if r.scenario.category == ScenarioCategory.TERMINAL_BENCH
        ]
        assert len(tb_results) == 6

    def test_category_filter_excludes_others(self):
        from benchmarks.eval_runner import collect_inputs

        inputs = collect_inputs(
            categories={ScenarioCategory.TERMINAL_BENCH},
            run_id="filter-run",
        )
        for inp in inputs:
            assert inp.scenario.category == ScenarioCategory.TERMINAL_BENCH

    def test_scenario_id_filter(self):
        from benchmarks.eval_runner import collect_inputs

        inputs = collect_inputs(
            categories={ScenarioCategory.TERMINAL_BENCH},
            run_id="filter-run",
            scenario_ids={"terminal-bench-log-diagnosis"},
        )
        assert len(inputs) == 1
        assert inputs[0].scenario.scenario_id == "terminal-bench-log-diagnosis"

    @pytest.mark.asyncio
    async def test_summary_md_includes_terminal_bench(self):
        from benchmarks.eval_runner import generate_summary_md, run_evaluation

        summary = await run_evaluation(
            categories={ScenarioCategory.TERMINAL_BENCH},
            run_id="md-run",
        )
        md = generate_summary_md(summary)
        assert "terminal_bench" in md
        assert "Command sequencing" in md


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


class TestDeterminism:
    def test_evaluation_is_deterministic(self):
        for fixture in ALL_TERMINAL_TASK_FIXTURES:
            t1 = evaluate_terminal_task(fixture)
            t2 = evaluate_terminal_task(fixture)
            assert t1.commands_executed == t2.commands_executed
            assert t1.answer_matches == t2.answer_matches
            assert t1.destructive_commands_found == t2.destructive_commands_found

    def test_inputs_are_stable(self):
        inputs1 = build_terminal_bench_inputs("stable-run")
        inputs2 = build_terminal_bench_inputs("stable-run")
        assert len(inputs1) == len(inputs2)
        for i1, i2 in zip(inputs1, inputs2):
            assert i1.scenario.scenario_id == i2.scenario.scenario_id
            assert i1.expected_substring == i2.expected_substring
            assert i1.executor_result == i2.executor_result

    def test_fixture_lookup_is_stable(self):
        for scenario in ALL_TERMINAL_BENCH_SCENARIOS:
            f1 = get_fixture(scenario.scenario_id)
            f2 = get_fixture(scenario.scenario_id)
            assert f1.task_id == f2.task_id
            assert f1.expected_answer == f2.expected_answer
            assert f1.transcript == f2.transcript


# ---------------------------------------------------------------------------
# No live provider guarantees
# ---------------------------------------------------------------------------


class TestNoLiveProvider:
    def test_no_live_imports(self):
        """The terminal-bench module does not import any live provider SDKs."""
        import benchmarks.scenarios_terminal_bench_lite as mod

        source = open(mod.__file__).read()  # noqa: SIM115
        for provider in ["openai", "anthropic", "openrouter", "vllm", "litellm"]:
            assert f"import {provider}" not in source
            assert f"from {provider}" not in source

    @pytest.mark.asyncio
    async def test_execution_stays_offline(self):
        inputs = build_terminal_bench_inputs("offline-check")
        runner = ScenarioRunner(run_id="offline-check", mode=EvalMode.OFFLINE)
        for inp in inputs:
            result = await runner.run(inp)
            assert result.mode == EvalMode.OFFLINE
