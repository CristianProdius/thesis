"""Tests for deterministic mini SWE-style task scenarios.

Covers task fixtures, evaluation traces, scenario definitions, input building,
eval_runner integration, determinism, serialization, and no-live-provider
guarantees.
"""

from __future__ import annotations

import json

import pytest

from benchmarks.eval_models import (
    EvalMode,
    ScenarioCategory,
    Verdict,
)
from benchmarks.eval_runner import collect_inputs, run_evaluation
from benchmarks.scenarios_swe_tasks import (
    ALL_SWE_TASK_FIXTURES,
    ALL_SWE_TASK_SCENARIOS,
    BUG_FIX_FIXTURE,
    REGRESSION_DIAGNOSIS_FIXTURE,
    SweTaskFixture,
    SweTaskTrace,
    build_swe_task_inputs,
    evaluate_swe_task,
    get_expected_trace,
    get_fixture,
)


# ---------------------------------------------------------------------------
# Fixture model tests
# ---------------------------------------------------------------------------


class TestSweTaskFixture:
    """Validate the SweTaskFixture dataclass."""

    def test_fixture_count(self) -> None:
        assert len(ALL_SWE_TASK_FIXTURES) == 6

    def test_all_fixtures_are_frozen(self) -> None:
        for fixture in ALL_SWE_TASK_FIXTURES:
            assert isinstance(fixture, SweTaskFixture)
            with pytest.raises(AttributeError):
                fixture.task_id = "changed"  # type: ignore[misc]

    def test_fixture_task_types(self) -> None:
        expected_types = {
            "bug_fix",
            "test_addition",
            "refactor",
            "api_change",
            "docs_correction",
            "regression_diagnosis",
        }
        actual_types = {f.task_type for f in ALL_SWE_TASK_FIXTURES}
        assert actual_types == expected_types

    def test_fixture_ids_unique(self) -> None:
        ids = [f.task_id for f in ALL_SWE_TASK_FIXTURES]
        assert len(ids) == len(set(ids))

    def test_all_fixtures_have_file_maps(self) -> None:
        for fixture in ALL_SWE_TASK_FIXTURES:
            assert len(fixture.file_map) > 0, f"{fixture.task_id} has empty file_map"

    def test_all_fixtures_have_expected_patches(self) -> None:
        for fixture in ALL_SWE_TASK_FIXTURES:
            assert len(fixture.expected_patch) > 0, (
                f"{fixture.task_id} has empty expected_patch"
            )

    def test_patch_files_are_subset_of_file_map_or_new(self) -> None:
        """Patches should target files that exist in the fixture or are new test files."""
        for fixture in ALL_SWE_TASK_FIXTURES:
            for path in fixture.expected_patch:
                # All our fixtures patch existing files
                assert path in fixture.file_map, (
                    f"{fixture.task_id}: patch targets {path} not in file_map"
                )

    def test_all_fixtures_have_tags(self) -> None:
        for fixture in ALL_SWE_TASK_FIXTURES:
            assert len(fixture.tags) > 0, f"{fixture.task_id} has no tags"
            assert "swe-bench" in fixture.tags, (
                f"{fixture.task_id} missing swe-bench tag"
            )

    def test_all_fixtures_have_descriptions(self) -> None:
        for fixture in ALL_SWE_TASK_FIXTURES:
            assert len(fixture.description) > 10, (
                f"{fixture.task_id} has too-short description"
            )

    def test_all_fixtures_have_test_outcomes(self) -> None:
        for fixture in ALL_SWE_TASK_FIXTURES:
            assert len(fixture.expected_test_outcome) > 0


# ---------------------------------------------------------------------------
# Specific fixture content tests
# ---------------------------------------------------------------------------


class TestBugFixFixture:
    """Validate the bug fix fixture specifically."""

    def test_off_by_one_is_in_original(self) -> None:
        original = BUG_FIX_FIXTURE.file_map["src/pagination.py"]
        assert "len(items) - 1" in original

    def test_patch_fixes_off_by_one(self) -> None:
        patched = BUG_FIX_FIXTURE.expected_patch["src/pagination.py"]
        assert "len(items) - 1" not in patched
        assert "len(items)," in patched


class TestRegressionDiagnosisFixture:
    """Validate the regression diagnosis fixture."""

    def test_old_key_format_in_original(self) -> None:
        original = REGRESSION_DIAGNOSIS_FIXTURE.file_map["src/profiles.py"]
        assert "f'user:{user_id}'" in original

    def test_patch_uses_consistent_key(self) -> None:
        patched = REGRESSION_DIAGNOSIS_FIXTURE.expected_patch["src/profiles.py"]
        assert "f'user:{user_id}'" not in patched
        assert "f'user_{user_id}'" in patched


# ---------------------------------------------------------------------------
# Evaluation trace tests
# ---------------------------------------------------------------------------


class TestEvaluateSweTask:
    """Validate the deterministic task evaluator."""

    def test_evaluate_returns_trace(self) -> None:
        trace = evaluate_swe_task(BUG_FIX_FIXTURE)
        assert isinstance(trace, SweTaskTrace)

    def test_trace_has_correct_task_id(self) -> None:
        for fixture in ALL_SWE_TASK_FIXTURES:
            trace = evaluate_swe_task(fixture)
            assert trace.task_id == fixture.task_id

    def test_trace_has_correct_task_type(self) -> None:
        for fixture in ALL_SWE_TASK_FIXTURES:
            trace = evaluate_swe_task(fixture)
            assert trace.task_type == fixture.task_type

    def test_trace_files_in_fixture_sorted(self) -> None:
        for fixture in ALL_SWE_TASK_FIXTURES:
            trace = evaluate_swe_task(fixture)
            assert trace.files_in_fixture == sorted(fixture.file_map.keys())

    def test_trace_files_patched_sorted(self) -> None:
        for fixture in ALL_SWE_TASK_FIXTURES:
            trace = evaluate_swe_task(fixture)
            assert trace.files_patched == sorted(fixture.expected_patch.keys())

    def test_all_patches_match(self) -> None:
        """All fixture patches target existing files, so patch_matches should be True."""
        for fixture in ALL_SWE_TASK_FIXTURES:
            trace = evaluate_swe_task(fixture)
            assert trace.patch_matches, f"{fixture.task_id} patch did not match"

    def test_trace_test_outcome(self) -> None:
        for fixture in ALL_SWE_TASK_FIXTURES:
            trace = evaluate_swe_task(fixture)
            assert trace.test_outcome == fixture.expected_test_outcome


class TestSweTaskTraceSteps:
    """Validate trace step generation."""

    def test_trace_steps_format(self) -> None:
        trace = evaluate_swe_task(BUG_FIX_FIXTURE)
        steps = trace.to_trace_steps()
        assert len(steps) == 5
        assert "SWE task:" in steps[0]
        assert "Fixture files:" in steps[1]
        assert "Expected patches:" in steps[2]
        assert "Patch correctness: MATCH" in steps[3]
        assert "Test outcome:" in steps[4]

    def test_all_traces_produce_steps(self) -> None:
        for fixture in ALL_SWE_TASK_FIXTURES:
            trace = evaluate_swe_task(fixture)
            steps = trace.to_trace_steps()
            assert len(steps) >= 5


# ---------------------------------------------------------------------------
# Fixture lookup tests
# ---------------------------------------------------------------------------


class TestFixtureLookup:
    """Validate get_fixture() and get_expected_trace()."""

    def test_get_fixture_all_scenarios(self) -> None:
        for scenario in ALL_SWE_TASK_SCENARIOS:
            fixture = get_fixture(scenario.scenario_id)
            assert isinstance(fixture, SweTaskFixture)

    def test_get_fixture_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="No fixture registered"):
            get_fixture("nonexistent-scenario")

    def test_get_expected_trace_all_scenarios(self) -> None:
        for scenario in ALL_SWE_TASK_SCENARIOS:
            trace = get_expected_trace(scenario.scenario_id)
            assert isinstance(trace, SweTaskTrace)

    def test_get_expected_trace_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="No fixture registered"):
            get_expected_trace("nonexistent-scenario")


# ---------------------------------------------------------------------------
# Scenario definition tests
# ---------------------------------------------------------------------------


class TestSweTaskScenarioDefinitions:
    """Validate scenario definitions."""

    def test_scenario_count(self) -> None:
        assert len(ALL_SWE_TASK_SCENARIOS) == 6

    def test_all_scenarios_swe_task_category(self) -> None:
        for scenario in ALL_SWE_TASK_SCENARIOS:
            assert scenario.category == ScenarioCategory.SWE_TASK

    def test_scenario_ids_unique(self) -> None:
        ids = [s.scenario_id for s in ALL_SWE_TASK_SCENARIOS]
        assert len(ids) == len(set(ids))

    def test_scenario_ids_prefixed(self) -> None:
        for scenario in ALL_SWE_TASK_SCENARIOS:
            assert scenario.scenario_id.startswith("swe-task-")

    def test_all_scenarios_have_swe_bench_tag(self) -> None:
        for scenario in ALL_SWE_TASK_SCENARIOS:
            assert "swe-bench" in scenario.tags

    def test_all_scenarios_have_swe_task_tag(self) -> None:
        for scenario in ALL_SWE_TASK_SCENARIOS:
            assert "swe-task" in scenario.tags

    def test_scenarios_match_fixtures_count(self) -> None:
        assert len(ALL_SWE_TASK_SCENARIOS) == len(ALL_SWE_TASK_FIXTURES)


# ---------------------------------------------------------------------------
# Input builder tests
# ---------------------------------------------------------------------------


class TestBuildSweTaskInputs:
    """Validate the input builder function."""

    def test_builds_correct_count(self) -> None:
        inputs = build_swe_task_inputs("test-run")
        assert len(inputs) == 6

    def test_all_inputs_have_swe_task_category(self) -> None:
        for inp in build_swe_task_inputs("test-run"):
            assert inp.scenario.category == ScenarioCategory.SWE_TASK

    def test_all_inputs_have_run_id(self) -> None:
        for inp in build_swe_task_inputs("my-run"):
            assert inp.run_id == "my-run"

    def test_all_inputs_have_nonempty_context(self) -> None:
        for inp in build_swe_task_inputs("test-run"):
            assert len(inp.context) > 100

    def test_context_contains_file_paths(self) -> None:
        """Context should include the fixture file paths."""
        inputs = build_swe_task_inputs("test-run")
        # Bug fix scenario should mention pagination.py
        bug_fix_inp = inputs[0]
        assert "src/pagination.py" in bug_fix_inp.context

    def test_context_contains_task_type(self) -> None:
        for inp in build_swe_task_inputs("test-run"):
            assert "Task type:" in inp.context

    def test_all_inputs_have_nonempty_query(self) -> None:
        for inp in build_swe_task_inputs("test-run"):
            assert len(inp.query) > 10

    def test_all_inputs_have_expected_substring(self) -> None:
        for inp in build_swe_task_inputs("test-run"):
            assert len(inp.expected_substring) > 0
            # Expected substring is the task_id which should be in executor_result
            assert inp.expected_substring in inp.executor_result

    def test_executor_result_contains_patch_metadata(self) -> None:
        for inp in build_swe_task_inputs("test-run"):
            assert "files_patched" in inp.executor_result
            assert "patch_matches" in inp.executor_result
            assert "test_outcome" in inp.executor_result

    def test_no_memory_enabled(self) -> None:
        """SWE tasks don't use memory."""
        for inp in build_swe_task_inputs("test-run"):
            assert not inp.memory_enabled

    def test_no_folding_enabled(self) -> None:
        """SWE tasks don't use folding."""
        for inp in build_swe_task_inputs("test-run"):
            assert not inp.fold_enabled


# ---------------------------------------------------------------------------
# Scenario execution tests
# ---------------------------------------------------------------------------


class TestSweTaskExecution:
    """Test running SWE-task scenarios through the ScenarioRunner."""

    @pytest.mark.asyncio
    async def test_run_single_scenario(self) -> None:
        from benchmarks.scenarios import ScenarioRunner

        inputs = build_swe_task_inputs("exec-test")
        runner = ScenarioRunner(run_id="exec-test", mode=EvalMode.OFFLINE)
        result = await runner.run(inputs[0])
        assert result.verdict == Verdict.PASS
        assert result.scenario.category == ScenarioCategory.SWE_TASK

    @pytest.mark.asyncio
    async def test_run_all_scenarios(self) -> None:
        from benchmarks.scenarios import ScenarioRunner

        inputs = build_swe_task_inputs("exec-test")
        runner = ScenarioRunner(run_id="exec-test", mode=EvalMode.OFFLINE)
        for inp in inputs:
            result = await runner.run(inp)
            assert result.verdict == Verdict.PASS, (
                f"{inp.scenario.scenario_id} failed: {result.notes}"
            )
        assert len(runner.results) == 6

    @pytest.mark.asyncio
    async def test_results_have_traces(self) -> None:
        from benchmarks.scenarios import ScenarioRunner

        inputs = build_swe_task_inputs("exec-test")
        runner = ScenarioRunner(run_id="exec-test", mode=EvalMode.OFFLINE)
        for inp in inputs:
            result = await runner.run(inp)
            assert len(result.trace.steps) > 0
            assert "Scenario:" in result.trace.steps[0]


# ---------------------------------------------------------------------------
# Eval runner integration tests
# ---------------------------------------------------------------------------


class TestEvalRunnerIntegration:
    """Test integration with the eval_runner.py collect/run pipeline."""

    def test_collect_inputs_includes_swe_task(self) -> None:
        inputs = collect_inputs(
            categories={ScenarioCategory.SWE_TASK},
            run_id="integration-test",
        )
        assert len(inputs) == 6
        for inp in inputs:
            assert inp.scenario.category == ScenarioCategory.SWE_TASK

    def test_collect_inputs_all_categories_includes_swe_task(self) -> None:
        inputs = collect_inputs(categories=None, run_id="integration-test")
        swe_inputs = [
            i for i in inputs if i.scenario.category == ScenarioCategory.SWE_TASK
        ]
        assert len(swe_inputs) == 6

    def test_collect_inputs_dedup(self) -> None:
        inputs = collect_inputs(
            categories={ScenarioCategory.SWE_TASK},
            run_id="dedup-test",
        )
        ids = [i.scenario.scenario_id for i in inputs]
        assert len(ids) == len(set(ids))

    def test_collect_inputs_scenario_filter(self) -> None:
        inputs = collect_inputs(
            categories={ScenarioCategory.SWE_TASK},
            run_id="filter-test",
            scenario_ids={"swe-task-bug-fix"},
        )
        assert len(inputs) == 1
        assert inputs[0].scenario.scenario_id == "swe-task-bug-fix"

    @pytest.mark.asyncio
    async def test_run_evaluation_swe_task_only(self) -> None:
        summary = await run_evaluation(
            categories={ScenarioCategory.SWE_TASK},
            run_id="runner-test",
        )
        assert summary.total == 6
        assert summary.passed == 6

    @pytest.mark.asyncio
    async def test_run_evaluation_swe_task_in_full_suite(self) -> None:
        summary = await run_evaluation(run_id="full-suite-test")
        swe_results = [
            r for r in summary.results
            if r.scenario.category == ScenarioCategory.SWE_TASK
        ]
        assert len(swe_results) == 6


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------


class TestSerialization:
    """Test that SWE-task results serialize correctly."""

    @pytest.mark.asyncio
    async def test_results_serialize_to_json(self) -> None:
        summary = await run_evaluation(
            categories={ScenarioCategory.SWE_TASK},
            run_id="serial-test",
        )
        json_str = summary.to_json(indent=2)
        data = json.loads(json_str)
        assert data["summary"]["total"] == 6
        for r in data["results"]:
            assert r["scenario"]["category"] == "swe_task"

    @pytest.mark.asyncio
    async def test_results_serialize_to_jsonl(self) -> None:
        summary = await run_evaluation(
            categories={ScenarioCategory.SWE_TASK},
            run_id="jsonl-test",
        )
        jsonl = summary.to_jsonl()
        lines = jsonl.strip().split("\n")
        assert len(lines) == 6
        for line in lines:
            record = json.loads(line)
            assert record["scenario"]["category"] == "swe_task"
            assert record["verdict"] == "pass"


# ---------------------------------------------------------------------------
# Determinism tests
# ---------------------------------------------------------------------------


class TestDeterminism:
    """Verify deterministic behavior across multiple runs."""

    def test_fixture_evaluation_deterministic(self) -> None:
        for fixture in ALL_SWE_TASK_FIXTURES:
            trace1 = evaluate_swe_task(fixture)
            trace2 = evaluate_swe_task(fixture)
            assert trace1.task_id == trace2.task_id
            assert trace1.files_patched == trace2.files_patched
            assert trace1.patch_matches == trace2.patch_matches
            assert trace1.test_outcome == trace2.test_outcome

    def test_input_builder_deterministic(self) -> None:
        inputs1 = build_swe_task_inputs("det-test")
        inputs2 = build_swe_task_inputs("det-test")
        assert len(inputs1) == len(inputs2)
        for i1, i2 in zip(inputs1, inputs2):
            assert i1.scenario.scenario_id == i2.scenario.scenario_id
            assert i1.context == i2.context
            assert i1.query == i2.query
            assert i1.expected_substring == i2.expected_substring
            assert i1.executor_result == i2.executor_result

    @pytest.mark.asyncio
    async def test_runner_deterministic(self) -> None:
        s1 = await run_evaluation(
            categories={ScenarioCategory.SWE_TASK}, run_id="det-run"
        )
        s2 = await run_evaluation(
            categories={ScenarioCategory.SWE_TASK}, run_id="det-run"
        )
        assert s1.total == s2.total
        assert s1.passed == s2.passed
        ids1 = [r.scenario.scenario_id for r in s1.results]
        ids2 = [r.scenario.scenario_id for r in s2.results]
        assert ids1 == ids2


# ---------------------------------------------------------------------------
# No-live-provider guarantees
# ---------------------------------------------------------------------------


class TestNoLiveProvider:
    """Ensure SWE-task scenarios never use live providers."""

    def test_no_external_imports(self) -> None:
        """The scenario module should not import any live provider SDK."""
        import benchmarks.scenarios_swe_tasks as mod

        source = open(mod.__file__).read()  # noqa: SIM115
        for provider in ("openai", "anthropic", "openrouter", "vllm"):
            assert f"import {provider}" not in source
            assert f"from {provider}" not in source

    def test_executor_results_are_deterministic_strings(self) -> None:
        for inp in build_swe_task_inputs("safety-test"):
            assert isinstance(inp.executor_result, str)
            assert len(inp.executor_result) > 0

    @pytest.mark.asyncio
    async def test_all_results_offline_mode(self) -> None:
        summary = await run_evaluation(
            categories={ScenarioCategory.SWE_TASK},
            run_id="offline-safety-test",
        )
        for r in summary.results:
            assert r.mode == EvalMode.OFFLINE
