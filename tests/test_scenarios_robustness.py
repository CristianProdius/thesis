"""Tests for robustness and failure-mode evaluation scenarios."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from benchmarks.eval_models import (
    ScenarioCategory,
    Verdict,
)
from benchmarks.fakes import FakeMemoryService, FakeQueryExecutor
from benchmarks.scenarios import ScenarioRunner
from benchmarks.scenarios_robustness import (
    ALL_ROBUSTNESS_SCENARIOS,
    DISABLED_FOLDING,
    DISABLED_MEMORY,
    INVALID_VLLM_URL,
    MALFORMED_PAYLOAD,
    MISSING_CREDENTIALS,
    PROVIDER_EXCEPTION,
    STORAGE_CONSTRUCTION_FAILURE,
    build_malformed_payload_case,
    build_robustness_cases,
)
from src.api.schemas import QueryRequest
from src.services.query_service import QueryService


# -----------------------------------------------------------------------
# Scenario definition completeness
# -----------------------------------------------------------------------


class TestRobustnessScenarioDefinitions:
    def test_all_robustness_scenarios_count(self) -> None:
        assert len(ALL_ROBUSTNESS_SCENARIOS) == 7

    def test_all_robustness_category(self) -> None:
        for s in ALL_ROBUSTNESS_SCENARIOS:
            assert s.category == ScenarioCategory.ROBUSTNESS

    def test_unique_ids(self) -> None:
        ids = [s.scenario_id for s in ALL_ROBUSTNESS_SCENARIOS]
        assert len(ids) == len(set(ids))

    def test_no_overlap_with_other_categories(self) -> None:
        from benchmarks.scenarios import ALL_SCENARIOS as BASELINE_ALL
        from benchmarks.scenarios_combined import ALL_COMBINED_SCENARIOS
        from benchmarks.scenarios_folding import ALL_FOLDING_SCENARIOS
        from benchmarks.scenarios_memory import ALL_MEMORY_SCENARIOS

        robustness_ids = {s.scenario_id for s in ALL_ROBUSTNESS_SCENARIOS}
        other_ids = (
            {s.scenario_id for s in BASELINE_ALL}
            | {s.scenario_id for s in ALL_FOLDING_SCENARIOS}
            | {s.scenario_id for s in ALL_MEMORY_SCENARIOS}
            | {s.scenario_id for s in ALL_COMBINED_SCENARIOS}
        )
        assert robustness_ids.isdisjoint(other_ids)

    def test_all_have_descriptions(self) -> None:
        for s in ALL_ROBUSTNESS_SCENARIOS:
            assert s.description
            assert s.title

    def test_all_have_tags(self) -> None:
        for s in ALL_ROBUSTNESS_SCENARIOS:
            assert s.tags
            assert "robustness" in s.tags

    def test_failure_scenarios_tagged(self) -> None:
        failure_scenarios = [
            MISSING_CREDENTIALS,
            INVALID_VLLM_URL,
            STORAGE_CONSTRUCTION_FAILURE,
            MALFORMED_PAYLOAD,
            PROVIDER_EXCEPTION,
        ]
        for s in failure_scenarios:
            assert "failure" in s.tags

    def test_bypass_scenarios_tagged(self) -> None:
        bypass_scenarios = [DISABLED_FOLDING, DISABLED_MEMORY]
        for s in bypass_scenarios:
            assert "bypass" in s.tags

    def test_serialization(self) -> None:
        for s in ALL_ROBUSTNESS_SCENARIOS:
            d = s.to_dict()
            assert d["category"] == "robustness"
            assert isinstance(d["tags"], list)
            json.dumps(d)  # must be JSON-serializable


# -----------------------------------------------------------------------
# Case builder completeness
# -----------------------------------------------------------------------


class TestRobustnessCaseBuilders:
    def test_build_robustness_cases_count(self) -> None:
        cases = build_robustness_cases()
        assert len(cases) == 6

    def test_all_cases_have_descriptions(self) -> None:
        cases = build_robustness_cases()
        for case in cases:
            assert case.description

    def test_failure_cases_have_service(self) -> None:
        cases = build_robustness_cases()
        failure_cases = [c for c in cases if c.expected_verdict == Verdict.ERROR]
        for case in failure_cases:
            assert case.service is not None

    def test_bypass_cases_no_service(self) -> None:
        cases = build_robustness_cases()
        bypass_cases = [c for c in cases if c.expected_verdict == Verdict.PASS]
        for case in bypass_cases:
            assert case.service is None

    def test_malformed_payload_case(self) -> None:
        case = build_malformed_payload_case()
        assert case.expected_verdict == Verdict.ERROR
        assert case.scenario_input.scenario == MALFORMED_PAYLOAD

    def test_custom_run_id(self) -> None:
        cases = build_robustness_cases("custom-run")
        for case in cases:
            assert case.scenario_input.run_id == "custom-run"


# -----------------------------------------------------------------------
# Failure scenario execution
# -----------------------------------------------------------------------


class TestFailureScenarioExecution:
    @pytest.mark.asyncio
    async def test_missing_credentials_error(self) -> None:
        cases = build_robustness_cases()
        case = next(
            c
            for c in cases
            if c.scenario_input.scenario == MISSING_CREDENTIALS
        )
        runner = ScenarioRunner()
        result = await runner.run(case.scenario_input, service=case.service)

        assert result.verdict == Verdict.ERROR
        assert "Missing API key" in result.notes
        assert "RuntimeError" in result.trace.steps[-1]

    @pytest.mark.asyncio
    async def test_invalid_vllm_url_error(self) -> None:
        cases = build_robustness_cases()
        case = next(
            c
            for c in cases
            if c.scenario_input.scenario == INVALID_VLLM_URL
        )
        runner = ScenarioRunner()
        result = await runner.run(case.scenario_input, service=case.service)

        assert result.verdict == Verdict.ERROR
        assert "Connection refused" in result.notes
        assert "ConnectionError" in result.trace.steps[-1]

    @pytest.mark.asyncio
    async def test_storage_construction_failure_error(self) -> None:
        cases = build_robustness_cases()
        case = next(
            c
            for c in cases
            if c.scenario_input.scenario == STORAGE_CONSTRUCTION_FAILURE
        )
        runner = ScenarioRunner()
        result = await runner.run(case.scenario_input, service=case.service)

        assert result.verdict == Verdict.ERROR
        assert "storage directory" in result.notes
        assert "OSError" in result.trace.steps[-1]

    @pytest.mark.asyncio
    async def test_provider_exception_error(self) -> None:
        cases = build_robustness_cases()
        case = next(
            c
            for c in cases
            if c.scenario_input.scenario == PROVIDER_EXCEPTION
        )
        runner = ScenarioRunner()
        result = await runner.run(case.scenario_input, service=case.service)

        assert result.verdict == Verdict.ERROR
        assert "model overloaded" in result.notes
        assert "RuntimeError" in result.trace.steps[-1]

    @pytest.mark.asyncio
    async def test_malformed_payload_validation_error(self) -> None:
        """Test that invalid request fields produce a ValidationError."""
        with pytest.raises(ValidationError):
            QueryRequest(
                context="valid context",
                query="valid query",
                model="gpt-4o",
                backend="invalid_backend",  # type: ignore[arg-type]
            )

    @pytest.mark.asyncio
    async def test_malformed_payload_structured_error(self) -> None:
        """Malformed payload produces structured ERROR result via runner."""
        case = build_malformed_payload_case()
        runner = ScenarioRunner()

        # Simulate: the runner receives a service that throws during request
        # construction (e.g., invalid backend triggers validation error in route).
        # We emulate by injecting the error into the executor.
        executor = FakeQueryExecutor(
            failure=ValueError(
                "validation error: backend must be one of "
                "'openai', 'anthropic', 'openrouter', 'vllm'"
            ),
        )
        service = QueryService(executor=executor, memory_service=FakeMemoryService())
        result = await runner.run(case.scenario_input, service=service)

        assert result.verdict == Verdict.ERROR
        assert "validation error" in result.notes
        assert "ValueError" in result.trace.steps[-1]


# -----------------------------------------------------------------------
# Bypass scenario execution
# -----------------------------------------------------------------------


class TestBypassScenarioExecution:
    @pytest.mark.asyncio
    async def test_disabled_folding_passes(self) -> None:
        cases = build_robustness_cases()
        case = next(
            c
            for c in cases
            if c.scenario_input.scenario == DISABLED_FOLDING
        )
        runner = ScenarioRunner()
        result = await runner.run(case.scenario_input)

        assert result.verdict == Verdict.PASS
        assert result.folding is None
        assert any(
            "Folding disabled" in step for step in result.trace.steps
        )

    @pytest.mark.asyncio
    async def test_disabled_memory_passes(self) -> None:
        cases = build_robustness_cases()
        case = next(
            c
            for c in cases
            if c.scenario_input.scenario == DISABLED_MEMORY
        )
        runner = ScenarioRunner()
        result = await runner.run(case.scenario_input)

        assert result.verdict == Verdict.PASS
        assert result.memory is None
        assert any(
            "Memory disabled" in step for step in result.trace.steps
        )

    @pytest.mark.asyncio
    async def test_disabled_folding_no_folding_stats(self) -> None:
        cases = build_robustness_cases()
        case = next(
            c
            for c in cases
            if c.scenario_input.scenario == DISABLED_FOLDING
        )
        runner = ScenarioRunner()
        result = await runner.run(case.scenario_input)

        assert any(
            "No folding stats" in step for step in result.trace.steps
        )

    @pytest.mark.asyncio
    async def test_disabled_memory_no_memory_stats(self) -> None:
        cases = build_robustness_cases()
        case = next(
            c
            for c in cases
            if c.scenario_input.scenario == DISABLED_MEMORY
        )
        runner = ScenarioRunner()
        result = await runner.run(case.scenario_input)

        assert any(
            "No memory stats" in step for step in result.trace.steps
        )


# -----------------------------------------------------------------------
# Structured output guarantees
# -----------------------------------------------------------------------


class TestStructuredFailureOutput:
    @pytest.mark.asyncio
    async def test_all_failure_results_have_trace(self) -> None:
        cases = build_robustness_cases()
        runner = ScenarioRunner()
        for case in cases:
            result = await runner.run(case.scenario_input, service=case.service)
            assert result.trace.steps
            assert len(result.trace.steps) >= 3  # scenario + call + error/pass

    @pytest.mark.asyncio
    async def test_all_failure_results_serializable(self) -> None:
        cases = build_robustness_cases()
        runner = ScenarioRunner()
        for case in cases:
            result = await runner.run(case.scenario_input, service=case.service)
            d = result.to_dict()
            json_str = json.dumps(d)
            parsed = json.loads(json_str)
            assert parsed["verdict"] in ("pass", "fail", "error")
            assert parsed["scenario"]["category"] == "robustness"

    @pytest.mark.asyncio
    async def test_error_results_have_notes(self) -> None:
        cases = build_robustness_cases()
        runner = ScenarioRunner()
        for case in cases:
            if case.expected_verdict == Verdict.ERROR:
                result = await runner.run(case.scenario_input, service=case.service)
                assert result.notes  # error message captured

    @pytest.mark.asyncio
    async def test_error_results_have_execution_time(self) -> None:
        cases = build_robustness_cases()
        runner = ScenarioRunner()
        for case in cases:
            result = await runner.run(case.scenario_input, service=case.service)
            assert result.execution_time >= 0.0

    @pytest.mark.asyncio
    async def test_error_trace_contains_exception_type(self) -> None:
        cases = build_robustness_cases()
        runner = ScenarioRunner()
        for case in cases:
            if case.expected_verdict == Verdict.ERROR:
                result = await runner.run(case.scenario_input, service=case.service)
                error_steps = [
                    s for s in result.trace.steps if "ERROR:" in s
                ]
                assert error_steps


# -----------------------------------------------------------------------
# Determinism
# -----------------------------------------------------------------------


class TestDeterminism:
    @pytest.mark.asyncio
    async def test_repeated_runs_same_verdict(self) -> None:
        cases = build_robustness_cases()
        for case in cases:
            verdicts = []
            for _ in range(3):
                runner = ScenarioRunner()
                result = await runner.run(case.scenario_input, service=case.service)
                verdicts.append(result.verdict)
            assert len(set(verdicts)) == 1

    @pytest.mark.asyncio
    async def test_repeated_runs_same_notes(self) -> None:
        cases = build_robustness_cases()
        for case in cases:
            if case.expected_verdict == Verdict.ERROR:
                notes_list = []
                for _ in range(3):
                    runner = ScenarioRunner()
                    result = await runner.run(
                        case.scenario_input, service=case.service
                    )
                    notes_list.append(result.notes)
                assert len(set(notes_list)) == 1


# -----------------------------------------------------------------------
# Offline guarantees
# -----------------------------------------------------------------------


class TestOfflineGuarantees:
    def test_no_live_imports(self) -> None:
        """Robustness scenarios do not import live provider modules."""
        import benchmarks.scenarios_robustness as mod

        source_file = mod.__file__
        assert source_file is not None
        with open(source_file) as fh:
            source = fh.read()

        forbidden = ["openai", "anthropic", "httpx", "requests", "aiohttp"]
        for pkg in forbidden:
            assert f"import {pkg}" not in source

    @pytest.mark.asyncio
    async def test_no_network_calls_in_failure_cases(self) -> None:
        """All failure cases complete without network — verified by fakes."""
        cases = build_robustness_cases()
        runner = ScenarioRunner()
        for case in cases:
            result = await runner.run(case.scenario_input, service=case.service)
            # If we got here without timeout or real connection, it's offline
            assert result.execution_time < 1.0

    def test_robustness_module_not_imported_by_production(self) -> None:
        """No production src module imports from scenarios_robustness."""
        import importlib
        import pkgutil

        import src

        for importer, modname, _ in pkgutil.walk_packages(
            src.__path__, prefix="src."
        ):
            try:
                mod = importlib.import_module(modname)
            except Exception:
                continue
            source_file = getattr(mod, "__file__", None)
            if source_file is None:
                continue
            with open(source_file) as fh:
                content = fh.read()
            assert "scenarios_robustness" not in content, (
                f"Production module {modname} imports scenarios_robustness"
            )
