"""Tests for benchmarks.thesis2_eval."""

from __future__ import annotations

from types import SimpleNamespace

from benchmarks.eval_models import (
    EvalMode,
    EvalResult,
    EvalRunSummary,
    RunMetadata,
    ScenarioCategory,
    ScenarioDefinition,
    TraceSummary,
    UsageRecord,
    Verdict,
)
from benchmarks.thesis2_eval import (
    THESIS2_CORE_SCENARIO_IDS,
    _collect_thesis2_inputs,
    append_governance_trace_steps,
    compute_thesis2_score,
    LiveThesisRunner,
    validate_live_response_integrity,
)


def _make_result(
    scenario_id: str,
    category: ScenarioCategory,
    verdict: Verdict = Verdict.PASS,
    execution_time: float = 1.0,
    tokens: int = 100,
) -> EvalResult:
    return EvalResult(
        scenario=ScenarioDefinition(
            scenario_id=scenario_id,
            title=scenario_id,
            category=category,
        ),
        run_id="test-run",
        mode=EvalMode.OFFLINE,
        verdict=verdict,
        execution_time=execution_time,
        usage=UsageRecord(
            model_usage={
                "fake-model": {
                    "total_calls": 1,
                    "total_input_tokens": tokens // 2,
                    "total_output_tokens": tokens - tokens // 2,
                }
            }
        ),
        trace=TraceSummary(steps=["ok"]),
    )


def test_collect_thesis2_inputs_matches_core_ids() -> None:
    inputs = _collect_thesis2_inputs("test-run")
    ids = {item.scenario.scenario_id for item in inputs}
    assert ids == set(THESIS2_CORE_SCENARIO_IDS)


def test_collect_thesis2_inputs_unique() -> None:
    inputs = _collect_thesis2_inputs("test-run")
    ids = [item.scenario.scenario_id for item in inputs]
    assert len(ids) == len(set(ids))


def test_compute_thesis2_score_reports_all_metrics() -> None:
    summary = EvalRunSummary(
        metadata=RunMetadata.capture("test-run", EvalMode.OFFLINE),
        results=[
            _make_result("lc", ScenarioCategory.LONG_CONTEXT),
            _make_result("fd", ScenarioCategory.FOLDING),
            _make_result("mem", ScenarioCategory.MEMORY),
            _make_result("comb", ScenarioCategory.COMBINED),
        ],
    )

    metrics = compute_thesis2_score(summary)

    assert set(metrics) == {
        "score_total",
        "pass_rate",
        "long_context_pass_rate",
        "folding_pass_rate",
        "memory_pass_rate",
        "combined_pass_rate",
        "total_tokens",
        "avg_execution_time",
    }
    assert metrics["pass_rate"] == 1.0
    assert metrics["combined_pass_rate"] == 1.0


def test_compute_thesis2_score_penalizes_failures() -> None:
    strong = EvalRunSummary(
        metadata=RunMetadata.capture("strong", EvalMode.OFFLINE),
        results=[
            _make_result("lc", ScenarioCategory.LONG_CONTEXT, Verdict.PASS),
            _make_result("fd", ScenarioCategory.FOLDING, Verdict.PASS),
            _make_result("mem", ScenarioCategory.MEMORY, Verdict.PASS),
            _make_result("comb", ScenarioCategory.COMBINED, Verdict.PASS),
        ],
    )
    weak = EvalRunSummary(
        metadata=RunMetadata.capture("weak", EvalMode.OFFLINE),
        results=[
            _make_result("lc", ScenarioCategory.LONG_CONTEXT, Verdict.FAIL),
            _make_result("fd", ScenarioCategory.FOLDING, Verdict.FAIL),
            _make_result("mem", ScenarioCategory.MEMORY, Verdict.PASS),
            _make_result("comb", ScenarioCategory.COMBINED, Verdict.FAIL),
        ],
    )

    assert compute_thesis2_score(strong)["score_total"] > compute_thesis2_score(weak)["score_total"]


def test_live_runner_adapts_contexts_for_small_window_models() -> None:
    inputs = _collect_thesis2_inputs("test-run")
    runner = LiveThesisRunner(
        run_id="live-test",
        model="openai/thesis2-qwen",
        api_base="http://127.0.0.1:8012/v1",
    )

    adjusted = {
        item.scenario.scenario_id: runner._make_live_context(item)
        for item in inputs
    }

    assert adjusted["baseline-multi-hop"].context != next(
        item.context for item in inputs if item.scenario.scenario_id == "baseline-multi-hop"
    )
    assert "Parquet" in adjusted["memory-quality-preference-update"].memory_context
    assert len(str(adjusted["long-context-middle-position-degradation"].context)) < len(
        str(
            next(
                item.context
                for item in inputs
                if item.scenario.scenario_id == "long-context-middle-position-degradation"
            )
        )
    )


def test_validate_live_response_integrity_rejects_zero_usage_shortcuts() -> None:
    response = SimpleNamespace(
        execution_time=0.0,
        usage=SimpleNamespace(model_usage_summaries={}),
    )

    reason = validate_live_response_integrity(response)

    assert reason is not None
    assert "zero" in reason.lower()


def test_compute_thesis2_score_rejects_invalid_live_runs() -> None:
    summary = EvalRunSummary(
        metadata=RunMetadata.capture("live-invalid", EvalMode.LIVE),
        results=[
            EvalResult(
                scenario=ScenarioDefinition(
                    scenario_id="bad-live",
                    title="bad-live",
                    category=ScenarioCategory.FOLDING,
                ),
                run_id="live-invalid",
                mode=EvalMode.LIVE,
                verdict=Verdict.PASS,
                execution_time=0.0,
                usage=UsageRecord(model_usage={}),
                trace=TraceSummary(steps=["shortcut"]),
            )
        ],
    )

    metrics = compute_thesis2_score(summary)

    assert metrics["score_total"] == 0.0


def test_append_governance_trace_steps_records_policy_actions_and_stages() -> None:
    trace_steps = ["Scenario: Governance trace"]
    governance = SimpleNamespace(
        policy_name="reflective-rule-v1",
        actions=[
            SimpleNamespace(action_type="retrieve_memory", rationale="Need preference memory."),
            SimpleNamespace(action_type="recurse", rationale="Query is multi-hop."),
        ],
        stage_transitions=["initial", "memory_augmented", "recursive", "completed"],
        rationale="Retrieve scoped memory, then recurse.",
    )

    append_governance_trace_steps(trace_steps, governance)

    assert trace_steps[-4:] == [
        "Governance policy: reflective-rule-v1",
        "Governance actions: retrieve_memory -> recurse",
        "Governance stages: initial -> memory_augmented -> recursive -> completed",
        "Governance rationale: Retrieve scoped memory, then recurse.",
    ]
