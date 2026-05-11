"""
Baseline and long-context evaluation scenarios.

Implements deterministic offline scenarios exercising the QueryService
through its real execution path with injected fakes. Each scenario
produces an EvalResult record with pass/fail criteria and trace summaries.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from benchmarks.eval_models import (
    EvalMode,
    EvalResult,
    FoldingRecord,
    MemoryRecord,
    ScenarioCategory,
    ScenarioDefinition,
    TraceSummary,
    UsageRecord,
    Verdict,
)
from benchmarks.fakes import FakeMemoryService, FakeQueryExecutor
from benchmarks.governance_trace import append_governance_trace_steps
from src.api.schemas import FoldingStats, QueryRequest
from src.services.query_service import QueryService


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

SIMPLE_QA = ScenarioDefinition(
    scenario_id="baseline-simple-qa",
    title="Simple QA",
    category=ScenarioCategory.BASELINE,
    description="Single-fact question answerable from short context.",
    tags=("baseline", "qa", "short-context"),
)

MULTI_FACT_EXTRACTION = ScenarioDefinition(
    scenario_id="baseline-multi-fact",
    title="Multi-fact extraction",
    category=ScenarioCategory.BASELINE,
    description="Extract multiple facts from a structured context paragraph.",
    tags=("baseline", "extraction", "multi-fact"),
)

MULTI_HOP_REASONING = ScenarioDefinition(
    scenario_id="baseline-multi-hop",
    title="Multi-hop reasoning",
    category=ScenarioCategory.BASELINE,
    description="Answer requires combining two separate facts from context.",
    tags=("baseline", "reasoning", "multi-hop"),
)

NEEDLE_START = ScenarioDefinition(
    scenario_id="long-context-needle-start",
    title="Needle at start",
    category=ScenarioCategory.LONG_CONTEXT,
    description="Target fact placed at the beginning of a long context.",
    tags=("long-context", "needle", "position-start"),
)

NEEDLE_MIDDLE = ScenarioDefinition(
    scenario_id="long-context-needle-middle",
    title="Needle at middle",
    category=ScenarioCategory.LONG_CONTEXT,
    description="Target fact placed in the middle of a long context.",
    tags=("long-context", "needle", "position-middle"),
)

NEEDLE_END = ScenarioDefinition(
    scenario_id="long-context-needle-end",
    title="Needle at end",
    category=ScenarioCategory.LONG_CONTEXT,
    description="Target fact placed at the end of a long context.",
    tags=("long-context", "needle", "position-end"),
)

ALL_BASELINE_SCENARIOS = (SIMPLE_QA, MULTI_FACT_EXTRACTION, MULTI_HOP_REASONING)
ALL_LONG_CONTEXT_SCENARIOS = (NEEDLE_START, NEEDLE_MIDDLE, NEEDLE_END)
ALL_SCENARIOS = ALL_BASELINE_SCENARIOS + ALL_LONG_CONTEXT_SCENARIOS


# ---------------------------------------------------------------------------
# Scenario context builders
# ---------------------------------------------------------------------------

_FILLER_SENTENCE = "The quick brown fox jumps over the lazy dog. "


def _build_needle_context(
    needle: str, position: str, filler_sentences: int = 200
) -> str:
    """Build a long context with a needle fact at the specified position."""
    filler = _FILLER_SENTENCE * filler_sentences
    if position == "start":
        return f"{needle}\n\n{filler}"
    elif position == "middle":
        half = filler_sentences // 2
        first_half = _FILLER_SENTENCE * half
        second_half = _FILLER_SENTENCE * (filler_sentences - half)
        return f"{first_half}\n\n{needle}\n\n{second_half}"
    else:  # end
        return f"{filler}\n\n{needle}"


# ---------------------------------------------------------------------------
# Scenario runner
# ---------------------------------------------------------------------------


@dataclass
class ScenarioInput:
    """Input configuration for a single scenario execution."""

    scenario: ScenarioDefinition
    context: str | dict[str, Any] | list[dict[str, Any]]
    query: str
    expected_substring: str
    executor_result: str
    run_id: str = "offline-run"
    fold_enabled: bool = False
    fold_workflow: str = "general"
    memory_enabled: bool = False
    user_id: str | None = None
    session_id: str | None = None
    executor_folding_stats: FoldingStats | None = None
    # Memory fake configuration
    memory_context: str = "fake memory context"
    memory_retrieved_count: int = 3
    memory_context_tokens: int = 120
    memory_added_count: int = 1


@dataclass
class ScenarioRunner:
    """Runs evaluation scenarios against the real QueryService with fakes."""

    run_id: str = "offline-run"
    mode: EvalMode = EvalMode.OFFLINE
    results: list[EvalResult] = field(default_factory=list)

    async def run(
        self,
        scenario_input: ScenarioInput,
        service: QueryService | None = None,
    ) -> EvalResult:
        """Execute a single scenario and return the result record."""
        if service is None:
            executor = FakeQueryExecutor(
                result=scenario_input.executor_result,
                folding_stats=scenario_input.executor_folding_stats,
            )
            memory_service = FakeMemoryService(
                context=scenario_input.memory_context,
                memories_retrieved=scenario_input.memory_retrieved_count,
                memory_context_tokens=scenario_input.memory_context_tokens,
                memories_added=scenario_input.memory_added_count,
            )
            service = QueryService(
                executor=executor,
                memory_service=memory_service,
            )

        request = QueryRequest(
            context=scenario_input.context,
            query=scenario_input.query,
            model="fake-model",
            backend="openai",
            fold_enabled=scenario_input.fold_enabled,
            fold_workflow=scenario_input.fold_workflow,
            memory_enabled=scenario_input.memory_enabled,
            user_id=scenario_input.user_id,
            session_id=scenario_input.session_id,
        )

        trace_steps: list[str] = []
        trace_steps.append(f"Scenario: {scenario_input.scenario.title}")
        trace_steps.append("QueryService.execute() called with fakes")
        if scenario_input.fold_enabled:
            trace_steps.append(
                f"Folding enabled (workflow={scenario_input.fold_workflow})"
            )
        else:
            trace_steps.append(
                "Folding disabled — context passed to model at full length"
            )
        if scenario_input.memory_enabled:
            scope_parts = []
            if scenario_input.user_id:
                scope_parts.append(f"user_id={scenario_input.user_id}")
            if scenario_input.session_id:
                scope_parts.append(f"session_id={scenario_input.session_id}")
            trace_steps.append(
                f"Memory enabled ({', '.join(scope_parts) or 'no scope'})"
            )
        else:
            trace_steps.append("Memory disabled")

        start = time.perf_counter()
        try:
            response = await service.execute(request)
            elapsed = time.perf_counter() - start

            trace_steps.append(f"Response received in {elapsed:.4f}s")

            # Verdict: check that expected substring is in result
            if scenario_input.expected_substring in response.result:
                verdict = Verdict.PASS
                trace_steps.append("PASS: expected content found in result")
            else:
                verdict = Verdict.FAIL
                trace_steps.append(
                    f"FAIL: expected '{scenario_input.expected_substring}' "
                    f"not in '{response.result}'"
                )

            # Build usage record from response
            usage = UsageRecord(model_usage=response.usage.model_usage_summaries)

            # Build folding record if present
            folding = None
            if response.folding:
                folding = FoldingRecord(
                    sessions_used=response.folding.sessions_used,
                    total_original_tokens=response.folding.total_original_tokens,
                    current_tokens=response.folding.current_tokens,
                    compression_ratio=response.folding.compression_ratio,
                    summaries_count=response.folding.summaries_count,
                )
                trace_steps.append(
                    f"Folding stats: {response.folding.sessions_used} sessions, "
                    f"{response.folding.total_original_tokens}"
                    f"→{response.folding.current_tokens} tokens "
                    f"(ratio={response.folding.compression_ratio:.2f}), "
                    f"{response.folding.summaries_count} summaries"
                )
            else:
                trace_steps.append("No folding stats emitted")

            # Build memory record if present
            memory = None
            if response.memory:
                scope = (
                    f"user={scenario_input.user_id}"
                    if scenario_input.user_id
                    else f"session={scenario_input.session_id}"
                )
                memory = MemoryRecord(
                    memories_retrieved=response.memory.memories_retrieved,
                    memories_added=response.memory.memories_added,
                    memory_context_tokens=response.memory.memory_context_tokens,
                    scope=scope,
                )
                trace_steps.append(
                    f"Memory stats: {response.memory.memories_retrieved} retrieved, "
                    f"{response.memory.memories_added} added, "
                    f"{response.memory.memory_context_tokens} context tokens "
                    f"(scope={scope})"
                )
                trace_steps.append(
                    "Memory flow: retrieve-before-execution → store-after-execution"
                )
            else:
                trace_steps.append("No memory stats emitted")

            append_governance_trace_steps(trace_steps, response.governance)

            result = EvalResult(
                scenario=scenario_input.scenario,
                run_id=self.run_id,
                mode=self.mode,
                verdict=verdict,
                execution_time=elapsed,
                usage=usage,
                folding=folding,
                memory=memory,
                trace=TraceSummary(steps=trace_steps),
            )

        except Exception as exc:
            elapsed = time.perf_counter() - start
            trace_steps.append(f"ERROR: {type(exc).__name__}: {exc}")
            result = EvalResult(
                scenario=scenario_input.scenario,
                run_id=self.run_id,
                mode=self.mode,
                verdict=Verdict.ERROR,
                execution_time=elapsed,
                trace=TraceSummary(steps=trace_steps),
                notes=str(exc),
            )

        self.results.append(result)
        return result


# ---------------------------------------------------------------------------
# Pre-built scenario inputs
# ---------------------------------------------------------------------------


def build_baseline_inputs(run_id: str = "offline-run") -> list[ScenarioInput]:
    """Return ready-to-run inputs for all baseline scenarios."""
    return [
        ScenarioInput(
            scenario=SIMPLE_QA,
            context="The capital of France is Paris. It has been the capital since the 10th century.",
            query="What is the capital of France?",
            expected_substring="Paris",
            executor_result="The capital of France is Paris.",
            run_id=run_id,
        ),
        ScenarioInput(
            scenario=MULTI_FACT_EXTRACTION,
            context=(
                "Project Alpha: started 2023-01-15, budget $2.4M, "
                "team size 12, status active, lead engineer Sarah Chen."
            ),
            query="Extract the project start date, budget, and lead engineer.",
            expected_substring="2023-01-15",
            executor_result="Start: 2023-01-15, Budget: $2.4M, Lead: Sarah Chen.",
            run_id=run_id,
        ),
        ScenarioInput(
            scenario=MULTI_HOP_REASONING,
            context=(
                "Alice works at Acme Corp. "
                "Acme Corp is headquartered in Berlin. "
                "Berlin is the capital of Germany."
            ),
            query="In which country is Alice's employer headquartered?",
            expected_substring="Germany",
            executor_result="Alice's employer Acme Corp is headquartered in Germany.",
            run_id=run_id,
        ),
    ]


def build_long_context_inputs(run_id: str = "offline-run") -> list[ScenarioInput]:
    """Return ready-to-run inputs for all long-context needle scenarios."""
    needle_fact = "The secret code is ALPHA-7742."
    return [
        ScenarioInput(
            scenario=NEEDLE_START,
            context=_build_needle_context(needle_fact, "start"),
            query="What is the secret code?",
            expected_substring="ALPHA-7742",
            executor_result="The secret code is ALPHA-7742.",
            run_id=run_id,
        ),
        ScenarioInput(
            scenario=NEEDLE_MIDDLE,
            context=_build_needle_context(needle_fact, "middle"),
            query="What is the secret code?",
            expected_substring="ALPHA-7742",
            executor_result="The secret code is ALPHA-7742.",
            run_id=run_id,
        ),
        ScenarioInput(
            scenario=NEEDLE_END,
            context=_build_needle_context(needle_fact, "end"),
            query="What is the secret code?",
            expected_substring="ALPHA-7742",
            executor_result="The secret code is ALPHA-7742.",
            run_id=run_id,
        ),
    ]


def build_all_inputs(run_id: str = "offline-run") -> list[ScenarioInput]:
    """Return all baseline and long-context scenario inputs."""
    return build_baseline_inputs(run_id) + build_long_context_inputs(run_id)
