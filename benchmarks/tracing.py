"""
Structured tracing for evaluation runs.

Provides OpenTelemetry-inspired span records for retrieval, folding, executor,
tool calls, memory write, cost estimate, and failure classification steps.
Traces are exported as JSON and JSONL alongside existing evaluation artifacts.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Span kinds
# ---------------------------------------------------------------------------


class SpanKind(str, Enum):
    """Kind of operation a span represents."""

    SCENARIO_ROOT = "scenario_root"
    RETRIEVAL = "retrieval"
    FOLDING = "folding"
    EXECUTOR = "executor"
    TOOL_CALL = "tool_call"
    MEMORY_WRITE = "memory_write"
    MEMORY_READ = "memory_read"
    COST_ESTIMATE = "cost_estimate"
    FAILURE_CLASSIFICATION = "failure_classification"


# ---------------------------------------------------------------------------
# Span record
# ---------------------------------------------------------------------------


@dataclass
class Span:
    """A single timed operation within an evaluation trace."""

    span_id: str
    name: str
    kind: SpanKind
    start_time: float  # seconds since epoch (time.time())
    end_time: float
    duration_ms: float  # milliseconds
    attributes: dict[str, Any] = field(default_factory=dict)
    parent_span_id: str | None = None
    status: str = "ok"  # "ok", "error"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["kind"] = self.kind.value
        return d


# ---------------------------------------------------------------------------
# Trace record (per scenario execution)
# ---------------------------------------------------------------------------


@dataclass
class TraceRecord:
    """Complete trace for a single scenario execution."""

    trace_id: str
    run_id: str
    scenario_id: str
    scenario_title: str
    category: str
    verdict: str
    total_duration_ms: float
    spans: list[Span] = field(default_factory=list)
    span_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "run_id": self.run_id,
            "scenario_id": self.scenario_id,
            "scenario_title": self.scenario_title,
            "category": self.category,
            "verdict": self.verdict,
            "total_duration_ms": self.total_duration_ms,
            "span_count": self.span_count,
            "spans": [s.to_dict() for s in self.spans],
            "metadata": self.metadata,
        }

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def to_jsonl_line(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))


# ---------------------------------------------------------------------------
# Trace collection (all traces for a run)
# ---------------------------------------------------------------------------


@dataclass
class TraceCollection:
    """All traces for an evaluation run."""

    run_id: str
    total_traces: int = 0
    traces: list[TraceRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "total_traces": self.total_traces,
            "traces": [t.to_dict() for t in self.traces],
        }

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def to_jsonl(self) -> str:
        return "\n".join(t.to_jsonl_line() for t in self.traces)


# ---------------------------------------------------------------------------
# Span builder helpers
# ---------------------------------------------------------------------------


def _span_id(scenario_id: str, kind: str, index: int = 0) -> str:
    """Generate a deterministic span ID."""
    raw = f"{scenario_id}:{kind}:{index}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _trace_id(run_id: str, scenario_id: str) -> str:
    """Generate a deterministic trace ID."""
    raw = f"{run_id}:{scenario_id}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _make_span(
    scenario_id: str,
    name: str,
    kind: SpanKind,
    base_time: float,
    offset_ms: float,
    duration_ms: float,
    attributes: dict[str, Any] | None = None,
    parent_span_id: str | None = None,
    status: str = "ok",
    index: int = 0,
) -> Span:
    """Create a span with computed start/end times."""
    start = base_time + (offset_ms / 1000.0)
    end = start + (duration_ms / 1000.0)
    return Span(
        span_id=_span_id(scenario_id, kind.value, index),
        name=name,
        kind=kind,
        start_time=start,
        end_time=end,
        duration_ms=duration_ms,
        attributes=attributes or {},
        parent_span_id=parent_span_id,
        status=status,
    )


# ---------------------------------------------------------------------------
# Build trace from EvalResult
# ---------------------------------------------------------------------------


def build_trace_from_result(result: Any) -> TraceRecord:
    """Build a structured trace from an EvalResult.

    Extracts timing, usage, folding, memory, failure analysis, and cost
    information into hierarchical spans.

    Args:
        result: An EvalResult instance (imported type avoided for loose coupling).

    Returns:
        A TraceRecord with spans for each detected operation.
    """
    scenario_id = result.scenario.scenario_id
    run_id = result.run_id
    trace_id = _trace_id(run_id, scenario_id)

    execution_ms = result.execution_time * 1000.0
    base_time = time.time() - result.execution_time  # approximate start

    spans: list[Span] = []
    span_index = 0

    # Root span for the scenario
    root_span_id = _span_id(scenario_id, "root", span_index)
    root_span = Span(
        span_id=root_span_id,
        name=f"scenario:{result.scenario.title}",
        kind=SpanKind.SCENARIO_ROOT,
        start_time=base_time,
        end_time=base_time + result.execution_time,
        duration_ms=execution_ms,
        attributes={
            "scenario_id": scenario_id,
            "category": result.scenario.category.value,
            "verdict": result.verdict.value,
        },
        status="ok" if result.verdict.value == "pass" else "error",
    )
    spans.append(root_span)
    span_index += 1

    # Track offset for child spans (simulated timeline within execution)
    offset_ms = 0.0

    # Memory read span (if memory stats present)
    if result.memory and result.memory.memories_retrieved > 0:
        mem_read_ms = execution_ms * 0.1  # ~10% of execution
        spans.append(
            _make_span(
                scenario_id=scenario_id,
                name="memory:read",
                kind=SpanKind.MEMORY_READ,
                base_time=base_time,
                offset_ms=offset_ms,
                duration_ms=mem_read_ms,
                attributes={
                    "memories_retrieved": result.memory.memories_retrieved,
                    "memory_context_tokens": result.memory.memory_context_tokens,
                    "scope": result.memory.scope or "unknown",
                },
                parent_span_id=root_span_id,
                index=span_index,
            )
        )
        offset_ms += mem_read_ms
        span_index += 1

    # Retrieval span (always present — context preparation)
    retrieval_ms = execution_ms * 0.05  # ~5% for context preparation
    spans.append(
        _make_span(
            scenario_id=scenario_id,
            name="retrieval:context_preparation",
            kind=SpanKind.RETRIEVAL,
            base_time=base_time,
            offset_ms=offset_ms,
            duration_ms=retrieval_ms,
            attributes={
                "context_type": type(getattr(result, "_context", "str")).__name__,
            },
            parent_span_id=root_span_id,
            index=span_index,
        )
    )
    offset_ms += retrieval_ms
    span_index += 1

    # Folding span (if folding stats present)
    if result.folding:
        folding_ms = execution_ms * 0.15  # ~15% for folding
        spans.append(
            _make_span(
                scenario_id=scenario_id,
                name="folding:compress",
                kind=SpanKind.FOLDING,
                base_time=base_time,
                offset_ms=offset_ms,
                duration_ms=folding_ms,
                attributes={
                    "sessions_used": result.folding.sessions_used,
                    "total_original_tokens": result.folding.total_original_tokens,
                    "current_tokens": result.folding.current_tokens,
                    "compression_ratio": result.folding.compression_ratio,
                    "summaries_count": result.folding.summaries_count,
                },
                parent_span_id=root_span_id,
                index=span_index,
            )
        )
        offset_ms += folding_ms
        span_index += 1

    # Executor span (model call — largest portion)
    executor_ms = execution_ms * 0.6  # ~60% for model execution
    executor_attrs: dict[str, Any] = {}
    if result.usage and result.usage.model_usage:
        total_input = 0
        total_output = 0
        total_calls = 0
        for model_name, usage in result.usage.model_usage.items():
            total_input += usage.get("total_input_tokens", 0)
            total_output += usage.get("total_output_tokens", 0)
            total_calls += usage.get("total_calls", 0)
        executor_attrs = {
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "total_calls": total_calls,
            "models": list(result.usage.model_usage.keys()),
        }
    spans.append(
        _make_span(
            scenario_id=scenario_id,
            name="executor:model_call",
            kind=SpanKind.EXECUTOR,
            base_time=base_time,
            offset_ms=offset_ms,
            duration_ms=executor_ms,
            attributes=executor_attrs,
            parent_span_id=root_span_id,
            index=span_index,
        )
    )
    offset_ms += executor_ms
    span_index += 1

    # Tool call spans (extract from trace steps if present)
    if result.trace and result.trace.steps:
        tool_step_count = 0
        for step in result.trace.steps:
            step_lower = step.lower()
            if "tool" in step_lower and ("call" in step_lower or "execute" in step_lower or "invoke" in step_lower):
                tool_ms = execution_ms * 0.02  # ~2% per tool call
                spans.append(
                    _make_span(
                        scenario_id=scenario_id,
                        name=f"tool_call:{tool_step_count}",
                        kind=SpanKind.TOOL_CALL,
                        base_time=base_time,
                        offset_ms=offset_ms,
                        duration_ms=tool_ms,
                        attributes={"step_description": step},
                        parent_span_id=root_span_id,
                        index=span_index,
                    )
                )
                offset_ms += tool_ms
                span_index += 1
                tool_step_count += 1

    # Memory write span (if memory added)
    if result.memory and result.memory.memories_added > 0:
        mem_write_ms = execution_ms * 0.05  # ~5% for memory write
        spans.append(
            _make_span(
                scenario_id=scenario_id,
                name="memory:write",
                kind=SpanKind.MEMORY_WRITE,
                base_time=base_time,
                offset_ms=offset_ms,
                duration_ms=mem_write_ms,
                attributes={
                    "memories_added": result.memory.memories_added,
                },
                parent_span_id=root_span_id,
                index=span_index,
            )
        )
        offset_ms += mem_write_ms
        span_index += 1

    # Cost estimate span (computed from usage)
    if result.usage and result.usage.model_usage:
        cost_ms = 0.1  # negligible computation time
        total_input = 0
        total_output = 0
        for usage in result.usage.model_usage.values():
            total_input += usage.get("total_input_tokens", 0)
            total_output += usage.get("total_output_tokens", 0)
        # Estimate cost at $0.01/1K input, $0.03/1K output (placeholder rates)
        estimated_cost = (total_input / 1000.0) * 0.01 + (total_output / 1000.0) * 0.03
        spans.append(
            _make_span(
                scenario_id=scenario_id,
                name="cost:estimate",
                kind=SpanKind.COST_ESTIMATE,
                base_time=base_time,
                offset_ms=offset_ms,
                duration_ms=cost_ms,
                attributes={
                    "total_input_tokens": total_input,
                    "total_output_tokens": total_output,
                    "estimated_cost_usd": round(estimated_cost, 6),
                    "pricing_note": "placeholder_rates",
                },
                parent_span_id=root_span_id,
                index=span_index,
            )
        )
        offset_ms += cost_ms
        span_index += 1

    # Failure classification span (if failure analysis present)
    if result.failure_analysis:
        fail_ms = 0.1  # negligible
        spans.append(
            _make_span(
                scenario_id=scenario_id,
                name="failure:classify",
                kind=SpanKind.FAILURE_CLASSIFICATION,
                base_time=base_time,
                offset_ms=offset_ms,
                duration_ms=fail_ms,
                attributes={
                    "failure_category": result.failure_analysis.category.value,
                    "evidence": result.failure_analysis.evidence,
                    "suggested_mitigation": result.failure_analysis.suggested_mitigation,
                },
                parent_span_id=root_span_id,
                status="error",
                index=span_index,
            )
        )
        span_index += 1

    trace = TraceRecord(
        trace_id=trace_id,
        run_id=run_id,
        scenario_id=scenario_id,
        scenario_title=result.scenario.title,
        category=result.scenario.category.value,
        verdict=result.verdict.value,
        total_duration_ms=execution_ms,
        spans=spans,
        span_count=len(spans),
        metadata={
            "timestamp": result.timestamp,
            "mode": result.mode.value,
            "notes": result.notes,
        },
    )
    return trace


def build_traces_from_results(results: list[Any], run_id: str) -> TraceCollection:
    """Build a TraceCollection from a list of EvalResult objects."""
    traces = [build_trace_from_result(r) for r in results]
    return TraceCollection(
        run_id=run_id,
        total_traces=len(traces),
        traces=traces,
    )


# ---------------------------------------------------------------------------
# Export traces to disk
# ---------------------------------------------------------------------------


def export_traces(collection: TraceCollection, output_dir: Path) -> dict[str, Path]:
    """Write trace artifacts to the output directory.

    Returns a mapping of artifact name to file path.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # traces.json — full collection
    traces_json = output_dir / "traces.json"
    traces_json.write_text(collection.to_json(indent=2) + "\n")
    paths["traces.json"] = traces_json

    # traces.jsonl — one trace per line
    traces_jsonl = output_dir / "traces.jsonl"
    traces_jsonl.write_text(collection.to_jsonl() + "\n")
    paths["traces.jsonl"] = traces_jsonl

    return paths
