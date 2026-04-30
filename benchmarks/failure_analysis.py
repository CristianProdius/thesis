"""
Failure analysis classification for evaluation results.

Classifies failed/error EvalResult records into a taxonomy of root causes
using trace metadata, scenario tags, folding/memory stats, and result notes.
Produces FailureAnalysisRecord attachments and aggregate Markdown tables.

Taxonomy (from FailureCategory enum):
    lost_in_middle    — answer degradation due to mid-context position
    bad_retrieval     — memory retrieval returned insufficient/wrong data
    over_compression  — folding compressed away the answer-bearing segment
    memory_pollution  — stale, contradictory, or irrelevant memories injected
    tool_misuse       — wrong tool, wrong order, or invalid tool call
    provider_error    — upstream provider/API failure
    validation_error  — schema or input validation rejected the request
    unknown           — no matching signal in traces/metadata
"""

from __future__ import annotations

from benchmarks.eval_models import (
    EvalResult,
    FailureAnalysisRecord,
    FailureCategory,
    Verdict,
)


# ---------------------------------------------------------------------------
# Keyword sets used by the heuristic classifier
# ---------------------------------------------------------------------------

_LOST_IN_MIDDLE_SIGNALS = frozenset({
    "middle", "position-middle", "position-sensitive",
    "lost_in_middle", "mid-position", "middle-position",
    "degradation",
})

_BAD_RETRIEVAL_SIGNALS = frozenset({
    "bad_retrieval", "retrieval", "no memories", "empty retrieval",
    "memories_retrieved: 0", "retrieval-comparison",
})

_OVER_COMPRESSION_SIGNALS = frozenset({
    "over_compression", "compression", "folding", "summarization",
    "compressed away", "high compression",
})

_MEMORY_POLLUTION_SIGNALS = frozenset({
    "memory_pollution", "stale", "contradiction", "conflicting",
    "outdated", "pollution", "stale memory",
})

_TOOL_MISUSE_SIGNALS = frozenset({
    "tool_misuse", "invalid tool", "wrong tool", "unknown_tool",
    "tool_error", "invalid-tool", "policy",
})

_PROVIDER_ERROR_SIGNALS = frozenset({
    "provider_error", "provider error", "api error", "timeout",
    "rate limit", "connection error", "500", "503",
})

_VALIDATION_ERROR_SIGNALS = frozenset({
    "validation_error", "validationerror", "validation",
    "schema", "malformed", "invalid payload",
})


def _collect_signals(result: EvalResult) -> set[str]:
    """Gather all lowercase text signals from a result's metadata."""
    signals: set[str] = set()

    # Scenario tags
    for tag in result.scenario.tags:
        signals.add(tag.lower())

    # Trace steps
    for step in result.trace.steps:
        signals.add(step.lower())

    # Trace notes and result notes
    if result.trace.notes:
        signals.add(result.trace.notes.lower())
    if result.notes:
        signals.add(result.notes.lower())

    # Category as signal
    signals.add(result.scenario.category.value.lower())

    return signals


def _signal_match(signals: set[str], keywords: frozenset[str]) -> str:
    """Return the first keyword that matches any signal, or empty string."""
    for kw in keywords:
        for sig in signals:
            if kw in sig:
                return kw
    return ""


def classify_failure(result: EvalResult) -> FailureAnalysisRecord | None:
    """Classify a failed/error result into a failure category.

    Returns None if the result is a PASS (no failure to classify).
    """
    if result.verdict == Verdict.PASS:
        return None

    signals = _collect_signals(result)

    # 1. Validation errors — strongest signal, check first
    match = _signal_match(signals, _VALIDATION_ERROR_SIGNALS)
    if match:
        return FailureAnalysisRecord(
            category=FailureCategory.VALIDATION_ERROR,
            evidence=f"Signal: {match}",
            suggested_mitigation="Review input schema and validation rules.",
        )

    # 2. Provider errors
    match = _signal_match(signals, _PROVIDER_ERROR_SIGNALS)
    if match:
        return FailureAnalysisRecord(
            category=FailureCategory.PROVIDER_ERROR,
            evidence=f"Signal: {match}",
            suggested_mitigation="Check provider availability, rate limits, and API keys.",
        )

    # 3. Tool misuse — check before generic categories
    match = _signal_match(signals, _TOOL_MISUSE_SIGNALS)
    if match:
        return FailureAnalysisRecord(
            category=FailureCategory.TOOL_MISUSE,
            evidence=f"Signal: {match}",
            suggested_mitigation="Review tool selection logic and available tool registry.",
        )

    # 4. Memory pollution — stale/contradictory memories
    match = _signal_match(signals, _MEMORY_POLLUTION_SIGNALS)
    if match:
        return FailureAnalysisRecord(
            category=FailureCategory.MEMORY_POLLUTION,
            evidence=f"Signal: {match}",
            suggested_mitigation="Implement memory freshness scoring or contradiction detection.",
        )

    # 5. Bad retrieval — memory retrieval failures
    match = _signal_match(signals, _BAD_RETRIEVAL_SIGNALS)
    if match:
        return FailureAnalysisRecord(
            category=FailureCategory.BAD_RETRIEVAL,
            evidence=f"Signal: {match}",
            suggested_mitigation="Improve retrieval relevance scoring or expand memory search.",
        )

    # Also check memory stats for zero retrievals in memory scenarios
    if result.memory is not None and result.memory.memories_retrieved == 0:
        if "memory" in result.scenario.category.value.lower():
            return FailureAnalysisRecord(
                category=FailureCategory.BAD_RETRIEVAL,
                evidence="Memory scenario with 0 memories retrieved.",
                suggested_mitigation="Check memory index and retrieval query formulation.",
            )

    # 6. Over-compression — folding compressed too aggressively
    match = _signal_match(signals, _OVER_COMPRESSION_SIGNALS)
    if match:
        return FailureAnalysisRecord(
            category=FailureCategory.OVER_COMPRESSION,
            evidence=f"Signal: {match}",
            suggested_mitigation="Reduce folding aggressiveness or preserve key segments.",
        )

    # Also check folding stats for high compression ratio
    if result.folding is not None and result.folding.compression_ratio < 0.3:
        return FailureAnalysisRecord(
            category=FailureCategory.OVER_COMPRESSION,
            evidence=f"High compression: ratio={result.folding.compression_ratio:.2f}",
            suggested_mitigation="Reduce folding aggressiveness or preserve key segments.",
        )

    # 7. Lost in middle — position-sensitive degradation
    match = _signal_match(signals, _LOST_IN_MIDDLE_SIGNALS)
    if match:
        return FailureAnalysisRecord(
            category=FailureCategory.LOST_IN_MIDDLE,
            evidence=f"Signal: {match}",
            suggested_mitigation="Reorder context or use positional attention strategies.",
        )

    # 8. Unknown — no matching signals
    return FailureAnalysisRecord(
        category=FailureCategory.UNKNOWN,
        evidence="No matching failure signals in trace metadata.",
        suggested_mitigation="Manual inspection required.",
    )


def attach_failure_analysis(results: list[EvalResult]) -> int:
    """Attach FailureAnalysisRecord to failed/error results in-place.

    Only attaches when the result doesn't already have a failure_analysis.
    Returns the number of records classified.
    """
    count = 0
    for result in results:
        if result.verdict == Verdict.PASS:
            continue
        if result.failure_analysis is not None:
            continue
        record = classify_failure(result)
        if record is not None:
            result.failure_analysis = record
            count += 1
    return count


def generate_failure_summary_md(results: list[EvalResult]) -> str:
    """Generate Markdown failure analysis tables from results.

    Produces:
    1. Aggregate failure category counts
    2. Per-failure detail table with scenario, category, and evidence
    """
    failed = [r for r in results if r.failure_analysis is not None]
    if not failed:
        return ""

    lines: list[str] = []
    lines.append("## Failure Analysis\n")

    # Aggregate counts by category
    counts: dict[str, int] = {}
    for r in failed:
        cat = r.failure_analysis.category.value  # type: ignore[union-attr]
        counts[cat] = counts.get(cat, 0) + 1

    lines.append("### Category Distribution\n")
    lines.append("| Failure Category | Count |")
    lines.append("|-----------------|-------|")
    for cat in sorted(counts.keys()):
        lines.append(f"| {cat} | {counts[cat]} |")
    lines.append("")

    # Per-failure detail table
    lines.append("### Failure Details\n")
    lines.append("| Scenario | Category | Evidence | Mitigation |")
    lines.append("|----------|----------|----------|------------|")
    for r in failed:
        fa = r.failure_analysis
        assert fa is not None
        lines.append(
            f"| {r.scenario.title} | {fa.category.value} "
            f"| {fa.evidence} | {fa.suggested_mitigation} |"
        )
    lines.append("")

    return "\n".join(lines)
