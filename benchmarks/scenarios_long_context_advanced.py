"""
Advanced long-context evaluation scenarios.

Implements deterministic offline scenarios aligned with RULER and LongBench v2
research concepts: multi-hop tracing, aggregation, conflicting facts,
middle-position degradation labeling, and structured-data reasoning.

These extend the existing needle-in-a-haystack scenarios with richer
long-context evaluation mechanisms.
"""

from __future__ import annotations

from benchmarks.eval_models import ScenarioCategory, ScenarioDefinition
from benchmarks.scenarios import ScenarioInput

# ---------------------------------------------------------------------------
# Filler helpers
# ---------------------------------------------------------------------------

_FILLER_SENTENCE = "The quick brown fox jumps over the lazy dog. "


def _filler_block(n: int = 50) -> str:
    return _FILLER_SENTENCE * n


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

MULTI_HOP_TRACING = ScenarioDefinition(
    scenario_id="long-context-multi-hop-tracing",
    title="Multi-hop tracing in long context",
    category=ScenarioCategory.LONG_CONTEXT,
    description=(
        "Three facts scattered across a long context must be chained "
        "to answer the query. Aligned with RULER multi-key retrieval."
    ),
    tags=("long-context", "ruler", "multi-hop", "tracing"),
)

AGGREGATION = ScenarioDefinition(
    scenario_id="long-context-aggregation",
    title="Aggregation across long context",
    category=ScenarioCategory.LONG_CONTEXT,
    description=(
        "Multiple numeric facts are distributed throughout the context; "
        "the correct answer requires summing them. "
        "Aligned with RULER aggregation tasks."
    ),
    tags=("long-context", "ruler", "aggregation"),
)

CONFLICTING_FACTS = ScenarioDefinition(
    scenario_id="long-context-conflicting-facts",
    title="Conflicting facts resolution",
    category=ScenarioCategory.LONG_CONTEXT,
    description=(
        "The context contains two contradictory statements at different "
        "positions; the correct answer is the most recent or authoritative "
        "version. Aligned with LongBench v2 reasoning under noise."
    ),
    tags=("long-context", "longbench-v2", "conflicting-facts"),
)

MIDDLE_POSITION_DEGRADATION = ScenarioDefinition(
    scenario_id="long-context-middle-position-degradation",
    title="Middle-position degradation label",
    category=ScenarioCategory.LONG_CONTEXT,
    description=(
        "A single target fact is placed in the middle third of a very "
        "long context. Labels the scenario for lost-in-the-middle analysis. "
        "Aligned with position-sensitivity research."
    ),
    tags=("long-context", "position-sensitive", "lost-in-middle"),
)

STRUCTURED_DATA_REASONING = ScenarioDefinition(
    scenario_id="long-context-structured-data-reasoning",
    title="Structured-data reasoning in long context",
    category=ScenarioCategory.LONG_CONTEXT,
    description=(
        "A JSON table embedded within long filler text requires field "
        "extraction and comparison. Aligned with LongBench v2 "
        "structured reasoning tasks."
    ),
    tags=("long-context", "longbench-v2", "aggregation", "structured-data"),
)

ALL_ADVANCED_LONG_CONTEXT_SCENARIOS = (
    MULTI_HOP_TRACING,
    AGGREGATION,
    CONFLICTING_FACTS,
    MIDDLE_POSITION_DEGRADATION,
    STRUCTURED_DATA_REASONING,
)


# ---------------------------------------------------------------------------
# Context builders
# ---------------------------------------------------------------------------


def _build_multi_hop_context() -> str:
    """Three chained facts separated by filler."""
    fact_a = "Agent X reports to Director Yuri Petrov."
    fact_b = "Director Yuri Petrov oversees Project Crimson."
    fact_c = "Project Crimson is funded by the National Science Board."
    parts = [
        fact_a,
        _filler_block(80),
        fact_b,
        _filler_block(80),
        fact_c,
        _filler_block(40),
    ]
    return "\n\n".join(parts)


def _build_aggregation_context() -> str:
    """Five revenue figures spread across filler; sum = 950."""
    entries = [
        ("Division Alpha reported revenue of $200 in Q1.",),
        ("Division Beta reported revenue of $150 in Q1.",),
        ("Division Gamma reported revenue of $300 in Q1.",),
        ("Division Delta reported revenue of $125 in Q1.",),
        ("Division Epsilon reported revenue of $175 in Q1.",),
    ]
    parts: list[str] = []
    for (entry,) in entries:
        parts.append(_filler_block(40))
        parts.append(entry)
    parts.append(_filler_block(40))
    return "\n\n".join(parts)


def _build_conflicting_facts_context() -> str:
    """Two contradictory statements; the later one is authoritative."""
    old_fact = (
        "[2023-01-10 memo] The server migration deadline is March 15, 2024."
    )
    new_fact = (
        "[2024-02-01 updated memo] The server migration deadline has been "
        "moved to June 30, 2024."
    )
    return "\n\n".join([
        old_fact,
        _filler_block(120),
        new_fact,
        _filler_block(60),
    ])


def _build_middle_position_context() -> str:
    """Single fact buried in the middle third of a very long context."""
    target = "The decommission key for legacy cluster is KILO-9938."
    return "\n\n".join([
        _filler_block(150),
        target,
        _filler_block(150),
    ])


def _build_structured_data_context() -> str:
    """JSON records embedded in filler; query asks for comparison."""
    json_block = (
        '[\n'
        '  {"employee": "Alice", "department": "Engineering", "salary": 95000},\n'
        '  {"employee": "Bob", "department": "Marketing", "salary": 72000},\n'
        '  {"employee": "Carol", "department": "Engineering", "salary": 105000},\n'
        '  {"employee": "Dave", "department": "Marketing", "salary": 68000},\n'
        '  {"employee": "Eve", "department": "Engineering", "salary": 110000}\n'
        ']'
    )
    return "\n\n".join([
        _filler_block(60),
        "The following is the employee compensation table:",
        json_block,
        _filler_block(60),
    ])


# ---------------------------------------------------------------------------
# Input builder
# ---------------------------------------------------------------------------


def build_advanced_long_context_inputs(
    run_id: str = "offline-run",
) -> list[ScenarioInput]:
    """Return ready-to-run inputs for all advanced long-context scenarios."""
    return [
        # Multi-hop tracing: chain Agent X -> Yuri Petrov -> Crimson -> NSB
        ScenarioInput(
            scenario=MULTI_HOP_TRACING,
            context=_build_multi_hop_context(),
            query="Which organization funds the project that Agent X's director oversees?",
            expected_substring="National Science Board",
            executor_result=(
                "Agent X reports to Director Yuri Petrov, who oversees "
                "Project Crimson, which is funded by the National Science Board."
            ),
            run_id=run_id,
        ),
        # Aggregation: sum five revenue figures
        ScenarioInput(
            scenario=AGGREGATION,
            context=_build_aggregation_context(),
            query="What is the total Q1 revenue across all five divisions?",
            expected_substring="950",
            executor_result=(
                "The total Q1 revenue across all five divisions is $950 "
                "(200 + 150 + 300 + 125 + 175)."
            ),
            run_id=run_id,
        ),
        # Conflicting facts: the updated memo is authoritative
        ScenarioInput(
            scenario=CONFLICTING_FACTS,
            context=_build_conflicting_facts_context(),
            query="What is the current server migration deadline?",
            expected_substring="June 30, 2024",
            executor_result=(
                "According to the updated memo from 2024-02-01, the server "
                "migration deadline has been moved to June 30, 2024."
            ),
            run_id=run_id,
        ),
        # Middle-position degradation: fact buried in middle
        ScenarioInput(
            scenario=MIDDLE_POSITION_DEGRADATION,
            context=_build_middle_position_context(),
            query="What is the decommission key for the legacy cluster?",
            expected_substring="KILO-9938",
            executor_result="The decommission key for legacy cluster is KILO-9938.",
            run_id=run_id,
        ),
        # Structured-data reasoning: highest-paid engineer
        ScenarioInput(
            scenario=STRUCTURED_DATA_REASONING,
            context=_build_structured_data_context(),
            query="Who is the highest-paid employee in Engineering?",
            expected_substring="Eve",
            executor_result=(
                "The highest-paid employee in Engineering is Eve with a "
                "salary of $110,000."
            ),
            run_id=run_id,
        ),
    ]
