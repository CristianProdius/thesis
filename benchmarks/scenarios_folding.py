"""
Folding evaluation scenarios.

Deterministic offline scenarios for context folding behaviour:
disabled path, below-threshold passthrough, above-threshold compression,
and workflow-specific folding. Each scenario exercises the real QueryService
with fakes and produces an EvalResult that captures folding statistics.

These scenarios distinguish *context folding* (compressing context before
model input) from *long-context model scaling* (passing full context to a
large-window model). Long-context scenarios are in ``scenarios.py``.
"""

from __future__ import annotations

from benchmarks.eval_models import ScenarioCategory, ScenarioDefinition
from benchmarks.scenarios import ScenarioInput
from src.api.schemas import FoldingStats

# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

FOLDING_DISABLED = ScenarioDefinition(
    scenario_id="folding-disabled",
    title="Folding disabled",
    category=ScenarioCategory.FOLDING,
    description=(
        "Folding explicitly disabled; context is passed to the model at full "
        "length (long-context scaling, not context folding)."
    ),
    tags=("folding", "disabled", "bypass"),
)

FOLDING_BELOW_THRESHOLD = ScenarioDefinition(
    scenario_id="folding-below-threshold",
    title="Folding below threshold",
    category=ScenarioCategory.FOLDING,
    description=(
        "Folding enabled but context is under the token threshold; the engine "
        "reports stats with compression_ratio=1.0 and zero summaries."
    ),
    tags=("folding", "below-threshold", "no-compression"),
)

FOLDING_ABOVE_THRESHOLD = ScenarioDefinition(
    scenario_id="folding-above-threshold",
    title="Folding above threshold",
    category=ScenarioCategory.FOLDING,
    description=(
        "Folding enabled and context exceeds the threshold; the engine "
        "compresses context, reducing tokens with a measurable ratio."
    ),
    tags=("folding", "above-threshold", "compression"),
)

FOLDING_WORKFLOW_CODE = ScenarioDefinition(
    scenario_id="folding-workflow-code",
    title="Workflow-specific folding (code)",
    category=ScenarioCategory.FOLDING,
    description=(
        "Folding with fold_workflow='code'; verifies workflow-specific "
        "compression is requested and stats are emitted."
    ),
    tags=("folding", "workflow", "code"),
)

ALL_FOLDING_SCENARIOS = (
    FOLDING_DISABLED,
    FOLDING_BELOW_THRESHOLD,
    FOLDING_ABOVE_THRESHOLD,
    FOLDING_WORKFLOW_CODE,
)

# ---------------------------------------------------------------------------
# Pre-built scenario inputs
# ---------------------------------------------------------------------------

_SHORT_CONTEXT = "The project deadline is 2025-06-30. Budget is $1.2M."
_LONG_CONTEXT = (
    "The quick brown fox jumps over the lazy dog. " * 300
    + "\nThe secret project code is FOLD-9921.\n"
    + "The quick brown fox jumps over the lazy dog. " * 300
)


def build_folding_inputs(run_id: str = "offline-run") -> list[ScenarioInput]:
    """Return ready-to-run inputs for all folding scenarios."""
    return [
        # 1) Folding disabled — no stats returned
        ScenarioInput(
            scenario=FOLDING_DISABLED,
            context=_LONG_CONTEXT,
            query="What is the project code?",
            expected_substring="FOLD-9921",
            executor_result="The project code is FOLD-9921.",
            run_id=run_id,
            fold_enabled=False,
            executor_folding_stats=None,
        ),
        # 2) Folding enabled, below threshold — stats show no compression
        ScenarioInput(
            scenario=FOLDING_BELOW_THRESHOLD,
            context=_SHORT_CONTEXT,
            query="What is the project deadline?",
            expected_substring="2025-06-30",
            executor_result="The project deadline is 2025-06-30.",
            run_id=run_id,
            fold_enabled=True,
            executor_folding_stats=FoldingStats(
                sessions_used=1,
                total_original_tokens=500,
                current_tokens=500,
                compression_ratio=1.0,
                summaries_count=0,
            ),
        ),
        # 3) Folding enabled, above threshold — real compression
        ScenarioInput(
            scenario=FOLDING_ABOVE_THRESHOLD,
            context=_LONG_CONTEXT,
            query="What is the project code?",
            expected_substring="FOLD-9921",
            executor_result="The project code is FOLD-9921.",
            run_id=run_id,
            fold_enabled=True,
            executor_folding_stats=FoldingStats(
                sessions_used=3,
                total_original_tokens=50000,
                current_tokens=20000,
                compression_ratio=0.4,
                summaries_count=2,
            ),
        ),
        # 4) Workflow-specific folding (code workflow)
        ScenarioInput(
            scenario=FOLDING_WORKFLOW_CODE,
            context=_LONG_CONTEXT,
            query="What is the project code?",
            expected_substring="FOLD-9921",
            executor_result="The project code is FOLD-9921.",
            run_id=run_id,
            fold_enabled=True,
            fold_workflow="code",
            executor_folding_stats=FoldingStats(
                sessions_used=2,
                total_original_tokens=30000,
                current_tokens=12000,
                compression_ratio=0.4,
                summaries_count=1,
            ),
        ),
    ]
