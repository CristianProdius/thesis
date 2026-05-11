"""
Combined folding-memory evaluation scenarios.

Deterministic offline scenarios that exercise both context folding and
persistent memory simultaneously.  Each scenario captures both folding
statistics (compression ratio, summaries) and memory statistics (retrieval
count, storage, scope) in a single EvalResult, showing how the two
subsystems interact within the QueryService pipeline.

Key insight: memory context is retrieved *before* the folding decision,
so memory-augmented context may push total tokens above the folding
threshold.  These scenarios make that interaction observable.
"""

from __future__ import annotations

from benchmarks.eval_models import ScenarioCategory, ScenarioDefinition
from benchmarks.scenarios import ScenarioInput
from src.api.schemas import FoldingStats

# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

COMBINED_LONG_CONTEXT = ScenarioDefinition(
    scenario_id="combined-folding-memory-long-context",
    title="Folding + memory on long context",
    category=ScenarioCategory.COMBINED,
    description=(
        "Both folding and memory enabled on a long-context task. "
        "Memory retrieves prior context, folding compresses the combined "
        "input.  Result records both subsystem statistics."
    ),
    tags=("combined", "folding", "memory", "long-context"),
)

COMBINED_MULTI_SESSION = ScenarioDefinition(
    scenario_id="combined-folding-memory-multi-session",
    title="Folding + memory multi-session",
    category=ScenarioCategory.COMBINED,
    description=(
        "Both folding and memory enabled across sessions for the same user. "
        "Memory provides cross-session continuity while folding compresses "
        "the accumulated context."
    ),
    tags=("combined", "folding", "memory", "multi-session", "continuity"),
)

ALL_COMBINED_SCENARIOS = (COMBINED_LONG_CONTEXT, COMBINED_MULTI_SESSION)

# ---------------------------------------------------------------------------
# Pre-built scenario inputs
# ---------------------------------------------------------------------------

_LONG_CONTEXT = (
    "The quick brown fox jumps over the lazy dog. " * 300
    + "\nThe deployment target is cluster PROD-WEST-3.\n"
    + "The quick brown fox jumps over the lazy dog. " * 300
)

_MEMORY_CONTEXT_LONG = (
    "Previous interaction: user asked about cluster topology. "
    "Answer mentioned PROD-WEST-3 runs 48 nodes with Kubernetes 1.29."
)

_MEMORY_CONTEXT_MULTI = (
    "Cross-session memory: user previously discussed scaling the PROD-WEST-3 "
    "cluster and was advised to add a node pool for GPU workloads."
)


def build_combined_inputs(run_id: str = "offline-run") -> list[ScenarioInput]:
    """Return ready-to-run inputs for all combined folding+memory scenarios."""
    return [
        # 1) Folding + memory on long context
        ScenarioInput(
            scenario=COMBINED_LONG_CONTEXT,
            context=_LONG_CONTEXT,
            query="What is the deployment target cluster?",
            expected_substring="PROD-WEST-3",
            executor_result="The deployment target is cluster PROD-WEST-3.",
            run_id=run_id,
            fold_enabled=True,
            fold_workflow="general",
            executor_folding_stats=FoldingStats(
                sessions_used=3,
                total_original_tokens=45000,
                current_tokens=18000,
                compression_ratio=0.4,
                summaries_count=2,
            ),
            memory_enabled=True,
            user_id="user-ops-lead",
            memory_context=_MEMORY_CONTEXT_LONG,
            memory_retrieved_count=3,
            memory_context_tokens=100,
            memory_added_count=1,
        ),
        # 2) Folding + memory multi-session continuity
        ScenarioInput(
            scenario=COMBINED_MULTI_SESSION,
            context=_LONG_CONTEXT,
            query="What scaling advice was given for the cluster?",
            expected_substring="GPU",
            executor_result="Advice: add a node pool for GPU workloads to PROD-WEST-3.",
            run_id=run_id,
            fold_enabled=True,
            fold_workflow="general",
            executor_folding_stats=FoldingStats(
                sessions_used=4,
                total_original_tokens=55000,
                current_tokens=22000,
                compression_ratio=0.4,
                summaries_count=3,
            ),
            memory_enabled=True,
            user_id="user-ops-lead",
            session_id="sess-scaling-07",
            memory_context=_MEMORY_CONTEXT_MULTI,
            memory_retrieved_count=5,
            memory_context_tokens=160,
            memory_added_count=1,
        ),
    ]
