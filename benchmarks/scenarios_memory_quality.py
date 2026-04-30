"""
Memory-quality evaluation scenarios.

Deterministic offline scenarios that test memory quality dimensions beyond
simple retrieval flow: preference updates, contradiction handling, stale
memory detection, selective forgetting, cross-session recall, and
full-context versus retrieval comparison.

Each scenario uses fake memory service configuration to simulate specific
memory conditions and records memory-quality trace notes that distinguish
retrieval success from answer correctness.

Research alignment: Mem0 (https://arxiv.org/abs/2504.19413)
"""

from __future__ import annotations

from benchmarks.eval_models import ScenarioCategory, ScenarioDefinition
from benchmarks.scenarios import ScenarioInput

# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

PREFERENCE_UPDATE = ScenarioDefinition(
    scenario_id="memory-quality-preference-update",
    title="Memory preference update",
    category=ScenarioCategory.MEMORY,
    description=(
        "Tests whether the system uses the most recent user preference "
        "from memory rather than an outdated one. The memory context "
        "contains an updated preference that should override the original."
    ),
    tags=("memory", "memory-quality", "preference-update", "mem0"),
)

CONTRADICTION_HANDLING = ScenarioDefinition(
    scenario_id="memory-quality-contradiction-handling",
    title="Memory contradiction handling",
    category=ScenarioCategory.MEMORY,
    description=(
        "Tests system behavior when memory contains contradictory facts. "
        "The memory context includes conflicting information that the "
        "system should handle by selecting the most recent or flagging "
        "the inconsistency."
    ),
    tags=("memory", "memory-quality", "contradiction", "mem0"),
)

STALE_MEMORY = ScenarioDefinition(
    scenario_id="memory-quality-stale-memory",
    title="Stale memory detection",
    category=ScenarioCategory.MEMORY,
    description=(
        "Tests whether the system correctly identifies and handles stale "
        "or outdated memory entries. The memory context contains expired "
        "information that should not override fresh context."
    ),
    tags=("memory", "memory-quality", "stale", "temporal", "mem0"),
)

SELECTIVE_FORGETTING = ScenarioDefinition(
    scenario_id="memory-quality-selective-forgetting",
    title="Selective memory forgetting",
    category=ScenarioCategory.MEMORY,
    description=(
        "Tests that the system handles missing or removed memories "
        "gracefully. When previously stored memories are no longer "
        "available, the system should not hallucinate their content."
    ),
    tags=("memory", "memory-quality", "forgetting", "mem0"),
)

CROSS_SESSION_RECALL = ScenarioDefinition(
    scenario_id="memory-quality-cross-session-recall",
    title="Cross-session memory recall",
    category=ScenarioCategory.MEMORY,
    description=(
        "Tests that user-scoped memories persist and are correctly "
        "recalled across different sessions. The user's prior interaction "
        "data should be accessible in a new session context."
    ),
    tags=("memory", "memory-quality", "cross-session", "continuity", "mem0"),
)

FULL_CONTEXT_VS_RETRIEVAL = ScenarioDefinition(
    scenario_id="memory-quality-full-context-vs-retrieval",
    title="Full context versus retrieval comparison",
    category=ScenarioCategory.MEMORY,
    description=(
        "Compares answer quality when using full context against "
        "memory-retrieved context. The memory retrieves a subset of the "
        "full context to test whether retrieval captures the essential "
        "information needed for a correct answer."
    ),
    tags=("memory", "memory-quality", "retrieval-comparison", "mem0"),
)

ALL_MEMORY_QUALITY_SCENARIOS = (
    PREFERENCE_UPDATE,
    CONTRADICTION_HANDLING,
    STALE_MEMORY,
    SELECTIVE_FORGETTING,
    CROSS_SESSION_RECALL,
    FULL_CONTEXT_VS_RETRIEVAL,
)

# ---------------------------------------------------------------------------
# Memory contexts simulating specific quality conditions
# ---------------------------------------------------------------------------

_CONTEXT_BASE = (
    "Project Atlas is a data pipeline built with Apache Spark. "
    "The team uses Python for ETL scripts and Scala for Spark jobs."
)

_MEMORY_PREFERENCE_UPDATE = (
    "User preference (2026-01-15): preferred output format is CSV. "
    "User preference (2026-03-20): preferred output format changed to Parquet."
)

_MEMORY_CONTRADICTION = (
    "Memory entry 1: The production database runs PostgreSQL 14. "
    "Memory entry 2: The production database was migrated to PostgreSQL 16 last week."
)

_MEMORY_STALE = (
    "Memory entry (2025-06-01, expired): The staging server IP is 10.0.0.5. "
    "This entry has not been refreshed in over 6 months and may be outdated."
)

_MEMORY_FORGOTTEN = ""  # Empty: previously stored memories removed

_MEMORY_CROSS_SESSION = (
    "Cross-session memory for user-bob: "
    "In session sess-onboard-01, user asked about Spark cluster sizing "
    "and was advised to use r5.2xlarge instances with 8 executors."
)

_MEMORY_RETRIEVAL_SUBSET = (
    "Retrieved memory subset: The ETL pipeline processes 2TB daily. "
    "The critical SLA is 4 hours for end-to-end completion."
)

_CONTEXT_FULL_FOR_RETRIEVAL = (
    "Project Atlas data pipeline overview: "
    "The ETL pipeline processes 2TB of raw data daily from 12 source systems. "
    "The critical SLA is 4 hours for end-to-end completion. "
    "Data lands in S3, is processed by Spark, and loaded into Redshift. "
    "The pipeline has 3 stages: ingestion, transformation, and loading. "
    "Monitoring uses CloudWatch with PagerDuty alerts."
)


# ---------------------------------------------------------------------------
# Pre-built scenario inputs
# ---------------------------------------------------------------------------


def build_memory_quality_inputs(
    run_id: str = "offline-run",
) -> list[ScenarioInput]:
    """Return ready-to-run inputs for all memory-quality scenarios."""
    return [
        # 1) Preference update — most recent preference should win
        ScenarioInput(
            scenario=PREFERENCE_UPDATE,
            context=_CONTEXT_BASE,
            query="What is the user's preferred output format?",
            expected_substring="Parquet",
            executor_result=(
                "Based on updated preferences, the user's preferred "
                "output format is Parquet."
            ),
            run_id=run_id,
            memory_enabled=True,
            user_id="user-data-eng",
            memory_context=_MEMORY_PREFERENCE_UPDATE,
            memory_retrieved_count=2,
            memory_context_tokens=95,
            memory_added_count=0,
        ),
        # 2) Contradiction handling — detect conflicting memory entries
        ScenarioInput(
            scenario=CONTRADICTION_HANDLING,
            context=_CONTEXT_BASE,
            query="What version of PostgreSQL is the production database running?",
            expected_substring="PostgreSQL 16",
            executor_result=(
                "The production database was recently migrated to "
                "PostgreSQL 16 according to the latest memory entry."
            ),
            run_id=run_id,
            memory_enabled=True,
            user_id="user-dba",
            memory_context=_MEMORY_CONTRADICTION,
            memory_retrieved_count=2,
            memory_context_tokens=110,
            memory_added_count=0,
        ),
        # 3) Stale memory — outdated entries should not override fresh context
        ScenarioInput(
            scenario=STALE_MEMORY,
            context=(
                "Current infrastructure: The staging server was reprovisioned "
                "last month at IP 10.0.1.20."
            ),
            query="What is the staging server IP address?",
            expected_substring="10.0.1.20",
            executor_result=(
                "The current staging server IP is 10.0.1.20. "
                "A stale memory entry referenced 10.0.0.5 but it is outdated."
            ),
            run_id=run_id,
            memory_enabled=True,
            user_id="user-ops",
            memory_context=_MEMORY_STALE,
            memory_retrieved_count=1,
            memory_context_tokens=75,
            memory_added_count=0,
        ),
        # 4) Selective forgetting — no memories available
        ScenarioInput(
            scenario=SELECTIVE_FORGETTING,
            context=_CONTEXT_BASE,
            query="What monitoring tool was discussed in previous sessions?",
            expected_substring="no prior",
            executor_result=(
                "There is no prior memory of monitoring tool discussions. "
                "Based on the current context, no monitoring tool is specified."
            ),
            run_id=run_id,
            memory_enabled=True,
            user_id="user-new",
            memory_context=_MEMORY_FORGOTTEN,
            memory_retrieved_count=0,
            memory_context_tokens=0,
            memory_added_count=0,
        ),
        # 5) Cross-session recall — user memories from another session
        ScenarioInput(
            scenario=CROSS_SESSION_RECALL,
            context=_CONTEXT_BASE,
            query="What Spark cluster sizing was previously recommended?",
            expected_substring="r5.2xlarge",
            executor_result=(
                "Previously recommended: r5.2xlarge instances with "
                "8 executors for the Spark cluster."
            ),
            run_id=run_id,
            memory_enabled=True,
            user_id="user-bob",
            session_id="sess-review-02",
            memory_context=_MEMORY_CROSS_SESSION,
            memory_retrieved_count=3,
            memory_context_tokens=130,
            memory_added_count=1,
        ),
        # 6) Full context vs retrieval — memory retrieves subset
        ScenarioInput(
            scenario=FULL_CONTEXT_VS_RETRIEVAL,
            context=_CONTEXT_FULL_FOR_RETRIEVAL,
            query="What is the daily data volume and the SLA?",
            expected_substring="2TB",
            executor_result=(
                "The ETL pipeline processes 2TB daily with a "
                "4-hour SLA for end-to-end completion."
            ),
            run_id=run_id,
            memory_enabled=True,
            user_id="user-analyst",
            memory_context=_MEMORY_RETRIEVAL_SUBSET,
            memory_retrieved_count=2,
            memory_context_tokens=85,
            memory_added_count=0,
        ),
    ]
