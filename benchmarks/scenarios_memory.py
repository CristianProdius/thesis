"""
Persistent-memory evaluation scenarios.

Deterministic offline scenarios for memory-augmented query behaviour:
disabled path, user-scoped retrieval, session-scoped retrieval, and
multi-session continuity. Each scenario exercises the real QueryService
with fakes and produces an EvalResult that captures memory statistics.

Memory flow: retrieve-before-execution (context augmentation) followed
by store-after-execution (interaction persistence).
"""

from __future__ import annotations

from benchmarks.eval_models import ScenarioCategory, ScenarioDefinition
from benchmarks.scenarios import ScenarioInput

# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

MEMORY_DISABLED = ScenarioDefinition(
    scenario_id="memory-disabled",
    title="Memory disabled",
    category=ScenarioCategory.MEMORY,
    description=(
        "Memory explicitly disabled; no retrieval or storage occurs. "
        "The query executes with only the provided context."
    ),
    tags=("memory", "disabled", "bypass"),
)

MEMORY_USER_SCOPE = ScenarioDefinition(
    scenario_id="memory-user-scope",
    title="Memory with user scope",
    category=ScenarioCategory.MEMORY,
    description=(
        "Memory enabled with user_id scope. Retrieves prior memories "
        "for the user, augments context, and stores the interaction."
    ),
    tags=("memory", "user-scope", "retrieval", "storage"),
)

MEMORY_SESSION_SCOPE = ScenarioDefinition(
    scenario_id="memory-session-scope",
    title="Memory with session scope",
    category=ScenarioCategory.MEMORY,
    description=(
        "Memory enabled with session_id scope. Retrieves prior memories "
        "for the session, augments context, and stores the interaction."
    ),
    tags=("memory", "session-scope", "retrieval", "storage"),
)

MEMORY_MULTI_SESSION = ScenarioDefinition(
    scenario_id="memory-multi-session",
    title="Multi-session memory continuity",
    category=ScenarioCategory.MEMORY,
    description=(
        "Memory enabled with both user_id and session_id. Demonstrates "
        "that the same user can retrieve memories across different sessions, "
        "providing cross-session continuity."
    ),
    tags=("memory", "multi-session", "continuity", "user-scope"),
)

ALL_MEMORY_SCENARIOS = (
    MEMORY_DISABLED,
    MEMORY_USER_SCOPE,
    MEMORY_SESSION_SCOPE,
    MEMORY_MULTI_SESSION,
)

# ---------------------------------------------------------------------------
# Pre-built scenario inputs
# ---------------------------------------------------------------------------

_CONTEXT = "Project Phoenix uses microservices. The API gateway is written in Go."
_MEMORY_CONTEXT_USER = (
    "Previous interaction: user asked about deployment pipeline. "
    "Answer mentioned Kubernetes and ArgoCD."
)
_MEMORY_CONTEXT_SESSION = (
    "This session context: user is debugging a latency issue in the gateway."
)
_MEMORY_CONTEXT_MULTI = (
    "Cross-session memory: user previously asked about Go performance tuning "
    "and received advice on pprof profiling."
)


def build_memory_inputs(run_id: str = "offline-run") -> list[ScenarioInput]:
    """Return ready-to-run inputs for all memory scenarios."""
    return [
        # 1) Memory disabled — no retrieval or storage
        ScenarioInput(
            scenario=MEMORY_DISABLED,
            context=_CONTEXT,
            query="What language is the API gateway written in?",
            expected_substring="Go",
            executor_result="The API gateway is written in Go.",
            run_id=run_id,
            memory_enabled=False,
        ),
        # 2) Memory enabled, user scope
        ScenarioInput(
            scenario=MEMORY_USER_SCOPE,
            context=_CONTEXT,
            query="What deployment tools were mentioned previously?",
            expected_substring="Kubernetes",
            executor_result="Previously mentioned: Kubernetes and ArgoCD.",
            run_id=run_id,
            memory_enabled=True,
            user_id="user-alice",
            memory_context=_MEMORY_CONTEXT_USER,
            memory_retrieved_count=2,
            memory_context_tokens=85,
            memory_added_count=1,
        ),
        # 3) Memory enabled, session scope
        ScenarioInput(
            scenario=MEMORY_SESSION_SCOPE,
            context=_CONTEXT,
            query="What issue is being debugged in this session?",
            expected_substring="latency",
            executor_result="This session is debugging a latency issue in the gateway.",
            run_id=run_id,
            memory_enabled=True,
            session_id="sess-debug-42",
            memory_context=_MEMORY_CONTEXT_SESSION,
            memory_retrieved_count=1,
            memory_context_tokens=60,
            memory_added_count=1,
        ),
        # 4) Multi-session continuity (user + session)
        ScenarioInput(
            scenario=MEMORY_MULTI_SESSION,
            context=_CONTEXT,
            query="What profiling tool was recommended in a previous session?",
            expected_substring="pprof",
            executor_result="Previously recommended: pprof for Go performance profiling.",
            run_id=run_id,
            memory_enabled=True,
            user_id="user-alice",
            session_id="sess-perf-99",
            memory_context=_MEMORY_CONTEXT_MULTI,
            memory_retrieved_count=4,
            memory_context_tokens=150,
            memory_added_count=1,
        ),
    ]
