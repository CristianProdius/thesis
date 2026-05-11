"""Typed domain models for context-governance control."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class GovernanceActionType(str, Enum):
    """Typed control actions available to the governance layer."""

    DIRECT_ANSWER = "direct_answer"
    RETRIEVE_MEMORY = "retrieve_memory"
    FOLD_CONTEXT = "fold_context"
    RECURSE = "recurse"
    ABORT = "abort"


class GovernanceStage(str, Enum):
    """Execution stages tracked by the governance runtime."""

    INITIAL = "initial"
    MEMORY_AUGMENTED = "memory_augmented"
    FOLDED = "folded"
    RECURSIVE = "recursive"
    COMPLETED = "completed"
    ABORTED = "aborted"


@dataclass(frozen=True, slots=True)
class GovernanceState:
    """Typed state used for reflective policy selection."""

    request_id: str
    query: str
    context_kind: str
    context_tokens: int
    fold_token_budget: int
    fold_enabled: bool
    memory_enabled: bool
    recursion_enabled: bool
    recursion_budget: int
    has_user_scope: bool
    has_session_scope: bool
    stage: GovernanceStage


@dataclass(frozen=True, slots=True)
class GovernanceAction:
    """A single typed governance action with explicit parameters."""

    action_type: GovernanceActionType
    rationale: str
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class GovernanceDecision:
    """Primary and supporting actions chosen by the reflective policy."""

    policy_name: str
    primary_action: GovernanceAction
    supporting_actions: list[GovernanceAction] = field(default_factory=list)
    rationale: str = ""
    rejected_actions: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class GovernanceTrace:
    """Trace payload describing governance state transitions."""

    policy_name: str
    actions: list[GovernanceAction] = field(default_factory=list)
    stage_transitions: list[str] = field(default_factory=list)
    rationale: str = ""
