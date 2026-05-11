"""Governance orchestration boundary for query execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.api.schemas import QueryRequest
from src.governance.models import (
    GovernanceAction,
    GovernanceActionType,
    GovernanceStage,
    GovernanceState,
    GovernanceTrace,
)
from src.governance.policy import ReflectivePolicySelector
from src.services.memory_service import RetrievedMemoryContext


@dataclass(frozen=True, slots=True)
class PreparedExecution:
    """Adapted request/context bundle emitted by the governance layer."""

    request: QueryRequest
    context: str | dict[str, Any] | list[dict[str, Any]]
    memory: RetrievedMemoryContext
    decision: Any
    trace: GovernanceTrace


class GovernanceOrchestrator:
    """Build state, select policy, and adapt execution inputs."""

    def __init__(
        self,
        policy_selector: ReflectivePolicySelector | None = None,
    ) -> None:
        self.policy_selector = policy_selector or ReflectivePolicySelector()

    def prepare(
        self,
        request: QueryRequest,
        memory_service: Any | None = None,
    ) -> PreparedExecution:
        state = self._build_state(request)
        decision = self.policy_selector.select(state)
        retrieved_memory = RetrievedMemoryContext(context="", memories_retrieved=0)
        prepared_context = request.context

        if self._supports_action(decision.supporting_actions, GovernanceActionType.RETRIEVE_MEMORY):
            retrieved_memory = self._retrieve_memory(request, memory_service)
            prepared_context = self._merge_memory_context(request.context, retrieved_memory.context)

        adapted_request = request.model_copy(
            update={
                "memory_enabled": self._supports_action(
                    decision.supporting_actions,
                    GovernanceActionType.RETRIEVE_MEMORY,
                ),
                "fold_enabled": self._supports_action(
                    decision.supporting_actions,
                    GovernanceActionType.FOLD_CONTEXT,
                ),
                "recursive_model": (
                    request.recursive_model or request.model
                    if decision.primary_action.action_type is GovernanceActionType.RECURSE
                    else request.recursive_model
                ),
            }
        )

        actions = [*decision.supporting_actions, decision.primary_action]
        trace = GovernanceTrace(
            policy_name=decision.policy_name,
            actions=actions,
            stage_transitions=self._build_stage_transitions(actions),
            rationale=decision.rationale,
        )

        return PreparedExecution(
            request=adapted_request,
            context=prepared_context,
            memory=retrieved_memory,
            decision=decision,
            trace=trace,
        )

    def _build_state(self, request: QueryRequest) -> GovernanceState:
        return GovernanceState(
            request_id=f"{id(request)}",
            query=request.query,
            context_kind=self._context_kind(request.context),
            context_tokens=self._estimate_tokens(request.context),
            fold_token_budget=request.max_tokens,
            fold_enabled=request.fold_enabled,
            memory_enabled=request.memory_enabled,
            recursion_enabled=True,
            recursion_budget=max(request.max_iterations, 1),
            has_user_scope=bool(request.user_id),
            has_session_scope=bool(request.session_id),
            stage=GovernanceStage.INITIAL,
        )

    def _retrieve_memory(
        self,
        request: QueryRequest,
        memory_service: Any | None,
    ) -> RetrievedMemoryContext:
        if memory_service is None:
            return RetrievedMemoryContext(context="", memories_retrieved=0)
        return memory_service.retrieve_for_query(
            query=request.query,
            user_id=request.user_id,
            session_id=request.session_id,
        )

    def _merge_memory_context(
        self,
        context: str | dict[str, Any] | list[dict[str, Any]],
        memory_context: str,
    ) -> str | dict[str, Any] | list[dict[str, Any]]:
        if not memory_context:
            return context
        if isinstance(context, str):
            return f"{memory_context}\n\n---\n\n{context}"
        if isinstance(context, dict):
            return {"_memory_context": memory_context, **context}
        if isinstance(context, list):
            return [{"role": "system", "content": memory_context}] + context
        return context

    def _supports_action(
        self,
        actions: list[GovernanceAction],
        action_type: GovernanceActionType,
    ) -> bool:
        return any(action.action_type is action_type for action in actions)

    def _build_stage_transitions(self, actions: list[GovernanceAction]) -> list[str]:
        transitions = [GovernanceStage.INITIAL.value]
        for action in actions:
            if action.action_type is GovernanceActionType.RETRIEVE_MEMORY:
                transitions.append(GovernanceStage.MEMORY_AUGMENTED.value)
            elif action.action_type is GovernanceActionType.FOLD_CONTEXT:
                transitions.append(GovernanceStage.FOLDED.value)
            elif action.action_type is GovernanceActionType.RECURSE:
                transitions.append(GovernanceStage.RECURSIVE.value)
        transitions.append(GovernanceStage.COMPLETED.value)
        return transitions

    def _context_kind(
        self,
        context: str | dict[str, Any] | list[dict[str, Any]],
    ) -> str:
        if isinstance(context, str):
            return "text"
        if isinstance(context, dict):
            return "mapping"
        return "messages"

    def _estimate_tokens(
        self,
        context: str | dict[str, Any] | list[dict[str, Any]],
    ) -> int:
        return max(1, len(str(context)) // 4)
