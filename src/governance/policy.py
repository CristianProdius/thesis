"""Rule-based reflective policy selection for governance control."""

from __future__ import annotations

from dataclasses import dataclass

from src.governance.models import (
    GovernanceAction,
    GovernanceActionType,
    GovernanceDecision,
    GovernanceState,
)


@dataclass(slots=True)
class ReflectivePolicySelector:
    """Choose a typed action plan from a typed governance state."""

    policy_name: str = "reflective-rule-v1"
    fold_trigger_tokens: int = 3000

    def select(self, state: GovernanceState) -> GovernanceDecision:
        supporting_actions: list[GovernanceAction] = []
        rejected_actions: list[str] = []

        fold_threshold = max(1, min(self.fold_trigger_tokens, state.fold_token_budget))
        needs_memory = bool(
            state.memory_enabled and (state.has_user_scope or state.has_session_scope)
        )
        needs_fold = bool(state.fold_enabled and state.context_tokens >= fold_threshold)
        needs_recursion = self._needs_recursion(state)

        if needs_memory:
            scope = "user" if state.has_user_scope else "session"
            supporting_actions.append(
                GovernanceAction(
                    action_type=GovernanceActionType.RETRIEVE_MEMORY,
                    rationale="Scoped memory is available and should be retrieved before execution.",
                    parameters={"scope": scope},
                )
            )
        else:
            rejected_actions.append(GovernanceActionType.RETRIEVE_MEMORY.value)

        if needs_fold:
            supporting_actions.append(
                GovernanceAction(
                    action_type=GovernanceActionType.FOLD_CONTEXT,
                    rationale="Context token pressure exceeds the active fold budget.",
                    parameters={
                        "context_tokens": state.context_tokens,
                        "fold_threshold": fold_threshold,
                    },
                )
            )
        else:
            rejected_actions.append(GovernanceActionType.FOLD_CONTEXT.value)

        if needs_recursion:
            primary_action = GovernanceAction(
                action_type=GovernanceActionType.RECURSE,
                rationale="The query shape indicates multi-step reasoning that exceeds the direct path.",
                parameters={"recursion_budget": state.recursion_budget},
            )
            rejected_actions.append(GovernanceActionType.DIRECT_ANSWER.value)
            rationale = self._compose_rationale(
                supporting_actions,
                "Use recursive execution after preparatory governance actions.",
            )
        else:
            primary_action = GovernanceAction(
                action_type=GovernanceActionType.DIRECT_ANSWER,
                rationale="Direct execution is sufficient for the current query and context shape.",
                parameters={},
            )
            rejected_actions.append(GovernanceActionType.RECURSE.value)
            rationale = self._compose_rationale(
                supporting_actions,
                "Direct execution is sufficient after optional preparation.",
            )

        return GovernanceDecision(
            policy_name=self.policy_name,
            primary_action=primary_action,
            supporting_actions=supporting_actions,
            rationale=rationale,
            rejected_actions=rejected_actions,
        )

    def _needs_recursion(self, state: GovernanceState) -> bool:
        if not state.recursion_enabled or state.recursion_budget <= 1:
            return False

        lowered = state.query.lower()
        recursion_signals = (
            "which organization",
            "determine the correct target",
            "prior preference",
            "previously",
            "using the prior",
            "director oversees",
        )
        return any(signal in lowered for signal in recursion_signals)

    def _compose_rationale(
        self,
        supporting_actions: list[GovernanceAction],
        base: str,
    ) -> str:
        if not supporting_actions:
            return base
        steps = ", ".join(action.action_type.value for action in supporting_actions)
        return f"{base} Supporting actions: {steps}."
