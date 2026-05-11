"""Helpers for surfacing governance evidence in benchmark traces."""

from __future__ import annotations


def append_governance_trace_steps(
    trace_steps: list[str],
    governance: object | None,
) -> None:
    """Append governance evidence to a trace when available."""
    if governance is None:
        return

    policy_name = getattr(governance, "policy_name", None)
    actions = getattr(governance, "actions", None) or []
    stage_transitions = getattr(governance, "stage_transitions", None) or []
    rationale = getattr(governance, "rationale", None)

    if policy_name:
        trace_steps.append(f"Governance policy: {policy_name}")

    action_labels = [
        getattr(action, "action_type", "")
        for action in actions
        if getattr(action, "action_type", "")
    ]
    if action_labels:
        trace_steps.append(f"Governance actions: {' -> '.join(action_labels)}")

    if stage_transitions:
        trace_steps.append(f"Governance stages: {' -> '.join(stage_transitions)}")

    if rationale:
        trace_steps.append(f"Governance rationale: {rationale}")
