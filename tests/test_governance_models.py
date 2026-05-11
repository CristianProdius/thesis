"""Tests for governance domain models."""

from __future__ import annotations

import importlib

import pytest


def _load_governance_models_module():
    try:
        return importlib.import_module("src.governance.models")
    except ModuleNotFoundError as exc:
        pytest.fail(f"Governance models module is missing: {exc}")


def test_governance_action_types_cover_core_control_surface() -> None:
    module = _load_governance_models_module()

    assert module.GovernanceActionType.DIRECT_ANSWER.value == "direct_answer"
    assert module.GovernanceActionType.RETRIEVE_MEMORY.value == "retrieve_memory"
    assert module.GovernanceActionType.FOLD_CONTEXT.value == "fold_context"
    assert module.GovernanceActionType.RECURSE.value == "recurse"
    assert module.GovernanceActionType.ABORT.value == "abort"


def test_governance_state_captures_control_relevant_runtime_facts() -> None:
    module = _load_governance_models_module()

    state = module.GovernanceState(
        request_id="req-1",
        query="Explain the deployment target.",
        context_kind="text",
        context_tokens=2400,
        fold_token_budget=1000,
        fold_enabled=True,
        memory_enabled=True,
        recursion_enabled=True,
        recursion_budget=4,
        has_user_scope=True,
        has_session_scope=False,
        stage=module.GovernanceStage.INITIAL,
    )

    assert state.request_id == "req-1"
    assert state.context_tokens == 2400
    assert state.fold_token_budget == 1000
    assert state.fold_enabled is True
    assert state.memory_enabled is True
    assert state.recursion_enabled is True
    assert state.recursion_budget == 4
    assert state.stage is module.GovernanceStage.INITIAL


def test_governance_decision_exposes_primary_and_supporting_actions() -> None:
    module = _load_governance_models_module()

    retrieve = module.GovernanceAction(
        action_type=module.GovernanceActionType.RETRIEVE_MEMORY,
        rationale="Scoped memory is available and query depends on prior interaction.",
        parameters={"scope": "user"},
    )
    recurse = module.GovernanceAction(
        action_type=module.GovernanceActionType.RECURSE,
        rationale="Multi-hop reasoning exceeds direct path confidence.",
        parameters={"max_depth": 1},
    )
    decision = module.GovernanceDecision(
        policy_name="reflective-rule-v1",
        primary_action=recurse,
        supporting_actions=[retrieve],
        rationale="Retrieve memory first, then recurse on the enriched context.",
        rejected_actions=["direct_answer"],
    )

    assert decision.primary_action.action_type is module.GovernanceActionType.RECURSE
    assert decision.supporting_actions[0].action_type is module.GovernanceActionType.RETRIEVE_MEMORY
    assert decision.policy_name == "reflective-rule-v1"
    assert "direct_answer" in decision.rejected_actions
