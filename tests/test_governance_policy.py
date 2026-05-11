"""Tests for reflective governance policy selection."""

from __future__ import annotations

import importlib

import pytest

from src.governance.models import GovernanceActionType, GovernanceStage, GovernanceState


def _load_governance_policy_module():
    try:
        return importlib.import_module("src.governance.policy")
    except ModuleNotFoundError as exc:
        pytest.fail(f"Governance policy module is missing: {exc}")


def _make_state(**overrides) -> GovernanceState:
    base = dict(
        request_id="req-1",
        query="Summarize the deployment target.",
        context_kind="text",
        context_tokens=800,
        fold_token_budget=3000,
        fold_enabled=True,
        memory_enabled=True,
        recursion_enabled=True,
        recursion_budget=4,
        has_user_scope=True,
        has_session_scope=False,
        stage=GovernanceStage.INITIAL,
    )
    base.update(overrides)
    return GovernanceState(**base)


def test_policy_prefers_direct_answer_for_simple_low_token_requests() -> None:
    module = _load_governance_policy_module()
    selector = module.ReflectivePolicySelector()

    decision = selector.select(
        _make_state(context_tokens=300, memory_enabled=False, recursion_budget=1)
    )

    assert decision.primary_action.action_type is GovernanceActionType.DIRECT_ANSWER
    assert decision.supporting_actions == []


def test_policy_adds_memory_retrieval_when_scoped_memory_is_available() -> None:
    module = _load_governance_policy_module()
    selector = module.ReflectivePolicySelector()

    decision = selector.select(_make_state(context_tokens=600, memory_enabled=True))

    assert decision.primary_action.action_type is GovernanceActionType.DIRECT_ANSWER
    assert [a.action_type for a in decision.supporting_actions] == [
        GovernanceActionType.RETRIEVE_MEMORY
    ]


def test_policy_folds_context_when_token_pressure_is_high() -> None:
    module = _load_governance_policy_module()
    selector = module.ReflectivePolicySelector()

    decision = selector.select(_make_state(context_tokens=3200, memory_enabled=False))

    assert decision.primary_action.action_type is GovernanceActionType.DIRECT_ANSWER
    assert [a.action_type for a in decision.supporting_actions] == [
        GovernanceActionType.FOLD_CONTEXT
    ]


def test_policy_uses_request_specific_fold_budget_when_lower_than_default() -> None:
    module = _load_governance_policy_module()
    selector = module.ReflectivePolicySelector()

    decision = selector.select(
        _make_state(
            context_tokens=1200,
            fold_token_budget=1000,
            memory_enabled=False,
        )
    )

    assert decision.primary_action.action_type is GovernanceActionType.DIRECT_ANSWER
    assert [a.action_type for a in decision.supporting_actions] == [
        GovernanceActionType.FOLD_CONTEXT
    ]


def test_policy_chooses_recurse_for_multi_hop_queries_with_budget() -> None:
    module = _load_governance_policy_module()
    selector = module.ReflectivePolicySelector()

    decision = selector.select(
        _make_state(query="Which organization funds the project that Agent X's director oversees?")
    )

    assert decision.primary_action.action_type is GovernanceActionType.RECURSE


def test_policy_combines_memory_and_folding_before_recursive_execution() -> None:
    module = _load_governance_policy_module()
    selector = module.ReflectivePolicySelector()

    decision = selector.select(
        _make_state(
            query="Using the prior preference and the deployment record, determine the correct target.",
            context_tokens=3600,
            memory_enabled=True,
        )
    )

    assert decision.primary_action.action_type is GovernanceActionType.RECURSE
    assert [a.action_type for a in decision.supporting_actions] == [
        GovernanceActionType.RETRIEVE_MEMORY,
        GovernanceActionType.FOLD_CONTEXT,
    ]
