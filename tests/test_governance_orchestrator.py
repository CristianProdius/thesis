"""Tests for governance orchestration."""

from __future__ import annotations

import importlib

import pytest

from src.api.schemas import QueryRequest
from src.governance.models import GovernanceActionType


def _load_governance_orchestrator_module():
    try:
        return importlib.import_module("src.governance.orchestrator")
    except ModuleNotFoundError as exc:
        pytest.fail(f"Governance orchestrator module is missing: {exc}")


class StubMemoryService:
    def __init__(self, context: str = "Remembered preference: use Parquet.") -> None:
        self.context = context
        self.calls: list[dict[str, str | None]] = []

    def retrieve_for_query(
        self,
        query: str,
        user_id: str | None,
        session_id: str | None,
    ):
        memory_module = importlib.import_module("src.services.memory_service")
        self.calls.append(
            {"query": query, "user_id": user_id, "session_id": session_id}
        )
        return memory_module.RetrievedMemoryContext(
            context=self.context,
            memories_retrieved=1,
            memory_context_tokens=len(self.context) // 4,
        )


def test_orchestrator_retrieves_memory_and_merges_context_explicitly() -> None:
    module = _load_governance_orchestrator_module()
    orchestrator = module.GovernanceOrchestrator()
    memory_service = StubMemoryService()
    request = QueryRequest(
        context="The deployment target is PROD-WEST-3.",
        query="What is the preferred output format for this deployment summary?",
        model="gpt-4o-mini",
        user_id="user-123",
        memory_enabled=True,
    )

    prepared = orchestrator.prepare(request, memory_service=memory_service)

    assert memory_service.calls == [
        {
            "query": request.query,
            "user_id": "user-123",
            "session_id": None,
        }
    ]
    assert "Remembered preference: use Parquet." in prepared.context
    assert prepared.decision.supporting_actions[0].action_type is GovernanceActionType.RETRIEVE_MEMORY
    assert prepared.memory.memories_retrieved == 1


def test_orchestrator_disables_folding_when_policy_does_not_select_it() -> None:
    module = _load_governance_orchestrator_module()
    orchestrator = module.GovernanceOrchestrator()
    request = QueryRequest(
        context="Short context.",
        query="Summarize the deployment target.",
        model="gpt-4o-mini",
        fold_enabled=True,
    )

    prepared = orchestrator.prepare(request)

    assert prepared.request.fold_enabled is False
    assert prepared.decision.primary_action.action_type is GovernanceActionType.DIRECT_ANSWER


def test_orchestrator_promotes_recursive_policy_into_request_shape() -> None:
    module = _load_governance_orchestrator_module()
    orchestrator = module.GovernanceOrchestrator()
    request = QueryRequest(
        context="Agent X reports to Director Yuri Petrov. Director Yuri Petrov oversees Project Crimson.",
        query="Which organization funds the project that Agent X's director oversees?",
        model="gpt-4o-mini",
        fold_enabled=False,
    )

    prepared = orchestrator.prepare(request)

    assert prepared.decision.primary_action.action_type is GovernanceActionType.RECURSE
    assert prepared.request.recursive_model == "gpt-4o-mini"
    assert prepared.trace.actions[-1].action_type is GovernanceActionType.RECURSE
