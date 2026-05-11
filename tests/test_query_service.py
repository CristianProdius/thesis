"""Tests for the query service abstraction."""

from __future__ import annotations

import importlib

import pytest

from src.api.schemas import QueryRequest


def _load_query_service_module():
    try:
        return importlib.import_module("src.services.query_service")
    except ModuleNotFoundError as exc:
        pytest.fail(f"Query service module is missing: {exc}")


class StubMemoryManager:
    """Deterministic memory manager for service tests."""

    def __init__(self) -> None:
        self.context_requests: list[dict[str, str | None]] = []
        self.search_requests: list[dict[str, str | None]] = []
        self.add_requests: list[dict[str, object]] = []
        self.context = "Remembered preference: user prefers concise answers."
        self.search_results = [{"id": "mem-1"}, {"id": "mem-2"}]
        self.add_results = [{"id": "mem-new"}]

    def get_context(self, query: str, user_id: str | None = None, session_id: str | None = None) -> str:
        self.context_requests.append(
            {"query": query, "user_id": user_id, "session_id": session_id}
        )
        return self.context

    def search(self, query: str, user_id: str | None = None, session_id: str | None = None):
        self.search_requests.append(
            {"query": query, "user_id": user_id, "session_id": session_id}
        )
        return self.search_results

    def add(
        self,
        messages: list[dict[str, str]],
        query: str,
        user_id: str | None = None,
        session_id: str | None = None,
    ):
        self.add_requests.append(
            {
                "messages": messages,
                "query": query,
                "user_id": user_id,
                "session_id": session_id,
            }
        )
        return self.add_results


class StubMemoryService:
    """Deterministic memory service boundary for query orchestration tests."""

    def __init__(self) -> None:
        self.retrieve_requests: list[dict[str, str | None]] = []
        self.store_requests: list[dict[str, object]] = []
        self.context = "Remembered preference: user prefers concise answers."

    def retrieve_for_query(
        self,
        query: str,
        user_id: str | None,
        session_id: str | None,
    ):
        module = importlib.import_module("src.services.memory_service")
        self.retrieve_requests.append(
            {"query": query, "user_id": user_id, "session_id": session_id}
        )
        return module.RetrievedMemoryContext(
            context=self.context,
            memories_retrieved=2,
            memory_context_tokens=len(self.context) // 4,
        )

    def store_interaction(
        self,
        query: str,
        response: str,
        user_id: str | None,
        session_id: str | None,
    ):
        module = importlib.import_module("src.services.memory_service")
        self.store_requests.append(
            {
                "query": query,
                "response": response,
                "user_id": user_id,
                "session_id": session_id,
            }
        )
        return module.StoredMemoryResult(memories_added=1)


@pytest.mark.asyncio
async def test_query_service_injects_memory_and_preserves_response_shape():
    """The service should orchestrate memory and preserve the API schema."""
    module = _load_query_service_module()

    class StubExecutor:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        async def execute(self, request: QueryRequest, context):
            self.calls.append({"request": request, "context": context})
            return module.QueryExecutionResult(
                result="Paris",
                execution_time=0.25,
                usage={
                    "openai/gpt-4o-mini": module.ModelUsage(
                        total_calls=1,
                        total_input_tokens=12,
                        total_output_tokens=3,
                    )
                },
                folding=None,
            )

    service = module.QueryService(
        executor=StubExecutor(),
        memory_manager=StubMemoryManager(),
    )
    request = QueryRequest(
        context="The capital of France is Paris.",
        query="What is the capital of France?",
        model="gpt-4o-mini",
        fold_enabled=False,
        memory_enabled=True,
        user_id="user-123",
    )

    response = await service.execute(request)

    assert response.result == "Paris"
    assert response.execution_time == 0.25
    assert response.usage.model_usage_summaries["openai/gpt-4o-mini"] == {
        "total_calls": 1,
        "total_input_tokens": 12,
        "total_output_tokens": 3,
    }
    assert response.folding is None
    assert response.memory is not None
    assert response.memory.memories_retrieved == 2
    assert response.memory.memories_added == 1
    assert response.memory.memory_context_tokens == len(
        "Remembered preference: user prefers concise answers."
    ) // 4

    executor = service.executor
    assert len(executor.calls) == 1
    assert executor.calls[0]["context"] == (
        "Remembered preference: user prefers concise answers.\n\n---\n\n"
        "The capital of France is Paris."
    )


@pytest.mark.asyncio
async def test_query_service_uses_memory_service_boundary_before_and_after_execution():
    """Memory retrieval and storage should be explicit calls around executor execution."""
    module = _load_query_service_module()

    class StubExecutor:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        async def execute(self, request: QueryRequest, context):
            self.calls.append({"request": request, "context": context})
            return module.QueryExecutionResult(
                result="Use Python.",
                execution_time=0.1,
                usage={
                    "openai/gpt-4o-mini": module.ModelUsage(
                        total_calls=1,
                        total_input_tokens=10,
                        total_output_tokens=5,
                    )
                },
            )

    memory_service = StubMemoryService()
    executor = StubExecutor()
    service = module.QueryService(executor=executor, memory_service=memory_service)
    request = QueryRequest(
        context={"task": "recommend"},
        query="Which language should I use?",
        memory_enabled=True,
        user_id="user-123",
        session_id="session-abc",
        fold_enabled=False,
    )

    response = await service.execute(request)

    assert executor.calls[0]["context"] == {
        "_memory_context": "Remembered preference: user prefers concise answers.",
        "task": "recommend",
    }
    assert memory_service.retrieve_requests == [
        {
            "query": "Which language should I use?",
            "user_id": "user-123",
            "session_id": "session-abc",
        }
    ]
    assert memory_service.store_requests == [
        {
            "query": "Which language should I use?",
            "response": "Use Python.",
            "user_id": "user-123",
            "session_id": "session-abc",
        }
    ]
    assert response.memory is not None
    assert response.memory.memories_retrieved == 2
    assert response.memory.memories_added == 1


@pytest.mark.asyncio
async def test_query_service_exposes_governance_trace_for_prepared_execution():
    """Governance should explicitly prepare the request/context and expose a trace."""
    module = _load_query_service_module()
    governance_module = importlib.import_module("src.governance.orchestrator")

    class StubExecutor:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        async def execute(self, request: QueryRequest, context):
            self.calls.append({"request": request, "context": context})
            return module.QueryExecutionResult(
                result="Use Parquet for PROD-WEST-3.",
                execution_time=0.3,
                usage={
                    "openai/gpt-4o-mini": module.ModelUsage(
                        total_calls=2,
                        total_input_tokens=24,
                        total_output_tokens=9,
                    )
                },
            )

    memory_service = StubMemoryService()
    executor = StubExecutor()
    service = module.QueryService(
        executor=executor,
        memory_service=memory_service,
        governance_orchestrator=governance_module.GovernanceOrchestrator(),
    )
    request = QueryRequest(
        context="The deployment target is PROD-WEST-3.",
        query="What is the preferred output format for this deployment summary?",
        model="gpt-4o-mini",
        memory_enabled=True,
        user_id="user-123",
    )

    response = await service.execute(request)

    assert "Remembered preference" in executor.calls[0]["context"]
    assert response.governance is not None
    assert response.governance.policy_name == "reflective-rule-v1"
    assert response.governance.actions[0].action_type == "retrieve_memory"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("memory_enabled", "user_id", "session_id"),
    [
        (False, "user-123", "session-abc"),
        (True, None, None),
    ],
)
async def test_query_service_runs_without_memory_when_disabled_or_unscoped(
    memory_enabled: bool,
    user_id: str | None,
    session_id: str | None,
):
    """Query execution should not require memory when disabled or no scope exists."""
    module = _load_query_service_module()

    class StubExecutor:
        def __init__(self) -> None:
            self.contexts: list[object] = []

        async def execute(self, request: QueryRequest, context):
            self.contexts.append(context)
            return module.QueryExecutionResult(
                result="answer",
                execution_time=0.1,
                usage={
                    "openai/gpt-4o-mini": module.ModelUsage(
                        total_calls=1,
                        total_input_tokens=1,
                        total_output_tokens=1,
                    )
                },
            )

    memory_service = StubMemoryService()
    executor = StubExecutor()
    service = module.QueryService(executor=executor, memory_service=memory_service)

    response = await service.execute(
        QueryRequest(
            context="plain context",
            query="question",
            memory_enabled=memory_enabled,
            user_id=user_id,
            session_id=session_id,
            fold_enabled=False,
        )
    )

    assert executor.contexts == ["plain context"]
    assert memory_service.retrieve_requests == []
    assert memory_service.store_requests == []
    assert response.memory is None
