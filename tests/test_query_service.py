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
