"""FastAPI dependency override regression tests for API wiring."""

from __future__ import annotations

from typing import get_type_hints

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from src.api import dependencies, memory_routes, routes
from src.config import Settings
from src.main import app
from src.memory import MemoryConfig
from src.query import DspyQueryExecutor, LegacyRlmQueryExecutor, RoutingQueryExecutor
from src.services import (
    ContextFoldingService,
    ModelUsage,
    QueryExecutionResult,
    RetrievedMemoryContext,
    StoredMemoryResult,
)


class RecordingQueryExecutor:
    """Deterministic query executor for route-level dependency tests."""

    def __init__(self) -> None:
        self.contexts: list[object] = []

    async def execute(self, request, context):
        self.contexts.append(context)
        return QueryExecutionResult(
            result="query-result",
            execution_time=0.01,
            usage={
                "openai/gpt-4o-mini": ModelUsage(
                    total_calls=1,
                    total_input_tokens=2,
                    total_output_tokens=3,
                )
            },
        )


class RecordingMemoryService:
    """Memory service fake that records query orchestration calls."""

    def __init__(self) -> None:
        self.retrieve_calls: list[dict[str, str | None]] = []
        self.store_calls: list[dict[str, str | None]] = []

    def retrieve_for_query(
        self,
        query: str,
        user_id: str | None,
        session_id: str | None,
    ) -> RetrievedMemoryContext:
        self.retrieve_calls.append(
            {"query": query, "user_id": user_id, "session_id": session_id}
        )
        return RetrievedMemoryContext(
            context="memory context from override",
            memories_retrieved=1,
            memory_context_tokens=4,
        )

    def store_interaction(
        self,
        query: str,
        response: str,
        user_id: str | None,
        session_id: str | None,
    ) -> StoredMemoryResult:
        self.store_calls.append(
            {
                "query": query,
                "response": response,
                "user_id": user_id,
                "session_id": session_id,
            }
        )
        return StoredMemoryResult(memories_added=1)


class RecordingMemoryManager:
    """Memory manager fake used to prove transitive memory DI for query routes."""

    def __init__(self) -> None:
        self.context_calls: list[dict[str, str | None]] = []
        self.search_calls: list[dict[str, str | None]] = []
        self.add_calls: list[dict[str, object]] = []

    def get_context(
        self,
        query: str,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> str:
        self.context_calls.append(
            {"query": query, "user_id": user_id, "session_id": session_id}
        )
        return "manager memory context from override"

    def search(
        self,
        query: str,
        user_id: str | None = None,
        session_id: str | None = None,
        memory_types=None,
        limit=None,
    ) -> list:
        self.search_calls.append(
            {"query": query, "user_id": user_id, "session_id": session_id}
        )
        return [object()]

    def add(
        self,
        messages: list[dict[str, str]],
        query: str | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        extract: bool = True,
    ) -> list:
        self.add_calls.append(
            {
                "messages": messages,
                "query": query,
                "user_id": user_id,
                "session_id": session_id,
                "extract": extract,
            }
        )
        return [object()]


def test_settings_override_flows_to_memory_config_dependency():
    """Overriding settings through FastAPI should affect lower-level memory config wiring."""
    test_app = FastAPI()

    @test_app.get("/memory-config")
    def memory_config_endpoint(config: MemoryConfig = Depends(dependencies.get_memory_config)):
        return {"storage_path": config.storage_path}

    test_app.dependency_overrides[dependencies.get_settings] = lambda: Settings(
        MEMORY_STORAGE_PATH="/tmp/override-memory"
    )

    response = TestClient(test_app).get("/memory-config")

    assert response.status_code == 200
    assert response.json() == {"storage_path": "/tmp/override-memory"}


def test_settings_override_flows_to_legacy_executor_dependency():
    """Overriding settings should affect legacy executor construction."""
    test_app = FastAPI()

    @test_app.get("/legacy-settings")
    def legacy_settings_endpoint(
        executor: LegacyRlmQueryExecutor = Depends(dependencies.get_legacy_query_executor),
    ):
        return {"vllm_base_url": executor._settings.vllm_base_url}

    test_app.dependency_overrides[dependencies.get_settings] = lambda: Settings(
        VLLM_BASE_URL="http://override-vllm"
    )

    response = TestClient(test_app).get("/legacy-settings")

    assert response.status_code == 200
    assert response.json() == {"vllm_base_url": "http://override-vllm"}


def test_folding_service_override_flows_to_dspy_executor_dependency():
    """Overriding folding service should affect DSPy executor wiring through FastAPI DI."""
    test_app = FastAPI()
    folding_service = ContextFoldingService(summarizer=lambda messages: "override-summary")

    @test_app.get("/dspy-folding")
    def dspy_folding_endpoint(
        executor: DspyQueryExecutor = Depends(dependencies.get_dspy_query_executor),
    ):
        return {"uses_override": executor._folding_service is folding_service}

    test_app.dependency_overrides[dependencies.get_folding_service] = lambda: folding_service

    response = TestClient(test_app).get("/dspy-folding")

    assert response.status_code == 200
    assert response.json() == {"uses_override": True}


def test_explicit_dependency_graph_accepts_lower_level_overrides_without_private_globals():
    """Routing and query service dependencies should compose from overridable lower seams."""
    test_app = FastAPI()
    folding_service = ContextFoldingService(summarizer=lambda messages: "override-summary")
    settings = Settings(VLLM_BASE_URL="http://override-vllm")

    @test_app.get("/query-graph")
    def query_graph_endpoint(
        executor: RoutingQueryExecutor = Depends(dependencies.get_query_executor),
    ):
        return {
            "uses_folding_override": executor.dspy_executor._folding_service is folding_service,
            "vllm_base_url": executor.legacy_executor._settings.vllm_base_url,
        }

    test_app.dependency_overrides[dependencies.get_folding_service] = lambda: folding_service
    test_app.dependency_overrides[dependencies.get_settings] = lambda: settings

    response = TestClient(test_app).get("/query-graph")

    assert response.status_code == 200
    assert response.json() == {
        "uses_folding_override": True,
        "vllm_base_url": "http://override-vllm",
    }


def test_memory_enabled_query_uses_overridden_memory_service(monkeypatch):
    """Memory-enabled query requests should receive memory service through FastAPI DI."""
    query_executor = RecordingQueryExecutor()
    memory_service = RecordingMemoryService()

    class FailingMemoryManager:
        def __init__(self, *args, **kwargs) -> None:
            raise AssertionError("real MemoryManager constructed")

    monkeypatch.setattr(dependencies, "MemoryManager", FailingMemoryManager)
    app.dependency_overrides[dependencies.get_query_executor] = lambda: query_executor
    app.dependency_overrides[dependencies.get_memory_service] = lambda: memory_service

    try:
        response = TestClient(app).post(
            "/api/v1/query",
            json={
                "context": "request context",
                "query": "memory-aware query",
                "user_id": "user-123",
                "memory_enabled": True,
                "fold_enabled": False,
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json()["memory"] == {
        "memories_retrieved": 1,
        "memories_added": 1,
        "memory_context_tokens": 4,
    }
    assert memory_service.retrieve_calls == [
        {
            "query": "memory-aware query",
            "user_id": "user-123",
            "session_id": None,
        }
    ]
    assert memory_service.store_calls == [
        {
            "query": "memory-aware query",
            "response": "query-result",
            "user_id": "user-123",
            "session_id": None,
        }
    ]
    assert query_executor.contexts == [
        "memory context from override\n\n---\n\nrequest context"
    ]


def test_memory_disabled_query_does_not_construct_memory_manager(monkeypatch):
    """Memory-disabled query requests should not construct memory dependencies."""
    query_executor = RecordingQueryExecutor()

    class FailingMemoryManager:
        def __init__(self, *args, **kwargs) -> None:
            raise AssertionError("real MemoryManager constructed")

    monkeypatch.setattr(dependencies, "MemoryManager", FailingMemoryManager)
    app.dependency_overrides[dependencies.get_query_executor] = lambda: query_executor

    try:
        response = TestClient(app).post(
            "/api/v1/query",
            json={
                "context": "request context",
                "query": "memory-disabled query",
                "user_id": "user-123",
                "memory_enabled": False,
                "fold_enabled": False,
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json()["memory"] is None
    assert query_executor.contexts == ["request context"]


def test_memory_enabled_query_uses_overridden_memory_manager(monkeypatch):
    """Memory-enabled query requests should honor transitive memory manager overrides."""
    query_executor = RecordingQueryExecutor()
    memory_manager = RecordingMemoryManager()

    class FailingMemoryManager:
        def __init__(self, *args, **kwargs) -> None:
            raise AssertionError("real MemoryManager constructed")

    monkeypatch.setattr(dependencies, "MemoryManager", FailingMemoryManager)
    app.dependency_overrides[dependencies.get_query_executor] = lambda: query_executor
    app.dependency_overrides[dependencies.get_memory_manager] = lambda: memory_manager

    try:
        response = TestClient(app).post(
            "/api/v1/query",
            json={
                "context": "request context",
                "query": "memory-aware query",
                "user_id": "user-123",
                "memory_enabled": True,
                "fold_enabled": False,
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json()["memory"] == {
        "memories_retrieved": 1,
        "memories_added": 1,
        "memory_context_tokens": 9,
    }
    assert memory_manager.context_calls == [
        {
            "query": "memory-aware query",
            "user_id": "user-123",
            "session_id": None,
        }
    ]
    assert memory_manager.search_calls == [
        {
            "query": "memory-aware query",
            "user_id": "user-123",
            "session_id": None,
        }
    ]
    assert memory_manager.add_calls == [
        {
            "messages": [
                {"role": "user", "content": "memory-aware query"},
                {"role": "assistant", "content": "query-result"},
            ],
            "query": "memory-aware query",
            "user_id": "user-123",
            "session_id": None,
            "extract": True,
        }
    ]
    assert query_executor.contexts == [
        "manager memory context from override\n\n---\n\nrequest context"
    ]


def test_query_route_is_typed_against_route_facing_protocol():
    """The query route should depend on a protocol, not the concrete QueryService."""
    annotation = get_type_hints(routes.query)["query_service"]

    assert annotation is dependencies.QueryServiceProtocol


def test_memory_routes_are_typed_against_crud_memory_protocol():
    """Memory routes should depend on a CRUD-capable protocol, not concrete MemoryService."""
    route_handlers = [
        memory_routes.add_memory,
        memory_routes.add_from_messages,
        memory_routes.search_memories,
        memory_routes.get_memory,
        memory_routes.list_memories,
        memory_routes.update_memory,
        memory_routes.delete_memory,
        memory_routes.delete_all_memories,
        memory_routes.get_stats,
        memory_routes.get_user_profile,
        memory_routes.get_memory_context,
    ]

    for handler in route_handlers:
        annotation = get_type_hints(handler)["memory_service"]
        assert annotation is dependencies.MemoryCrudServiceProtocol
