"""Direct memory endpoint tests."""

from __future__ import annotations

import importlib

import pytest
from fastapi.testclient import TestClient

from src.main import app
from src.memory import Memory, MemoryLevel, MemorySearchResult, MemoryStats, MemoryType


def _load_dependencies_module():
    try:
        return importlib.import_module("src.api.dependencies")
    except ModuleNotFoundError as exc:
        pytest.fail(f"API dependency module is missing: {exc}")


class FakeMemoryService:
    """In-memory fake for dependency-overridden direct memory routes."""

    def __init__(self) -> None:
        self.add_memory_calls: list[dict[str, object]] = []
        self.search_calls: list[dict[str, object]] = []
        self.context_calls: list[dict[str, object]] = []
        self.memories: dict[str, Memory] = {}

    def add_memory(
        self,
        content: str,
        memory_type: MemoryType = MemoryType.FACT,
        user_id: str | None = None,
        session_id: str | None = None,
        importance: float = 0.5,
        metadata: dict[str, object] | None = None,
    ) -> Memory:
        self.add_memory_calls.append(
            {
                "content": content,
                "memory_type": memory_type,
                "user_id": user_id,
                "session_id": session_id,
                "importance": importance,
                "metadata": metadata,
            }
        )
        memory = Memory(
            id="mem-1",
            content=content,
            memory_type=memory_type,
            level=MemoryLevel.USER if user_id else MemoryLevel.SESSION,
            user_id=user_id,
            session_id=session_id,
            importance=importance,
            metadata=metadata or {},
        )
        self.memories[memory.id] = memory
        return memory

    def search(
        self,
        query: str,
        user_id: str | None = None,
        session_id: str | None = None,
        memory_types: list[MemoryType] | None = None,
        limit: int | None = None,
    ) -> list[MemorySearchResult]:
        self.search_calls.append(
            {
                "query": query,
                "user_id": user_id,
                "session_id": session_id,
                "memory_types": memory_types,
                "limit": limit,
            }
        )
        memory = Memory(
            id="mem-search",
            content="Use Python for backend services.",
            memory_type=MemoryType.PREFERENCE,
            level=MemoryLevel.USER,
            user_id=user_id,
            session_id=session_id,
        )
        return [MemorySearchResult(memory=memory, relevance_score=0.91)]

    def get_context(
        self,
        query: str,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> str:
        self.context_calls.append(
            {"query": query, "user_id": user_id, "session_id": session_id}
        )
        return "Relevant memory context"

    def get_stats(self) -> MemoryStats:
        return MemoryStats(total_memories=len(self.memories), total_users=1)


def test_direct_memory_endpoints_use_overridable_dependency_independent_of_query_route():
    """Direct memory routes should work without constructing query endpoint dependencies."""
    dependencies = _load_dependencies_module()
    fake_service = FakeMemoryService()
    client = TestClient(app)
    app.dependency_overrides[dependencies.get_memory_service] = lambda: fake_service
    try:
        response = client.post(
            "/api/memory/add",
            json={
                "content": "User prefers Python.",
                "memory_type": "preference",
                "user_id": "user-123",
                "session_id": "session-abc",
                "importance": 0.8,
                "metadata": {"source": "test"},
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json()["content"] == "User prefers Python."
    assert response.json()["memory_type"] == "preference"
    assert fake_service.add_memory_calls == [
        {
            "content": "User prefers Python.",
            "memory_type": MemoryType.PREFERENCE,
            "user_id": "user-123",
            "session_id": "session-abc",
            "importance": 0.8,
            "metadata": {"source": "test"},
        }
    ]


def test_direct_memory_search_and_context_pass_user_session_scope_through_dependency():
    """Search and context endpoints should preserve user/session scoping."""
    dependencies = _load_dependencies_module()
    fake_service = FakeMemoryService()
    client = TestClient(app)
    app.dependency_overrides[dependencies.get_memory_service] = lambda: fake_service
    try:
        search_response = client.post(
            "/api/memory/search",
            json={
                "query": "backend language",
                "user_id": "user-123",
                "session_id": "session-abc",
                "memory_types": ["preference"],
                "limit": 5,
            },
        )
        context_response = client.get(
            "/api/memory/context",
            params={
                "query": "backend language",
                "user_id": "user-123",
                "session_id": "session-abc",
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert search_response.status_code == 200
    assert search_response.json()[0]["relevance_score"] == 0.91
    assert context_response.status_code == 200
    assert context_response.json() == {"context": "Relevant memory context"}
    assert fake_service.search_calls == [
        {
            "query": "backend language",
            "user_id": "user-123",
            "session_id": "session-abc",
            "memory_types": [MemoryType.PREFERENCE],
            "limit": 5,
        }
    ]
    assert fake_service.context_calls == [
        {
            "query": "backend language",
            "user_id": "user-123",
            "session_id": "session-abc",
        }
    ]
