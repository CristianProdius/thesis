"""Service boundary for persistent memory orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from src.memory import Memory, MemorySearchResult, MemoryStats, MemoryType


@dataclass(slots=True)
class RetrievedMemoryContext:
    """Memory context prepared for query execution."""

    context: str
    memories_retrieved: int
    memory_context_tokens: int = 0


@dataclass(slots=True)
class StoredMemoryResult:
    """Result of storing memories extracted from an interaction."""

    memories_added: int


class MemoryManagerProtocol(Protocol):
    """Subset of the memory manager API used by the service layer."""

    def add(
        self,
        messages: list[dict[str, str]],
        query: str | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        extract: bool = True,
    ) -> list[Memory]:
        """Extract and store memories from messages."""

    def add_memory(
        self,
        content: str,
        memory_type: MemoryType = MemoryType.FACT,
        user_id: str | None = None,
        session_id: str | None = None,
        importance: float = 0.5,
        metadata: dict[str, Any] | None = None,
    ) -> Memory:
        """Store a memory directly."""

    def search(
        self,
        query: str,
        user_id: str | None = None,
        session_id: str | None = None,
        memory_types: list[MemoryType] | None = None,
        limit: int | None = None,
    ) -> list[MemorySearchResult]:
        """Search scoped memories."""

    def get_context(
        self,
        query: str,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> str:
        """Return formatted memory context."""

    def get(self, memory_id: str) -> Memory | None:
        """Get a memory by ID."""

    def get_all(
        self,
        user_id: str | None = None,
        session_id: str | None = None,
        memory_types: list[MemoryType] | None = None,
        limit: int = 100,
    ) -> list[Memory]:
        """List memories."""

    def update(self, memory: Memory) -> bool:
        """Update a memory."""

    def delete(self, memory_id: str) -> bool:
        """Delete a memory."""

    def delete_all(
        self,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> int:
        """Delete scoped memories."""

    def get_stats(self) -> MemoryStats:
        """Return memory store stats."""

    def get_user_profile(self, user_id: str) -> dict[str, Any]:
        """Return a structured user memory profile."""


class MemoryServiceProtocol(Protocol):
    """Persistent memory boundary consumed by API and query services."""

    def retrieve_for_query(
        self,
        query: str,
        user_id: str | None,
        session_id: str | None,
    ) -> RetrievedMemoryContext:
        """Retrieve scoped memory context before query execution."""

    def store_interaction(
        self,
        query: str,
        response: str,
        user_id: str | None,
        session_id: str | None,
    ) -> StoredMemoryResult:
        """Extract and store memory after query execution."""


class MemoryCrudServiceProtocol(MemoryServiceProtocol, Protocol):
    """CRUD-capable persistent memory boundary consumed by direct memory routes."""

    def add(
        self,
        messages: list[dict[str, str]],
        query: str | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        extract: bool = True,
    ) -> list[Memory]:
        """Extract and store memories from messages."""

    def add_memory(
        self,
        content: str,
        memory_type: MemoryType = MemoryType.FACT,
        user_id: str | None = None,
        session_id: str | None = None,
        importance: float = 0.5,
        metadata: dict[str, Any] | None = None,
    ) -> Memory:
        """Store a memory directly."""

    def search(
        self,
        query: str,
        user_id: str | None = None,
        session_id: str | None = None,
        memory_types: list[MemoryType] | None = None,
        limit: int | None = None,
    ) -> list[MemorySearchResult]:
        """Search scoped memories."""

    def get_context(
        self,
        query: str,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> str:
        """Return formatted memory context."""

    def get(self, memory_id: str) -> Memory | None:
        """Get a memory by ID."""

    def get_all(
        self,
        user_id: str | None = None,
        session_id: str | None = None,
        memory_types: list[MemoryType] | None = None,
        limit: int = 100,
    ) -> list[Memory]:
        """List memories."""

    def update(self, memory: Memory) -> bool:
        """Update a memory."""

    def delete(self, memory_id: str) -> bool:
        """Delete a memory."""

    def delete_all(
        self,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> int:
        """Delete scoped memories."""

    def get_stats(self) -> MemoryStats:
        """Return memory store stats."""

    def get_user_profile(self, user_id: str) -> dict[str, Any]:
        """Return a structured user memory profile."""


class MemoryService:
    """First-class service wrapper around the persistent memory manager."""

    def __init__(self, manager: MemoryManagerProtocol) -> None:
        self.manager = manager

    def retrieve_for_query(
        self,
        query: str,
        user_id: str | None,
        session_id: str | None,
    ) -> RetrievedMemoryContext:
        """Retrieve memory context and stats for prompt injection."""
        context = self.manager.get_context(
            query=query,
            user_id=user_id,
            session_id=session_id,
        )
        if not context:
            return RetrievedMemoryContext(context="", memories_retrieved=0)

        memories = self.manager.search(
            query=query,
            user_id=user_id,
            session_id=session_id,
        )
        return RetrievedMemoryContext(
            context=context,
            memories_retrieved=len(memories),
            memory_context_tokens=len(context) // 4,
        )

    def store_interaction(
        self,
        query: str,
        response: str,
        user_id: str | None,
        session_id: str | None,
    ) -> StoredMemoryResult:
        """Extract and store memories from a completed query interaction."""
        memories = self.manager.add(
            messages=[
                {"role": "user", "content": query},
                {"role": "assistant", "content": response},
            ],
            query=query,
            user_id=user_id,
            session_id=session_id,
        )
        return StoredMemoryResult(memories_added=len(memories))

    def add(
        self,
        messages: list[dict[str, str]],
        query: str | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        extract: bool = True,
    ) -> list[Memory]:
        """Extract and store memories from messages."""
        return self.manager.add(
            messages=messages,
            query=query,
            user_id=user_id,
            session_id=session_id,
            extract=extract,
        )

    def add_memory(
        self,
        content: str,
        memory_type: MemoryType = MemoryType.FACT,
        user_id: str | None = None,
        session_id: str | None = None,
        importance: float = 0.5,
        metadata: dict[str, Any] | None = None,
    ) -> Memory:
        """Store a single memory directly."""
        return self.manager.add_memory(
            content=content,
            memory_type=memory_type,
            user_id=user_id,
            session_id=session_id,
            importance=importance,
            metadata=metadata,
        )

    def search(
        self,
        query: str,
        user_id: str | None = None,
        session_id: str | None = None,
        memory_types: list[MemoryType] | None = None,
        limit: int | None = None,
    ) -> list[MemorySearchResult]:
        """Search scoped memories."""
        return self.manager.search(
            query=query,
            user_id=user_id,
            session_id=session_id,
            memory_types=memory_types,
            limit=limit,
        )

    def get_context(
        self,
        query: str,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> str:
        """Return formatted context for direct API callers."""
        return self.manager.get_context(query=query, user_id=user_id, session_id=session_id)

    def get(self, memory_id: str) -> Memory | None:
        """Get a memory by ID."""
        return self.manager.get(memory_id)

    def get_all(
        self,
        user_id: str | None = None,
        session_id: str | None = None,
        memory_types: list[MemoryType] | None = None,
        limit: int = 100,
    ) -> list[Memory]:
        """List memories."""
        return self.manager.get_all(
            user_id=user_id,
            session_id=session_id,
            memory_types=memory_types,
            limit=limit,
        )

    def update(self, memory: Memory) -> bool:
        """Update a memory."""
        return self.manager.update(memory)

    def delete(self, memory_id: str) -> bool:
        """Delete a memory."""
        return self.manager.delete(memory_id)

    def delete_all(
        self,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> int:
        """Delete scoped memories."""
        return self.manager.delete_all(user_id=user_id, session_id=session_id)

    def get_stats(self) -> MemoryStats:
        """Return memory store stats."""
        return self.manager.get_stats()

    def get_user_profile(self, user_id: str) -> dict[str, Any]:
        """Return a structured user memory profile."""
        return self.manager.get_user_profile(user_id)
