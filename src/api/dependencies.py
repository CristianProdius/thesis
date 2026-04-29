"""Shared FastAPI dependency wiring."""

from __future__ import annotations

from src.config import settings
from src.memory import MemoryConfig, MemoryManager
from src.query import RoutingQueryExecutor
from src.services import MemoryService, QueryService

_memory_manager: MemoryManager | None = None
_memory_service: MemoryService | None = None
_query_service: QueryService | None = None


def get_memory_config() -> MemoryConfig:
    """Build memory configuration outside API handlers."""
    return MemoryConfig(storage_path=settings.memory_storage_path)


def get_memory_manager() -> MemoryManager:
    """Get or create the shared memory manager."""
    global _memory_manager
    if _memory_manager is None:
        _memory_manager = MemoryManager(config=get_memory_config())
    return _memory_manager


def get_memory_service() -> MemoryService:
    """Get or create the shared memory service."""
    global _memory_service
    if _memory_service is None:
        _memory_service = MemoryService(manager=get_memory_manager())
    return _memory_service


def get_query_service() -> QueryService:
    """Get or create the canonical query service."""
    global _query_service
    if _query_service is None:
        _query_service = QueryService(
            executor=RoutingQueryExecutor(),
            memory_service_factory=get_memory_service,
        )
    return _query_service
