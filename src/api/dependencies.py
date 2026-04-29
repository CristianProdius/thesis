"""Shared FastAPI dependency wiring."""

from __future__ import annotations

from src.config import Settings, settings
from src.memory import MemoryConfig, MemoryManager
from src.query import DspyQueryExecutor, LegacyRlmQueryExecutor, RoutingQueryExecutor
from src.query.dspy_executor import DspyContextSummarizer
from src.services import ContextFoldingService, MemoryService, QueryService

_folding_service: ContextFoldingService | None = None
_dspy_query_executor: DspyQueryExecutor | None = None
_legacy_query_executor: LegacyRlmQueryExecutor | None = None
_query_executor: RoutingQueryExecutor | None = None
_memory_manager: MemoryManager | None = None
_memory_service: MemoryService | None = None
_query_service: QueryService | None = None


def get_settings() -> Settings:
    """Return application settings through an overridable dependency seam."""
    return settings


def get_memory_config() -> MemoryConfig:
    """Build memory configuration outside API handlers."""
    return MemoryConfig(storage_path=get_settings().memory_storage_path)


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


def get_folding_service() -> ContextFoldingService:
    """Get or create the shared context folding service."""
    global _folding_service
    if _folding_service is None:
        _folding_service = ContextFoldingService(summarizer=DspyContextSummarizer())
    return _folding_service


def get_dspy_query_executor() -> DspyQueryExecutor:
    """Get or create the DSPy-first query executor."""
    global _dspy_query_executor
    if _dspy_query_executor is None:
        _dspy_query_executor = DspyQueryExecutor(folding_service=get_folding_service())
    return _dspy_query_executor


def get_legacy_query_executor() -> LegacyRlmQueryExecutor:
    """Get or create the legacy-compatible RLM executor."""
    global _legacy_query_executor
    if _legacy_query_executor is None:
        _legacy_query_executor = LegacyRlmQueryExecutor(settings=get_settings())
    return _legacy_query_executor


def get_query_executor() -> RoutingQueryExecutor:
    """Get or create the routing executor from explicit execution engines."""
    global _query_executor
    if _query_executor is None:
        _query_executor = RoutingQueryExecutor(
            dspy_executor=get_dspy_query_executor(),
            legacy_executor=get_legacy_query_executor(),
        )
    return _query_executor


def get_query_service() -> QueryService:
    """Get or create the canonical query service."""
    global _query_service
    if _query_service is None:
        _query_service = QueryService(
            executor=get_query_executor(),
            memory_service_factory=get_memory_service,
        )
    return _query_service
