"""Shared FastAPI dependency wiring."""

from __future__ import annotations

from typing import Annotated, Callable

from fastapi import Depends, Request

from src.config import Settings, settings
from src.memory import MemoryConfig, MemoryManager
from src.query import DspyQueryExecutor, LegacyRlmQueryExecutor, RoutingQueryExecutor
from src.query.dspy_executor import DspyContextSummarizer
from src.services import (
    ContextFoldingService,
    FoldingService,
    MemoryCrudServiceProtocol,
    MemoryService,
    QueryService,
    QueryServiceProtocol,
)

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


def get_memory_config(
    app_settings: Annotated[Settings | None, Depends(get_settings)] = None,
) -> MemoryConfig:
    """Build memory configuration outside API handlers."""
    app_settings = app_settings or get_settings()
    return MemoryConfig(storage_path=app_settings.memory_storage_path)


def get_memory_manager(
    config: Annotated[MemoryConfig | None, Depends(get_memory_config)] = None,
) -> MemoryManager:
    """Get or create the shared memory manager."""
    global _memory_manager
    if config is not None:
        return MemoryManager(config=config)

    if _memory_manager is None:
        _memory_manager = MemoryManager(config=get_memory_config())
    return _memory_manager


def get_memory_service(
    manager: Annotated[MemoryManager | None, Depends(get_memory_manager)] = None,
) -> MemoryCrudServiceProtocol:
    """Get or create the shared memory service."""
    global _memory_service
    if manager is not None:
        return MemoryService(manager=manager)

    if _memory_service is None:
        _memory_service = MemoryService(manager=get_memory_manager())
    return _memory_service


def get_query_memory_service_factory(
    request: Request,
) -> Callable[[], MemoryCrudServiceProtocol]:
    """Build a lazy query memory factory that still honors FastAPI overrides."""
    resolved: MemoryCrudServiceProtocol | None = None

    def resolve() -> MemoryCrudServiceProtocol:
        nonlocal resolved
        if resolved is None:
            resolved = _resolve_query_memory_service(request)
        return resolved

    return resolve


def _resolve_query_memory_service(request: Request) -> MemoryCrudServiceProtocol:
    overrides = request.app.dependency_overrides
    override = overrides.get(get_memory_service)
    if override is not None:
        return override()
    return MemoryService(manager=_resolve_query_memory_manager(request))


def _resolve_query_memory_manager(request: Request) -> MemoryManager:
    overrides = request.app.dependency_overrides
    override = overrides.get(get_memory_manager)
    if override is not None:
        return override()
    return MemoryManager(config=_resolve_query_memory_config(request))


def _resolve_query_memory_config(request: Request) -> MemoryConfig:
    overrides = request.app.dependency_overrides
    override = overrides.get(get_memory_config)
    if override is not None:
        return override()
    return MemoryConfig(storage_path=_resolve_query_settings(request).memory_storage_path)


def _resolve_query_settings(request: Request) -> Settings:
    overrides = request.app.dependency_overrides
    override = overrides.get(get_settings)
    if override is not None:
        return override()
    return get_settings()


def get_folding_service() -> ContextFoldingService:
    """Get or create the shared context folding service."""
    global _folding_service
    if _folding_service is None:
        _folding_service = ContextFoldingService(summarizer=DspyContextSummarizer())
    return _folding_service


def get_dspy_query_executor(
    folding_service: Annotated[FoldingService | None, Depends(get_folding_service)] = None,
) -> DspyQueryExecutor:
    """Get or create the DSPy-first query executor."""
    global _dspy_query_executor
    if folding_service is not None:
        return DspyQueryExecutor(folding_service=folding_service)

    if _dspy_query_executor is None:
        _dspy_query_executor = DspyQueryExecutor(folding_service=get_folding_service())
    return _dspy_query_executor


def get_legacy_query_executor(
    app_settings: Annotated[Settings | None, Depends(get_settings)] = None,
) -> LegacyRlmQueryExecutor:
    """Get or create the legacy-compatible RLM executor."""
    global _legacy_query_executor
    if app_settings is not None:
        return LegacyRlmQueryExecutor(settings=app_settings)

    if _legacy_query_executor is None:
        _legacy_query_executor = LegacyRlmQueryExecutor(settings=get_settings())
    return _legacy_query_executor


def get_query_executor(
    dspy_executor: Annotated[DspyQueryExecutor | None, Depends(get_dspy_query_executor)] = None,
    legacy_executor: Annotated[
        LegacyRlmQueryExecutor | None,
        Depends(get_legacy_query_executor),
    ] = None,
) -> RoutingQueryExecutor:
    """Get or create the routing executor from explicit execution engines."""
    global _query_executor
    if dspy_executor is not None or legacy_executor is not None:
        return RoutingQueryExecutor(
            dspy_executor=dspy_executor or get_dspy_query_executor(),
            legacy_executor=legacy_executor or get_legacy_query_executor(),
        )

    if _query_executor is None:
        _query_executor = RoutingQueryExecutor(
            dspy_executor=get_dspy_query_executor(),
            legacy_executor=get_legacy_query_executor(),
        )
    return _query_executor


def get_query_service(
    query_executor: Annotated[RoutingQueryExecutor | None, Depends(get_query_executor)] = None,
    memory_service_factory: Annotated[
        Callable[[], MemoryCrudServiceProtocol] | None,
        Depends(get_query_memory_service_factory),
    ] = None,
) -> QueryServiceProtocol:
    """Get or create the canonical query service."""
    global _query_service
    if query_executor is not None or memory_service_factory is not None:
        return QueryService(
            executor=query_executor or get_query_executor(),
            memory_service_factory=memory_service_factory,
        )

    if _query_service is None:
        _query_service = QueryService(
            executor=get_query_executor(),
            memory_service_factory=get_memory_service,
        )
    return _query_service
