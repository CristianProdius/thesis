"""Application service for query execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol

from src.services.memory_service import (
    MemoryService,
    MemoryServiceProtocol,
    RetrievedMemoryContext,
    StoredMemoryResult,
)
from src.api.schemas import (
    FoldingStats,
    MemoryStats,
    QueryRequest,
    QueryResponse,
    UsageStats,
)


@dataclass(slots=True)
class ModelUsage:
    """Token and call counts for one model."""

    total_calls: int
    total_input_tokens: int
    total_output_tokens: int

    def to_dict(self) -> dict[str, int]:
        return {
            "total_calls": self.total_calls,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
        }


@dataclass(slots=True)
class QueryExecutionResult:
    """Internal result returned by a query executor."""

    result: str
    execution_time: float
    usage: dict[str, ModelUsage]
    folding: FoldingStats | None = None


class QueryExecutor(Protocol):
    """Internal boundary for query execution engines."""

    async def execute(
        self,
        request: QueryRequest,
        context: str | dict[str, Any] | list[dict[str, Any]],
    ) -> QueryExecutionResult:
        """Execute the query and return structured output."""


class QueryServiceProtocol(Protocol):
    """Route-facing query service boundary."""

    async def execute(self, request: QueryRequest) -> QueryResponse:
        """Run a query and return the public API response."""


class QueryService:
    """Coordinates memory orchestration and query execution."""

    def __init__(
        self,
        executor: QueryExecutor,
        memory_manager: Any | None = None,
        memory_manager_factory: Callable[[], Any] | None = None,
        memory_service: MemoryServiceProtocol | None = None,
        memory_service_factory: Callable[[], MemoryServiceProtocol | None] | None = None,
    ) -> None:
        self.executor = executor
        self.memory_manager = memory_manager
        self.memory_manager_factory = memory_manager_factory
        self.memory_service = memory_service
        self.memory_service_factory = memory_service_factory

    async def execute(self, request: QueryRequest) -> QueryResponse:
        """Run a query through the canonical execution path."""
        retrieved_memory = RetrievedMemoryContext(context="", memories_retrieved=0)

        if self._should_use_memory(request):
            retrieved_memory = self._retrieve_memory_context(request)

        context = self._merge_memory_context(request.context, retrieved_memory.context)
        execution = await self.executor.execute(request, context)

        memory_stats = None
        if self._should_use_memory(request):
            stored_memory = self._store_interaction(request, execution.result)
            memory_stats = MemoryStats(
                memories_retrieved=retrieved_memory.memories_retrieved,
                memories_added=stored_memory.memories_added,
                memory_context_tokens=retrieved_memory.memory_context_tokens,
            )

        return QueryResponse(
            result=execution.result,
            execution_time=execution.execution_time,
            usage=UsageStats(
                model_usage_summaries={
                    model: stats.to_dict() for model, stats in execution.usage.items()
                }
            ),
            folding=execution.folding,
            memory=memory_stats,
        )

    def _should_use_memory(self, request: QueryRequest) -> bool:
        return bool(request.memory_enabled and (request.user_id or request.session_id))

    def _get_memory_service(self) -> MemoryServiceProtocol | None:
        if self.memory_service is not None:
            return self.memory_service

        if self.memory_service_factory is not None:
            self.memory_service = self.memory_service_factory()
            return self.memory_service

        if self.memory_manager is None and self.memory_manager_factory is not None:
            self.memory_manager = self.memory_manager_factory()

        if self.memory_manager is not None:
            self.memory_service = MemoryService(self.memory_manager)
            return self.memory_service

        return None

    def _retrieve_memory_context(self, request: QueryRequest) -> RetrievedMemoryContext:
        memory_service = self._get_memory_service()
        if memory_service is None:
            return RetrievedMemoryContext(context="", memories_retrieved=0)

        return memory_service.retrieve_for_query(
            query=request.query,
            user_id=request.user_id,
            session_id=request.session_id,
        )

    def _store_interaction(self, request: QueryRequest, result: str) -> StoredMemoryResult:
        memory_service = self._get_memory_service()
        if memory_service is None:
            return StoredMemoryResult(memories_added=0)

        return memory_service.store_interaction(
            query=request.query,
            response=result,
            user_id=request.user_id,
            session_id=request.session_id,
        )

    def _merge_memory_context(
        self,
        context: str | dict[str, Any] | list[dict[str, Any]],
        memory_context: str,
    ) -> str | dict[str, Any] | list[dict[str, Any]]:
        if not memory_context:
            return context

        if isinstance(context, str):
            return f"{memory_context}\n\n---\n\n{context}"
        if isinstance(context, dict):
            return {"_memory_context": memory_context, **context}
        if isinstance(context, list):
            return [{"role": "system", "content": memory_context}] + context
        return context
