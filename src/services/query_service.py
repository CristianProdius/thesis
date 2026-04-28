"""Application service for query execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol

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


class QueryService:
    """Coordinates memory orchestration and query execution."""

    def __init__(
        self,
        executor: QueryExecutor,
        memory_manager: Any | None = None,
        memory_manager_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.executor = executor
        self.memory_manager = memory_manager
        self.memory_manager_factory = memory_manager_factory

    async def execute(self, request: QueryRequest) -> QueryResponse:
        """Run a query through the canonical execution path."""
        memory_context = ""
        memories_retrieved = 0
        memories_added = 0

        if self._should_use_memory(request):
            memory_context, memories_retrieved = self._load_memory_context(request)

        context = self._merge_memory_context(request.context, memory_context)
        execution = await self.executor.execute(request, context)

        memory_stats = None
        if self._should_use_memory(request):
            memories_added = self._store_memories(request, execution.result)
            memory_stats = MemoryStats(
                memories_retrieved=memories_retrieved,
                memories_added=memories_added,
                memory_context_tokens=len(memory_context) // 4,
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

    def _get_memory_manager(self) -> Any | None:
        if self.memory_manager is None and self.memory_manager_factory is not None:
            self.memory_manager = self.memory_manager_factory()
        return self.memory_manager

    def _load_memory_context(self, request: QueryRequest) -> tuple[str, int]:
        memory_manager = self._get_memory_manager()
        if memory_manager is None:
            return "", 0

        memory_context = memory_manager.get_context(
            query=request.query,
            user_id=request.user_id,
            session_id=request.session_id,
        )

        if not memory_context:
            return "", 0

        search_results = memory_manager.search(
            query=request.query,
            user_id=request.user_id,
            session_id=request.session_id,
        )
        return memory_context, len(search_results)

    def _store_memories(self, request: QueryRequest, result: str) -> int:
        memory_manager = self._get_memory_manager()
        if memory_manager is None:
            return 0

        stored = memory_manager.add(
            messages=[
                {"role": "user", "content": request.query},
                {"role": "assistant", "content": result},
            ],
            query=request.query,
            user_id=request.user_id,
            session_id=request.session_id,
        )
        return len(stored)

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
