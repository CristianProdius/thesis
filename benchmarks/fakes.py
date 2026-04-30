"""
Deterministic fakes for offline benchmark evaluation.

These fakes implement the query executor, folding service, and memory service
protocols with configurable, deterministic behavior. They must NEVER be
imported by production API modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.api.schemas import FoldingStats, QueryRequest
from src.services.folding_service import FoldedContext
from src.services.memory_service import RetrievedMemoryContext, StoredMemoryResult
from src.services.query_service import ModelUsage, QueryExecutionResult


# ---------------------------------------------------------------------------
# Query executor fake
# ---------------------------------------------------------------------------


@dataclass
class FakeQueryExecutor:
    """Deterministic query executor for offline benchmarks.

    Returns a fixed result string with configurable usage stats.
    Optionally raises to simulate provider failures.
    """

    result: str = "fake-answer"
    execution_time: float = 0.42
    model_name: str = "fake-model"
    input_tokens: int = 100
    output_tokens: int = 50
    folding_stats: FoldingStats | None = None
    failure: Exception | None = None

    calls: list[dict[str, Any]] = field(default_factory=list)

    async def execute(
        self,
        request: QueryRequest,
        context: str | dict[str, Any] | list[dict[str, Any]],
    ) -> QueryExecutionResult:
        self.calls.append({"request": request, "context": context})
        if self.failure is not None:
            raise self.failure
        return QueryExecutionResult(
            result=self.result,
            execution_time=self.execution_time,
            usage={
                self.model_name: ModelUsage(
                    total_calls=1,
                    total_input_tokens=self.input_tokens,
                    total_output_tokens=self.output_tokens,
                ),
            },
            folding=self.folding_stats,
        )


# ---------------------------------------------------------------------------
# Folding service fake
# ---------------------------------------------------------------------------


@dataclass
class FakeFoldingService:
    """Deterministic folding service for offline benchmarks.

    Simulates folding behavior with configurable stats. When
    ``should_fold_result`` is True, ``fold_context`` returns compressed
    context with the configured stats; otherwise it passes context through.
    """

    should_fold_result: bool = False
    token_count: int = 500
    sessions_used: int = 1
    original_tokens: int = 5000
    current_tokens: int = 2000
    compression_ratio: float = 0.4
    summaries_count: int = 2
    summary_text: str = "[folded summary]"
    failure: Exception | None = None

    calls: list[dict[str, Any]] = field(default_factory=list)

    def count_tokens(
        self,
        request: QueryRequest,
        context: str | dict[str, Any] | list[dict[str, Any]],
    ) -> int:
        return self.token_count

    def should_fold(
        self,
        request: QueryRequest,
        context: str | dict[str, Any] | list[dict[str, Any]],
    ) -> bool:
        return self.should_fold_result

    async def summarize(
        self,
        request: QueryRequest,
        messages: list[dict[str, Any]],
    ) -> str:
        return self.summary_text

    def recover_folded_state(
        self,
        folded_messages: list[dict[str, Any]],
        stats: dict[str, Any],
    ) -> FoldedContext:
        return FoldedContext(
            context=self.summary_text,
            stats=self._build_stats(),
        )

    async def fold_context(
        self,
        request: QueryRequest,
        context: str | dict[str, Any] | list[dict[str, Any]],
    ) -> FoldedContext:
        self.calls.append({"request": request, "context": context})
        if self.failure is not None:
            raise self.failure

        if not self.should_fold_result:
            ctx = context if isinstance(context, str) else str(context)
            return FoldedContext(context=ctx, stats=None)

        return FoldedContext(
            context=self.summary_text,
            stats=self._build_stats(),
        )

    def _build_stats(self) -> FoldingStats:
        return FoldingStats(
            sessions_used=self.sessions_used,
            total_original_tokens=self.original_tokens,
            current_tokens=self.current_tokens,
            compression_ratio=self.compression_ratio,
            summaries_count=self.summaries_count,
        )


# ---------------------------------------------------------------------------
# Memory service fake
# ---------------------------------------------------------------------------


@dataclass
class FakeMemoryService:
    """Deterministic memory service for offline benchmarks.

    Returns configurable retrieval context and stored-memory counts.
    Tracks all calls for assertion in tests.
    """

    context: str = "fake memory context"
    memories_retrieved: int = 3
    memory_context_tokens: int = 120
    memories_added: int = 1
    failure: Exception | None = None

    retrieve_calls: list[dict[str, Any]] = field(default_factory=list)
    store_calls: list[dict[str, Any]] = field(default_factory=list)

    def retrieve_for_query(
        self,
        query: str,
        user_id: str | None,
        session_id: str | None,
    ) -> RetrievedMemoryContext:
        self.retrieve_calls.append(
            {"query": query, "user_id": user_id, "session_id": session_id}
        )
        if self.failure is not None:
            raise self.failure
        return RetrievedMemoryContext(
            context=self.context,
            memories_retrieved=self.memories_retrieved,
            memory_context_tokens=self.memory_context_tokens,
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
        if self.failure is not None:
            raise self.failure
        return StoredMemoryResult(memories_added=self.memories_added)
