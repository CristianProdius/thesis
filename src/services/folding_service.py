"""Service boundary for context folding in query executors."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Protocol

from src.api.schemas import FoldingStats, QueryRequest
from src.folding import ContextFoldingEngine, FoldingConfig
from src.folding.prompts import get_summary_prompt


@dataclass(slots=True)
class FoldedContext:
    """Context prepared for a query executor plus public folding stats."""

    context: str
    stats: FoldingStats | None = None


class FoldingService(Protocol):
    """Boundary consumed by query executors that support context folding."""

    def count_tokens(
        self,
        request: QueryRequest,
        context: str | dict[str, Any] | list[dict[str, Any]],
    ) -> int:
        """Count context tokens according to the folding policy."""

    def should_fold(
        self,
        request: QueryRequest,
        context: str | dict[str, Any] | list[dict[str, Any]],
    ) -> bool:
        """Return whether context exceeds the fold trigger."""

    async def summarize(
        self,
        request: QueryRequest,
        messages: list[dict[str, Any]],
    ) -> str:
        """Run async summarization for a workflow-specific folding prompt."""

    def recover_folded_state(
        self,
        folded_messages: list[dict[str, Any]],
        stats: dict[str, Any],
    ) -> FoldedContext:
        """Convert folded session state into executor-ready context and stats."""

    async def fold_context(
        self,
        request: QueryRequest,
        context: str | dict[str, Any] | list[dict[str, Any]],
    ) -> FoldedContext:
        """Return context suitable for model input and optional folding stats."""


Summarizer = Callable[[list[dict[str, Any]]], Awaitable[str]]


class ContextFoldingService:
    """Adapts ContextFoldingEngine to the public query execution shape."""

    def __init__(self, summarizer: Summarizer | None = None) -> None:
        self._summarizer = summarizer

    async def fold_context(
        self,
        request: QueryRequest,
        context: str | dict[str, Any] | list[dict[str, Any]],
    ) -> FoldedContext:
        """Fold over-threshold context and return DSPy-ready string context."""
        engine = self._build_engine(request)
        messages = self.to_messages(context)

        if not engine.should_fold(messages):
            return FoldedContext(
                context=self._serialize_context(context),
                stats=self._to_public_stats(engine.get_stats()),
            )

        folded_messages = await engine.fold(messages)
        folded_context = folded_messages + self._rolled_back_messages(messages)
        engine.state.current_tokens = engine.count_tokens(folded_context)
        return self.recover_folded_state(folded_context, engine.get_stats())

    def count_tokens(
        self,
        request: QueryRequest,
        context: str | dict[str, Any] | list[dict[str, Any]],
    ) -> int:
        """Count tokens for a request context using the folding engine policy."""
        return self._build_engine(request).count_tokens(self.to_messages(context))

    def should_fold(
        self,
        request: QueryRequest,
        context: str | dict[str, Any] | list[dict[str, Any]],
    ) -> bool:
        """Return whether the request context crosses the folding threshold."""
        return self._build_engine(request).should_fold(self.to_messages(context))

    async def summarize(
        self,
        request: QueryRequest,
        messages: list[dict[str, Any]],
    ) -> str:
        """Run summarization with the workflow-specific handoff prompt appended."""
        prompted_messages = messages + [
            {"role": "user", "content": get_summary_prompt(request.fold_workflow)}
        ]
        if self._summarizer is None:
            raise RuntimeError(
                "Context folding requires an async summarizer for over-threshold context."
            )
        return await self._summarizer(prompted_messages)

    def recover_folded_state(
        self,
        folded_messages: list[dict[str, Any]],
        stats: dict[str, Any],
    ) -> FoldedContext:
        """Recover executor context and public stats from folded session state."""
        return FoldedContext(
            context=self._serialize_context(folded_messages),
            stats=self._to_public_stats(stats),
        )

    def _build_engine(self, request: QueryRequest) -> ContextFoldingEngine:
        async def summarize(messages: list[dict[str, Any]]) -> str:
            return await self.summarize(request, messages)

        return ContextFoldingEngine(
            FoldingConfig(
                max_tokens=request.max_tokens,
                workflow=request.fold_workflow,
            ),
            summarize,
        )

    def to_messages(
        self,
        context: str | dict[str, Any] | list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if isinstance(context, list):
            return context
        if isinstance(context, str):
            return [{"role": "user", "content": context}]
        return [{"role": "user", "content": self._serialize_context(context)}]

    def _rolled_back_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return messages[-2:] if len(messages) > 2 else []

    def _serialize_context(
        self,
        context: str | dict[str, Any] | list[dict[str, Any]],
    ) -> str:
        if isinstance(context, str):
            return context
        return json.dumps(context, indent=2, default=str)

    def _to_public_stats(self, stats: dict[str, Any]) -> FoldingStats:
        return FoldingStats(
            sessions_used=stats.get("sessions_used", 1),
            total_original_tokens=stats.get("total_original_tokens", 0),
            current_tokens=stats.get("current_tokens", 0),
            compression_ratio=stats.get("compression_ratio", 1.0),
            summaries_count=stats.get("summaries_count", 0),
        )
