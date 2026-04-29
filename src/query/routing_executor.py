"""Routing executor that selects between DSPy and legacy-compatible paths."""

from __future__ import annotations

from typing import Any

from src.api.schemas import QueryRequest
from src.query.dspy_executor import DspyQueryExecutor
from src.query.legacy_executor import LegacyRlmQueryExecutor
from src.services.query_service import QueryExecutionResult


class RoutingQueryExecutor:
    """Selects the executor path that can honor a request's public behavior."""

    _DEFAULT_MAX_ITERATIONS = QueryRequest.model_fields["max_iterations"].default

    def __init__(
        self,
        dspy_executor: DspyQueryExecutor | None = None,
        legacy_executor: LegacyRlmQueryExecutor | None = None,
    ) -> None:
        self.dspy_executor = dspy_executor or DspyQueryExecutor()
        self.legacy_executor = legacy_executor or LegacyRlmQueryExecutor()

    async def execute(
        self,
        request: QueryRequest,
        context: str | dict[str, Any] | list[dict[str, Any]],
    ) -> QueryExecutionResult:
        if self._requires_legacy_executor(request):
            return await self.legacy_executor.execute(request, context)
        return await self.dspy_executor.execute(request, context)

    def _requires_legacy_executor(self, request: QueryRequest) -> bool:
        return bool(
            request.fold_enabled
            or request.recursive_model is not None
            or request.max_iterations != self._DEFAULT_MAX_ITERATIONS
            or request.verbose
        )
