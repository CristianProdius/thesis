"""Legacy-compatible RLM executor for feature-complete query execution."""

from __future__ import annotations

import asyncio
from typing import Any, Callable

from src.api.schemas import FoldingStats, QueryRequest
from src.config import settings as app_settings
from src.folding import FoldingConfig
from src.rlm import RLM
from src.services.query_service import ModelUsage, QueryExecutionResult


class LegacyRlmQueryExecutor:
    """Compatibility executor that preserves the pre-existing RLM behavior."""

    def __init__(
        self,
        rlm_factory: Callable[..., Any] | None = None,
        settings: Any | None = None,
    ) -> None:
        self._rlm_factory = rlm_factory or RLM
        self._settings = settings or app_settings

    async def execute(
        self,
        request: QueryRequest,
        context: str | dict[str, Any] | list[dict[str, Any]],
    ) -> QueryExecutionResult:
        backend_kwargs = self._build_backend_kwargs(request.backend, request.model)

        other_backends = None
        other_backend_kwargs = None
        if request.recursive_model:
            other_backends = [request.backend]
            other_backend_kwargs = [
                self._build_backend_kwargs(request.backend, request.recursive_model)
            ]

        fold_config = None
        if request.fold_enabled:
            fold_config = FoldingConfig(
                max_tokens=request.max_tokens,
                workflow=request.fold_workflow,
            )

        rlm = self._rlm_factory(
            backend=request.backend,
            backend_kwargs=backend_kwargs,
            fold_enabled=request.fold_enabled,
            fold_config=fold_config,
            max_iterations=request.max_iterations,
            other_backends=other_backends,
            other_backend_kwargs=other_backend_kwargs,
            verbose=request.verbose,
        )

        # The legacy RLM path uses synchronous completion internals that may
        # call asyncio.run() during folding. Offload it to a worker thread so
        # the async service path can invoke folding safely.
        result = await asyncio.to_thread(
            rlm.completion,
            prompt=context,
            root_prompt=request.query,
        )

        usage = {
            model_name: ModelUsage(
                total_calls=stats.total_calls,
                total_input_tokens=stats.total_input_tokens,
                total_output_tokens=stats.total_output_tokens,
            )
            for model_name, stats in result.usage_summary.model_usage_summaries.items()
        }

        folding = None
        if request.fold_enabled:
            fold_data = rlm.get_folding_stats()
            if fold_data:
                folding = FoldingStats(
                    sessions_used=fold_data.get("sessions_used", 1),
                    total_original_tokens=fold_data.get("total_original_tokens", 0),
                    current_tokens=fold_data.get("current_tokens", 0),
                    compression_ratio=fold_data.get("compression_ratio", 1.0),
                    summaries_count=fold_data.get("summaries_count", 0),
                )

        return QueryExecutionResult(
            result=result.response,
            execution_time=result.execution_time,
            usage=usage,
            folding=folding,
        )

    def _normalize_model_name(self, backend: str, model_name: str) -> str:
        """Convert DSPy-style IDs only for backends that expect provider-native names."""
        if backend == "openrouter" or "/" not in model_name:
            return model_name
        return model_name.split("/", 1)[1]

    def _build_backend_kwargs(self, backend: str, model_name: str) -> dict[str, str]:
        """Build backend kwargs for the legacy path using app configuration."""
        backend_kwargs = {"model_name": self._normalize_model_name(backend, model_name)}
        if backend == "vllm":
            if not self._settings.vllm_base_url:
                raise ValueError("VLLM_BASE_URL must be set for legacy vllm routing")
            backend_kwargs["base_url"] = self._settings.vllm_base_url
        return backend_kwargs
