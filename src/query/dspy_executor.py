"""DSPy-backed query executor."""

from __future__ import annotations

import json
import time
from typing import Any, Callable

import dspy
from dspy.utils.usage_tracker import track_usage

from src.api.schemas import QueryRequest
from src.services.folding_service import ContextFoldingService, FoldingService
from src.services.query_service import ModelUsage, QueryExecutionResult


class QuerySignature(dspy.Signature):
    """Answer a user query using the supplied context."""

    context: str = dspy.InputField()
    query: str = dspy.InputField()
    answer: str = dspy.OutputField()


class FoldingSummarySignature(dspy.Signature):
    """Summarize context for a continuation session."""

    context: str = dspy.InputField()
    instruction: str = dspy.InputField()
    summary: str = dspy.OutputField()


class DspyContextSummarizer:
    """DSPy-backed summarizer used by the default folding service."""

    def __init__(self, predictor_factory: Callable[[], dspy.Module] | None = None) -> None:
        self._predictor_factory = predictor_factory or self._build_predictor

    async def __call__(self, messages: list[dict[str, Any]]) -> str:
        predictor = self._predictor_factory()
        instruction = str(messages[-1].get("content", "")) if messages else ""
        context = json.dumps(messages[:-1], indent=2, default=str)
        prediction = predictor(context=context, instruction=instruction)
        return str(prediction.summary)

    def _build_predictor(self) -> dspy.Module:
        return dspy.Predict(FoldingSummarySignature)


class DspyQueryExecutor:
    """Canonical DSPy-first executor for query requests."""

    def __init__(
        self,
        lm_factory: Callable[[QueryRequest], dspy.BaseLM] | None = None,
        predictor_factory: Callable[[], dspy.Module] | None = None,
        folding_service: FoldingService | None = None,
    ) -> None:
        self._lm_factory = lm_factory or self._build_lm
        self._predictor_factory = predictor_factory or self._build_predictor
        self._folding_service = folding_service or ContextFoldingService(
            summarizer=DspyContextSummarizer()
        )

    async def execute(
        self,
        request: QueryRequest,
        context: str | dict[str, Any] | list[dict[str, Any]],
    ) -> QueryExecutionResult:
        start = time.perf_counter()
        lm = self._lm_factory(request)
        predictor = self._predictor_factory()
        model_context = self._serialize_context(context)
        folding = None

        with track_usage() as usage_tracker:
            with dspy.context(lm=lm):
                if request.fold_enabled:
                    folded = await self._folding_service.fold_context(request, context)
                    model_context = folded.context
                    folding = folded.stats

                prediction = predictor(
                    context=model_context,
                    query=request.query,
                )

        return QueryExecutionResult(
            result=str(prediction.answer),
            execution_time=time.perf_counter() - start,
            usage=self._build_usage(usage_tracker),
            folding=folding,
        )

    def _build_lm(self, request: QueryRequest) -> dspy.BaseLM:
        return dspy.LM(
            model=self._build_model_name(request),
            temperature=0.0,
        )

    def _build_predictor(self) -> dspy.Module:
        return dspy.Predict(QuerySignature)

    def _build_model_name(self, request: QueryRequest) -> str:
        if "/" in request.model:
            return request.model

        providers = {
            "openai": "openai",
            "anthropic": "anthropic",
            "openrouter": "openrouter",
            "vllm": "openai",
        }
        provider = providers.get(request.backend, request.backend)
        return f"{provider}/{request.model}"

    def _serialize_context(
        self,
        context: str | dict[str, Any] | list[dict[str, Any]],
    ) -> str:
        if isinstance(context, str):
            return context
        return json.dumps(context, indent=2, default=str)

    def _build_usage(self, usage_tracker) -> dict[str, ModelUsage]:
        usage: dict[str, ModelUsage] = {}
        usage_data = usage_tracker.get_total_tokens()
        for model_name, stats in usage_data.items():
            usage[model_name] = ModelUsage(
                total_calls=len(usage_tracker.usage_data.get(model_name, [])),
                total_input_tokens=int(stats.get("prompt_tokens", 0)),
                total_output_tokens=int(stats.get("completion_tokens", 0)),
            )
        return usage
