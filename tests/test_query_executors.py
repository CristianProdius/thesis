"""Tests for query executor routing and compatibility behavior."""

from __future__ import annotations

import asyncio
import importlib
from types import SimpleNamespace

import pytest

from src.api.schemas import FoldingStats, QueryRequest
from src.services import ModelUsage, QueryExecutionResult
from src.query.dspy_executor import DspyQueryExecutor


def _load_query_module():
    try:
        return importlib.import_module("src.query")
    except ModuleNotFoundError as exc:
        pytest.fail(f"Query module is missing: {exc}")


@pytest.mark.asyncio
async def test_dspy_executor_folds_context_when_request_enables_folding():
    """DSPy execution should consume folded context and expose folding stats."""
    folded_stats = FoldingStats(
        sessions_used=2,
        total_original_tokens=3000,
        current_tokens=900,
        compression_ratio=3.33,
        summaries_count=1,
    )

    class StubFoldingService:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        async def fold_context(self, request: QueryRequest, context):
            self.calls.append({"request": request, "context": context})
            return SimpleNamespace(context="folded context", stats=folded_stats)

    class StubPredictor:
        def __init__(self) -> None:
            self.calls: list[dict[str, str]] = []

        def __call__(self, *, context: str, query: str):
            self.calls.append({"context": context, "query": query})
            return SimpleNamespace(answer="folded answer")

    folding_service = StubFoldingService()
    predictor = StubPredictor()
    executor = DspyQueryExecutor(
        lm_factory=lambda request: object(),
        predictor_factory=lambda: predictor,
        folding_service=folding_service,
    )
    request = QueryRequest(
        context="original context",
        query="query",
        fold_enabled=True,
    )

    result = await executor.execute(request, request.context)

    assert result.result == "folded answer"
    assert result.folding == folded_stats
    assert folding_service.calls == [{"request": request, "context": "original context"}]
    assert predictor.calls == [{"context": "folded context", "query": "query"}]


@pytest.mark.asyncio
async def test_dspy_executor_skips_folding_service_when_request_disables_folding():
    """DSPy execution should not touch the folding boundary for disabled folding."""

    class StubFoldingService:
        async def fold_context(self, request: QueryRequest, context):
            raise AssertionError("fold_context should not be called")

    class StubPredictor:
        def __init__(self) -> None:
            self.calls: list[dict[str, str]] = []

        def __call__(self, *, context: str, query: str):
            self.calls.append({"context": context, "query": query})
            return SimpleNamespace(answer="plain answer")

    predictor = StubPredictor()
    executor = DspyQueryExecutor(
        lm_factory=lambda request: object(),
        predictor_factory=lambda: predictor,
        folding_service=StubFoldingService(),
    )
    request = QueryRequest(
        context={"key": "value"},
        query="query",
        fold_enabled=False,
    )

    result = await executor.execute(request, request.context)

    assert result.result == "plain answer"
    assert result.folding is None
    assert predictor.calls == [{"context": '{\n  "key": "value"\n}', "query": "query"}]


def test_dspy_executor_default_folding_service_uses_model_backed_summarizer():
    """Default fold-enabled DSPy routing must not use the lossy local fallback."""
    executor = DspyQueryExecutor(
        lm_factory=lambda request: object(),
        predictor_factory=lambda: object(),
    )

    summarizer = executor._folding_service._summarizer

    assert "_summarize_locally" not in getattr(summarizer, "__qualname__", "")
    assert "Dspy" in type(summarizer).__name__


@pytest.mark.asyncio
async def test_routing_executor_routes_simple_fold_enabled_requests_to_dspy_executor():
    """Simple fold-enabled requests should use DSPy folding, not legacy routing."""
    module = _load_query_module()

    class StubExecutor:
        def __init__(self, name: str) -> None:
            self.name = name
            self.calls: list[dict[str, object]] = []

        async def execute(self, request: QueryRequest, context):
            self.calls.append({"request": request, "context": context})
            return QueryExecutionResult(
                result=f"{self.name}-result",
                execution_time=0.2,
                usage={
                    self.name: ModelUsage(
                        total_calls=1,
                        total_input_tokens=5,
                        total_output_tokens=7,
                    )
                },
                folding=FoldingStats(
                    sessions_used=2,
                    total_original_tokens=4000,
                    current_tokens=1000,
                    compression_ratio=4.0,
                    summaries_count=1,
                ) if self.name == "dspy" else None,
            )

    dspy_executor = StubExecutor("dspy")
    legacy_executor = StubExecutor("legacy")
    executor = module.RoutingQueryExecutor(
        dspy_executor=dspy_executor,
        legacy_executor=legacy_executor,
    )
    request = QueryRequest(
        context="context",
        query="query",
        fold_enabled=True,
    )

    result = await executor.execute(request, request.context)

    assert result.result == "dspy-result"
    assert result.folding is not None
    assert len(dspy_executor.calls) == 1
    assert len(legacy_executor.calls) == 0


@pytest.mark.asyncio
async def test_routing_executor_routes_simple_nonfolding_requests_to_dspy_executor():
    """Simple requests should stay on the DSPy-first path."""
    module = _load_query_module()

    class StubExecutor:
        def __init__(self, name: str) -> None:
            self.name = name
            self.calls: list[dict[str, object]] = []

        async def execute(self, request: QueryRequest, context):
            self.calls.append({"request": request, "context": context})
            return QueryExecutionResult(
                result=f"{self.name}-result",
                execution_time=0.1,
                usage={
                    self.name: ModelUsage(
                        total_calls=1,
                        total_input_tokens=2,
                        total_output_tokens=3,
                    )
                },
            )

    dspy_executor = StubExecutor("dspy")
    legacy_executor = StubExecutor("legacy")
    executor = module.RoutingQueryExecutor(
        dspy_executor=dspy_executor,
        legacy_executor=legacy_executor,
    )
    request = QueryRequest(
        context="context",
        query="query",
        fold_enabled=False,
    )

    result = await executor.execute(request, request.context)

    assert result.result == "dspy-result"
    assert len(dspy_executor.calls) == 1
    assert len(legacy_executor.calls) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_kwargs", "label"),
    [
        ({"recursive_model": "gpt-4o-mini"}, "recursive_model"),
        ({"max_iterations": 7, "fold_enabled": False}, "max_iterations"),
        ({"verbose": True, "fold_enabled": False}, "verbose"),
    ],
)
async def test_routing_executor_routes_unsupported_dspy_knobs_to_legacy_executor(
    request_kwargs,
    label,
):
    """Unsupported DSPy features should be routed, not silently ignored."""
    module = _load_query_module()

    class StubExecutor:
        def __init__(self, name: str) -> None:
            self.name = name
            self.calls: list[dict[str, object]] = []

        async def execute(self, request: QueryRequest, context):
            self.calls.append({"request": request, "context": context})
            return QueryExecutionResult(
                result=f"{self.name}-{label}",
                execution_time=0.1,
                usage={
                    self.name: ModelUsage(
                        total_calls=1,
                        total_input_tokens=1,
                        total_output_tokens=1,
                    )
                },
            )

    dspy_executor = StubExecutor("dspy")
    legacy_executor = StubExecutor("legacy")
    executor = module.RoutingQueryExecutor(
        dspy_executor=dspy_executor,
        legacy_executor=legacy_executor,
    )
    request = QueryRequest(
        context="context",
        query="query",
        **request_kwargs,
    )

    result = await executor.execute(request, request.context)

    assert result.result == f"legacy-{label}"
    assert len(dspy_executor.calls) == 0
    assert len(legacy_executor.calls) == 1


@pytest.mark.asyncio
async def test_legacy_executor_preserves_folding_and_tuning_inputs():
    """The legacy-compatible executor should honor pre-existing request knobs."""
    module = _load_query_module()

    class StubRlmInstance:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            self.completion_calls: list[dict[str, object]] = []

        def completion(self, prompt, root_prompt):
            self.completion_calls.append({"prompt": prompt, "root_prompt": root_prompt})
            return SimpleNamespace(
                response="legacy-answer",
                execution_time=0.4,
                usage_summary=SimpleNamespace(
                    model_usage_summaries={
                        "gpt-4o-mini": SimpleNamespace(
                            total_calls=2,
                            total_input_tokens=30,
                            total_output_tokens=12,
                        )
                    }
                ),
            )

        def get_folding_stats(self):
            return {
                "sessions_used": 3,
                "total_original_tokens": 9000,
                "current_tokens": 2000,
                "compression_ratio": 4.5,
                "summaries_count": 2,
            }

    created_instances: list[StubRlmInstance] = []

    def rlm_factory(**kwargs):
        instance = StubRlmInstance(**kwargs)
        created_instances.append(instance)
        return instance

    executor = module.LegacyRlmQueryExecutor(rlm_factory=rlm_factory)
    request = QueryRequest(
        context="context",
        query="query",
        model="gpt-4o-mini",
        recursive_model="gpt-4o-mini",
        fold_enabled=True,
        fold_workflow="code",
        max_iterations=7,
        max_tokens=2048,
        verbose=True,
    )

    result = await executor.execute(request, request.context)

    assert result.result == "legacy-answer"
    assert result.folding is not None
    assert result.folding.summaries_count == 2
    assert result.usage["gpt-4o-mini"].total_calls == 2

    instance = created_instances[0]
    assert instance.kwargs["max_iterations"] == 7
    assert instance.kwargs["verbose"] is True
    assert instance.kwargs["other_backend_kwargs"] == [{"model_name": "gpt-4o-mini"}]
    assert instance.kwargs["fold_config"].max_tokens == 2048
    assert instance.kwargs["fold_config"].workflow == "code"


@pytest.mark.asyncio
async def test_legacy_executor_normalizes_provider_prefixed_model_ids():
    """Slash-form model IDs should be normalized before reaching the legacy RLM path."""
    module = _load_query_module()

    class StubRlmInstance:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def completion(self, prompt, root_prompt):
            return SimpleNamespace(
                response="legacy-answer",
                execution_time=0.1,
                usage_summary=SimpleNamespace(
                    model_usage_summaries={
                        "gpt-4o-mini": SimpleNamespace(
                            total_calls=1,
                            total_input_tokens=5,
                            total_output_tokens=2,
                        )
                    }
                ),
            )

        def get_folding_stats(self):
            return None

    created_instances: list[StubRlmInstance] = []

    def rlm_factory(**kwargs):
        instance = StubRlmInstance(**kwargs)
        created_instances.append(instance)
        return instance

    executor = module.LegacyRlmQueryExecutor(rlm_factory=rlm_factory)
    request = QueryRequest(
        context="context",
        query="query",
        model="openai/gpt-4o-mini",
        recursive_model="openai/gpt-4o-mini",
        fold_enabled=False,
    )

    await executor.execute(request, request.context)

    instance = created_instances[0]
    assert instance.kwargs["backend_kwargs"] == {"model_name": "gpt-4o-mini"}
    assert instance.kwargs["other_backend_kwargs"] == [{"model_name": "gpt-4o-mini"}]


@pytest.mark.asyncio
async def test_legacy_executor_preserves_provider_prefixed_model_ids_for_openrouter():
    """OpenRouter legacy requests should keep slash-form model IDs intact."""
    module = _load_query_module()

    class StubRlmInstance:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def completion(self, prompt, root_prompt):
            return SimpleNamespace(
                response="legacy-answer",
                execution_time=0.1,
                usage_summary=SimpleNamespace(
                    model_usage_summaries={
                        "openai/gpt-4o-mini": SimpleNamespace(
                            total_calls=1,
                            total_input_tokens=5,
                            total_output_tokens=2,
                        )
                    }
                ),
            )

        def get_folding_stats(self):
            return None

    created_instances: list[StubRlmInstance] = []

    def rlm_factory(**kwargs):
        instance = StubRlmInstance(**kwargs)
        created_instances.append(instance)
        return instance

    executor = module.LegacyRlmQueryExecutor(rlm_factory=rlm_factory)
    request = QueryRequest(
        context="context",
        query="query",
        backend="openrouter",
        model="openai/gpt-4o-mini",
        recursive_model="openai/gpt-4o-mini",
        fold_enabled=False,
    )

    await executor.execute(request, request.context)

    instance = created_instances[0]
    assert instance.kwargs["backend_kwargs"] == {"model_name": "openai/gpt-4o-mini"}
    assert instance.kwargs["other_backend_kwargs"] == [{"model_name": "openai/gpt-4o-mini"}]


@pytest.mark.asyncio
async def test_legacy_executor_includes_configured_vllm_base_url():
    """Legacy vLLM requests should receive a configured base URL in backend kwargs."""
    module = _load_query_module()

    class StubRlmInstance:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def completion(self, prompt, root_prompt):
            return SimpleNamespace(
                response="legacy-answer",
                execution_time=0.1,
                usage_summary=SimpleNamespace(
                    model_usage_summaries={
                        "gpt-4o-mini": SimpleNamespace(
                            total_calls=1,
                            total_input_tokens=5,
                            total_output_tokens=2,
                        )
                    }
                ),
            )

        def get_folding_stats(self):
            return None

    created_instances: list[StubRlmInstance] = []

    def rlm_factory(**kwargs):
        instance = StubRlmInstance(**kwargs)
        created_instances.append(instance)
        return instance

    executor = module.LegacyRlmQueryExecutor(
        rlm_factory=rlm_factory,
        settings=SimpleNamespace(vllm_base_url="http://127.0.0.1:8001/v1"),
    )
    request = QueryRequest(
        context="context",
        query="query",
        backend="vllm",
        model="openai/gpt-4o-mini",
        recursive_model="openai/gpt-4o-mini",
        fold_enabled=False,
    )

    await executor.execute(request, request.context)

    instance = created_instances[0]
    assert instance.kwargs["backend_kwargs"] == {
        "model_name": "gpt-4o-mini",
        "base_url": "http://127.0.0.1:8001/v1",
    }
    assert instance.kwargs["other_backend_kwargs"] == [
        {
            "model_name": "gpt-4o-mini",
            "base_url": "http://127.0.0.1:8001/v1",
        }
    ]


@pytest.mark.asyncio
async def test_legacy_executor_requires_explicit_vllm_base_url():
    """Legacy vLLM requests should fail clearly when no base URL is configured."""
    module = _load_query_module()

    executor = module.LegacyRlmQueryExecutor(
        rlm_factory=lambda **kwargs: None,
        settings=SimpleNamespace(vllm_base_url=None),
    )
    request = QueryRequest(
        context="context",
        query="query",
        backend="vllm",
        model="openai/gpt-4o-mini",
        fold_enabled=False,
    )

    with pytest.raises(ValueError, match="VLLM_BASE_URL must be set for legacy vllm routing"):
        await executor.execute(request, request.context)


@pytest.mark.asyncio
async def test_legacy_executor_offloads_legacy_completion_for_folding():
    """Legacy folding should remain callable from the async service path."""
    module = _load_query_module()

    class StubRlmInstance:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def completion(self, prompt, root_prompt):
            async def _fold_stub() -> None:
                return None

            asyncio.run(_fold_stub())
            return SimpleNamespace(
                response="legacy-answer",
                execution_time=0.1,
                usage_summary=SimpleNamespace(
                    model_usage_summaries={
                        "gpt-4o-mini": SimpleNamespace(
                            total_calls=1,
                            total_input_tokens=5,
                            total_output_tokens=2,
                        )
                    }
                ),
            )

        def get_folding_stats(self):
            return None

    executor = module.LegacyRlmQueryExecutor(
        rlm_factory=lambda **kwargs: StubRlmInstance(**kwargs),
    )
    request = QueryRequest(
        context="context",
        query="query",
        fold_enabled=True,
        max_tokens=2048,
    )

    result = await executor.execute(request, request.context)

    assert result.result == "legacy-answer"
