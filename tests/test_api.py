"""API integration tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.dependencies import get_query_service
from src.api.schemas import (
    GovernanceActionTrace,
    GovernanceTraceResponse,
    MemoryStats,
    QueryRequest,
    QueryResponse,
    UsageStats,
)
from src.main import app
from src.query import RoutingQueryExecutor
from src.services import ModelUsage, QueryExecutionResult, QueryService


class StubQueryService:
    """Deterministic query service used for API tests."""

    def __init__(self) -> None:
        self.requests: list[QueryRequest] = []

    async def execute(self, request: QueryRequest) -> QueryResponse:
        self.requests.append(request)
        return QueryResponse(
            result="Deterministic answer",
            execution_time=0.01,
            usage=UsageStats(
                model_usage_summaries={
                    "openai/gpt-4o-mini": {
                        "total_calls": 1,
                        "total_input_tokens": 10,
                        "total_output_tokens": 4,
                    }
                }
            ),
            folding=None,
            memory=MemoryStats(
                memories_retrieved=1,
                memories_added=1,
                memory_context_tokens=7,
            ),
            governance=GovernanceTraceResponse(
                policy_name="reflective-rule-v1",
                actions=[
                    GovernanceActionTrace(
                        action_type="retrieve_memory",
                        rationale="Scoped memory retrieval selected.",
                        parameters={"scope": "user"},
                    )
                ],
                stage_transitions=["initial", "memory_augmented", "completed"],
                rationale="Retrieve memory before answering directly.",
            ),
        )


class StubExecutor:
    """Deterministic executor used to exercise the real service boundary."""

    def __init__(self, result: QueryExecutionResult) -> None:
        self.result = result
        self.calls: list[dict[str, object]] = []

    async def execute(self, request: QueryRequest, context):
        self.calls.append({"request": request, "context": context})
        return self.result


def test_health_endpoint():
    """Test health check endpoint."""
    client = TestClient(app)
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["version"] == "1.1.0"


def test_root_endpoint():
    """Test root endpoint."""
    client = TestClient(app)
    response = client.get("/api/")
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "God RLM Endpoint"
    assert data["version"] == "1.1.0"
    assert data["endpoints"] == {
        "query": "POST /api/v1/query",
        "health": "GET /api/health",
        "memory": "GET/POST/PUT/DELETE /api/memory/*",
    }
    assert data["architecture"] == {
        "query_engine": "DSPy-first routing executor",
        "context_folding": "enabled",
        "persistent_memory": "available",
    }


def test_query_endpoint_validation():
    """Test query endpoint validates input."""
    client = TestClient(app)
    stub_service = StubQueryService()
    app.dependency_overrides[get_query_service] = lambda: stub_service
    try:
        # Missing required fields
        response = client.post("/api/v1/query", json={})
        assert response.status_code == 422

        # Missing query
        response = client.post("/api/v1/query", json={"context": "test"})
        assert response.status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_query_endpoint_returns_deterministic_success_response():
    """The query endpoint should use the injected service boundary."""
    client = TestClient(app)
    stub_service = StubQueryService()
    app.dependency_overrides[get_query_service] = lambda: stub_service
    try:
        response = client.post("/api/v1/query", json={
            "context": "The capital of France is Paris.",
            "query": "What is the capital of France?",
            "model": "gpt-4o-mini",
            "fold_enabled": False,
            "max_iterations": 3,
            "user_id": "user-123",
        })
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    data = response.json()
    assert data == {
        "result": "Deterministic answer",
        "execution_time": 0.01,
        "usage": {
            "model_usage_summaries": {
                "openai/gpt-4o-mini": {
                    "total_calls": 1,
                    "total_input_tokens": 10,
                    "total_output_tokens": 4,
                }
            }
        },
        "folding": None,
        "memory": {
            "memories_retrieved": 1,
            "memories_added": 1,
            "memory_context_tokens": 7,
        },
        "governance": {
            "policy_name": "reflective-rule-v1",
            "actions": [
                {
                    "action_type": "retrieve_memory",
                    "rationale": "Scoped memory retrieval selected.",
                    "parameters": {"scope": "user"},
                }
            ],
            "stage_transitions": ["initial", "memory_augmented", "completed"],
            "rationale": "Retrieve memory before answering directly.",
        },
    }
    assert len(stub_service.requests) == 1
    assert stub_service.requests[0].query == "What is the capital of France?"


def test_query_endpoint_usage_stats_shape():
    """Usage stats should retain the expected nested shape."""
    client = TestClient(app)
    stub_service = StubQueryService()
    app.dependency_overrides[get_query_service] = lambda: stub_service
    try:
        response = client.post("/api/v1/query", json={
            "context": "context",
            "query": "query",
        })
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    usage = response.json()["usage"]["model_usage_summaries"]["openai/gpt-4o-mini"]
    assert set(usage) == {"total_calls", "total_input_tokens", "total_output_tokens"}
    assert all(isinstance(usage[key], int) for key in usage)


def test_query_endpoint_routes_folding_requests_through_real_service_boundary():
    """Simple fold-enabled requests should stay on the DSPy side of routing."""
    client = TestClient(app)
    dspy_executor = StubExecutor(
        QueryExecutionResult(
            result="dspy-answer",
            execution_time=0.01,
            usage={
                "openai/gpt-4o-mini": ModelUsage(
                    total_calls=1,
                    total_input_tokens=3,
                    total_output_tokens=2,
                )
            },
        )
    )
    legacy_executor = StubExecutor(
        QueryExecutionResult(
            result="legacy-answer",
            execution_time=0.02,
            usage={
                "openai/gpt-4o-mini": ModelUsage(
                    total_calls=2,
                    total_input_tokens=20,
                    total_output_tokens=6,
                )
            },
            folding=None,
        )
    )
    service = QueryService(
        executor=RoutingQueryExecutor(
            dspy_executor=dspy_executor,
            legacy_executor=legacy_executor,
        )
    )
    app.dependency_overrides[get_query_service] = lambda: service
    try:
        response = client.post("/api/v1/query", json={
            "context": "context",
            "query": "query",
            "fold_enabled": True,
        })
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json()["result"] == "dspy-answer"
    assert len(dspy_executor.calls) == 1
    assert len(legacy_executor.calls) == 0


def test_query_endpoint_routes_simple_requests_through_real_service_boundary():
    """Simple non-folding requests should stay on the DSPy side of the routing executor."""
    client = TestClient(app)
    dspy_executor = StubExecutor(
        QueryExecutionResult(
            result="dspy-answer",
            execution_time=0.01,
            usage={
                "openai/gpt-4o-mini": ModelUsage(
                    total_calls=1,
                    total_input_tokens=3,
                    total_output_tokens=2,
                )
            },
        )
    )
    legacy_executor = StubExecutor(
        QueryExecutionResult(
            result="legacy-answer",
            execution_time=0.02,
            usage={
                "openai/gpt-4o-mini": ModelUsage(
                    total_calls=2,
                    total_input_tokens=20,
                    total_output_tokens=6,
                )
            },
        )
    )
    service = QueryService(
        executor=RoutingQueryExecutor(
            dspy_executor=dspy_executor,
            legacy_executor=legacy_executor,
        )
    )
    app.dependency_overrides[get_query_service] = lambda: service
    try:
        response = client.post("/api/v1/query", json={
            "context": "context",
            "query": "query",
            "fold_enabled": False,
        })
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json()["result"] == "dspy-answer"
    assert len(dspy_executor.calls) == 1
    assert len(legacy_executor.calls) == 0
