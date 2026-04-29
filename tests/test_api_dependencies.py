"""API dependency wiring tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.main import app
from src.query import DspyQueryExecutor, LegacyRlmQueryExecutor, RoutingQueryExecutor
from src.services import ContextFoldingService, QueryService


def test_query_service_dependency_composes_explicit_query_executor_graph(monkeypatch):
    """The default query service should be built from separately injectable services."""
    from src.api import dependencies

    folding_service = ContextFoldingService(summarizer=lambda messages: "summary")

    monkeypatch.setattr(dependencies, "_folding_service", None)
    monkeypatch.setattr(dependencies, "_dspy_query_executor", None)
    monkeypatch.setattr(dependencies, "_legacy_query_executor", None)
    monkeypatch.setattr(dependencies, "_query_executor", None)
    monkeypatch.setattr(dependencies, "_query_service", None)
    monkeypatch.setattr(dependencies, "get_folding_service", lambda: folding_service)
    monkeypatch.setattr(dependencies, "get_memory_service", lambda: None)

    service = dependencies.get_query_service()

    assert isinstance(service, QueryService)
    assert isinstance(service.executor, RoutingQueryExecutor)
    assert isinstance(service.executor.dspy_executor, DspyQueryExecutor)
    assert isinstance(service.executor.legacy_executor, LegacyRlmQueryExecutor)
    assert service.executor.dspy_executor._folding_service is folding_service


def test_query_endpoint_uses_dependency_module_query_service():
    """Route overrides should target the dependency module, not route-level construction."""
    from src.api import dependencies
    from tests.test_api import StubQueryService

    stub_service = StubQueryService()
    client = TestClient(app)
    app.dependency_overrides[dependencies.get_query_service] = lambda: stub_service
    try:
        response = client.post(
            "/api/v1/query",
            json={
                "context": "context",
                "query": "query",
                "fold_enabled": False,
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json()["result"] == "Deterministic answer"
    assert len(stub_service.requests) == 1


def test_health_does_not_construct_memory_storage_or_external_query_services(monkeypatch):
    """Health checks should boot without constructing memory stores or model clients."""
    from src.api import dependencies

    def fail_construction(*args, **kwargs):
        raise AssertionError("health endpoint should not construct this dependency")

    monkeypatch.setattr(dependencies, "MemoryManager", fail_construction)
    monkeypatch.setattr(dependencies, "DspyQueryExecutor", fail_construction)
    monkeypatch.setattr(dependencies, "LegacyRlmQueryExecutor", fail_construction)

    client = TestClient(app)
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["version"] == "1.1.0"
