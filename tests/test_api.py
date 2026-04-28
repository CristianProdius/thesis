"""
API Integration Tests
"""

import pytest
from fastapi.testclient import TestClient

from src.main import app


client = TestClient(app)


def test_health_endpoint():
    """Test health check endpoint."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["version"] == "1.0.0"


def test_root_endpoint():
    """Test root endpoint."""
    response = client.get("/api/")
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "God RLM Endpoint"


def test_query_endpoint_validation():
    """Test query endpoint validates input."""
    # Missing required fields
    response = client.post("/api/v1/query", json={})
    assert response.status_code == 422

    # Missing query
    response = client.post("/api/v1/query", json={"context": "test"})
    assert response.status_code == 422


@pytest.mark.skipif(
    not pytest.importorskip("openai", reason="OpenAI not installed"),
    reason="Requires OpenAI API key"
)
class TestWithAPI:
    """Tests that require actual API calls - skip if no key."""

    def test_simple_query(self):
        """Test a simple query works."""
        response = client.post("/api/v1/query", json={
            "context": "The capital of France is Paris.",
            "query": "What is the capital of France?",
            "model": "gpt-4o-mini",
            "fold_enabled": False,
            "max_iterations": 3
        })

        if response.status_code == 500 and "API key" in response.text:
            pytest.skip("No valid API key")

        assert response.status_code == 200
        data = response.json()
        assert "result" in data
        assert "Paris" in data["result"]
