#!/usr/bin/env python3
"""API endpoint smoke test — verify health, root, and query endpoints respond.

Boots the FastAPI app with deterministic fakes (no live providers).

Run from project root:
    .venv/bin/python scripts/smoke_api.py

Safe to run offline. No provider credentials required.
"""

from __future__ import annotations

import json
import sys

from fastapi.testclient import TestClient

from benchmarks.fakes import FakeMemoryService, FakeQueryExecutor
from src.api.dependencies import get_query_service
from src.main import app
from src.services import QueryService


def _setup_fakes() -> None:
    """Override the query service with deterministic fakes."""
    executor = FakeQueryExecutor(result="smoke-test-answer")
    memory = FakeMemoryService()
    service = QueryService(
        executor=executor,
        memory_service_factory=lambda: memory,
    )
    app.dependency_overrides[get_query_service] = lambda: service


def _teardown_fakes() -> None:
    app.dependency_overrides.clear()


def _check(name: str, passed: bool, detail: str = "") -> bool:
    status = "PASS" if passed else "FAIL"
    suffix = f" — {detail}" if detail else ""
    print(f"  [{status}] {name}{suffix}")
    return passed


def main() -> int:
    _setup_fakes()
    try:
        client = TestClient(app)
        results: list[bool] = []

        # --- Health endpoint ---
        print("Health endpoint (GET /api/health):")
        resp = client.get("/api/health")
        results.append(_check("status 200", resp.status_code == 200))
        if resp.status_code == 200:
            data = resp.json()
            results.append(_check("status=healthy", data.get("status") == "healthy"))
            results.append(_check("version present", bool(data.get("version"))))

        # --- Root endpoint ---
        print("Root endpoint (GET /api/):")
        resp = client.get("/api/")
        results.append(_check("status 200", resp.status_code == 200))
        if resp.status_code == 200:
            data = resp.json()
            results.append(_check("service name", data.get("service") == "God RLM Endpoint"))
            results.append(_check("endpoints listed", "endpoints" in data))
            results.append(_check("architecture listed", "architecture" in data))

        # --- Query endpoint ---
        print("Query endpoint (POST /api/v1/query):")
        payload = {
            "context": "The speed of light is 299792458 m/s.",
            "query": "What is the speed of light?",
            "fold_enabled": False,
            "memory_enabled": False,
        }
        resp = client.post("/api/v1/query", json=payload)
        results.append(_check("status 200", resp.status_code == 200))
        if resp.status_code == 200:
            data = resp.json()
            results.append(_check("result present", bool(data.get("result"))))
            results.append(
                _check(
                    "result value",
                    data["result"] == "smoke-test-answer",
                    f"got {data['result']!r}",
                )
            )
            results.append(_check("execution_time present", "execution_time" in data))
            results.append(_check("usage present", "usage" in data))

        # --- Query validation ---
        print("Query validation (POST /api/v1/query with empty body):")
        resp = client.post("/api/v1/query", json={})
        results.append(_check("status 422", resp.status_code == 422))

        # --- Summary ---
        passed = sum(results)
        total = len(results)
        print()
        if all(results):
            print(f"OK — {passed}/{total} checks passed.")
            return 0
        else:
            print(f"FAIL — {passed}/{total} checks passed.")
            return 1
    finally:
        _teardown_fakes()


if __name__ == "__main__":
    sys.exit(main())
