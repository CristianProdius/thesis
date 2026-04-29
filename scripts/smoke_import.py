#!/usr/bin/env python3
"""API import smoke test — verify all key modules import without errors.

Run from project root:
    .venv/bin/python scripts/smoke_import.py

Safe to run offline. No provider credentials required.
"""

from __future__ import annotations

import importlib
import sys

MODULES = [
    # Core API
    "src.main",
    "src.config",
    "src.api.routes",
    "src.api.memory_routes",
    "src.api.schemas",
    "src.api.dependencies",
    # Services
    "src.services",
    "src.services.query_service",
    "src.services.folding_service",
    "src.services.memory_service",
    # Query executors
    "src.query",
    "src.query.dspy_executor",
    "src.query.legacy_executor",
    "src.query.routing_executor",
    # Memory
    "src.memory",
    "src.memory.store",
    "src.memory.retriever",
    "src.memory.extractor",
    # Folding
    "src.folding",
    # Benchmarks
    "benchmarks.eval_models",
    "benchmarks.fakes",
    "benchmarks.scenarios",
    "benchmarks.scenarios_folding",
    "benchmarks.scenarios_memory",
    "benchmarks.scenarios_combined",
    "benchmarks.scenarios_robustness",
    "benchmarks.eval_runner",
]


def main() -> int:
    failures: list[tuple[str, str]] = []
    for module in MODULES:
        try:
            importlib.import_module(module)
        except Exception as exc:
            failures.append((module, f"{type(exc).__name__}: {exc}"))

    if failures:
        print(f"FAIL — {len(failures)}/{len(MODULES)} modules failed to import:")
        for mod, err in failures:
            print(f"  {mod}: {err}")
        return 1

    print(f"OK — all {len(MODULES)} modules imported successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
