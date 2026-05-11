"""Query execution adapters."""

from __future__ import annotations

from typing import Any

__all__ = ["DspyQueryExecutor", "LegacyRlmQueryExecutor", "RoutingQueryExecutor"]


def __getattr__(name: str) -> Any:
    if name == "DspyQueryExecutor":
        from src.query.dspy_executor import DspyQueryExecutor

        return DspyQueryExecutor
    if name == "LegacyRlmQueryExecutor":
        from src.query.legacy_executor import LegacyRlmQueryExecutor

        return LegacyRlmQueryExecutor
    if name == "RoutingQueryExecutor":
        from src.query.routing_executor import RoutingQueryExecutor

        return RoutingQueryExecutor
    raise AttributeError(name)
