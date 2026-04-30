"""
Guarded live benchmark plumbing — configuration validation and budget accounting.

This module provides the safety gates for live benchmark runs:
- Explicit opt-in via allow_live flag
- Positive finite budget enforcement
- Provider and model configuration validation
- Budget tracking (without executing real provider calls)

No live provider calls are made by this module or its tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


class LiveRunnerError(Exception):
    """Raised when live runner safety gates are violated."""


@dataclass(frozen=True)
class ProviderConfig:
    """Configuration for a live model provider."""

    provider: str  # e.g. "openai", "anthropic", "openrouter"
    model: str  # e.g. "gpt-4o", "claude-sonnet-4-20250514"
    api_base: str = ""  # optional custom endpoint

    def validate(self) -> None:
        """Raise LiveRunnerError if configuration is incomplete."""
        if not self.provider or not self.provider.strip():
            raise LiveRunnerError("provider must be a non-empty string")
        if not self.model or not self.model.strip():
            raise LiveRunnerError("model must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "api_base": self.api_base,
        }


@dataclass
class BudgetTracker:
    """Tracks estimated spend against a hard budget cap.

    All amounts are in USD.  This is a local accounting object;
    it never contacts any billing API.
    """

    max_budget_usd: float
    spent_usd: float = 0.0
    calls: int = 0

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_budget_usd) or self.max_budget_usd <= 0:
            raise LiveRunnerError(
                f"max_budget_usd must be a positive finite number, got {self.max_budget_usd}"
            )

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.max_budget_usd - self.spent_usd)

    @property
    def exhausted(self) -> bool:
        return self.remaining_usd <= 0

    def record_spend(self, amount_usd: float) -> None:
        """Record a spend event.  Raises if budget would be exceeded."""
        if amount_usd < 0:
            raise LiveRunnerError("spend amount cannot be negative")
        if self.spent_usd + amount_usd > self.max_budget_usd:
            raise LiveRunnerError(
                f"budget exceeded: {self.spent_usd + amount_usd:.4f} > "
                f"{self.max_budget_usd:.4f} USD"
            )
        self.spent_usd += amount_usd
        self.calls += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_budget_usd": self.max_budget_usd,
            "spent_usd": self.spent_usd,
            "remaining_usd": self.remaining_usd,
            "calls": self.calls,
            "exhausted": self.exhausted,
        }


@dataclass
class LiveRunConfig:
    """Validated, immutable configuration for a guarded live benchmark run.

    Constructing this object validates all safety gates.  It does not
    execute any provider calls — it exists purely as a validated
    configuration object that downstream code can inspect.
    """

    allow_live: bool
    provider_config: ProviderConfig
    budget: BudgetTracker
    dry_run: bool = False
    tags: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Enforce all safety gates.  Raises LiveRunnerError on violation."""
        if not self.allow_live:
            raise LiveRunnerError(
                "live mode requires explicit opt-in via --allow-live flag"
            )
        self.provider_config.validate()
        # budget is validated in BudgetTracker.__post_init__

    def to_dict(self) -> dict[str, Any]:
        return {
            "allow_live": self.allow_live,
            "provider": self.provider_config.to_dict(),
            "budget": self.budget.to_dict(),
            "dry_run": self.dry_run,
            "tags": self.tags,
        }


def validate_live_cli_args(
    *,
    allow_live: bool,
    max_budget_usd: float | None,
    provider: str | None,
    model: str | None,
) -> LiveRunConfig:
    """Validate CLI arguments for live mode and return a LiveRunConfig.

    This is the single entry point that the eval_runner CLI uses to
    check whether a live run is allowed.

    Raises LiveRunnerError with a human-readable message on any
    safety-gate violation.
    """
    if not allow_live:
        raise LiveRunnerError(
            "live mode requires --allow-live flag"
        )

    if max_budget_usd is None:
        raise LiveRunnerError(
            "live mode requires --max-budget-usd with a positive value"
        )

    if provider is None or model is None:
        raise LiveRunnerError(
            "live mode requires --provider and --model to be set"
        )

    provider_cfg = ProviderConfig(provider=provider, model=model)
    budget = BudgetTracker(max_budget_usd=max_budget_usd)

    return LiveRunConfig(
        allow_live=True,
        provider_config=provider_cfg,
        budget=budget,
    )
