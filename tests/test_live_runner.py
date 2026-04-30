"""Tests for guarded live benchmark plumbing.

Proves that live mode is blocked by default, blocked without budget,
blocked without provider config, and accepted only as a validated
dry-run/config object.  No live provider calls are made.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from benchmarks.live_runner import (
    BudgetTracker,
    LiveRunConfig,
    LiveRunnerError,
    ProviderConfig,
    validate_live_cli_args,
)


# -----------------------------------------------------------------------
# ProviderConfig validation
# -----------------------------------------------------------------------


class TestProviderConfig:
    def test_valid_config(self) -> None:
        cfg = ProviderConfig(provider="openai", model="gpt-4o")
        cfg.validate()  # no error

    def test_empty_provider_rejected(self) -> None:
        cfg = ProviderConfig(provider="", model="gpt-4o")
        with pytest.raises(LiveRunnerError, match="provider must be"):
            cfg.validate()

    def test_whitespace_provider_rejected(self) -> None:
        cfg = ProviderConfig(provider="   ", model="gpt-4o")
        with pytest.raises(LiveRunnerError, match="provider must be"):
            cfg.validate()

    def test_empty_model_rejected(self) -> None:
        cfg = ProviderConfig(provider="openai", model="")
        with pytest.raises(LiveRunnerError, match="model must be"):
            cfg.validate()

    def test_whitespace_model_rejected(self) -> None:
        cfg = ProviderConfig(provider="openai", model="  ")
        with pytest.raises(LiveRunnerError, match="model must be"):
            cfg.validate()

    def test_to_dict(self) -> None:
        cfg = ProviderConfig(provider="anthropic", model="claude-sonnet-4-20250514", api_base="https://custom")
        d = cfg.to_dict()
        assert d["provider"] == "anthropic"
        assert d["model"] == "claude-sonnet-4-20250514"
        assert d["api_base"] == "https://custom"

    def test_frozen(self) -> None:
        cfg = ProviderConfig(provider="openai", model="gpt-4o")
        with pytest.raises(AttributeError):
            cfg.provider = "changed"  # type: ignore[misc]


# -----------------------------------------------------------------------
# BudgetTracker
# -----------------------------------------------------------------------


class TestBudgetTracker:
    def test_valid_budget(self) -> None:
        bt = BudgetTracker(max_budget_usd=10.0)
        assert bt.remaining_usd == 10.0
        assert not bt.exhausted

    def test_zero_budget_rejected(self) -> None:
        with pytest.raises(LiveRunnerError, match="positive finite"):
            BudgetTracker(max_budget_usd=0.0)

    def test_negative_budget_rejected(self) -> None:
        with pytest.raises(LiveRunnerError, match="positive finite"):
            BudgetTracker(max_budget_usd=-5.0)

    def test_inf_budget_rejected(self) -> None:
        with pytest.raises(LiveRunnerError, match="positive finite"):
            BudgetTracker(max_budget_usd=math.inf)

    def test_nan_budget_rejected(self) -> None:
        with pytest.raises(LiveRunnerError, match="positive finite"):
            BudgetTracker(max_budget_usd=math.nan)

    def test_record_spend(self) -> None:
        bt = BudgetTracker(max_budget_usd=1.0)
        bt.record_spend(0.3)
        assert bt.calls == 1
        assert bt.spent_usd == pytest.approx(0.3)
        assert bt.remaining_usd == pytest.approx(0.7)

    def test_budget_exceeded(self) -> None:
        bt = BudgetTracker(max_budget_usd=1.0)
        bt.record_spend(0.8)
        with pytest.raises(LiveRunnerError, match="budget exceeded"):
            bt.record_spend(0.3)

    def test_negative_spend_rejected(self) -> None:
        bt = BudgetTracker(max_budget_usd=1.0)
        with pytest.raises(LiveRunnerError, match="negative"):
            bt.record_spend(-0.1)

    def test_exact_budget_spend(self) -> None:
        bt = BudgetTracker(max_budget_usd=1.0)
        bt.record_spend(1.0)
        assert bt.exhausted
        assert bt.remaining_usd == 0.0

    def test_to_dict(self) -> None:
        bt = BudgetTracker(max_budget_usd=5.0)
        bt.record_spend(1.5)
        d = bt.to_dict()
        assert d["max_budget_usd"] == 5.0
        assert d["spent_usd"] == pytest.approx(1.5)
        assert d["remaining_usd"] == pytest.approx(3.5)
        assert d["calls"] == 1
        assert d["exhausted"] is False


# -----------------------------------------------------------------------
# LiveRunConfig
# -----------------------------------------------------------------------


class TestLiveRunConfig:
    def _valid_config(self, **overrides: object) -> LiveRunConfig:
        defaults: dict = {
            "allow_live": True,
            "provider_config": ProviderConfig(provider="openai", model="gpt-4o"),
            "budget": BudgetTracker(max_budget_usd=10.0),
        }
        defaults.update(overrides)
        return LiveRunConfig(**defaults)

    def test_valid_construction(self) -> None:
        cfg = self._valid_config()
        assert cfg.allow_live is True

    def test_blocked_without_allow_live(self) -> None:
        with pytest.raises(LiveRunnerError, match="--allow-live"):
            self._valid_config(allow_live=False)

    def test_blocked_with_empty_provider(self) -> None:
        with pytest.raises(LiveRunnerError, match="provider must be"):
            self._valid_config(
                provider_config=ProviderConfig(provider="", model="gpt-4o")
            )

    def test_blocked_with_empty_model(self) -> None:
        with pytest.raises(LiveRunnerError, match="model must be"):
            self._valid_config(
                provider_config=ProviderConfig(provider="openai", model="")
            )

    def test_to_dict(self) -> None:
        cfg = self._valid_config(dry_run=True, tags=["test"])
        d = cfg.to_dict()
        assert d["allow_live"] is True
        assert d["dry_run"] is True
        assert d["tags"] == ["test"]
        assert d["provider"]["provider"] == "openai"
        assert d["budget"]["max_budget_usd"] == 10.0


# -----------------------------------------------------------------------
# validate_live_cli_args (top-level entry point)
# -----------------------------------------------------------------------


class TestValidateLiveCliArgs:
    def test_blocked_without_allow_live(self) -> None:
        with pytest.raises(LiveRunnerError, match="--allow-live"):
            validate_live_cli_args(
                allow_live=False,
                max_budget_usd=10.0,
                provider="openai",
                model="gpt-4o",
            )

    def test_blocked_without_budget(self) -> None:
        with pytest.raises(LiveRunnerError, match="--max-budget-usd"):
            validate_live_cli_args(
                allow_live=True,
                max_budget_usd=None,
                provider="openai",
                model="gpt-4o",
            )

    def test_blocked_without_provider(self) -> None:
        with pytest.raises(LiveRunnerError, match="--provider"):
            validate_live_cli_args(
                allow_live=True,
                max_budget_usd=10.0,
                provider=None,
                model="gpt-4o",
            )

    def test_blocked_without_model(self) -> None:
        with pytest.raises(LiveRunnerError, match="--model"):
            validate_live_cli_args(
                allow_live=True,
                max_budget_usd=10.0,
                provider="openai",
                model=None,
            )

    def test_blocked_with_zero_budget(self) -> None:
        with pytest.raises(LiveRunnerError, match="positive finite"):
            validate_live_cli_args(
                allow_live=True,
                max_budget_usd=0.0,
                provider="openai",
                model="gpt-4o",
            )

    def test_blocked_with_negative_budget(self) -> None:
        with pytest.raises(LiveRunnerError, match="positive finite"):
            validate_live_cli_args(
                allow_live=True,
                max_budget_usd=-1.0,
                provider="openai",
                model="gpt-4o",
            )

    def test_blocked_with_inf_budget(self) -> None:
        with pytest.raises(LiveRunnerError, match="positive finite"):
            validate_live_cli_args(
                allow_live=True,
                max_budget_usd=math.inf,
                provider="openai",
                model="gpt-4o",
            )

    def test_valid_returns_config(self) -> None:
        cfg = validate_live_cli_args(
            allow_live=True,
            max_budget_usd=5.0,
            provider="anthropic",
            model="claude-sonnet-4-20250514",
        )
        assert isinstance(cfg, LiveRunConfig)
        assert cfg.allow_live is True
        assert cfg.budget.max_budget_usd == 5.0
        assert cfg.provider_config.provider == "anthropic"
        assert cfg.provider_config.model == "claude-sonnet-4-20250514"


# -----------------------------------------------------------------------
# CLI integration — eval_runner main()
# -----------------------------------------------------------------------


class TestCLILiveGates:
    """Test that eval_runner.main() enforces live gates via CLI args."""

    def test_live_mode_blocked_by_default(self) -> None:
        from benchmarks.eval_runner import main

        rc = main(["--mode", "live"])
        assert rc == 1

    def test_live_mode_blocked_without_budget(self) -> None:
        from benchmarks.eval_runner import main

        rc = main([
            "--mode", "live",
            "--allow-live",
            "--provider", "openai",
            "--model", "gpt-4o",
        ])
        assert rc == 1

    def test_live_mode_blocked_without_provider(self) -> None:
        from benchmarks.eval_runner import main

        rc = main([
            "--mode", "live",
            "--allow-live",
            "--max-budget-usd", "10",
            "--model", "gpt-4o",
        ])
        assert rc == 1

    def test_live_mode_blocked_without_model(self) -> None:
        from benchmarks.eval_runner import main

        rc = main([
            "--mode", "live",
            "--allow-live",
            "--max-budget-usd", "10",
            "--provider", "openai",
        ])
        assert rc == 1

    def test_live_mode_blocked_without_allow_live(self) -> None:
        from benchmarks.eval_runner import main

        rc = main([
            "--mode", "live",
            "--max-budget-usd", "10",
            "--provider", "openai",
            "--model", "gpt-4o",
        ])
        assert rc == 1

    def test_live_mode_with_all_gates_still_exits_nonzero(self) -> None:
        """Even with valid config, CLI exits 1 because automated live execution is not supported."""
        from benchmarks.eval_runner import main

        rc = main([
            "--mode", "live",
            "--allow-live",
            "--max-budget-usd", "10",
            "--provider", "openai",
            "--model", "gpt-4o",
        ])
        assert rc == 1

    def test_offline_mode_ignores_live_flags(self) -> None:
        """Live flags are harmlessly ignored in offline mode."""
        from benchmarks.eval_runner import main
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            rc = main([
                "--mode", "offline",
                "--allow-live",
                "--max-budget-usd", "10",
                "--provider", "openai",
                "--model", "gpt-4o",
                "--category", "baseline",
                "--output-dir", tmp,
                "--run-id", "live-flags-ignored",
            ])
            assert rc == 0


# -----------------------------------------------------------------------
# No live provider calls
# -----------------------------------------------------------------------


class TestNoLiveProviderCalls:
    def test_live_runner_no_requests_import(self) -> None:
        """live_runner.py must not import requests or httpx."""
        import benchmarks.live_runner as mod

        source = Path(mod.__file__).read_text()
        assert "import requests" not in source
        assert "import httpx" not in source

    def test_live_runner_no_openai_import(self) -> None:
        """live_runner.py must not import openai or anthropic SDKs."""
        import benchmarks.live_runner as mod

        source = Path(mod.__file__).read_text()
        assert "import openai" not in source
        assert "import anthropic" not in source

    def test_ci_quality_gate_has_no_allow_live(self) -> None:
        """The quality gate command in prd.json must not include --allow-live."""
        import json

        prd_path = Path(__file__).resolve().parent.parent / "scripts" / "ralph" / "prd.json"
        if prd_path.exists():
            prd = json.loads(prd_path.read_text())
            for gate in prd.get("qualityGates", []):
                assert "--allow-live" not in gate, (
                    f"CI quality gate must not include --allow-live: {gate}"
                )
