"""
Ablation study runner for thesis subsystem-effect evidence.

Executes the same scenarios under four deterministic configurations
(baseline_dspy, folding_only, memory_only, folding_memory) so the thesis
can report isolated subsystem contributions. Each configuration produces
comparable EvalResult records tagged with an AblationConfig.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

from benchmarks.eval_models import (
    AblationConfig,
    EvalMode,
    EvalResult,
)
from benchmarks.scenarios import ScenarioInput, ScenarioRunner

# ---------------------------------------------------------------------------
# Four canonical ablation configurations
# ---------------------------------------------------------------------------

BASELINE_DSPY = AblationConfig(
    config_name="baseline_dspy",
    folding_enabled=False,
    memory_enabled=False,
    description="DSPy baseline: no folding, no memory.",
)

FOLDING_ONLY = AblationConfig(
    config_name="folding_only",
    folding_enabled=True,
    memory_enabled=False,
    description="Folding enabled, memory disabled.",
)

MEMORY_ONLY = AblationConfig(
    config_name="memory_only",
    folding_enabled=False,
    memory_enabled=True,
    description="Memory enabled, folding disabled.",
)

FOLDING_MEMORY = AblationConfig(
    config_name="folding_memory",
    folding_enabled=True,
    memory_enabled=True,
    description="Full system: folding + memory.",
)

ALL_CONFIGS: tuple[AblationConfig, ...] = (
    BASELINE_DSPY,
    FOLDING_ONLY,
    MEMORY_ONLY,
    FOLDING_MEMORY,
)


# ---------------------------------------------------------------------------
# Input adaptation
# ---------------------------------------------------------------------------


def _adapt_input(
    scenario_input: ScenarioInput,
    config: AblationConfig,
) -> ScenarioInput:
    """Clone a ScenarioInput with fold/memory flags matching *config*."""
    adapted = copy.copy(scenario_input)
    adapted.fold_enabled = config.folding_enabled
    adapted.memory_enabled = config.memory_enabled
    # Memory needs user/session scope when enabled
    if config.memory_enabled:
        if not adapted.user_id and not adapted.session_id:
            adapted.user_id = "ablation-user"
    return adapted


# ---------------------------------------------------------------------------
# Ablation runner
# ---------------------------------------------------------------------------


@dataclass
class AblationRunner:
    """Run every scenario under each ablation configuration."""

    run_id: str = "ablation-run"
    mode: EvalMode = EvalMode.OFFLINE
    configs: tuple[AblationConfig, ...] = ALL_CONFIGS
    results: list[EvalResult] = field(default_factory=list)

    async def run(
        self,
        inputs: list[ScenarioInput],
    ) -> list[EvalResult]:
        """Execute *inputs* under every config, tagging results."""
        all_results: list[EvalResult] = []
        for config in self.configs:
            runner = ScenarioRunner(run_id=self.run_id, mode=self.mode)
            for scenario_input in inputs:
                adapted = _adapt_input(scenario_input, config)
                result = await runner.run(adapted)
                result.ablation = config
                all_results.append(result)
        self.results.extend(all_results)
        return all_results


# ---------------------------------------------------------------------------
# Aggregate delta computation
# ---------------------------------------------------------------------------


@dataclass
class AblationAggregate:
    """Aggregate metrics for a single ablation configuration."""

    config_name: str
    total: int = 0
    passed: int = 0
    pass_rate: float = 0.0
    avg_execution_time: float = 0.0
    total_tokens: int = 0
    avg_folding_ratio: float = 1.0
    total_memory_retrievals: int = 0


def compute_aggregates(
    results: list[EvalResult],
) -> dict[str, AblationAggregate]:
    """Group results by config_name and compute aggregate metrics."""
    groups: dict[str, list[EvalResult]] = {}
    for r in results:
        name = r.ablation.config_name if r.ablation else "unknown"
        groups.setdefault(name, []).append(r)

    aggregates: dict[str, AblationAggregate] = {}
    for name, group in groups.items():
        total = len(group)
        passed = sum(1 for r in group if r.passed)
        avg_time = sum(r.execution_time for r in group) / total if total else 0.0

        total_tokens = 0
        for r in group:
            for model_usage in r.usage.model_usage.values():
                total_tokens += sum(model_usage.values())

        folding_ratios = [
            r.folding.compression_ratio
            for r in group
            if r.folding is not None
        ]
        avg_folding = (
            sum(folding_ratios) / len(folding_ratios) if folding_ratios else 1.0
        )

        mem_retrievals = sum(
            r.memory.memories_retrieved for r in group if r.memory is not None
        )

        aggregates[name] = AblationAggregate(
            config_name=name,
            total=total,
            passed=passed,
            pass_rate=passed / total if total else 0.0,
            avg_execution_time=avg_time,
            total_tokens=total_tokens,
            avg_folding_ratio=avg_folding,
            total_memory_retrievals=mem_retrievals,
        )

    return aggregates


def compute_deltas(
    aggregates: dict[str, AblationAggregate],
    baseline_name: str = "baseline_dspy",
) -> dict[str, dict[str, float]]:
    """Compute deltas relative to *baseline_name* for each aggregate.

    Returns ``{config_name: {metric: delta_value}}`` where delta is
    ``config_value - baseline_value``.
    """
    baseline = aggregates.get(baseline_name)
    if baseline is None:
        return {}

    deltas: dict[str, dict[str, float]] = {}
    for name, agg in aggregates.items():
        if name == baseline_name:
            continue
        deltas[name] = {
            "pass_rate": agg.pass_rate - baseline.pass_rate,
            "avg_execution_time": agg.avg_execution_time - baseline.avg_execution_time,
            "total_tokens": float(agg.total_tokens - baseline.total_tokens),
            "avg_folding_ratio": agg.avg_folding_ratio - baseline.avg_folding_ratio,
            "total_memory_retrievals": float(
                agg.total_memory_retrievals - baseline.total_memory_retrievals
            ),
        }

    return deltas


# ---------------------------------------------------------------------------
# Markdown summary section
# ---------------------------------------------------------------------------

_CONFIG_ORDER = [c.config_name for c in ALL_CONFIGS]


def generate_ablation_summary_md(results: list[EvalResult]) -> str:
    """Generate a Markdown section summarising ablation aggregates and deltas."""
    aggregates = compute_aggregates(results)
    deltas = compute_deltas(aggregates)

    lines: list[str] = []
    lines.append("## Ablation Study\n")

    # Aggregate table
    lines.append("### Aggregate Metrics\n")
    lines.append(
        "| Config | Total | Passed | Pass Rate "
        "| Avg Time (s) | Tokens | Folding Ratio | Mem Retrievals |"
    )
    lines.append(
        "|--------|-------|--------|-----------|"
        "--------------|--------|---------------|----------------|"
    )
    for name in _CONFIG_ORDER:
        agg = aggregates.get(name)
        if agg is None:
            continue
        lines.append(
            f"| {name} | {agg.total} | {agg.passed} "
            f"| {agg.pass_rate * 100:.1f}% | {agg.avg_execution_time:.4f} "
            f"| {agg.total_tokens} | {agg.avg_folding_ratio:.2f} "
            f"| {agg.total_memory_retrievals} |"
        )
    lines.append("")

    # Delta table
    if deltas:
        lines.append("### Deltas vs Baseline (baseline_dspy)\n")
        lines.append(
            "| Config | Pass Rate | Avg Time (s) "
            "| Tokens | Folding Ratio | Mem Retrievals |"
        )
        lines.append(
            "|--------|-----------|--------------|"
            "--------|---------------|----------------|"
        )
        for name in _CONFIG_ORDER:
            d = deltas.get(name)
            if d is None:
                continue
            lines.append(
                f"| {name} | {d['pass_rate'] * 100:+.1f}pp "
                f"| {d['avg_execution_time']:+.4f} "
                f"| {d['total_tokens']:+.0f} "
                f"| {d['avg_folding_ratio']:+.2f} "
                f"| {d['total_memory_retrievals']:+.0f} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"
