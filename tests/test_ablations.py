"""Tests for the ablation study runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.ablations import (
    ALL_CONFIGS,
    BASELINE_DSPY,
    FOLDING_MEMORY,
    FOLDING_ONLY,
    MEMORY_ONLY,
    AblationRunner,
    compute_aggregates,
    compute_deltas,
    generate_ablation_summary_md,
)
from benchmarks.eval_models import (
    AblationConfig,
    EvalMode,
    EvalResult,
    FoldingRecord,
    MemoryRecord,
    ScenarioCategory,
    ScenarioDefinition,
    TraceSummary,
    UsageRecord,
    Verdict,
)
from benchmarks.eval_runner import (
    generate_summary_md,
    main,
    run_evaluation,
    write_artifacts,
)
from benchmarks.scenarios import build_baseline_inputs


# -----------------------------------------------------------------------
# Ablation config definitions
# -----------------------------------------------------------------------


class TestAblationConfigs:
    def test_four_configs_defined(self) -> None:
        assert len(ALL_CONFIGS) == 4

    def test_config_names(self) -> None:
        names = {c.config_name for c in ALL_CONFIGS}
        assert names == {"baseline_dspy", "folding_only", "memory_only", "folding_memory"}

    def test_baseline_has_nothing_enabled(self) -> None:
        assert not BASELINE_DSPY.folding_enabled
        assert not BASELINE_DSPY.memory_enabled

    def test_folding_only_flags(self) -> None:
        assert FOLDING_ONLY.folding_enabled
        assert not FOLDING_ONLY.memory_enabled

    def test_memory_only_flags(self) -> None:
        assert not MEMORY_ONLY.folding_enabled
        assert MEMORY_ONLY.memory_enabled

    def test_folding_memory_flags(self) -> None:
        assert FOLDING_MEMORY.folding_enabled
        assert FOLDING_MEMORY.memory_enabled

    def test_configs_are_frozen(self) -> None:
        with pytest.raises(AttributeError):
            BASELINE_DSPY.config_name = "oops"  # type: ignore[misc]

    def test_configs_serialize(self) -> None:
        for cfg in ALL_CONFIGS:
            d = cfg.to_dict()
            assert d["config_name"] == cfg.config_name
            assert isinstance(d["folding_enabled"], bool)
            assert isinstance(d["memory_enabled"], bool)


# -----------------------------------------------------------------------
# Ablation runner
# -----------------------------------------------------------------------


class TestAblationRunner:
    @pytest.mark.asyncio
    async def test_produces_four_results_per_scenario(self) -> None:
        inputs = build_baseline_inputs("abl-test")
        runner = AblationRunner(run_id="abl-test")
        results = await runner.run(inputs)

        assert len(results) == len(inputs) * 4

    @pytest.mark.asyncio
    async def test_each_scenario_has_all_configs(self) -> None:
        inputs = build_baseline_inputs("abl-cfg")
        runner = AblationRunner(run_id="abl-cfg")
        results = await runner.run(inputs)

        # Group by scenario_id
        by_scenario: dict[str, list[EvalResult]] = {}
        for r in results:
            by_scenario.setdefault(r.scenario.scenario_id, []).append(r)

        for scenario_id, group in by_scenario.items():
            config_names = {r.ablation.config_name for r in group if r.ablation}
            assert config_names == {
                "baseline_dspy",
                "folding_only",
                "memory_only",
                "folding_memory",
            }, f"Missing configs for {scenario_id}"

    @pytest.mark.asyncio
    async def test_results_carry_ablation_config(self) -> None:
        inputs = build_baseline_inputs("abl-tag")[:1]
        runner = AblationRunner(run_id="abl-tag")
        results = await runner.run(inputs)

        for r in results:
            assert r.ablation is not None
            assert isinstance(r.ablation, AblationConfig)

    @pytest.mark.asyncio
    async def test_all_results_are_offline(self) -> None:
        inputs = build_baseline_inputs("abl-offline")[:1]
        runner = AblationRunner(run_id="abl-offline")
        results = await runner.run(inputs)

        for r in results:
            assert r.mode == EvalMode.OFFLINE

    @pytest.mark.asyncio
    async def test_results_accumulate_in_runner(self) -> None:
        inputs = build_baseline_inputs("abl-acc")[:1]
        runner = AblationRunner(run_id="abl-acc")
        results = await runner.run(inputs)

        assert runner.results == results

    @pytest.mark.asyncio
    async def test_results_serialize_to_json(self) -> None:
        inputs = build_baseline_inputs("abl-json")[:1]
        runner = AblationRunner(run_id="abl-json")
        results = await runner.run(inputs)

        for r in results:
            d = r.to_dict()
            assert "ablation" in d
            assert d["ablation"]["config_name"] in {
                "baseline_dspy",
                "folding_only",
                "memory_only",
                "folding_memory",
            }
            # Round-trip through JSON
            json.loads(json.dumps(d))


# -----------------------------------------------------------------------
# Aggregate computation
# -----------------------------------------------------------------------


def _make_result(
    config_name: str,
    passed: bool = True,
    exec_time: float = 0.1,
    tokens: int = 100,
    folding_ratio: float = 1.0,
    mem_retrieved: int = 0,
) -> EvalResult:
    """Helper to build a minimal EvalResult with ablation config."""
    scenario = ScenarioDefinition(
        scenario_id="test-scenario",
        title="Test",
        category=ScenarioCategory.BASELINE,
    )
    return EvalResult(
        scenario=scenario,
        run_id="agg-test",
        mode=EvalMode.OFFLINE,
        verdict=Verdict.PASS if passed else Verdict.FAIL,
        execution_time=exec_time,
        usage=UsageRecord(model_usage={"fake-model": {"total": tokens}}),
        folding=FoldingRecord(compression_ratio=folding_ratio) if folding_ratio != 1.0 else None,
        memory=MemoryRecord(memories_retrieved=mem_retrieved) if mem_retrieved > 0 else None,
        trace=TraceSummary(),
        ablation=AblationConfig(config_name=config_name),
    )


class TestComputeAggregates:
    def test_groups_by_config(self) -> None:
        results = [
            _make_result("baseline_dspy"),
            _make_result("baseline_dspy"),
            _make_result("folding_only"),
        ]
        aggs = compute_aggregates(results)
        assert "baseline_dspy" in aggs
        assert "folding_only" in aggs
        assert aggs["baseline_dspy"].total == 2
        assert aggs["folding_only"].total == 1

    def test_pass_rate_computed(self) -> None:
        results = [
            _make_result("baseline_dspy", passed=True),
            _make_result("baseline_dspy", passed=False),
        ]
        aggs = compute_aggregates(results)
        assert aggs["baseline_dspy"].pass_rate == pytest.approx(0.5)

    def test_avg_execution_time(self) -> None:
        results = [
            _make_result("baseline_dspy", exec_time=0.1),
            _make_result("baseline_dspy", exec_time=0.3),
        ]
        aggs = compute_aggregates(results)
        assert aggs["baseline_dspy"].avg_execution_time == pytest.approx(0.2)

    def test_total_tokens(self) -> None:
        results = [
            _make_result("baseline_dspy", tokens=100),
            _make_result("baseline_dspy", tokens=200),
        ]
        aggs = compute_aggregates(results)
        assert aggs["baseline_dspy"].total_tokens == 300

    def test_avg_folding_ratio(self) -> None:
        results = [
            _make_result("folding_only", folding_ratio=0.5),
            _make_result("folding_only", folding_ratio=0.7),
        ]
        aggs = compute_aggregates(results)
        assert aggs["folding_only"].avg_folding_ratio == pytest.approx(0.6)

    def test_memory_retrievals(self) -> None:
        results = [
            _make_result("memory_only", mem_retrieved=3),
            _make_result("memory_only", mem_retrieved=5),
        ]
        aggs = compute_aggregates(results)
        assert aggs["memory_only"].total_memory_retrievals == 8


class TestComputeDeltas:
    def test_deltas_relative_to_baseline(self) -> None:
        results = [
            _make_result("baseline_dspy", passed=True, exec_time=0.2, tokens=100),
            _make_result("folding_only", passed=True, exec_time=0.1, tokens=80),
        ]
        aggs = compute_aggregates(results)
        deltas = compute_deltas(aggs)

        assert "folding_only" in deltas
        assert "baseline_dspy" not in deltas  # baseline excluded
        assert deltas["folding_only"]["avg_execution_time"] == pytest.approx(-0.1)
        assert deltas["folding_only"]["total_tokens"] == pytest.approx(-20.0)

    def test_no_baseline_returns_empty(self) -> None:
        results = [_make_result("folding_only")]
        aggs = compute_aggregates(results)
        deltas = compute_deltas(aggs)
        assert deltas == {}

    def test_pass_rate_delta(self) -> None:
        results = [
            _make_result("baseline_dspy", passed=False),
            _make_result("folding_memory", passed=True),
        ]
        aggs = compute_aggregates(results)
        deltas = compute_deltas(aggs)
        assert deltas["folding_memory"]["pass_rate"] == pytest.approx(1.0)


# -----------------------------------------------------------------------
# Markdown summary
# -----------------------------------------------------------------------


class TestAblationSummaryMd:
    def test_contains_aggregate_table(self) -> None:
        results = [_make_result(c.config_name) for c in ALL_CONFIGS]
        md = generate_ablation_summary_md(results)
        assert "## Ablation Study" in md
        assert "### Aggregate Metrics" in md
        assert "baseline_dspy" in md
        assert "folding_only" in md

    def test_contains_delta_table(self) -> None:
        results = [_make_result(c.config_name) for c in ALL_CONFIGS]
        md = generate_ablation_summary_md(results)
        assert "### Deltas vs Baseline" in md

    def test_empty_results(self) -> None:
        md = generate_ablation_summary_md([])
        assert "## Ablation Study" in md


# -----------------------------------------------------------------------
# Integration with eval_runner
# -----------------------------------------------------------------------


class TestAblationViaEvalRunner:
    @pytest.mark.asyncio
    async def test_ablation_flag_produces_four_per_scenario(self) -> None:
        summary = await run_evaluation(
            categories={ScenarioCategory.BASELINE},
            run_id="abl-integ",
            ablation=True,
        )
        # 3 baseline scenarios * 4 configs = 12 results
        assert summary.total == 12
        # All results have ablation config
        for r in summary.results:
            assert r.ablation is not None

    @pytest.mark.asyncio
    async def test_ablation_summary_md_included(self) -> None:
        summary = await run_evaluation(
            categories={ScenarioCategory.BASELINE},
            run_id="abl-md",
            ablation=True,
        )
        md = generate_summary_md(summary)
        assert "## Ablation Study" in md
        assert "### Aggregate Metrics" in md
        assert "### Deltas vs Baseline" in md

    @pytest.mark.asyncio
    async def test_ablation_artifacts_written(self, tmp_path: Path) -> None:
        summary = await run_evaluation(
            categories={ScenarioCategory.BASELINE},
            run_id="abl-artifacts",
            ablation=True,
        )
        write_artifacts(tmp_path, summary)
        # summary.md should contain ablation tables
        md = (tmp_path / "summary.md").read_text()
        assert "Ablation Study" in md

        # results.json should have ablation in records
        data = json.loads((tmp_path / "results.json").read_text())
        for rec in data["results"]:
            assert "ablation" in rec

    def test_ablation_cli_flag(self) -> None:
        from benchmarks.eval_runner import build_parser

        parser = build_parser()
        args = parser.parse_args(["--ablation"])
        assert args.ablation is True

    def test_ablation_cli_default_off(self) -> None:
        from benchmarks.eval_runner import build_parser

        parser = build_parser()
        args = parser.parse_args([])
        assert args.ablation is False

    def test_ablation_cli_runs(self, tmp_path: Path) -> None:
        out = tmp_path / "abl-cli"
        rc = main([
            "--ablation",
            "--category", "baseline",
            "--output-dir", str(out),
            "--run-id", "abl-cli-test",
        ])
        assert rc == 0
        data = json.loads((out / "results.json").read_text())
        assert len(data["results"]) == 12  # 3 baseline * 4 configs
        md = (out / "summary.md").read_text()
        assert "Ablation Study" in md


# -----------------------------------------------------------------------
# No live provider calls
# -----------------------------------------------------------------------


class TestAblationOfflineGuarantees:
    def test_no_requests_import(self) -> None:
        import benchmarks.ablations as mod

        source = Path(mod.__file__).read_text()
        assert "import requests" not in source

    @pytest.mark.asyncio
    async def test_full_ablation_is_offline(self) -> None:
        summary = await run_evaluation(
            categories={ScenarioCategory.BASELINE},
            run_id="abl-offline-proof",
            ablation=True,
        )
        for r in summary.results:
            assert r.mode == EvalMode.OFFLINE
