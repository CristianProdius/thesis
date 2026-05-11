"""Tests for the evaluation runner CLI and artifact writer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.eval_models import (
    EvalMode,
    EvalRunSummary,
    RunMetadata,
    ScenarioCategory,
    Verdict,
)
from benchmarks.eval_runner import (
    build_parser,
    collect_inputs,
    collect_robustness_cases,
    generate_run_id,
    generate_summary_md,
    main,
    run_evaluation,
    write_artifacts,
)


# -----------------------------------------------------------------------
# Run ID generation
# -----------------------------------------------------------------------


class TestGenerateRunId:
    def test_returns_string(self) -> None:
        rid = generate_run_id()
        assert isinstance(rid, str)
        assert len(rid) > 0

    def test_unique_across_calls(self) -> None:
        ids = {generate_run_id() for _ in range(10)}
        assert len(ids) == 10

    def test_contains_timestamp_prefix(self) -> None:
        rid = generate_run_id()
        # Format: YYYYMMDDTHHMMSSz-hexchars
        assert "T" in rid
        assert "Z" in rid


# -----------------------------------------------------------------------
# Input collection
# -----------------------------------------------------------------------


class TestCollectInputs:
    def test_all_categories_returns_inputs(self) -> None:
        inputs = collect_inputs(categories=None, run_id="test-run")
        assert len(inputs) > 0
        # Should include baseline, long_context, folding, memory, combined
        categories = {i.scenario.category for i in inputs}
        assert ScenarioCategory.BASELINE in categories
        assert ScenarioCategory.FOLDING in categories
        assert ScenarioCategory.MEMORY in categories

    def test_single_category_filter(self) -> None:
        inputs = collect_inputs(
            categories={ScenarioCategory.BASELINE},
            run_id="test-run",
        )
        assert len(inputs) > 0
        for inp in inputs:
            assert inp.scenario.category == ScenarioCategory.BASELINE

    def test_multiple_category_filter(self) -> None:
        inputs = collect_inputs(
            categories={ScenarioCategory.BASELINE, ScenarioCategory.FOLDING},
            run_id="test-run",
        )
        categories = {i.scenario.category for i in inputs}
        assert categories <= {ScenarioCategory.BASELINE, ScenarioCategory.FOLDING}

    def test_scenario_id_filter(self) -> None:
        inputs = collect_inputs(
            categories=None,
            run_id="test-run",
            scenario_ids={"baseline-simple-qa"},
        )
        assert len(inputs) == 1
        assert inputs[0].scenario.scenario_id == "baseline-simple-qa"

    def test_no_duplicates(self) -> None:
        inputs = collect_inputs(categories=None, run_id="test-run")
        ids = [i.scenario.scenario_id for i in inputs]
        assert len(ids) == len(set(ids))

    def test_run_id_propagated(self) -> None:
        inputs = collect_inputs(categories=None, run_id="my-run")
        for inp in inputs:
            assert inp.run_id == "my-run"


# -----------------------------------------------------------------------
# Robustness case collection
# -----------------------------------------------------------------------


class TestCollectRobustnessCases:
    def test_all_cases_returned(self) -> None:
        cases = collect_robustness_cases(run_id="test-run")
        # 6 from build_robustness_cases + 1 malformed payload
        assert len(cases) == 7

    def test_scenario_id_filter(self) -> None:
        cases = collect_robustness_cases(
            run_id="test-run",
            scenario_ids={"robustness-missing-credentials"},
        )
        assert len(cases) == 1

    def test_includes_malformed_payload(self) -> None:
        cases = collect_robustness_cases(run_id="test-run")
        ids = {c.scenario_input.scenario.scenario_id for c in cases}
        assert "robustness-malformed-payload" in ids


# -----------------------------------------------------------------------
# Evaluation execution
# -----------------------------------------------------------------------


class TestRunEvaluation:
    @pytest.mark.asyncio
    async def test_offline_run_produces_summary(self) -> None:
        summary = await run_evaluation(
            categories={ScenarioCategory.BASELINE},
            run_id="test-offline",
        )
        assert isinstance(summary, EvalRunSummary)
        assert summary.total > 0
        assert summary.metadata.mode == EvalMode.OFFLINE
        assert summary.metadata.run_id == "test-offline"

    @pytest.mark.asyncio
    async def test_all_categories_run(self) -> None:
        summary = await run_evaluation(run_id="test-all")
        assert summary.total > 0
        categories = {r.scenario.category for r in summary.results}
        # Should include multiple categories
        assert len(categories) >= 3

    @pytest.mark.asyncio
    async def test_scenario_id_filter(self) -> None:
        summary = await run_evaluation(
            scenario_ids={"baseline-simple-qa"},
            run_id="test-filter",
        )
        assert summary.total == 1
        assert summary.results[0].scenario.scenario_id == "baseline-simple-qa"

    @pytest.mark.asyncio
    async def test_robustness_included_by_default(self) -> None:
        summary = await run_evaluation(run_id="test-robust")
        categories = {r.scenario.category for r in summary.results}
        assert ScenarioCategory.ROBUSTNESS in categories

    @pytest.mark.asyncio
    async def test_robustness_excluded_when_filtered(self) -> None:
        summary = await run_evaluation(
            categories={ScenarioCategory.BASELINE},
            run_id="test-no-robust",
        )
        categories = {r.scenario.category for r in summary.results}
        assert ScenarioCategory.ROBUSTNESS not in categories

    @pytest.mark.asyncio
    async def test_results_have_verdicts(self) -> None:
        summary = await run_evaluation(
            categories={ScenarioCategory.BASELINE},
            run_id="test-verdicts",
        )
        for r in summary.results:
            assert r.verdict in (Verdict.PASS, Verdict.FAIL, Verdict.ERROR)

    @pytest.mark.asyncio
    async def test_auto_generated_run_id(self) -> None:
        summary = await run_evaluation(
            categories={ScenarioCategory.BASELINE},
        )
        assert summary.metadata.run_id
        assert "T" in summary.metadata.run_id  # timestamp format


# -----------------------------------------------------------------------
# Artifact writing
# -----------------------------------------------------------------------


class TestWriteArtifacts:
    @pytest.mark.asyncio
    async def test_writes_all_artifact_files(self, tmp_path: Path) -> None:
        summary = await run_evaluation(
            categories={ScenarioCategory.BASELINE},
            run_id="test-artifacts",
        )
        paths = write_artifacts(tmp_path, summary)

        assert "results.json" in paths
        assert "results.jsonl" in paths
        assert "metadata.json" in paths
        assert "summary.md" in paths

        for name, path in paths.items():
            assert path.exists(), f"{name} not written"
            assert path.stat().st_size > 0, f"{name} is empty"

    @pytest.mark.asyncio
    async def test_results_json_is_valid(self, tmp_path: Path) -> None:
        summary = await run_evaluation(
            categories={ScenarioCategory.BASELINE},
            run_id="test-json",
        )
        write_artifacts(tmp_path, summary)

        data = json.loads((tmp_path / "results.json").read_text())
        assert "metadata" in data
        assert "results" in data
        assert "summary" in data
        assert data["metadata"]["run_id"] == "test-json"
        assert len(data["results"]) == summary.total

    @pytest.mark.asyncio
    async def test_results_jsonl_has_one_line_per_result(self, tmp_path: Path) -> None:
        summary = await run_evaluation(
            categories={ScenarioCategory.BASELINE},
            run_id="test-jsonl",
        )
        write_artifacts(tmp_path, summary)

        lines = (tmp_path / "results.jsonl").read_text().strip().split("\n")
        assert len(lines) == summary.total
        for line in lines:
            record = json.loads(line)
            assert "scenario" in record
            assert "verdict" in record

    @pytest.mark.asyncio
    async def test_metadata_json_matches_run(self, tmp_path: Path) -> None:
        summary = await run_evaluation(
            categories={ScenarioCategory.BASELINE},
            run_id="test-meta",
        )
        write_artifacts(tmp_path, summary)

        meta = json.loads((tmp_path / "metadata.json").read_text())
        assert meta["run_id"] == "test-meta"
        assert meta["mode"] == "offline"
        assert "git_sha" in meta

    @pytest.mark.asyncio
    async def test_summary_md_contains_table(self, tmp_path: Path) -> None:
        summary = await run_evaluation(
            categories={ScenarioCategory.BASELINE},
            run_id="test-md",
        )
        write_artifacts(tmp_path, summary)

        md = (tmp_path / "summary.md").read_text()
        assert "# Evaluation Run Summary" in md
        assert "| Total |" in md
        assert "| Scenario |" in md
        assert "test-md" in md

    @pytest.mark.asyncio
    async def test_creates_nested_output_dir(self, tmp_path: Path) -> None:
        nested = tmp_path / "deep" / "nested" / "dir"
        summary = await run_evaluation(
            categories={ScenarioCategory.BASELINE},
            run_id="test-nested",
        )
        write_artifacts(nested, summary)
        assert nested.exists()
        assert (nested / "results.json").exists()


# -----------------------------------------------------------------------
# Summary markdown generation
# -----------------------------------------------------------------------


class TestGenerateSummaryMd:
    def test_contains_run_metadata(self) -> None:
        meta = RunMetadata(
            run_id="test-123",
            mode=EvalMode.OFFLINE,
            timestamp="2026-01-01T00:00:00+00:00",
            git_sha="abc1234",
            git_dirty=False,
            python_version="3.12.0",
            platform="macOS-15.0",
        )
        summary = EvalRunSummary(metadata=meta, results=[])
        md = generate_summary_md(summary)
        assert "test-123" in md
        assert "offline" in md
        assert "abc1234" in md

    def test_zero_results_renders(self) -> None:
        meta = RunMetadata.capture(run_id="empty", mode=EvalMode.OFFLINE)
        summary = EvalRunSummary(metadata=meta, results=[])
        md = generate_summary_md(summary)
        assert "| 0 |" in md


# -----------------------------------------------------------------------
# CLI parser
# -----------------------------------------------------------------------


class TestBuildParser:
    def test_default_mode_is_offline(self) -> None:
        parser = build_parser()
        args = parser.parse_args([])
        assert args.mode == "offline"

    def test_category_filter(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["--category", "baseline", "folding"])
        assert args.category == ["baseline", "folding"]

    def test_scenario_filter(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["--scenario", "baseline-simple-qa"])
        assert args.scenario == ["baseline-simple-qa"]

    def test_output_dir(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["--output-dir", "/tmp/test-out"])
        assert args.output_dir == "/tmp/test-out"

    def test_custom_run_id(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["--run-id", "my-run"])
        assert args.run_id == "my-run"


# -----------------------------------------------------------------------
# CLI main()
# -----------------------------------------------------------------------


class TestMainCli:
    def test_live_mode_rejected(self) -> None:
        rc = main(["--mode", "live"])
        assert rc == 1

    def test_offline_run_succeeds(self, tmp_path: Path) -> None:
        out = tmp_path / "output"
        rc = main([
            "--category", "baseline",
            "--output-dir", str(out),
            "--run-id", "cli-test",
        ])
        assert rc == 0
        assert (out / "results.json").exists()
        assert (out / "results.jsonl").exists()
        assert (out / "metadata.json").exists()
        assert (out / "summary.md").exists()

    def test_scenario_filter_via_cli(self, tmp_path: Path) -> None:
        out = tmp_path / "filtered"
        rc = main([
            "--scenario", "baseline-simple-qa",
            "--output-dir", str(out),
            "--run-id", "cli-filter",
        ])
        assert rc == 0
        data = json.loads((out / "results.json").read_text())
        assert len(data["results"]) == 1
        assert data["results"][0]["scenario"]["scenario_id"] == "baseline-simple-qa"

    def test_full_offline_run(self, tmp_path: Path) -> None:
        out = tmp_path / "full"
        rc = main([
            "--output-dir", str(out),
            "--run-id", "cli-full",
        ])
        assert rc == 0
        data = json.loads((out / "results.json").read_text())
        # Should have scenarios from multiple categories
        categories = {r["scenario"]["category"] for r in data["results"]}
        assert len(categories) >= 3

    def test_default_output_dir(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # Ensure default artifacts go under artifacts/evaluation/<run-id>
        monkeypatch.chdir(tmp_path)
        rc = main([
            "--category", "baseline",
            "--run-id", "default-dir-test",
        ])
        assert rc == 0
        expected = tmp_path / "artifacts" / "evaluation" / "default-dir-test"
        assert expected.exists()
        assert (expected / "results.json").exists()


# -----------------------------------------------------------------------
# No live provider calls
# -----------------------------------------------------------------------


class TestOfflineGuarantees:
    def test_no_requests_import(self) -> None:
        """eval_runner must not import requests (live HTTP client)."""
        import benchmarks.eval_runner as mod

        source = Path(mod.__file__).read_text()
        assert "import requests" not in source

    @pytest.mark.asyncio
    async def test_full_run_is_offline(self) -> None:
        """Full evaluation run must complete without network access."""
        summary = await run_evaluation(run_id="offline-proof")
        assert summary.total > 0
        for r in summary.results:
            assert r.mode == EvalMode.OFFLINE
