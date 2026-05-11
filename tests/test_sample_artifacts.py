"""Tests validating sample artifact schema and generated output schema.

Ensures committed sample artifacts under artifacts/evaluation/sample-offline/
have the expected structure, and that freshly generated artifacts match the
same schema. Also verifies no secrets leak into artifact output.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.eval_models import ScenarioCategory, Verdict
from benchmarks.eval_runner import main as runner_main, run_evaluation, write_artifacts

# Path to the committed sample artifacts
_SAMPLE_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "evaluation" / "sample-offline"

# Required top-level keys in results.json
_RESULTS_JSON_KEYS = {"metadata", "summary", "results"}
_METADATA_KEYS = {"run_id", "mode", "timestamp", "git_sha", "git_dirty", "python_version", "platform"}
_SUMMARY_KEYS = {"total", "passed", "failed", "errors", "pass_rate"}
_RESULT_KEYS = {
    "result_id", "scenario", "run_id", "mode", "verdict",
    "passed", "execution_time", "usage", "trace", "notes", "timestamp",
}
_SCENARIO_KEYS = {"scenario_id", "title", "category", "description", "tags"}

# Patterns indicating actual secret values (not env var name references)
_SECRET_VALUE_PATTERNS = [
    "sk-",       # OpenAI key prefix
    "Bearer ",   # auth header with value
    "password=", # password values
]


# -----------------------------------------------------------------------
# Committed sample artifacts — existence and structure
# -----------------------------------------------------------------------


class TestSampleArtifactsExist:
    """Verify the committed sample artifacts are present."""

    def test_sample_dir_exists(self) -> None:
        assert _SAMPLE_DIR.is_dir(), f"Sample artifact directory missing: {_SAMPLE_DIR}"

    @pytest.mark.parametrize("filename", ["results.json", "results.jsonl", "metadata.json", "summary.md"])
    def test_artifact_file_exists(self, filename: str) -> None:
        path = _SAMPLE_DIR / filename
        assert path.is_file(), f"Missing artifact: {path}"
        assert path.stat().st_size > 0, f"Empty artifact: {path}"


class TestSampleResultsJsonSchema:
    """Validate the schema of the committed results.json."""

    @pytest.fixture
    def data(self) -> dict:
        return json.loads((_SAMPLE_DIR / "results.json").read_text())

    def test_top_level_keys(self, data: dict) -> None:
        assert _RESULTS_JSON_KEYS <= set(data.keys())

    def test_metadata_keys(self, data: dict) -> None:
        assert _METADATA_KEYS <= set(data["metadata"].keys())

    def test_metadata_mode_is_offline(self, data: dict) -> None:
        assert data["metadata"]["mode"] == "offline"

    def test_metadata_run_id(self, data: dict) -> None:
        assert data["metadata"]["run_id"] == "sample-offline"

    def test_summary_keys(self, data: dict) -> None:
        assert _SUMMARY_KEYS <= set(data["summary"].keys())

    def test_summary_totals_consistent(self, data: dict) -> None:
        s = data["summary"]
        assert s["total"] == s["passed"] + s["failed"] + s["errors"]
        assert s["total"] == len(data["results"])

    def test_pass_rate_range(self, data: dict) -> None:
        assert 0.0 <= data["summary"]["pass_rate"] <= 1.0

    def test_results_is_list(self, data: dict) -> None:
        assert isinstance(data["results"], list)
        assert len(data["results"]) > 0

    def test_each_result_has_required_keys(self, data: dict) -> None:
        for r in data["results"]:
            assert _RESULT_KEYS <= set(r.keys()), f"Missing keys in result: {set(r.keys()) - _RESULT_KEYS}"

    def test_each_scenario_has_required_keys(self, data: dict) -> None:
        for r in data["results"]:
            assert _SCENARIO_KEYS <= set(r["scenario"].keys())

    def test_verdicts_are_valid(self, data: dict) -> None:
        valid = {v.value for v in Verdict}
        for r in data["results"]:
            assert r["verdict"] in valid

    def test_categories_are_valid(self, data: dict) -> None:
        valid = {c.value for c in ScenarioCategory}
        for r in data["results"]:
            assert r["scenario"]["category"] in valid

    def test_scenario_ids_unique(self, data: dict) -> None:
        ids = [r["scenario"]["scenario_id"] for r in data["results"]]
        assert len(ids) == len(set(ids))

    def test_execution_times_non_negative(self, data: dict) -> None:
        for r in data["results"]:
            assert r["execution_time"] >= 0.0


class TestSampleResultsJsonlSchema:
    """Validate the committed results.jsonl line-by-line."""

    @pytest.fixture
    def lines(self) -> list[dict]:
        text = (_SAMPLE_DIR / "results.jsonl").read_text().strip()
        return [json.loads(line) for line in text.split("\n")]

    def test_line_count_matches_results_json(self, lines: list[dict]) -> None:
        data = json.loads((_SAMPLE_DIR / "results.json").read_text())
        assert len(lines) == len(data["results"])

    def test_each_line_is_valid_json_with_keys(self, lines: list[dict]) -> None:
        for record in lines:
            assert _RESULT_KEYS <= set(record.keys())

    def test_jsonl_scenario_ids_match_json(self, lines: list[dict]) -> None:
        data = json.loads((_SAMPLE_DIR / "results.json").read_text())
        json_ids = {r["scenario"]["scenario_id"] for r in data["results"]}
        jsonl_ids = {r["scenario"]["scenario_id"] for r in lines}
        assert json_ids == jsonl_ids


class TestSampleMetadataJsonSchema:
    """Validate the committed metadata.json."""

    @pytest.fixture
    def meta(self) -> dict:
        return json.loads((_SAMPLE_DIR / "metadata.json").read_text())

    def test_metadata_keys(self, meta: dict) -> None:
        assert _METADATA_KEYS <= set(meta.keys())

    def test_mode_is_offline(self, meta: dict) -> None:
        assert meta["mode"] == "offline"

    def test_git_sha_present(self, meta: dict) -> None:
        assert isinstance(meta["git_sha"], str)
        assert len(meta["git_sha"]) > 0

    def test_timestamp_is_iso(self, meta: dict) -> None:
        from datetime import datetime
        # Should parse as ISO 8601
        datetime.fromisoformat(meta["timestamp"])


class TestSampleSummaryMd:
    """Validate the committed summary.md."""

    @pytest.fixture
    def md(self) -> str:
        return (_SAMPLE_DIR / "summary.md").read_text()

    def test_has_title(self, md: str) -> None:
        assert "# Evaluation Run Summary" in md

    def test_has_results_table(self, md: str) -> None:
        assert "| Total |" in md

    def test_has_scenarios_table(self, md: str) -> None:
        assert "| Scenario |" in md

    def test_run_id_present(self, md: str) -> None:
        assert "sample-offline" in md


# -----------------------------------------------------------------------
# No secrets in artifacts
# -----------------------------------------------------------------------


class TestNoSecretsInArtifacts:
    """Ensure no secrets or API keys leak into committed artifacts."""

    @pytest.mark.parametrize("filename", ["results.json", "results.jsonl", "metadata.json", "summary.md"])
    def test_no_secret_value_patterns(self, filename: str) -> None:
        content = (_SAMPLE_DIR / filename).read_text()
        for pattern in _SECRET_VALUE_PATTERNS:
            assert pattern not in content, (
                f"Potential secret value pattern '{pattern}' found in {filename}"
            )


# -----------------------------------------------------------------------
# Freshly generated output schema validation
# -----------------------------------------------------------------------


class TestGeneratedOutputSchema:
    """Validate schema of freshly generated artifacts matches expectations."""

    @pytest.mark.asyncio
    async def test_fresh_run_produces_valid_schema(self, tmp_path: Path) -> None:
        summary = await run_evaluation(run_id="schema-test")
        paths = write_artifacts(tmp_path, summary)

        # results.json
        data = json.loads(paths["results.json"].read_text())
        assert _RESULTS_JSON_KEYS <= set(data.keys())
        assert _METADATA_KEYS <= set(data["metadata"].keys())
        assert _SUMMARY_KEYS <= set(data["summary"].keys())
        assert data["summary"]["total"] == len(data["results"])
        for r in data["results"]:
            assert _RESULT_KEYS <= set(r.keys())
            assert _SCENARIO_KEYS <= set(r["scenario"].keys())

        # results.jsonl
        lines = paths["results.jsonl"].read_text().strip().split("\n")
        assert len(lines) == data["summary"]["total"]
        for line in lines:
            record = json.loads(line)
            assert _RESULT_KEYS <= set(record.keys())

        # metadata.json
        meta = json.loads(paths["metadata.json"].read_text())
        assert _METADATA_KEYS <= set(meta.keys())

    @pytest.mark.asyncio
    async def test_generated_category_coverage(self, tmp_path: Path) -> None:
        """Generated artifacts cover all scenario categories that have registered builders."""
        summary = await run_evaluation(run_id="coverage-test")
        write_artifacts(tmp_path, summary)
        data = json.loads((tmp_path / "results.json").read_text())
        categories = {r["scenario"]["category"] for r in data["results"]}
        # Categories with registered scenario builders (new research categories
        # like ablation, tool_agent, swe_task, human_review are added
        # incrementally by later stories).
        expected_with_builders = {
            "baseline", "long_context", "folding", "memory",
            "combined", "robustness", "tool_agent", "swe_task",
            "terminal_bench", "browsecomp", "osworld", "tool_safety",
        }
        assert categories == expected_with_builders

    def test_cli_generates_valid_artifacts(self, tmp_path: Path) -> None:
        out = tmp_path / "cli-schema"
        rc = runner_main([
            "--output-dir", str(out),
            "--run-id", "cli-schema-test",
            "--category", "baseline",
        ])
        assert rc == 0
        data = json.loads((out / "results.json").read_text())
        assert _RESULTS_JSON_KEYS <= set(data.keys())
        assert data["metadata"]["run_id"] == "cli-schema-test"
        for r in data["results"]:
            assert _RESULT_KEYS <= set(r.keys())


# -----------------------------------------------------------------------
# No live provider outputs
# -----------------------------------------------------------------------


class TestNoLiveProviderOutputs:
    """Ensure sample artifacts contain only offline mode results."""

    def test_all_results_are_offline_mode(self) -> None:
        data = json.loads((_SAMPLE_DIR / "results.json").read_text())
        for r in data["results"]:
            assert r["mode"] == "offline"

    def test_no_real_model_usage(self) -> None:
        """Usage records contain only fake-model entries, not real providers."""
        real_providers = {"gpt-4", "gpt-3.5", "claude", "openai", "anthropic"}
        data = json.loads((_SAMPLE_DIR / "results.json").read_text())
        for r in data["results"]:
            for model_name in r["usage"]["model_usage"]:
                assert model_name not in real_providers, (
                    f"Real provider model '{model_name}' found in usage"
                )
