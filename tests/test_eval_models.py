"""Tests for the deterministic evaluation data model."""

import json

from benchmarks.eval_models import (
    AblationConfig,
    EvalMode,
    EvalResult,
    EvalRunSummary,
    FailureAnalysisRecord,
    FailureCategory,
    FoldingRecord,
    HumanReviewRecord,
    MemoryRecord,
    RunMetadata,
    ScenarioCategory,
    ScenarioDefinition,
    TraceSummary,
    UsageRecord,
    Verdict,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_scenario(**overrides):
    defaults = {
        "scenario_id": "baseline-simple-qa",
        "title": "Simple QA",
        "category": ScenarioCategory.BASELINE,
        "description": "Baseline single-hop question answering.",
        "tags": ("qa", "baseline"),
    }
    defaults.update(overrides)
    return ScenarioDefinition(**defaults)


def _make_result(**overrides):
    defaults = {
        "scenario": _make_scenario(),
        "run_id": "run-001",
        "mode": EvalMode.OFFLINE,
        "verdict": Verdict.PASS,
        "execution_time": 0.42,
        "usage": UsageRecord(
            model_usage={"fake-model": {"input_tokens": 100, "output_tokens": 50}}
        ),
        "folding": FoldingRecord(
            sessions_used=2,
            total_original_tokens=5000,
            current_tokens=3000,
            compression_ratio=0.6,
            summaries_count=1,
        ),
        "memory": MemoryRecord(
            memories_retrieved=3,
            memories_added=1,
            memory_context_tokens=200,
            scope="user",
        ),
        "trace": TraceSummary(steps=["retrieve", "execute", "store"], notes="ok"),
        "notes": "deterministic run",
    }
    defaults.update(overrides)
    return EvalResult(**defaults)


# ---------------------------------------------------------------------------
# ScenarioDefinition
# ---------------------------------------------------------------------------


class TestScenarioDefinition:
    def test_to_dict_category_is_string(self):
        s = _make_scenario()
        d = s.to_dict()
        assert d["category"] == "baseline"
        assert isinstance(d["tags"], list)

    def test_frozen(self):
        s = _make_scenario()
        try:
            s.scenario_id = "other"  # type: ignore[misc]
            assert False, "Should be frozen"
        except AttributeError:
            pass


# ---------------------------------------------------------------------------
# RunMetadata
# ---------------------------------------------------------------------------


class TestRunMetadata:
    def test_capture_returns_metadata(self):
        meta = RunMetadata.capture("test-run")
        assert meta.run_id == "test-run"
        assert meta.mode == EvalMode.OFFLINE
        assert "python" not in meta.git_sha  # sanity
        assert isinstance(meta.python_version, str)

    def test_to_dict_mode_is_string(self):
        meta = RunMetadata.capture("r1", mode=EvalMode.LIVE)
        d = meta.to_dict()
        assert d["mode"] == "live"


# ---------------------------------------------------------------------------
# EvalResult serialization
# ---------------------------------------------------------------------------


class TestEvalResult:
    def test_to_dict_is_json_serializable(self):
        r = _make_result()
        d = r.to_dict()
        serialized = json.dumps(d)
        assert isinstance(serialized, str)
        roundtrip = json.loads(serialized)
        assert roundtrip["verdict"] == "pass"
        assert roundtrip["passed"] is True

    def test_to_json_string(self):
        r = _make_result()
        s = r.to_json(indent=2)
        parsed = json.loads(s)
        assert parsed["scenario"]["scenario_id"] == "baseline-simple-qa"

    def test_to_jsonl_line_is_single_line(self):
        r = _make_result()
        line = r.to_jsonl_line()
        assert "\n" not in line
        parsed = json.loads(line)
        assert parsed["execution_time"] == 0.42

    def test_passed_property(self):
        assert _make_result(verdict=Verdict.PASS).passed is True
        assert _make_result(verdict=Verdict.FAIL).passed is False
        assert _make_result(verdict=Verdict.ERROR).passed is False

    def test_result_id_deterministic(self):
        r = _make_result()
        assert r.result_id == r.result_id  # same object
        # Different timestamps produce different IDs
        r2 = _make_result(timestamp="2099-01-01T00:00:00+00:00")
        # They differ because timestamp differs
        assert r.result_id != r2.result_id or r.timestamp == r2.timestamp

    def test_none_folding_and_memory(self):
        r = _make_result(folding=None, memory=None)
        d = r.to_dict()
        assert d["folding"] is None
        assert d["memory"] is None
        # Still JSON-serializable
        json.dumps(d)

    def test_all_required_fields_present(self):
        """Verify the result dict contains every field from the AC."""
        r = _make_result()
        d = r.to_dict()
        required = {
            "result_id",
            "scenario",
            "run_id",
            "mode",
            "verdict",
            "passed",
            "execution_time",
            "usage",
            "folding",
            "memory",
            "trace",
            "notes",
            "timestamp",
        }
        assert required.issubset(d.keys())

    def test_folding_fields(self):
        r = _make_result()
        f = r.to_dict()["folding"]
        assert f["sessions_used"] == 2
        assert f["compression_ratio"] == 0.6
        assert f["summaries_count"] == 1

    def test_memory_fields(self):
        r = _make_result()
        m = r.to_dict()["memory"]
        assert m["memories_retrieved"] == 3
        assert m["scope"] == "user"


# ---------------------------------------------------------------------------
# EvalRunSummary
# ---------------------------------------------------------------------------


class TestEvalRunSummary:
    def test_aggregate_stats(self):
        meta = RunMetadata.capture("run-agg")
        summary = EvalRunSummary(metadata=meta)
        summary.results.append(_make_result(verdict=Verdict.PASS))
        summary.results.append(_make_result(verdict=Verdict.FAIL))
        summary.results.append(_make_result(verdict=Verdict.ERROR))

        assert summary.total == 3
        assert summary.passed == 1
        assert summary.failed == 1
        assert summary.errors == 1
        assert abs(summary.pass_rate - 1 / 3) < 1e-9

    def test_to_json(self):
        meta = RunMetadata.capture("run-json")
        summary = EvalRunSummary(metadata=meta)
        summary.results.append(_make_result())
        s = summary.to_json()
        parsed = json.loads(s)
        assert parsed["summary"]["total"] == 1
        assert len(parsed["results"]) == 1

    def test_to_jsonl(self):
        meta = RunMetadata.capture("run-jsonl")
        summary = EvalRunSummary(metadata=meta)
        summary.results.append(_make_result())
        summary.results.append(_make_result(verdict=Verdict.FAIL))
        lines = summary.to_jsonl().split("\n")
        assert len(lines) == 2
        for line in lines:
            json.loads(line)  # each line is valid JSON

    def test_empty_run(self):
        meta = RunMetadata.capture("run-empty")
        summary = EvalRunSummary(metadata=meta)
        assert summary.total == 0
        assert summary.pass_rate == 0.0
        d = summary.to_dict()
        json.dumps(d)  # still serializable


# ---------------------------------------------------------------------------
# RS-001: New ScenarioCategory values
# ---------------------------------------------------------------------------


class TestNewScenarioCategories:
    def test_ablation_category_exists(self):
        assert ScenarioCategory.ABLATION.value == "ablation"

    def test_tool_agent_category_exists(self):
        assert ScenarioCategory.TOOL_AGENT.value == "tool_agent"

    def test_swe_task_category_exists(self):
        assert ScenarioCategory.SWE_TASK.value == "swe_task"

    def test_human_review_category_exists(self):
        assert ScenarioCategory.HUMAN_REVIEW.value == "human_review"

    def test_old_categories_still_exist(self):
        for name in ("BASELINE", "LONG_CONTEXT", "FOLDING", "MEMORY", "COMBINED", "ROBUSTNESS"):
            assert hasattr(ScenarioCategory, name)


# ---------------------------------------------------------------------------
# RS-001: AblationConfig
# ---------------------------------------------------------------------------


class TestAblationConfig:
    def test_to_dict(self):
        cfg = AblationConfig(
            config_name="folding_only",
            folding_enabled=True,
            memory_enabled=False,
            description="Folding subsystem only",
        )
        d = cfg.to_dict()
        assert d["config_name"] == "folding_only"
        assert d["folding_enabled"] is True
        assert d["memory_enabled"] is False
        serialized = json.dumps(d)
        assert isinstance(serialized, str)

    def test_frozen(self):
        cfg = AblationConfig(config_name="baseline_dspy")
        try:
            cfg.config_name = "other"  # type: ignore[misc]
            assert False, "Should be frozen"
        except AttributeError:
            pass


# ---------------------------------------------------------------------------
# RS-001: FailureAnalysisRecord
# ---------------------------------------------------------------------------


class TestFailureAnalysisRecord:
    def test_all_categories(self):
        expected = {
            "lost_in_middle", "bad_retrieval", "over_compression",
            "memory_pollution", "tool_misuse", "provider_error",
            "validation_error", "unknown",
        }
        assert {c.value for c in FailureCategory} == expected

    def test_to_dict_serializes_category(self):
        rec = FailureAnalysisRecord(
            category=FailureCategory.BAD_RETRIEVAL,
            evidence="Retrieved irrelevant passage",
            suggested_mitigation="Improve embedding model",
        )
        d = rec.to_dict()
        assert d["category"] == "bad_retrieval"
        assert d["evidence"] == "Retrieved irrelevant passage"
        serialized = json.dumps(d)
        assert isinstance(serialized, str)


# ---------------------------------------------------------------------------
# RS-001: HumanReviewRecord
# ---------------------------------------------------------------------------


class TestHumanReviewRecord:
    def test_to_dict(self):
        rec = HumanReviewRecord(
            reviewer_id="reviewer-1",
            correctness=4,
            grounding=5,
            completeness=3,
            conciseness=4,
            trace_usefulness=2,
            notes="Good overall",
        )
        d = rec.to_dict()
        assert d["reviewer_id"] == "reviewer-1"
        assert d["correctness"] == 4
        assert "timestamp" in d
        serialized = json.dumps(d)
        assert isinstance(serialized, str)


# ---------------------------------------------------------------------------
# RS-001: EvalResult with new optional fields
# ---------------------------------------------------------------------------


class TestEvalResultNewFields:
    def test_new_fields_absent_by_default(self):
        """Old-style results have no ablation/failure/review keys."""
        r = _make_result()
        d = r.to_dict()
        assert "ablation" not in d
        assert "failure_analysis" not in d
        assert "human_review" not in d
        # Still JSON-serializable
        json.dumps(d)

    def test_ablation_field_serializes(self):
        cfg = AblationConfig(config_name="memory_only", memory_enabled=True)
        r = _make_result(ablation=cfg)
        d = r.to_dict()
        assert d["ablation"]["config_name"] == "memory_only"
        assert d["ablation"]["memory_enabled"] is True
        json.dumps(d)

    def test_failure_analysis_field_serializes(self):
        fa = FailureAnalysisRecord(
            category=FailureCategory.OVER_COMPRESSION,
            evidence="Context was truncated beyond recovery",
        )
        r = _make_result(verdict=Verdict.FAIL, failure_analysis=fa)
        d = r.to_dict()
        assert d["failure_analysis"]["category"] == "over_compression"
        json.dumps(d)

    def test_human_review_field_serializes(self):
        hr = HumanReviewRecord(reviewer_id="r1", correctness=5)
        r = _make_result(human_review=hr)
        d = r.to_dict()
        assert d["human_review"]["reviewer_id"] == "r1"
        assert d["human_review"]["correctness"] == 5
        json.dumps(d)

    def test_all_new_fields_together(self):
        r = _make_result(
            ablation=AblationConfig(config_name="folding_memory", folding_enabled=True, memory_enabled=True),
            failure_analysis=FailureAnalysisRecord(category=FailureCategory.UNKNOWN),
            human_review=HumanReviewRecord(reviewer_id="r2", grounding=3),
        )
        d = r.to_dict()
        assert "ablation" in d
        assert "failure_analysis" in d
        assert "human_review" in d
        # Round-trip JSON
        parsed = json.loads(json.dumps(d))
        assert parsed["ablation"]["config_name"] == "folding_memory"

    def test_jsonl_with_new_fields(self):
        r = _make_result(
            ablation=AblationConfig(config_name="baseline_dspy"),
        )
        line = r.to_jsonl_line()
        assert "\n" not in line
        parsed = json.loads(line)
        assert parsed["ablation"]["config_name"] == "baseline_dspy"


# ---------------------------------------------------------------------------
# RS-001: Backward compatibility — existing sample artifacts
# ---------------------------------------------------------------------------


class TestBackwardCompatibility:
    def test_sample_artifact_loadable(self):
        """Existing sample-offline results.json must still be parseable."""
        from pathlib import Path

        artifact_path = Path("artifacts/evaluation/sample-offline/results.json")
        if not artifact_path.exists():
            # If no artifact, skip gracefully
            return
        data = json.loads(artifact_path.read_text())
        assert "metadata" in data
        assert "results" in data
        # Every result record must have all required old fields
        for rec in data["results"]:
            assert "result_id" in rec
            assert "scenario" in rec
            assert "verdict" in rec
            assert "execution_time" in rec
            # New fields may be absent — that's the point of backward compat
            # Old records should NOT be required to have ablation/failure/review

    def test_old_result_without_new_fields_still_works(self):
        """Constructing EvalResult without new fields still works."""
        r = EvalResult(
            scenario=_make_scenario(),
            run_id="old-run",
            mode=EvalMode.OFFLINE,
            verdict=Verdict.PASS,
            execution_time=0.1,
        )
        d = r.to_dict()
        assert "ablation" not in d
        assert "failure_analysis" not in d
        assert "human_review" not in d
        json.dumps(d)  # JSON-serializable
