"""Tests for the deterministic evaluation data model."""

import json

from benchmarks.eval_models import (
    EvalMode,
    EvalResult,
    EvalRunSummary,
    FoldingRecord,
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
