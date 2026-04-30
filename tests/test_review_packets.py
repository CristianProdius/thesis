"""Tests for benchmarks.review_packets and tools.reviewer_ui.server."""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from benchmarks.eval_models import (
    EvalMode,
    EvalResult,
    EvalRunSummary,
    HumanReviewRecord,
    RunMetadata,
    ScenarioCategory,
    ScenarioDefinition,
    TraceSummary,
    Verdict,
)
from benchmarks.review_packets import (
    RUBRIC_FIELD_NAMES,
    ReviewPacket,
    ReviewPacketItem,
    build_review_packet,
    build_review_packet_from_summary,
    export_review_packet,
    load_scores,
    save_scores,
    score_to_human_review_record,
    validate_score,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_result(
    *,
    scenario_id: str = "test-scenario",
    title: str = "Test Scenario",
    category: ScenarioCategory = ScenarioCategory.BASELINE,
    tags: tuple[str, ...] = ("tag-a", "tag-b"),
    verdict: Verdict = Verdict.PASS,
    notes: str = "some notes",
    trace_steps: list[str] | None = None,
    trace_notes: str = "trace note",
) -> EvalResult:
    return EvalResult(
        scenario=ScenarioDefinition(
            scenario_id=scenario_id,
            title=title,
            category=category,
            tags=tags,
        ),
        run_id="run-001",
        mode=EvalMode.OFFLINE,
        verdict=verdict,
        execution_time=0.1234,
        trace=TraceSummary(
            steps=trace_steps or ["step-1", "step-2"],
            notes=trace_notes,
        ),
        notes=notes,
    )


def _make_valid_score(
    *,
    reviewer_id: str = "reviewer-1",
    result_id: str = "abc123",
) -> dict:
    return {
        "reviewer_id": reviewer_id,
        "result_id": result_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "correctness": 4,
        "grounding": 3,
        "completeness": 5,
        "conciseness": 2,
        "trace_usefulness": 4,
        "notes": "Looks good overall.",
    }


# ---------------------------------------------------------------------------
# ReviewPacketItem tests
# ---------------------------------------------------------------------------

class TestReviewPacketItem:
    def test_to_dict_fields(self):
        item = ReviewPacketItem(
            result_id="r1",
            scenario_id="s1",
            scenario_title="Title",
            category="baseline",
            tags=["a"],
            verdict="pass",
            execution_time=0.5,
            context_excerpt="ctx",
            notes="n",
            trace_steps=["s"],
            trace_notes="tn",
            rubric=[{"name": "correctness"}],
        )
        d = item.to_dict()
        assert d["result_id"] == "r1"
        assert d["scenario_title"] == "Title"
        assert isinstance(d["rubric"], list)

    def test_to_dict_serializable(self):
        item = ReviewPacketItem(
            result_id="r1", scenario_id="s1", scenario_title="T",
            category="baseline", tags=[], verdict="pass",
            execution_time=0.1, context_excerpt="", notes="",
            trace_steps=[], trace_notes="", rubric=[],
        )
        text = json.dumps(item.to_dict())
        assert '"result_id"' in text


# ---------------------------------------------------------------------------
# ReviewPacket tests
# ---------------------------------------------------------------------------

class TestReviewPacket:
    def test_to_dict_structure(self):
        packet = ReviewPacket(
            packet_id="p1", run_id="r1",
            generated_at="2026-01-01T00:00:00Z",
            total_items=0, rubric_definition=[], items=[],
        )
        d = packet.to_dict()
        assert d["packet_id"] == "p1"
        assert d["items"] == []

    def test_to_json_roundtrip(self):
        packet = ReviewPacket(
            packet_id="p1", run_id="r1",
            generated_at="2026-01-01T00:00:00Z",
            total_items=0, rubric_definition=[], items=[],
        )
        text = packet.to_json(indent=2)
        loaded = json.loads(text)
        assert loaded["packet_id"] == "p1"


# ---------------------------------------------------------------------------
# Packet generation tests
# ---------------------------------------------------------------------------

class TestBuildReviewPacket:
    def test_builds_from_results(self):
        results = [_make_result(), _make_result(scenario_id="s2", title="S2")]
        packet = build_review_packet(results, run_id="run-001", packet_id="test-pkt")
        assert packet.packet_id == "test-pkt"
        assert packet.run_id == "run-001"
        assert packet.total_items == 2
        assert len(packet.items) == 2

    def test_auto_packet_id(self):
        packet = build_review_packet([_make_result()], run_id="r1")
        assert packet.packet_id.startswith("review-")

    def test_item_fields_populated(self):
        r = _make_result(notes="my notes", trace_notes="trace note")
        packet = build_review_packet([r], run_id="r1", packet_id="pkt")
        item = packet.items[0]
        assert item.scenario_id == "test-scenario"
        assert item.scenario_title == "Test Scenario"
        assert item.category == "baseline"
        assert item.verdict == "pass"
        assert item.tags == ["tag-a", "tag-b"]
        assert "my notes" in item.context_excerpt
        assert item.trace_steps == ["step-1", "step-2"]
        assert item.trace_notes == "trace note"
        assert len(item.rubric) == 5

    def test_context_excerpt_truncation(self):
        long_notes = "x" * 1000
        r = _make_result(notes=long_notes)
        packet = build_review_packet([r], run_id="r1", packet_id="pkt")
        assert len(packet.items[0].context_excerpt) <= 503  # 500 + "..."

    def test_context_excerpt_from_trace_notes(self):
        r = _make_result(notes="", trace_notes="from trace")
        packet = build_review_packet([r], run_id="r1", packet_id="pkt")
        assert "from trace" in packet.items[0].context_excerpt

    def test_context_excerpt_from_trace_steps(self):
        r = _make_result(notes="", trace_notes="", trace_steps=["a", "b"])
        packet = build_review_packet([r], run_id="r1", packet_id="pkt")
        assert "a" in packet.items[0].context_excerpt

    def test_rubric_definition_present(self):
        packet = build_review_packet([_make_result()], run_id="r1", packet_id="pkt")
        assert len(packet.rubric_definition) == 5
        names = [f["name"] for f in packet.rubric_definition]
        for fn in RUBRIC_FIELD_NAMES:
            assert fn in names

    def test_serializes_to_json(self):
        packet = build_review_packet([_make_result()], run_id="r1", packet_id="pkt")
        text = packet.to_json(indent=2)
        loaded = json.loads(text)
        assert loaded["total_items"] == 1
        assert len(loaded["items"]) == 1

    def test_empty_results(self):
        packet = build_review_packet([], run_id="r1", packet_id="pkt")
        assert packet.total_items == 0
        assert packet.items == []


class TestBuildReviewPacketFromSummary:
    def test_builds_from_summary(self):
        meta = RunMetadata(
            run_id="run-001", mode=EvalMode.OFFLINE,
            timestamp="2026-01-01T00:00:00Z", git_sha="abc",
            git_dirty=False, python_version="3.12", platform="test",
        )
        summary = EvalRunSummary(metadata=meta, results=[_make_result()])
        packet = build_review_packet_from_summary(summary, packet_id="sum-pkt")
        assert packet.run_id == "run-001"
        assert packet.total_items == 1


# ---------------------------------------------------------------------------
# Export tests
# ---------------------------------------------------------------------------

class TestExportReviewPacket:
    def test_export_creates_file(self, tmp_path: Path):
        packet = build_review_packet([_make_result()], run_id="r1", packet_id="pkt")
        out = tmp_path / "packets" / "test.json"
        result = export_review_packet(packet, out)
        assert result == out
        assert out.exists()
        loaded = json.loads(out.read_text())
        assert loaded["packet_id"] == "pkt"

    def test_export_creates_parent_dirs(self, tmp_path: Path):
        out = tmp_path / "a" / "b" / "c" / "packet.json"
        packet = build_review_packet([], run_id="r1", packet_id="pkt")
        export_review_packet(packet, out)
        assert out.exists()


# ---------------------------------------------------------------------------
# Score validation tests
# ---------------------------------------------------------------------------

class TestValidateScore:
    def test_valid_score_no_errors(self):
        score = _make_valid_score()
        assert validate_score(score) == []

    def test_missing_reviewer_id(self):
        score = _make_valid_score()
        del score["reviewer_id"]
        errors = validate_score(score)
        assert any("reviewer_id" in e for e in errors)

    def test_empty_reviewer_id(self):
        score = _make_valid_score()
        score["reviewer_id"] = ""
        errors = validate_score(score)
        assert any("reviewer_id" in e for e in errors)

    def test_missing_result_id(self):
        score = _make_valid_score()
        del score["result_id"]
        errors = validate_score(score)
        assert any("result_id" in e for e in errors)

    def test_missing_timestamp(self):
        score = _make_valid_score()
        del score["timestamp"]
        errors = validate_score(score)
        assert any("timestamp" in e for e in errors)

    def test_invalid_timestamp_format(self):
        score = _make_valid_score()
        score["timestamp"] = "not-a-date"
        errors = validate_score(score)
        assert any("timestamp" in e for e in errors)

    def test_missing_rubric_field(self):
        score = _make_valid_score()
        del score["correctness"]
        errors = validate_score(score)
        assert any("correctness" in e for e in errors)

    def test_rubric_field_not_int(self):
        score = _make_valid_score()
        score["grounding"] = 3.5
        errors = validate_score(score)
        assert any("grounding" in e for e in errors)

    def test_rubric_field_out_of_range_low(self):
        score = _make_valid_score()
        score["completeness"] = -1
        errors = validate_score(score)
        assert any("completeness" in e for e in errors)

    def test_rubric_field_out_of_range_high(self):
        score = _make_valid_score()
        score["conciseness"] = 6
        errors = validate_score(score)
        assert any("conciseness" in e for e in errors)

    def test_notes_not_string(self):
        score = _make_valid_score()
        score["notes"] = 123
        errors = validate_score(score)
        assert any("notes" in e for e in errors)

    def test_notes_optional(self):
        score = _make_valid_score()
        del score["notes"]
        assert validate_score(score) == []

    def test_multiple_errors(self):
        score = {"reviewer_id": "", "result_id": ""}
        errors = validate_score(score)
        assert len(errors) >= 2


# ---------------------------------------------------------------------------
# score_to_human_review_record tests
# ---------------------------------------------------------------------------

class TestScoreToHumanReviewRecord:
    def test_converts_valid_score(self):
        score = _make_valid_score()
        rec = score_to_human_review_record(score)
        assert isinstance(rec, HumanReviewRecord)
        assert rec.reviewer_id == "reviewer-1"
        assert rec.correctness == 4
        assert rec.grounding == 3
        assert rec.completeness == 5
        assert rec.conciseness == 2
        assert rec.trace_usefulness == 4
        assert rec.notes == "Looks good overall."

    def test_rejects_invalid_score(self):
        with pytest.raises(ValueError, match="Invalid score"):
            score_to_human_review_record({"reviewer_id": ""})


# ---------------------------------------------------------------------------
# Save / load tests
# ---------------------------------------------------------------------------

class TestSaveLoadScores:
    def test_save_and_load_roundtrip(self, tmp_path: Path):
        scores = [_make_valid_score(), _make_valid_score(reviewer_id="r2")]
        out = tmp_path / "scores.json"
        save_scores(scores, out)
        loaded = load_scores(out)
        assert len(loaded) == 2
        assert loaded[0]["reviewer_id"] == "reviewer-1"
        assert loaded[1]["reviewer_id"] == "r2"

    def test_save_creates_parent_dirs(self, tmp_path: Path):
        out = tmp_path / "a" / "b" / "scores.json"
        save_scores([_make_valid_score()], out)
        assert out.exists()

    def test_save_rejects_invalid_score(self, tmp_path: Path):
        out = tmp_path / "scores.json"
        with pytest.raises(ValueError, match="invalid"):
            save_scores([{"reviewer_id": ""}], out)

    def test_load_rejects_non_array(self, tmp_path: Path):
        out = tmp_path / "scores.json"
        out.write_text('{"not": "an array"}')
        with pytest.raises(ValueError, match="array"):
            load_scores(out)

    def test_load_empty_array(self, tmp_path: Path):
        out = tmp_path / "scores.json"
        out.write_text("[]")
        assert load_scores(out) == []


# ---------------------------------------------------------------------------
# Server module tests (no actual HTTP, just structure checks)
# ---------------------------------------------------------------------------

class TestServerModule:
    def test_server_module_importable(self):
        spec = importlib.util.find_spec("tools.reviewer_ui.server")
        assert spec is not None

    def test_server_has_build_parser(self):
        from tools.reviewer_ui.server import build_parser
        parser = build_parser()
        assert parser is not None

    def test_server_parser_requires_packet(self):
        from tools.reviewer_ui.server import build_parser
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([])

    def test_server_parser_accepts_packet(self):
        from tools.reviewer_ui.server import build_parser
        parser = build_parser()
        args = parser.parse_args(["--packet", "test.json"])
        assert args.packet == "test.json"
        assert args.port == 8099

    def test_server_main_missing_file(self):
        from tools.reviewer_ui.server import main
        rc = main(["--packet", "/nonexistent/file.json"])
        assert rc == 1


# ---------------------------------------------------------------------------
# Static UI file tests
# ---------------------------------------------------------------------------

class TestStaticUI:
    def test_index_html_exists(self):
        html_path = Path(__file__).parent.parent / "tools" / "reviewer_ui" / "static" / "index.html"
        assert html_path.exists()

    def test_index_html_has_required_elements(self):
        html_path = Path(__file__).parent.parent / "tools" / "reviewer_ui" / "static" / "index.html"
        content = html_path.read_text()
        # API endpoints for packet load and score save
        assert "/api/packet" in content
        assert "/api/scores" in content
        # Reviewer ID input
        assert "reviewer_id" in content or "reviewer-id" in content
        # Rubric field rendering (dynamic from rubric_definition)
        assert "rubric_definition" in content or "rubric-fields" in content
        # Score submission
        assert "saveScore" in content
        # Key UI sections
        assert "trace" in content.lower()
        assert "notes" in content.lower()


# ---------------------------------------------------------------------------
# No-provider / no-network guarantees
# ---------------------------------------------------------------------------

class TestNoProviderNoNetwork:
    def test_review_packets_no_provider_imports(self):
        spec = importlib.util.find_spec("benchmarks.review_packets")
        assert spec is not None and spec.origin is not None
        source = Path(spec.origin).read_text()
        for provider in ("openai", "anthropic", "openrouter", "vllm"):
            assert f"import {provider}" not in source
            assert f"from {provider}" not in source

    def test_server_no_provider_imports(self):
        spec = importlib.util.find_spec("tools.reviewer_ui.server")
        assert spec is not None and spec.origin is not None
        source = Path(spec.origin).read_text()
        for provider in ("openai", "anthropic", "openrouter", "vllm"):
            assert f"import {provider}" not in source
            assert f"from {provider}" not in source

    def test_server_no_external_network(self):
        spec = importlib.util.find_spec("tools.reviewer_ui.server")
        assert spec is not None and spec.origin is not None
        source = Path(spec.origin).read_text()
        for net in ("requests.", "urllib.request", "httpx", "aiohttp"):
            assert net not in source

    def test_review_packets_no_external_network(self):
        spec = importlib.util.find_spec("benchmarks.review_packets")
        assert spec is not None and spec.origin is not None
        source = Path(spec.origin).read_text()
        for net in ("requests.", "urllib.request", "httpx", "aiohttp"):
            assert net not in source


# ---------------------------------------------------------------------------
# Integration: packet generation -> export -> load cycle
# ---------------------------------------------------------------------------

class TestIntegrationCycle:
    def test_generate_export_load(self, tmp_path: Path):
        results = [
            _make_result(scenario_id=f"s{i}", title=f"Scenario {i}")
            for i in range(5)
        ]
        packet = build_review_packet(results, run_id="r1", packet_id="integ-pkt")
        out = tmp_path / "packet.json"
        export_review_packet(packet, out)

        loaded = json.loads(out.read_text())
        assert loaded["total_items"] == 5
        assert len(loaded["items"]) == 5

        # Verify each item has rubric
        for item in loaded["items"]:
            assert len(item["rubric"]) == 5
            assert "result_id" in item
            assert "scenario_title" in item

    def test_score_save_load_validate_cycle(self, tmp_path: Path):
        scores = [_make_valid_score(result_id=f"r{i}") for i in range(3)]
        out = tmp_path / "scores.json"
        save_scores(scores, out)
        loaded = load_scores(out)
        for s in loaded:
            assert validate_score(s) == []

    def test_score_to_record_to_dict(self):
        score = _make_valid_score()
        rec = score_to_human_review_record(score)
        d = rec.to_dict()
        assert d["reviewer_id"] == "reviewer-1"
        assert d["correctness"] == 4
        assert isinstance(d["timestamp"], str)
