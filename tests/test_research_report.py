"""Tests for the research report generator.

Validates report generation from sample artifacts, SVG chart output,
metadata correctness, offline guarantees, and deterministic output.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from scripts.generate_research_report import (
    EVIDENCE_ROOT,
    _build_failure_taxonomy,
    _build_reproducibility_metadata,
    _build_reviewer_summary,
    _build_trace_summary,
    _esc,
    _svg_bar_chart,
    _svg_empty,
    generate_ablation_chart,
    generate_appendix_markdown,
    generate_category_chart,
    generate_failure_chart,
    generate_report,
    generate_report_markdown,
)

# Sample evidence root for tests
_EVIDENCE = EVIDENCE_ROOT
_FULL_RESULTS = _EVIDENCE / "full-offline" / "results.json"
_ABLATION_RESULTS = _EVIDENCE / "ablation" / "results.json"
_REVIEW_PACKET = _EVIDENCE / "review-packet.json"
_TRACES = _EVIDENCE / "full-offline" / "traces.json"


def _load_json(path: Path) -> dict:
    if not path.exists():
        pytest.skip(f"Sample artifact not found: {path}")
    return json.loads(path.read_text())


# -----------------------------------------------------------------------
# SVG helpers
# -----------------------------------------------------------------------


class TestSvgBarChart:
    """Tests for _svg_bar_chart helper."""

    def test_basic_chart(self):
        svg = _svg_bar_chart("Test", ["A", "B", "C"], [10.0, 20.0, 30.0])
        assert svg.startswith("<svg")
        assert "</svg>" in svg
        assert "Test" in svg
        assert "A" in svg
        assert "B" in svg
        assert "C" in svg

    def test_empty_chart(self):
        svg = _svg_bar_chart("Empty", [], [])
        assert "<svg" in svg
        assert "No data available" in svg

    def test_value_suffix(self):
        svg = _svg_bar_chart("Rates", ["X"], [75.0], value_suffix="%")
        assert "75.0%" in svg

    def test_single_bar(self):
        svg = _svg_bar_chart("Single", ["Only"], [42.0])
        assert "Only" in svg
        assert "42.0" in svg

    def test_zero_values(self):
        svg = _svg_bar_chart("Zeros", ["A", "B"], [0.0, 0.0])
        assert "<svg" in svg
        assert "</svg>" in svg

    def test_deterministic(self):
        a = _svg_bar_chart("Det", ["X", "Y"], [1.0, 2.0])
        b = _svg_bar_chart("Det", ["X", "Y"], [1.0, 2.0])
        assert a == b


class TestSvgEmpty:
    """Tests for _svg_empty placeholder."""

    def test_contains_title(self):
        svg = _svg_empty("No Data Here")
        assert "No Data Here" in svg
        assert "No data available" in svg

    def test_valid_svg(self):
        svg = _svg_empty("Test")
        assert svg.startswith("<svg")
        assert "</svg>" in svg


class TestEsc:
    """Tests for XML escaping."""

    def test_amp(self):
        assert "&amp;" in _esc("a & b")

    def test_lt_gt(self):
        assert "&lt;" in _esc("<tag>")
        assert "&gt;" in _esc("<tag>")

    def test_no_change(self):
        assert _esc("plain text") == "plain text"


# -----------------------------------------------------------------------
# Data extraction helpers
# -----------------------------------------------------------------------


class TestBuildFailureTaxonomy:
    """Tests for failure taxonomy extraction."""

    def test_with_failures(self):
        results = [
            {"failure_analysis": {"category": "tool_misuse"}},
            {"failure_analysis": {"category": "tool_misuse"}},
            {"failure_analysis": {"category": "unknown"}},
            {"failure_analysis": None},
            {},
        ]
        tax = _build_failure_taxonomy(results)
        assert tax == {"tool_misuse": 2, "unknown": 1}

    def test_no_failures(self):
        results = [{"failure_analysis": None}, {}]
        assert _build_failure_taxonomy(results) == {}

    def test_empty_results(self):
        assert _build_failure_taxonomy([]) == {}

    def test_from_sample_artifacts(self):
        data = _load_json(_FULL_RESULTS)
        results = data.get("results", [])
        tax = _build_failure_taxonomy(results)
        # Should be a dict with string keys and int values
        assert isinstance(tax, dict)
        for k, v in tax.items():
            assert isinstance(k, str)
            assert isinstance(v, int)
            assert v > 0


class TestBuildReproducibilityMetadata:
    """Tests for reproducibility metadata builder."""

    def test_basic_metadata(self):
        full_data = {"metadata": {"git_sha": "abc123"}}
        meta = _build_reproducibility_metadata(full_data, None)
        assert "report_generated_at" in meta
        assert meta["generator"] == "scripts/generate_research_report.py"
        assert meta["git_sha"] == "abc123"
        assert "content_hash" in meta
        assert len(meta["content_hash"]) == 16
        assert meta["source_artifacts"]["ablation"] is None

    def test_with_ablation(self):
        full_data = {"metadata": {"git_sha": "def456"}}
        ablation_data = {"metadata": {"git_sha": "def456"}}
        meta = _build_reproducibility_metadata(full_data, ablation_data)
        assert meta["source_artifacts"]["ablation"] is not None

    def test_deterministic_hash(self):
        data = {"metadata": {"git_sha": "x"}, "results": [{"a": 1}]}
        m1 = _build_reproducibility_metadata(data, None)
        m2 = _build_reproducibility_metadata(data, None)
        assert m1["content_hash"] == m2["content_hash"]


class TestBuildReviewerSummary:
    """Tests for reviewer summary extraction."""

    def test_missing_file(self):
        result = _build_reviewer_summary(Path("/nonexistent/path.json"))
        assert result is None

    def test_from_sample_artifacts(self):
        if not _REVIEW_PACKET.exists():
            pytest.skip("Sample review packet not found")
        summary = _build_reviewer_summary(_REVIEW_PACKET)
        assert summary is not None
        assert "total_items" in summary
        assert summary["total_items"] > 0
        assert "verdict_distribution" in summary
        assert "rubric_fields" in summary


class TestBuildTraceSummary:
    """Tests for trace summary extraction."""

    def test_missing_file(self):
        result = _build_trace_summary(Path("/nonexistent/path.json"))
        assert result is None

    def test_from_sample_artifacts(self):
        if not _TRACES.exists():
            pytest.skip("Sample traces not found")
        summary = _build_trace_summary(_TRACES)
        assert summary is not None
        assert summary["total_traces"] > 0
        assert summary["total_spans"] > 0
        assert "span_kind_distribution" in summary


# -----------------------------------------------------------------------
# Chart generators
# -----------------------------------------------------------------------


class TestGenerateCategoryChart:
    """Tests for category pass rate chart."""

    def test_produces_svg(self):
        data = _load_json(_FULL_RESULTS)
        svg = generate_category_chart(data.get("results", []))
        assert svg.startswith("<svg")
        assert "</svg>" in svg
        assert "Pass Rate" in svg

    def test_deterministic(self):
        data = _load_json(_FULL_RESULTS)
        results = data.get("results", [])
        a = generate_category_chart(results)
        b = generate_category_chart(results)
        assert a == b


class TestGenerateFailureChart:
    """Tests for failure taxonomy chart."""

    def test_with_data(self):
        svg = generate_failure_chart({"tool_misuse": 3, "unknown": 1})
        assert "<svg" in svg
        assert "tool_misuse" in svg

    def test_empty_taxonomy(self):
        svg = generate_failure_chart({})
        assert "No data available" in svg

    def test_from_sample_artifacts(self):
        data = _load_json(_FULL_RESULTS)
        tax = _build_failure_taxonomy(data.get("results", []))
        svg = generate_failure_chart(tax)
        assert "<svg" in svg
        assert "</svg>" in svg


class TestGenerateAblationChart:
    """Tests for ablation comparison chart."""

    def test_no_data(self):
        svg = generate_ablation_chart(None)
        assert "No data available" in svg

    def test_from_sample_artifacts(self):
        data = _load_json(_ABLATION_RESULTS)
        svg = generate_ablation_chart(data)
        assert "<svg" in svg
        assert "</svg>" in svg


# -----------------------------------------------------------------------
# Report markdown generation
# -----------------------------------------------------------------------


class TestGenerateReportMarkdown:
    """Tests for the full Markdown report."""

    def test_basic_structure(self):
        full_data = _load_json(_FULL_RESULTS)
        ablation_data = _load_json(_ABLATION_RESULTS) if _ABLATION_RESULTS.exists() else None
        taxonomy = _build_failure_taxonomy(full_data.get("results", []))
        reviewer = _build_reviewer_summary(_REVIEW_PACKET)
        traces = _build_trace_summary(_TRACES)
        meta = _build_reproducibility_metadata(full_data, ablation_data)

        md = generate_report_markdown(
            full_data, ablation_data, taxonomy, reviewer, traces, meta,
        )
        assert "# Research Evidence Report" in md
        assert "## 1. Evaluation Summary" in md
        assert "## 2. Scenario Category Summary" in md
        assert "## 3. Ablation Summary" in md
        assert "## 4. Statistical Analysis" in md
        assert "## 5. Failure Taxonomy" in md
        assert "## 6. Reviewer Score Summary" in md
        assert "## 7. Reproducibility Metadata" in md

    def test_contains_tables(self):
        full_data = _load_json(_FULL_RESULTS)
        meta = _build_reproducibility_metadata(full_data, None)
        md = generate_report_markdown(full_data, None, {}, None, None, meta)
        # Should have markdown table markers
        assert "| Metric |" in md or "| Category |" in md

    def test_deterministic(self):
        full_data = _load_json(_FULL_RESULTS)
        meta = _build_reproducibility_metadata(full_data, None)
        a = generate_report_markdown(full_data, None, {}, None, None, meta)
        b = generate_report_markdown(full_data, None, {}, None, None, meta)
        assert a == b


class TestGenerateAppendixMarkdown:
    """Tests for appendix generation."""

    def test_basic_structure(self):
        full_data = _load_json(_FULL_RESULTS)
        traces = _build_trace_summary(_TRACES)
        md = generate_appendix_markdown(full_data, traces)
        assert "# Appendix" in md
        assert "## A. Scenario Listing" in md
        assert "## B. Category Distribution" in md

    def test_with_traces(self):
        full_data = _load_json(_FULL_RESULTS)
        traces = _build_trace_summary(_TRACES)
        if traces is None:
            pytest.skip("No trace data")
        md = generate_appendix_markdown(full_data, traces)
        assert "## C. Trace Span Summary" in md

    def test_without_traces(self):
        full_data = _load_json(_FULL_RESULTS)
        md = generate_appendix_markdown(full_data, None)
        assert "## C. Trace Span Summary" not in md


# -----------------------------------------------------------------------
# Full report generation
# -----------------------------------------------------------------------


class TestGenerateReport:
    """Tests for the full report generation pipeline."""

    def test_generates_all_artifacts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir)
            written = generate_report(evidence_root=_EVIDENCE, output_root=output)
            assert len(written) > 0

            # Check key artifacts exist
            assert (output / "report.md").exists()
            assert (output / "appendix.md").exists()
            assert (output / "metadata.json").exists()
            assert (output / "charts" / "category_pass_rates.svg").exists()
            assert (output / "charts" / "failure_taxonomy.svg").exists()
            assert (output / "charts" / "ablation_comparison.svg").exists()

    def test_tables_generated(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir)
            generate_report(evidence_root=_EVIDENCE, output_root=output)
            tables_dir = output / "tables"
            assert tables_dir.exists()
            # Should have csv, md, tex for each table type
            csv_files = list(tables_dir.glob("*.csv"))
            md_files = list(tables_dir.glob("*.md"))
            tex_files = list(tables_dir.glob("*.tex"))
            assert len(csv_files) >= 4
            assert len(md_files) >= 4
            assert len(tex_files) >= 4

    def test_metadata_valid_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir)
            generate_report(evidence_root=_EVIDENCE, output_root=output)
            meta = json.loads((output / "metadata.json").read_text())
            assert "report_generated_at" in meta
            assert "generator" in meta
            assert "content_hash" in meta
            assert "evaluation_metadata" in meta

    def test_report_md_not_empty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir)
            generate_report(evidence_root=_EVIDENCE, output_root=output)
            content = (output / "report.md").read_text()
            assert len(content) > 500  # Substantial report

    def test_svg_charts_valid(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir)
            generate_report(evidence_root=_EVIDENCE, output_root=output)
            for name in ["category_pass_rates.svg", "failure_taxonomy.svg",
                         "ablation_comparison.svg"]:
                svg = (output / "charts" / name).read_text()
                assert svg.startswith("<svg")
                assert "</svg>" in svg

    def test_missing_evidence_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = generate_report(
                evidence_root=Path(tmpdir) / "nonexistent",
                output_root=Path(tmpdir) / "output",
            )
            assert result == {}

    def test_deterministic_content_hash(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out1 = Path(tmpdir) / "r1"
            out2 = Path(tmpdir) / "r2"
            generate_report(evidence_root=_EVIDENCE, output_root=out1)
            generate_report(evidence_root=_EVIDENCE, output_root=out2)
            m1 = json.loads((out1 / "metadata.json").read_text())
            m2 = json.loads((out2 / "metadata.json").read_text())
            assert m1["content_hash"] == m2["content_hash"]


# -----------------------------------------------------------------------
# Offline and safety guarantees
# -----------------------------------------------------------------------


class TestNoLiveProviderCalls:
    """Ensure report generation has no live provider dependencies."""

    def test_no_network_imports(self):
        """Report generator must not import network libraries."""
        import importlib
        mod = importlib.import_module("scripts.generate_research_report")
        source = Path(mod.__file__).read_text()
        for network_mod in ["requests", "httpx", "urllib.request", "aiohttp",
                            "openai", "anthropic"]:
            assert f"import {network_mod}" not in source
            assert f"from {network_mod}" not in source

    def test_no_live_mode_in_output(self):
        """Generated metadata should reference offline mode only."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir)
            written = generate_report(evidence_root=_EVIDENCE, output_root=output)
            if not written:
                pytest.skip("No output generated")
            meta = json.loads((output / "metadata.json").read_text())
            eval_meta = meta.get("evaluation_metadata", {})
            assert eval_meta.get("mode") == "offline"


class TestNoSecretsInReport:
    """Ensure no secrets leak into report artifacts."""

    _SECRET_PATTERNS = ["sk-", "Bearer ", "password="]

    def test_report_md_no_secrets(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir)
            written = generate_report(evidence_root=_EVIDENCE, output_root=output)
            if not written:
                pytest.skip("No output generated")
            content = (output / "report.md").read_text()
            for pattern in self._SECRET_PATTERNS:
                assert pattern not in content, f"Secret pattern '{pattern}' found in report.md"

    def test_metadata_no_secrets(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir)
            written = generate_report(evidence_root=_EVIDENCE, output_root=output)
            if not written:
                pytest.skip("No output generated")
            content = (output / "metadata.json").read_text()
            for pattern in self._SECRET_PATTERNS:
                assert pattern not in content, f"Secret pattern '{pattern}' in metadata.json"


# -----------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------


class TestCli:
    """Tests for CLI entry point."""

    def test_cli_success(self):
        from scripts.generate_research_report import main

        with tempfile.TemporaryDirectory() as tmpdir:
            rc = main([
                "--evidence-dir", str(_EVIDENCE),
                "--output-dir", tmpdir,
            ])
            assert rc == 0
            assert (Path(tmpdir) / "report.md").exists()

    def test_cli_missing_evidence(self):
        from scripts.generate_research_report import main

        with tempfile.TemporaryDirectory() as tmpdir:
            rc = main([
                "--evidence-dir", str(Path(tmpdir) / "nonexistent"),
                "--output-dir", str(Path(tmpdir) / "out"),
            ])
            assert rc == 1
