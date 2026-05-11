"""Tests for benchmarks.report_tables module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.report_tables import (
    TableData,
    build_ablation_table,
    build_category_table,
    build_scenario_table,
    build_statistical_summary_table,
    build_summary_table,
    export_all_tables,
    load_results,
)
from benchmarks.statistics import analyze_results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_result(
    scenario_id: str = "test",
    category: str = "baseline",
    verdict: str = "pass",
    execution_time: float = 0.001,
    tokens: int = 150,
    ablation: dict | None = None,
) -> dict:
    r: dict = {
        "scenario": {
            "scenario_id": scenario_id,
            "title": scenario_id,
            "category": category,
        },
        "run_id": "test-run",
        "verdict": verdict,
        "execution_time": execution_time,
        "usage": {
            "model_usage": {
                "fake-model": {
                    "total_input_tokens": tokens // 2,
                    "total_output_tokens": tokens - tokens // 2,
                }
            }
        },
    }
    if ablation is not None:
        r["ablation"] = ablation
    return r


SAMPLE_RESULTS = [
    _make_result(scenario_id="s1", verdict="pass", execution_time=0.01),
    _make_result(scenario_id="s2", verdict="pass", execution_time=0.02),
    _make_result(scenario_id="s3", verdict="fail", execution_time=0.03),
    _make_result(scenario_id="s4", category="folding", verdict="pass"),
]


# ---------------------------------------------------------------------------
# TableData export formats
# ---------------------------------------------------------------------------


class TestTableData:
    def test_to_csv(self) -> None:
        t = TableData(
            title="Test",
            headers=["A", "B"],
            rows=[["1", "2"], ["3", "4"]],
        )
        csv = t.to_csv()
        lines = csv.strip().split("\n")
        assert lines[0] == "A,B"
        assert lines[1] == "1,2"
        assert lines[2] == "3,4"

    def test_to_markdown(self) -> None:
        t = TableData(
            title="Test Table",
            headers=["Name", "Value"],
            rows=[["alpha", "1"]],
        )
        md = t.to_markdown()
        assert "### Test Table" in md
        assert "| Name | Value |" in md
        assert "| --- | --- |" in md
        assert "| alpha | 1 |" in md

    def test_to_latex(self) -> None:
        t = TableData(
            title="My Table",
            headers=["X", "Y"],
            rows=[["a", "b"]],
        )
        tex = t.to_latex(label="tab:test")
        assert "\\begin{table}" in tex
        assert "\\caption{My Table}" in tex
        assert "\\label{tab:test}" in tex
        assert "X & Y \\\\" in tex
        assert "a & b \\\\" in tex
        assert "\\end{table}" in tex

    def test_to_latex_no_label(self) -> None:
        t = TableData(title="T", headers=["H"], rows=[["v"]])
        tex = t.to_latex()
        assert "\\label" not in tex

    def test_csv_special_chars(self) -> None:
        t = TableData(
            title="Special",
            headers=["Col"],
            rows=[["value, with comma"], ["value \"with quotes\""]],
        )
        csv_text = t.to_csv()
        # CSV should quote fields containing commas or quotes
        assert '"value, with comma"' in csv_text

    def test_deterministic_csv(self) -> None:
        t = TableData(title="T", headers=["A"], rows=[["1"], ["2"]])
        assert t.to_csv() == t.to_csv()

    def test_deterministic_md(self) -> None:
        t = TableData(title="T", headers=["A"], rows=[["1"]])
        assert t.to_markdown() == t.to_markdown()

    def test_deterministic_latex(self) -> None:
        t = TableData(title="T", headers=["A"], rows=[["1"]])
        assert t.to_latex() == t.to_latex()


# ---------------------------------------------------------------------------
# Table builders
# ---------------------------------------------------------------------------


class TestBuildSummaryTable:
    def test_basic(self) -> None:
        t = build_summary_table(SAMPLE_RESULTS)
        assert t.title == "Evaluation Summary"
        assert any("4" in row for row in t.rows)  # total=4
        assert any("3" in row for row in t.rows)  # passed=3

    def test_empty(self) -> None:
        t = build_summary_table([])
        assert t.title == "Evaluation Summary"
        assert any("0" in row for row in t.rows)


class TestBuildCategoryTable:
    def test_multiple_categories(self) -> None:
        t = build_category_table(SAMPLE_RESULTS)
        categories = [row[0] for row in t.rows]
        assert "baseline" in categories
        assert "folding" in categories

    def test_empty(self) -> None:
        t = build_category_table([])
        assert t.rows == []


class TestBuildScenarioTable:
    def test_rows_match_results(self) -> None:
        t = build_scenario_table(SAMPLE_RESULTS)
        assert len(t.rows) == len(SAMPLE_RESULTS)

    def test_empty(self) -> None:
        t = build_scenario_table([])
        assert t.rows == []


class TestBuildAblationTable:
    def test_no_ablation_data(self) -> None:
        t = build_ablation_table(SAMPLE_RESULTS)
        assert "(no ablation data)" in t.rows[0][0]

    def test_with_ablation_data(self) -> None:
        results = [
            _make_result(
                scenario_id="s1",
                verdict="pass",
                ablation={
                    "config_name": "baseline_dspy",
                    "folding_enabled": False,
                    "memory_enabled": False,
                },
            ),
            _make_result(
                scenario_id="s1",
                verdict="pass",
                ablation={
                    "config_name": "folding_only",
                    "folding_enabled": True,
                    "memory_enabled": False,
                },
            ),
        ]
        t = build_ablation_table(results)
        configs = [row[0] for row in t.rows]
        assert "baseline_dspy" in configs
        assert "folding_only" in configs


class TestBuildStatisticalSummaryTable:
    def test_basic(self) -> None:
        report = analyze_results(SAMPLE_RESULTS)
        t = build_statistical_summary_table(report)
        assert t.title == "Statistical Summary"
        assert len(t.rows) >= 3  # pass rate, exec time, tokens


# ---------------------------------------------------------------------------
# Batch export
# ---------------------------------------------------------------------------


class TestExportAllTables:
    def test_creates_files(self, tmp_path: Path) -> None:
        written = export_all_tables(SAMPLE_RESULTS, tmp_path)
        # Should produce CSV + MD + TEX for each table, plus statistical_report.json
        assert len(written) >= 16  # 5 tables × 3 formats + 1 JSON
        for name, path in written.items():
            assert path.exists(), f"{name} not written"
            assert path.stat().st_size > 0, f"{name} is empty"

    def test_csv_only(self, tmp_path: Path) -> None:
        written = export_all_tables(SAMPLE_RESULTS, tmp_path, formats=("csv",))
        csv_files = [n for n in written if n.endswith(".csv")]
        md_files = [n for n in written if n.endswith(".md")]
        assert len(csv_files) == 5
        assert len(md_files) == 0

    def test_statistical_report_json(self, tmp_path: Path) -> None:
        written = export_all_tables(SAMPLE_RESULTS, tmp_path)
        report_path = written["statistical_report.json"]
        data = json.loads(report_path.read_text())
        assert "overall_pass_rate" in data
        assert "by_category" in data

    def test_deterministic_output(self, tmp_path: Path) -> None:
        dir_a = tmp_path / "a"
        dir_b = tmp_path / "b"
        export_all_tables(SAMPLE_RESULTS, dir_a)
        export_all_tables(SAMPLE_RESULTS, dir_b)

        for name in ["summary.csv", "categories.md", "statistics.tex"]:
            a_content = (dir_a / name).read_text()
            b_content = (dir_b / name).read_text()
            assert a_content == b_content, f"{name} is not deterministic"


# ---------------------------------------------------------------------------
# load_results
# ---------------------------------------------------------------------------


class TestLoadResults:
    def test_load_from_file(self, tmp_path: Path) -> None:
        data = {"metadata": {}, "results": SAMPLE_RESULTS}
        path = tmp_path / "results.json"
        path.write_text(json.dumps(data))
        loaded = load_results(path)
        assert loaded["results"] == SAMPLE_RESULTS

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_results(tmp_path / "nonexistent.json")
