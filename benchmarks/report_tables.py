"""
Report table export for thesis evidence artifacts.

Reads evaluation results (from ``results.json`` or in-memory dicts) and
produces CSV, Markdown, and LaTeX tables suitable for direct inclusion
in a thesis document.  All output is deterministic and depends only on
the Python standard library.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from benchmarks.statistics import (
    StatisticalReport,
    analyze_results,
    summarize_by_category,
    wilson_score_interval,
)


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------


def load_results(path: str | Path) -> dict[str, Any]:
    """Load a ``results.json`` file and return the parsed dict."""
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------------------
# Table data model
# ---------------------------------------------------------------------------


@dataclass
class TableData:
    """A simple row/column table ready for multi-format export."""

    title: str
    headers: list[str]
    rows: list[list[str]]

    def to_csv(self) -> str:
        """Export as CSV text (RFC 4180)."""
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(self.headers)
        writer.writerows(self.rows)
        return buf.getvalue()

    def to_markdown(self) -> str:
        """Export as a GitHub-flavoured Markdown table."""
        lines: list[str] = []
        lines.append(f"### {self.title}\n")
        lines.append("| " + " | ".join(self.headers) + " |")
        lines.append("| " + " | ".join("---" for _ in self.headers) + " |")
        for row in self.rows:
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        return "\n".join(lines)

    def to_latex(self, label: str | None = None) -> str:
        """Export as a LaTeX table/tabular environment."""
        col_spec = "l" + "r" * (len(self.headers) - 1)
        lines: list[str] = []
        lines.append("\\begin{table}[htbp]")
        lines.append("\\centering")
        lines.append(f"\\caption{{{self.title}}}")
        if label:
            lines.append(f"\\label{{{label}}}")
        lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
        lines.append("\\hline")
        lines.append(" & ".join(self.headers) + " \\\\")
        lines.append("\\hline")
        for row in self.rows:
            lines.append(" & ".join(row) + " \\\\")
        lines.append("\\hline")
        lines.append("\\end{tabular}")
        lines.append("\\end{table}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Table builders  (operate on result dicts from results.json)
# ---------------------------------------------------------------------------


def build_summary_table(results: list[dict], confidence: float = 0.95) -> TableData:
    """Overall pass/fail summary with confidence interval."""
    n = len(results)
    passed = sum(1 for r in results if r.get("verdict") == "pass")
    failed = sum(1 for r in results if r.get("verdict") == "fail")
    errors = sum(1 for r in results if r.get("verdict") == "error")
    ci = wilson_score_interval(passed, n, confidence)

    return TableData(
        title="Evaluation Summary",
        headers=["Metric", "Value"],
        rows=[
            ["Total scenarios", str(n)],
            ["Passed", str(passed)],
            ["Failed", str(failed)],
            ["Errors", str(errors)],
            ["Pass rate", f"{ci.proportion * 100:.1f}%"],
            [f"{confidence * 100:.0f}% CI", f"[{ci.lower * 100:.1f}%, {ci.upper * 100:.1f}%]"],
        ],
    )


def build_category_table(results: list[dict], confidence: float = 0.95) -> TableData:
    """Per-category pass rate with confidence intervals."""
    cats = summarize_by_category(results, confidence)
    headers = ["Category", "N", "Pass Rate", "CI Lower", "CI Upper",
               "Avg Time (s)", "Avg Tokens"]
    rows: list[list[str]] = []
    for c in cats:
        rows.append([
            c.category,
            str(c.pass_rate_ci.n),
            f"{c.pass_rate_ci.proportion * 100:.1f}%",
            f"{c.pass_rate_ci.lower * 100:.1f}%",
            f"{c.pass_rate_ci.upper * 100:.1f}%",
            f"{c.execution_time.mean:.4f}",
            f"{c.total_tokens.mean:.0f}",
        ])
    return TableData(title="Results by Category", headers=headers, rows=rows)


def build_scenario_table(results: list[dict]) -> TableData:
    """Per-scenario verdict table."""
    headers = ["Scenario", "Category", "Verdict", "Time (s)", "Tokens"]
    rows: list[list[str]] = []
    for r in results:
        scenario = r.get("scenario", {})
        usage = r.get("usage", {}).get("model_usage", {})
        tokens = sum(
            v.get("total_input_tokens", 0) + v.get("total_output_tokens", 0)
            for v in usage.values()
        )
        rows.append([
            scenario.get("title", scenario.get("scenario_id", "?")),
            scenario.get("category", "?"),
            r.get("verdict", "?"),
            f"{r.get('execution_time', 0):.4f}",
            str(tokens),
        ])
    return TableData(title="Scenario Results", headers=headers, rows=rows)


def build_ablation_table(results: list[dict]) -> TableData:
    """Ablation study aggregate table."""
    from benchmarks.ablations import compute_aggregates, compute_deltas

    ablation_results = [r for r in results if r.get("ablation") is not None]
    if not ablation_results:
        return TableData(
            title="Ablation Study",
            headers=["Config", "N", "Passed", "Pass Rate"],
            rows=[["(no ablation data)", "", "", ""]],
        )

    # Convert dicts to EvalResult-compatible shape for compute_aggregates
    # We reuse the aggregation logic from ablations module by building
    # lightweight proxy objects.
    from benchmarks.eval_models import (
        AblationConfig,
        EvalMode,
        EvalResult,
        FoldingRecord,
        MemoryRecord,
        ScenarioDefinition,
        UsageRecord,
        Verdict,
    )

    eval_results: list[EvalResult] = []
    for r in ablation_results:
        abl = r["ablation"]
        scenario = r.get("scenario", {})
        usage_raw = r.get("usage", {}).get("model_usage", {})
        folding_raw = r.get("folding")
        memory_raw = r.get("memory")

        er = EvalResult(
            scenario=ScenarioDefinition(
                scenario_id=scenario.get("scenario_id", "?"),
                title=scenario.get("title", "?"),
                category=scenario.get("category", "baseline"),
            ),
            run_id=r.get("run_id", "?"),
            mode=EvalMode.OFFLINE,
            verdict=Verdict(r.get("verdict", "error")),
            execution_time=r.get("execution_time", 0),
            usage=UsageRecord(model_usage=usage_raw),
            folding=FoldingRecord(**folding_raw) if folding_raw else None,
            memory=MemoryRecord(**memory_raw) if memory_raw else None,
            ablation=AblationConfig(
                config_name=abl.get("config_name", "?"),
                folding_enabled=abl.get("folding_enabled", False),
                memory_enabled=abl.get("memory_enabled", False),
            ),
        )
        eval_results.append(er)

    aggregates = compute_aggregates(eval_results)
    deltas = compute_deltas(aggregates)

    headers = ["Config", "N", "Passed", "Pass Rate",
               "Avg Time (s)", "Tokens", "Δ Pass Rate"]
    rows: list[list[str]] = []
    config_order = ["baseline_dspy", "folding_only", "memory_only", "folding_memory"]
    for name in config_order:
        agg = aggregates.get(name)
        if agg is None:
            continue
        d = deltas.get(name, {})
        delta_pr = d.get("pass_rate")
        delta_str = f"{delta_pr * 100:+.1f}pp" if delta_pr is not None else "—"
        rows.append([
            name,
            str(agg.total),
            str(agg.passed),
            f"{agg.pass_rate * 100:.1f}%",
            f"{agg.avg_execution_time:.4f}",
            str(agg.total_tokens),
            delta_str,
        ])

    return TableData(title="Ablation Study", headers=headers, rows=rows)


def build_statistical_summary_table(report: StatisticalReport) -> TableData:
    """Statistical summary from a full analysis report."""
    ci = report.overall_pass_rate
    et = report.execution_time_summary
    tt = report.token_summary

    rows = [
        ["Pass rate", f"{ci.proportion * 100:.1f}%",
         f"[{ci.lower * 100:.1f}%, {ci.upper * 100:.1f}%]"],
        ["Execution time (s)", f"{et.mean:.4f}",
         f"σ={et.stdev:.4f}, med={et.median:.4f}"],
        ["Tokens per scenario", f"{tt.mean:.0f}",
         f"σ={tt.stdev:.0f}, med={tt.median:.0f}"],
    ]

    for d in report.paired_deltas:
        rows.append([
            f"Δ {d.config_b} vs {d.config_a} ({d.metric})",
            f"{d.mean_delta:+.4f}",
            f"CI=[{d.ci_lower:+.4f}, {d.ci_upper:+.4f}], d={d.cohens_d:.2f}",
        ])

    return TableData(
        title="Statistical Summary",
        headers=["Metric", "Value", "Details"],
        rows=rows,
    )


# ---------------------------------------------------------------------------
# Batch export
# ---------------------------------------------------------------------------


def export_all_tables(
    results: list[dict],
    output_dir: str | Path,
    confidence: float = 0.95,
    formats: Sequence[str] = ("csv", "md", "tex"),
) -> dict[str, Path]:
    """Generate all standard tables and write them to *output_dir*.

    Returns a mapping of ``{filename: path}`` for all written files.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    report = analyze_results(results, confidence)

    tables: list[tuple[str, TableData, str | None]] = [
        ("summary", build_summary_table(results, confidence), "tab:summary"),
        ("categories", build_category_table(results, confidence), "tab:categories"),
        ("scenarios", build_scenario_table(results), "tab:scenarios"),
        ("ablation", build_ablation_table(results), "tab:ablation"),
        ("statistics", build_statistical_summary_table(report), "tab:statistics"),
    ]

    written: dict[str, Path] = {}
    for name, table, label in tables:
        if "csv" in formats:
            p = out / f"{name}.csv"
            p.write_text(table.to_csv())
            written[f"{name}.csv"] = p
        if "md" in formats:
            p = out / f"{name}.md"
            p.write_text(table.to_markdown())
            written[f"{name}.md"] = p
        if "tex" in formats:
            p = out / f"{name}.tex"
            p.write_text(table.to_latex(label=label))
            written[f"{name}.tex"] = p

    # Write JSON statistical report
    report_path = out / "statistical_report.json"
    report_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n")
    written["statistical_report.json"] = report_path

    return written
