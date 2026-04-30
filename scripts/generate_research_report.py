#!/usr/bin/env python3
"""Generate thesis-ready research report from evaluation artifacts.

Reads sample/evaluation artifacts and writes a report bundle:
  artifacts/research-report/
    report.md               — Full Markdown report
    tables/                 — CSV, Markdown, LaTeX tables
    charts/                 — SVG charts (category pass rates, failure taxonomy, ablation)
    metadata.json           — Reproducibility metadata
    appendix.md             — Appendix material (scenario listing, trace summary)

All output is deterministic and uses only standard-library code.
"""

import datetime
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.report_tables import (
    build_ablation_table,
    build_category_table,
    build_scenario_table,
    build_statistical_summary_table,
    build_summary_table,
    export_all_tables,
    load_results,
)
from benchmarks.statistics import analyze_results, summarize_by_category

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVIDENCE_ROOT = PROJECT_ROOT / "artifacts" / "evaluation" / "sample-research-evidence"
REPORT_ROOT = PROJECT_ROOT / "artifacts" / "research-report"

FULL_RESULTS = EVIDENCE_ROOT / "full-offline" / "results.json"
ABLATION_RESULTS = EVIDENCE_ROOT / "ablation" / "results.json"
REVIEW_PACKET = EVIDENCE_ROOT / "review-packet.json"
TRACES_FILE = EVIDENCE_ROOT / "full-offline" / "traces.json"


# ---------------------------------------------------------------------------
# SVG chart helpers (deterministic, stdlib-only)
# ---------------------------------------------------------------------------

# Thesis-friendly colour palette (muted, print-safe)
PALETTE = [
    "#4472C4",  # blue
    "#ED7D31",  # orange
    "#A5A5A5",  # grey
    "#FFC000",  # gold
    "#5B9BD5",  # light blue
    "#70AD47",  # green
    "#264478",  # dark blue
    "#9B59B6",  # purple
    "#636363",  # dark grey
    "#E74C3C",  # red
    "#1ABC9C",  # teal
    "#F39C12",  # amber
    "#2C3E50",  # navy
]


def _svg_bar_chart(
    title: str,
    labels: list[str],
    values: list[float],
    *,
    value_suffix: str = "",
    width: int = 640,
    bar_height: int = 28,
    margin_left: int = 180,
    margin_top: int = 50,
    margin_right: int = 80,
    margin_bottom: int = 20,
) -> str:
    """Generate a horizontal bar chart as SVG text."""
    n = len(labels)
    if n == 0:
        return _svg_empty(title, width, 120)

    gap = 8
    chart_height = n * (bar_height + gap) - gap
    height = margin_top + chart_height + margin_bottom
    max_val = max(values) if values else 1.0
    if max_val <= 0:
        max_val = 1.0
    bar_area = width - margin_left - margin_right

    lines: list[str] = []
    lines.append(f'<svg xmlns="http://www.w3.org/2000/svg" '
                 f'width="{width}" height="{height}" '
                 f'viewBox="0 0 {width} {height}">')
    lines.append(f'  <text x="{width // 2}" y="28" text-anchor="middle" '
                 f'font-family="serif" font-size="16" font-weight="bold">{_esc(title)}</text>')

    for i, (label, val) in enumerate(zip(labels, values)):
        y = margin_top + i * (bar_height + gap)
        bw = max(1, int(bar_area * val / max_val))
        colour = PALETTE[i % len(PALETTE)]

        # Label
        lines.append(f'  <text x="{margin_left - 8}" y="{y + bar_height // 2 + 5}" '
                     f'text-anchor="end" font-family="sans-serif" font-size="12">'
                     f'{_esc(label)}</text>')
        # Bar
        lines.append(f'  <rect x="{margin_left}" y="{y}" width="{bw}" '
                     f'height="{bar_height}" fill="{colour}" rx="3"/>')
        # Value label
        val_text = f"{val:.1f}{value_suffix}" if isinstance(val, float) else f"{val}{value_suffix}"
        lines.append(f'  <text x="{margin_left + bw + 6}" y="{y + bar_height // 2 + 5}" '
                     f'font-family="sans-serif" font-size="11" fill="#333">{val_text}</text>')

    lines.append('</svg>')
    return "\n".join(lines)


def _svg_empty(title: str, width: int = 640, height: int = 120) -> str:
    """Produce a placeholder SVG when there is no data."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
        f'  <text x="{width // 2}" y="30" text-anchor="middle" '
        f'font-family="serif" font-size="16" font-weight="bold">{_esc(title)}</text>'
        f'  <text x="{width // 2}" y="70" text-anchor="middle" '
        f'font-family="sans-serif" font-size="13" fill="#999">No data available</text>'
        f'</svg>'
    )


def _esc(text: str) -> str:
    """Escape basic XML entities."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ---------------------------------------------------------------------------
# Report section builders
# ---------------------------------------------------------------------------


def _build_reproducibility_metadata(
    full_data: dict[str, Any],
    ablation_data: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build reproducibility metadata dict."""
    meta = full_data.get("metadata", {})
    sha = meta.get("git_sha", "unknown")
    return {
        "report_generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "generator": "scripts/generate_research_report.py",
        "source_artifacts": {
            "full_offline": str(FULL_RESULTS),
            "ablation": str(ABLATION_RESULTS) if ablation_data else None,
            "review_packet": str(REVIEW_PACKET),
            "traces": str(TRACES_FILE),
        },
        "evaluation_metadata": meta,
        "report_environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "content_hash": hashlib.sha256(
            json.dumps(full_data, sort_keys=True).encode()
        ).hexdigest()[:16],
        "git_sha": sha,
    }


def _build_failure_taxonomy(results: list[dict]) -> dict[str, int]:
    """Extract failure category counts from results with failure_analysis."""
    counts: dict[str, int] = {}
    for r in results:
        fa = r.get("failure_analysis")
        if fa and fa.get("category"):
            cat = fa["category"]
            counts[cat] = counts.get(cat, 0) + 1
    return dict(sorted(counts.items()))


def _build_reviewer_summary(packet_path: Path) -> dict[str, Any] | None:
    """Summarise review packet for the report."""
    if not packet_path.exists():
        return None
    packet = json.loads(packet_path.read_text())
    items = packet.get("items", [])
    rubric = packet.get("rubric_definition", {})
    verdicts: dict[str, int] = {}
    for item in items:
        v = item.get("verdict", "unknown")
        verdicts[v] = verdicts.get(v, 0) + 1
    return {
        "total_items": len(items),
        "verdict_distribution": verdicts,
        "rubric_fields": [f.get("name", "unknown") for f in rubric] if isinstance(rubric, list) else list(rubric.keys()),
        "packet_id": packet.get("packet_id", "unknown"),
    }


def _build_trace_summary(traces_path: Path) -> dict[str, Any] | None:
    """Summarise trace collection for the report."""
    if not traces_path.exists():
        return None
    traces = json.loads(traces_path.read_text())
    trace_list = traces.get("traces", [])
    span_kinds: dict[str, int] = {}
    total_spans = 0
    for tr in trace_list:
        for sp in tr.get("spans", []):
            kind = sp.get("kind", "unknown")
            span_kinds[kind] = span_kinds.get(kind, 0) + 1
            total_spans += 1
    return {
        "total_traces": len(trace_list),
        "total_spans": total_spans,
        "span_kind_distribution": dict(sorted(span_kinds.items())),
        "run_id": traces.get("run_id", "unknown"),
    }


# ---------------------------------------------------------------------------
# Markdown report builder
# ---------------------------------------------------------------------------


def generate_report_markdown(
    full_data: dict[str, Any],
    ablation_data: dict[str, Any] | None,
    failure_taxonomy: dict[str, int],
    reviewer_summary: dict[str, Any] | None,
    trace_summary: dict[str, Any] | None,
    metadata: dict[str, Any],
) -> str:
    """Generate the full Markdown research report."""
    results = full_data.get("results", [])
    run_meta = full_data.get("metadata", {})

    sections: list[str] = []

    # Title
    sections.append("# Research Evidence Report\n")
    sections.append(f"Generated: {metadata['report_generated_at']}")
    sections.append(f"Git SHA: `{metadata.get('git_sha', 'unknown')}`")
    sections.append(f"Content hash: `{metadata.get('content_hash', 'n/a')}`\n")

    # 1. Evaluation Summary
    sections.append("## 1. Evaluation Summary\n")
    tbl = build_summary_table(results)
    sections.append(tbl.to_markdown())

    # 2. Category Breakdown
    sections.append("## 2. Scenario Category Summary\n")
    tbl = build_category_table(results)
    sections.append(tbl.to_markdown())
    sections.append("![Category Pass Rates](charts/category_pass_rates.svg)\n")

    # 3. Ablation Summary
    sections.append("## 3. Ablation Summary\n")
    if ablation_data:
        abl_results = ablation_data.get("results", [])
        tbl = build_ablation_table(abl_results)
        sections.append(tbl.to_markdown())
        sections.append("![Ablation Comparison](charts/ablation_comparison.svg)\n")
    else:
        sections.append("*No ablation data available.*\n")

    # 4. Statistical Analysis
    sections.append("## 4. Statistical Analysis\n")
    report = analyze_results(results)
    tbl = build_statistical_summary_table(report)
    sections.append(tbl.to_markdown())

    # 5. Failure Taxonomy
    sections.append("## 5. Failure Taxonomy\n")
    if failure_taxonomy:
        sections.append("| Failure Category | Count |")
        sections.append("|-----------------|-------|")
        for cat, count in failure_taxonomy.items():
            sections.append(f"| {cat} | {count} |")
        sections.append("")
        sections.append("![Failure Taxonomy](charts/failure_taxonomy.svg)\n")
    else:
        sections.append("*No failures recorded.*\n")

    # 6. Reviewer Score Summary
    sections.append("## 6. Reviewer Score Summary\n")
    if reviewer_summary:
        sections.append(f"- **Total items**: {reviewer_summary['total_items']}")
        sections.append(f"- **Packet ID**: `{reviewer_summary['packet_id']}`")
        sections.append(f"- **Rubric fields**: {', '.join(reviewer_summary.get('rubric_fields', []))}")
        sections.append("")
        vd = reviewer_summary.get("verdict_distribution", {})
        if vd:
            sections.append("| Verdict | Count |")
            sections.append("|---------|-------|")
            for v, c in sorted(vd.items()):
                sections.append(f"| {v} | {c} |")
            sections.append("")
    else:
        sections.append("*No review packet available.*\n")

    # 7. Reproducibility Metadata
    sections.append("## 7. Reproducibility Metadata\n")
    sections.append(f"- **Run ID**: `{run_meta.get('run_id', 'n/a')}`")
    sections.append(f"- **Mode**: {run_meta.get('mode', 'n/a')}")
    sections.append(f"- **Timestamp**: {run_meta.get('timestamp', 'n/a')}")
    sections.append(f"- **Python**: {run_meta.get('python_version', 'n/a')}")
    sections.append(f"- **Platform**: {run_meta.get('platform', 'n/a')}")
    sections.append(f"- **Git SHA**: `{run_meta.get('git_sha', 'n/a')}`")
    sections.append(f"- **Git dirty**: {run_meta.get('git_dirty', 'n/a')}")
    sections.append("")
    sections.append("Full metadata is available in `metadata.json`.\n")

    # 8. Trace Summary
    if trace_summary:
        sections.append("## 8. Trace Summary\n")
        sections.append(f"- **Total traces**: {trace_summary['total_traces']}")
        sections.append(f"- **Total spans**: {trace_summary['total_spans']}")
        sections.append("")
        skd = trace_summary.get("span_kind_distribution", {})
        if skd:
            sections.append("| Span Kind | Count |")
            sections.append("|-----------|-------|")
            for kind, count in skd.items():
                sections.append(f"| {kind} | {count} |")
            sections.append("")

    return "\n".join(sections)


# ---------------------------------------------------------------------------
# Appendix builder
# ---------------------------------------------------------------------------


def generate_appendix_markdown(
    full_data: dict[str, Any],
    trace_summary: dict[str, Any] | None,
) -> str:
    """Generate appendix material."""
    results = full_data.get("results", [])
    sections: list[str] = []

    sections.append("# Appendix: Scenario Listing and Trace Details\n")

    # A. Full scenario listing
    sections.append("## A. Scenario Listing\n")
    tbl = build_scenario_table(results)
    sections.append(tbl.to_markdown())

    # B. Category distribution
    sections.append("## B. Category Distribution\n")
    cat_counts: dict[str, int] = {}
    for r in results:
        cat = r.get("scenario", {}).get("category", "unknown")
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
    sections.append("| Category | Scenario Count |")
    sections.append("|----------|---------------|")
    for cat in sorted(cat_counts.keys()):
        sections.append(f"| {cat} | {cat_counts[cat]} |")
    sections.append("")

    # C. Trace span summary
    if trace_summary:
        sections.append("## C. Trace Span Summary\n")
        sections.append(f"Total traces: {trace_summary['total_traces']}, "
                        f"Total spans: {trace_summary['total_spans']}\n")
        skd = trace_summary.get("span_kind_distribution", {})
        if skd:
            sections.append("| Span Kind | Count | Percentage |")
            sections.append("|-----------|-------|-----------|")
            total = trace_summary["total_spans"]
            for kind, count in skd.items():
                pct = count / total * 100 if total > 0 else 0
                sections.append(f"| {kind} | {count} | {pct:.1f}% |")
            sections.append("")

    return "\n".join(sections)


# ---------------------------------------------------------------------------
# Chart generators
# ---------------------------------------------------------------------------


def generate_category_chart(results: list[dict]) -> str:
    """SVG bar chart of pass rates by scenario category."""
    cats = summarize_by_category(results)
    labels = [c.category for c in cats]
    values = [c.pass_rate_ci.proportion * 100 for c in cats]
    return _svg_bar_chart("Pass Rate by Scenario Category", labels, values,
                          value_suffix="%")


def generate_failure_chart(taxonomy: dict[str, int]) -> str:
    """SVG bar chart of failure category distribution."""
    if not taxonomy:
        return _svg_empty("Failure Taxonomy")
    labels = list(taxonomy.keys())
    values = [float(v) for v in taxonomy.values()]
    return _svg_bar_chart("Failure Taxonomy Distribution", labels, values,
                          margin_left=200)


def generate_ablation_chart(ablation_data: dict[str, Any] | None) -> str:
    """SVG bar chart comparing ablation configurations."""
    if not ablation_data:
        return _svg_empty("Ablation Comparison")
    results = ablation_data.get("results", [])
    # Group by config_name
    configs: dict[str, list[dict]] = {}
    for r in results:
        abl = r.get("ablation")
        if abl:
            name = abl.get("config_name", "unknown")
            configs.setdefault(name, []).append(r)

    if not configs:
        return _svg_empty("Ablation Comparison")

    config_order = ["baseline_dspy", "folding_only", "memory_only", "folding_memory"]
    labels = []
    values = []
    for name in config_order:
        group = configs.get(name)
        if group:
            passed = sum(1 for r in group if r.get("verdict") == "pass")
            rate = passed / len(group) * 100 if group else 0
            labels.append(name)
            values.append(rate)

    return _svg_bar_chart("Ablation: Pass Rate by Configuration", labels, values,
                          value_suffix="%", margin_left=160)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def generate_report(
    evidence_root: Path | None = None,
    output_root: Path | None = None,
) -> dict[str, Path]:
    """Generate the full research report bundle.

    Returns a mapping of {artifact_name: path} for all written files.
    """
    evidence = evidence_root or EVIDENCE_ROOT
    output = output_root or REPORT_ROOT

    # Load source artifacts
    full_results_path = evidence / "full-offline" / "results.json"
    if not full_results_path.exists():
        print(f"ERROR: {full_results_path} not found. Run 'make sample-evidence' first.",
              file=sys.stderr)
        return {}

    full_data = load_results(full_results_path)
    results = full_data.get("results", [])

    ablation_path = evidence / "ablation" / "results.json"
    ablation_data = load_results(ablation_path) if ablation_path.exists() else None

    review_path = evidence / "review-packet.json"
    traces_path = evidence / "full-offline" / "traces.json"

    # Compute derived data
    failure_taxonomy = _build_failure_taxonomy(results)
    reviewer_summary = _build_reviewer_summary(review_path)
    trace_summary = _build_trace_summary(traces_path)
    metadata = _build_reproducibility_metadata(full_data, ablation_data)

    # Create output directories
    output.mkdir(parents=True, exist_ok=True)
    tables_dir = output / "tables"
    charts_dir = output / "charts"
    tables_dir.mkdir(exist_ok=True)
    charts_dir.mkdir(exist_ok=True)

    written: dict[str, Path] = {}

    # 1. Tables (CSV, Markdown, LaTeX)
    print("  Generating tables...")
    table_files = export_all_tables(results, tables_dir)
    written.update(table_files)

    # 2. Charts (SVG)
    print("  Generating charts...")
    chart_specs = [
        ("category_pass_rates.svg", generate_category_chart(results)),
        ("failure_taxonomy.svg", generate_failure_chart(failure_taxonomy)),
        ("ablation_comparison.svg", generate_ablation_chart(ablation_data)),
    ]
    for name, svg_content in chart_specs:
        p = charts_dir / name
        p.write_text(svg_content)
        written[name] = p

    # 3. Markdown report
    print("  Generating report.md...")
    report_md = generate_report_markdown(
        full_data, ablation_data, failure_taxonomy,
        reviewer_summary, trace_summary, metadata,
    )
    report_path = output / "report.md"
    report_path.write_text(report_md)
    written["report.md"] = report_path

    # 4. Appendix
    print("  Generating appendix.md...")
    appendix_md = generate_appendix_markdown(full_data, trace_summary)
    appendix_path = output / "appendix.md"
    appendix_path.write_text(appendix_md)
    written["appendix.md"] = appendix_path

    # 5. Metadata
    print("  Writing metadata.json...")
    meta_path = output / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    written["metadata.json"] = meta_path

    return written


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate thesis-ready research report from evaluation artifacts.",
    )
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=EVIDENCE_ROOT,
        help=f"Path to evidence artifacts (default: {EVIDENCE_ROOT})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPORT_ROOT,
        help=f"Path to write report bundle (default: {REPORT_ROOT})",
    )
    args = parser.parse_args(argv)

    print("=== Generating Research Report ===")
    print(f"  Evidence: {args.evidence_dir}")
    print(f"  Output:   {args.output_dir}")

    written = generate_report(args.evidence_dir, args.output_dir)
    if not written:
        return 1

    print(f"\n=== Report generated: {len(written)} artifacts ===")
    for name, path in sorted(written.items()):
        print(f"  {name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
