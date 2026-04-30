"""
Offline-first evaluation runner CLI and artifact writer.

Collects and executes all deterministic evaluation scenarios, then writes
reproducible evidence artifacts to disk.

Usage:
    .venv/bin/python -m benchmarks.eval_runner
    .venv/bin/python -m benchmarks.eval_runner --category baseline folding
    .venv/bin/python -m benchmarks.eval_runner --output-dir ./my-artifacts
    .venv/bin/python -m benchmarks.eval_runner --scenario baseline-simple-qa
    .venv/bin/python -m benchmarks.eval_runner --ablation --category baseline
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.eval_models import (
    EvalMode,
    EvalResult,
    EvalRunSummary,
    RunMetadata,
    ScenarioCategory,
    Verdict,
)
from benchmarks.scenarios import ScenarioInput, ScenarioRunner, build_all_inputs
from benchmarks.scenarios_combined import build_combined_inputs
from benchmarks.scenarios_folding import build_folding_inputs
from benchmarks.scenarios_long_context_advanced import (
    build_advanced_long_context_inputs,
)
from benchmarks.scenarios_memory import build_memory_inputs
from benchmarks.scenarios_memory_quality import build_memory_quality_inputs
from benchmarks.scenarios_swe_tasks import build_swe_task_inputs
from benchmarks.scenarios_terminal_bench_lite import build_terminal_bench_inputs
from benchmarks.scenarios_browsecomp_lite import build_browsecomp_inputs
from benchmarks.scenarios_osworld_lite import build_osworld_inputs
from benchmarks.scenarios_tool_agent import build_tool_agent_inputs
from benchmarks.scenarios_tool_safety import build_tool_safety_inputs
from benchmarks.scenarios_robustness import (
    RobustnessCase,
    build_malformed_payload_case,
    build_robustness_cases,
)

# Default artifact root relative to the project
_DEFAULT_ARTIFACT_ROOT = Path("artifacts/evaluation")

# Categories mapped to their input builder functions
_CATEGORY_BUILDERS: dict[ScenarioCategory, object] = {
    ScenarioCategory.BASELINE: build_all_inputs,  # includes long_context
    ScenarioCategory.LONG_CONTEXT: build_all_inputs,
    ScenarioCategory.FOLDING: build_folding_inputs,
    ScenarioCategory.MEMORY: build_memory_inputs,
    ScenarioCategory.COMBINED: build_combined_inputs,
    # ROBUSTNESS handled separately
}


def generate_run_id() -> str:
    """Generate a timestamped run ID."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short_uuid = uuid.uuid4().hex[:8]
    return f"{ts}-{short_uuid}"


def collect_inputs(
    categories: set[ScenarioCategory] | None,
    run_id: str,
    scenario_ids: set[str] | None = None,
) -> list[ScenarioInput]:
    """Collect scenario inputs, optionally filtered by category or scenario ID."""
    inputs: list[ScenarioInput] = []

    # If no category filter, collect everything
    if categories is None:
        all_categories = {
            ScenarioCategory.BASELINE,
            ScenarioCategory.LONG_CONTEXT,
            ScenarioCategory.FOLDING,
            ScenarioCategory.MEMORY,
            ScenarioCategory.COMBINED,
            ScenarioCategory.TOOL_AGENT,
            ScenarioCategory.SWE_TASK,
            ScenarioCategory.TERMINAL_BENCH,
            ScenarioCategory.BROWSECOMP,
            ScenarioCategory.OSWORLD,
            ScenarioCategory.TOOL_SAFETY,
        }
    else:
        all_categories = categories

    # Collect from standard builders
    seen_ids: set[str] = set()
    if ScenarioCategory.BASELINE in all_categories or ScenarioCategory.LONG_CONTEXT in all_categories:
        for inp in build_all_inputs(run_id):
            if inp.scenario.category.value in {c.value for c in all_categories}:
                if inp.scenario.scenario_id not in seen_ids:
                    inputs.append(inp)
                    seen_ids.add(inp.scenario.scenario_id)

    if ScenarioCategory.LONG_CONTEXT in all_categories:
        for inp in build_advanced_long_context_inputs(run_id):
            if inp.scenario.scenario_id not in seen_ids:
                inputs.append(inp)
                seen_ids.add(inp.scenario.scenario_id)

    if ScenarioCategory.FOLDING in all_categories:
        for inp in build_folding_inputs(run_id):
            if inp.scenario.scenario_id not in seen_ids:
                inputs.append(inp)
                seen_ids.add(inp.scenario.scenario_id)

    if ScenarioCategory.MEMORY in all_categories:
        for inp in build_memory_inputs(run_id):
            if inp.scenario.scenario_id not in seen_ids:
                inputs.append(inp)
                seen_ids.add(inp.scenario.scenario_id)

        for inp in build_memory_quality_inputs(run_id):
            if inp.scenario.scenario_id not in seen_ids:
                inputs.append(inp)
                seen_ids.add(inp.scenario.scenario_id)

    if ScenarioCategory.COMBINED in all_categories:
        for inp in build_combined_inputs(run_id):
            if inp.scenario.scenario_id not in seen_ids:
                inputs.append(inp)
                seen_ids.add(inp.scenario.scenario_id)

    if ScenarioCategory.TOOL_AGENT in all_categories:
        for inp in build_tool_agent_inputs(run_id):
            if inp.scenario.scenario_id not in seen_ids:
                inputs.append(inp)
                seen_ids.add(inp.scenario.scenario_id)

    if ScenarioCategory.SWE_TASK in all_categories:
        for inp in build_swe_task_inputs(run_id):
            if inp.scenario.scenario_id not in seen_ids:
                inputs.append(inp)
                seen_ids.add(inp.scenario.scenario_id)

    if ScenarioCategory.TERMINAL_BENCH in all_categories:
        for inp in build_terminal_bench_inputs(run_id):
            if inp.scenario.scenario_id not in seen_ids:
                inputs.append(inp)
                seen_ids.add(inp.scenario.scenario_id)

    if ScenarioCategory.BROWSECOMP in all_categories:
        for inp in build_browsecomp_inputs(run_id):
            if inp.scenario.scenario_id not in seen_ids:
                inputs.append(inp)
                seen_ids.add(inp.scenario.scenario_id)

    if ScenarioCategory.OSWORLD in all_categories:
        for inp in build_osworld_inputs(run_id):
            if inp.scenario.scenario_id not in seen_ids:
                inputs.append(inp)
                seen_ids.add(inp.scenario.scenario_id)

    if ScenarioCategory.TOOL_SAFETY in all_categories:
        for inp in build_tool_safety_inputs(run_id):
            if inp.scenario.scenario_id not in seen_ids:
                inputs.append(inp)
                seen_ids.add(inp.scenario.scenario_id)

    # Filter by scenario ID if specified
    if scenario_ids is not None:
        inputs = [i for i in inputs if i.scenario.scenario_id in scenario_ids]

    return inputs


def collect_robustness_cases(
    run_id: str,
    scenario_ids: set[str] | None = None,
) -> list[RobustnessCase]:
    """Collect robustness cases, optionally filtered by scenario ID."""
    cases = build_robustness_cases(run_id)
    cases.append(build_malformed_payload_case(run_id))
    if scenario_ids is not None:
        cases = [c for c in cases if c.scenario_input.scenario.scenario_id in scenario_ids]
    return cases


async def _run_malformed_payload_case(
    case: RobustnessCase,
    runner: ScenarioRunner,
) -> EvalResult:
    """Handle the malformed payload case with Pydantic validation error."""
    import time

    from pydantic import ValidationError

    from benchmarks.eval_models import TraceSummary
    from src.api.schemas import QueryRequest

    start = time.perf_counter()
    try:
        QueryRequest(
            context=case.scenario_input.context,
            query=case.scenario_input.query,
            model="",  # invalid: empty model triggers validation
            backend="invalid-backend",
        )
        elapsed = time.perf_counter() - start
        # If validation didn't fail, that's unexpected
        result = EvalResult(
            scenario=case.scenario_input.scenario,
            run_id=runner.run_id,
            mode=runner.mode,
            verdict=Verdict.FAIL,
            execution_time=elapsed,
            trace=TraceSummary(
                steps=[
                    f"Scenario: {case.scenario_input.scenario.title}",
                    "FAIL: expected ValidationError but request was accepted",
                ],
            ),
            notes="Validation did not reject malformed payload",
        )
    except (ValidationError, Exception) as exc:
        elapsed = time.perf_counter() - start
        result = EvalResult(
            scenario=case.scenario_input.scenario,
            run_id=runner.run_id,
            mode=runner.mode,
            verdict=Verdict.ERROR,
            execution_time=elapsed,
            trace=TraceSummary(
                steps=[
                    f"Scenario: {case.scenario_input.scenario.title}",
                    f"ERROR: {type(exc).__name__}: {exc}",
                    "Malformed payload correctly rejected",
                ],
            ),
            notes=f"{type(exc).__name__}: {exc}",
        )

    runner.results.append(result)
    return result


async def run_evaluation(
    categories: set[ScenarioCategory] | None = None,
    scenario_ids: set[str] | None = None,
    run_id: str | None = None,
    mode: EvalMode = EvalMode.OFFLINE,
    ablation: bool = False,
) -> EvalRunSummary:
    """Execute evaluation scenarios and return the run summary."""
    if run_id is None:
        run_id = generate_run_id()

    metadata = RunMetadata.capture(run_id=run_id, mode=mode)

    # Collect standard inputs (used by both normal and ablation paths)
    inputs = collect_inputs(categories, run_id, scenario_ids)

    if ablation:
        from benchmarks.ablations import AblationRunner

        ablation_runner = AblationRunner(run_id=run_id, mode=mode)
        await ablation_runner.run(inputs)
        return EvalRunSummary(metadata=metadata, results=ablation_runner.results)

    runner = ScenarioRunner(run_id=run_id, mode=mode)

    # Standard scenarios
    for scenario_input in inputs:
        await runner.run(scenario_input)

    # Robustness scenarios
    include_robustness = categories is None or ScenarioCategory.ROBUSTNESS in categories
    if include_robustness:
        robustness_cases = collect_robustness_cases(run_id, scenario_ids)
        for case in robustness_cases:
            if case.scenario_input.scenario.scenario_id == "robustness-malformed-payload":
                await _run_malformed_payload_case(case, runner)
            else:
                await runner.run(case.scenario_input, service=case.service)

    # Attach failure analysis to failed/error results
    from benchmarks.failure_analysis import attach_failure_analysis

    attach_failure_analysis(runner.results)

    return EvalRunSummary(metadata=metadata, results=runner.results)


def write_artifacts(output_dir: Path, summary: EvalRunSummary) -> dict[str, Path]:
    """Write evaluation artifacts to the output directory.

    Returns a mapping of artifact name to file path.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}

    # results.json — full run with metadata and all results
    results_json = output_dir / "results.json"
    results_json.write_text(summary.to_json(indent=2) + "\n")
    paths["results.json"] = results_json

    # results.jsonl — one line per result for streaming/analysis
    results_jsonl = output_dir / "results.jsonl"
    results_jsonl.write_text(summary.to_jsonl() + "\n")
    paths["results.jsonl"] = results_jsonl

    # metadata.json — run metadata only
    metadata_json = output_dir / "metadata.json"
    metadata_json.write_text(
        json.dumps(summary.metadata.to_dict(), indent=2) + "\n"
    )
    paths["metadata.json"] = metadata_json

    # summary.md — human-readable summary
    summary_md = output_dir / "summary.md"
    summary_md.write_text(generate_summary_md(summary))
    paths["summary.md"] = summary_md

    return paths


def generate_summary_md(summary: EvalRunSummary) -> str:
    """Generate a Markdown summary of the evaluation run."""
    meta = summary.metadata
    lines: list[str] = []
    lines.append("# Evaluation Run Summary\n")
    lines.append(f"- **Run ID:** {meta.run_id}")
    lines.append(f"- **Mode:** {meta.mode.value}")
    lines.append(f"- **Timestamp:** {meta.timestamp}")
    lines.append(f"- **Git SHA:** {meta.git_sha}")
    lines.append(f"- **Git dirty:** {meta.git_dirty}")
    lines.append(f"- **Python:** {meta.python_version.split()[0]}")
    lines.append(f"- **Platform:** {meta.platform}")
    lines.append("")
    lines.append("## Results\n")
    lines.append("| Total | Passed | Failed | Errors | Pass Rate |")
    lines.append("|-------|--------|--------|--------|-----------|")
    rate = f"{summary.pass_rate * 100:.1f}%"
    lines.append(
        f"| {summary.total} | {summary.passed} | {summary.failed} "
        f"| {summary.errors} | {rate} |"
    )
    lines.append("")
    lines.append("## Scenarios\n")
    lines.append("| Scenario | Category | Verdict | Time (s) |")
    lines.append("|----------|----------|---------|----------|")
    for r in summary.results:
        lines.append(
            f"| {r.scenario.title} | {r.scenario.category.value} "
            f"| {r.verdict.value} | {r.execution_time:.4f} |"
        )
    lines.append("")

    # Ablation summary section (if any results carry ablation configs)
    ablation_results = [r for r in summary.results if r.ablation is not None]
    if ablation_results:
        from benchmarks.ablations import generate_ablation_summary_md

        lines.append(generate_ablation_summary_md(ablation_results))

    # Failure analysis section (if any results carry failure analysis)
    failure_results = [r for r in summary.results if r.failure_analysis is not None]
    if failure_results:
        from benchmarks.failure_analysis import generate_failure_summary_md

        lines.append(generate_failure_summary_md(failure_results))

    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Run deterministic offline evaluation scenarios.",
        prog="python -m benchmarks.eval_runner",
    )
    parser.add_argument(
        "--mode",
        choices=["offline", "live"],
        default="offline",
        help="Evaluation mode (default: offline). Live mode is not implemented.",
    )
    parser.add_argument(
        "--category",
        nargs="+",
        choices=[c.value for c in ScenarioCategory],
        default=None,
        help="Filter scenarios by category (default: all).",
    )
    parser.add_argument(
        "--scenario",
        nargs="+",
        default=None,
        help="Filter by specific scenario ID(s).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for artifacts (default: artifacts/evaluation/<run-id>/).",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Custom run ID (default: auto-generated timestamp).",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        default=False,
        help="Run ablation study: execute scenarios under all four subsystem configurations.",
    )
    # Live-mode safety gates
    parser.add_argument(
        "--allow-live",
        action="store_true",
        default=False,
        help="Explicit opt-in for live benchmark mode (required with --mode live).",
    )
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=None,
        help="Maximum budget in USD for live mode (required with --mode live).",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="Provider name for live mode (e.g. openai, anthropic).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name for live mode (e.g. gpt-4o, claude-sonnet-4-20250514).",
    )
    parser.add_argument(
        "--tables",
        action="store_true",
        default=False,
        help="Generate CSV, Markdown, and LaTeX tables alongside standard artifacts.",
    )
    parser.add_argument(
        "--tables-from",
        type=str,
        default=None,
        metavar="RESULTS_JSON",
        help="Generate tables from an existing results.json file instead of running evaluation.",
    )
    parser.add_argument(
        "--traces",
        action="store_true",
        default=False,
        help="Generate structured trace artifacts (traces.json, traces.jsonl) alongside standard artifacts.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    # Tables-from mode: generate tables from an existing results.json
    if args.tables_from:
        from benchmarks.report_tables import export_all_tables, load_results

        data = load_results(args.tables_from)
        results_list = data.get("results", [])
        tables_dir = Path(args.output_dir) if args.output_dir else (
            Path(args.tables_from).parent / "tables"
        )
        written = export_all_tables(results_list, tables_dir)
        print(f"Tables generated from: {args.tables_from}")
        print(f"Output directory: {tables_dir}")
        for name, path in sorted(written.items()):
            print(f"  {name}: {path}")
        return 0

    # Live mode safety gates
    if args.mode == "live":
        from benchmarks.live_runner import LiveRunnerError, validate_live_cli_args

        try:
            validate_live_cli_args(
                allow_live=args.allow_live,
                max_budget_usd=args.max_budget_usd,
                provider=args.provider,
                model=args.model,
            )
        except LiveRunnerError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        # Live config validated but we do not execute live runs in CI/automation.
        # The validated config is available for manual execution only.
        print(
            "ERROR: Live execution is not supported in automated mode. "
            "Use the validated LiveRunConfig for manual provider calls.",
            file=sys.stderr,
        )
        return 1

    mode = EvalMode.OFFLINE
    run_id = args.run_id or generate_run_id()

    categories: set[ScenarioCategory] | None = None
    if args.category:
        categories = {ScenarioCategory(c) for c in args.category}

    scenario_ids: set[str] | None = None
    if args.scenario:
        scenario_ids = set(args.scenario)

    # Determine output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = _DEFAULT_ARTIFACT_ROOT / run_id

    # Run evaluation
    summary = asyncio.run(
        run_evaluation(
            categories=categories,
            scenario_ids=scenario_ids,
            run_id=run_id,
            mode=mode,
            ablation=args.ablation,
        )
    )

    # Write artifacts
    paths = write_artifacts(output_dir, summary)

    # Generate tables if requested
    if args.tables:
        from benchmarks.report_tables import export_all_tables

        results_dicts = [r.to_dict() for r in summary.results]
        tables_dir = output_dir / "tables"
        table_paths = export_all_tables(results_dicts, tables_dir)
        for name, path in table_paths.items():
            paths[f"tables/{name}"] = path

    # Generate structured traces if requested
    if args.traces:
        from benchmarks.tracing import build_traces_from_results, export_traces

        collection = build_traces_from_results(summary.results, run_id)
        trace_paths = export_traces(collection, output_dir)
        for name, path in trace_paths.items():
            paths[name] = path

    # Print summary to stdout
    print(f"Run ID: {run_id}")
    print(f"Mode: {mode.value}")
    print(f"Scenarios: {summary.total}")
    print(f"Passed: {summary.passed}  Failed: {summary.failed}  Errors: {summary.errors}")
    print(f"Pass rate: {summary.pass_rate * 100:.1f}%")
    print(f"\nArtifacts written to: {output_dir}")
    for name, path in paths.items():
        print(f"  {name}: {path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
