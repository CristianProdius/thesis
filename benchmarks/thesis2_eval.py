"""
Thesis2 evaluation runner for the context-governance architecture.

Provides two execution modes:
- offline: deterministic scenario evidence using the existing benchmark suite;
- live: real service-level execution against a configured backend/model.

The live mode is intentionally narrower than the full offline suite. It focuses
on the core thesis claims: long-context handling, folding, memory retrieval,
and combined folding+memory behavior.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

from benchmarks.eval_models import (
    EvalMode,
    EvalResult,
    EvalRunSummary,
    FoldingRecord,
    MemoryRecord,
    RunMetadata,
    ScenarioCategory,
    TraceSummary,
    UsageRecord,
    Verdict,
)
from benchmarks.eval_runner import (
    generate_run_id,
    run_evaluation,
    write_artifacts,
)
from benchmarks.governance_trace import append_governance_trace_steps
from benchmarks.report_tables import export_all_tables
from benchmarks.scenarios import ScenarioInput
from benchmarks.scenarios import build_all_inputs
from benchmarks.scenarios_combined import build_combined_inputs
from benchmarks.scenarios_folding import build_folding_inputs
from benchmarks.scenarios_long_context_advanced import (
    build_advanced_long_context_inputs,
)
from benchmarks.scenarios_memory import build_memory_inputs
from benchmarks.scenarios_memory_quality import build_memory_quality_inputs
from benchmarks.tracing import build_traces_from_results, export_traces
from src.api.schemas import QueryRequest
from src.config import Settings
from src.memory import MemoryConfig, MemoryManager, MemoryType
from src.query.legacy_executor import LegacyRlmQueryExecutor
from src.services.memory_service import MemoryService, StoredMemoryResult
from src.services.query_service import QueryService


THESIS2_CORE_SCENARIO_IDS: tuple[str, ...] = (
    "baseline-multi-hop",
    "long-context-middle-position-degradation",
    "long-context-structured-data-reasoning",
    "folding-above-threshold",
    "memory-user-scope",
    "memory-quality-preference-update",
    "combined-folding-memory-long-context",
)

_DEFAULT_ARTIFACT_ROOT = Path("artifacts/thesis2-evaluation")


def _live_filler(repeats: int) -> str:
    return "The quick brown fox jumps over the lazy dog. " * repeats


def _collect_thesis2_inputs(run_id: str) -> list[ScenarioInput]:
    all_inputs: list[ScenarioInput] = []
    for builder in (
        build_all_inputs,
        build_advanced_long_context_inputs,
        build_folding_inputs,
        build_memory_inputs,
        build_memory_quality_inputs,
        build_combined_inputs,
    ):
        all_inputs.extend(builder(run_id))

    wanted = set(THESIS2_CORE_SCENARIO_IDS)
    return [item for item in all_inputs if item.scenario.scenario_id in wanted]


def _usage_total_tokens(usage: UsageRecord) -> int:
    total = 0
    for stats in usage.model_usage.values():
        total += int(stats.get("total_input_tokens", 0))
        total += int(stats.get("total_output_tokens", 0))
    return total


def validate_live_response_integrity(response: object) -> str | None:
    """Reject shortcut responses that bypass real model execution."""
    execution_time = getattr(response, "execution_time", 0.0)
    usage = getattr(response, "usage", None)
    model_usage = getattr(usage, "model_usage_summaries", None)

    total_tokens = 0
    if isinstance(model_usage, dict):
        for stats in model_usage.values():
            total_tokens += int(stats.get("total_input_tokens", 0))
            total_tokens += int(stats.get("total_output_tokens", 0))

    if execution_time <= 0:
        return "Invalid live response: zero execution time."
    if total_tokens <= 0:
        return "Invalid live response: zero token usage."
    return None


def _pass_rate_for(results: Iterable[EvalResult], category: ScenarioCategory) -> float:
    scoped = [r for r in results if r.scenario.category == category]
    if not scoped:
        return 0.0
    passed = sum(1 for r in scoped if r.passed)
    return passed / len(scoped)


def compute_thesis2_score(summary: EvalRunSummary) -> dict[str, float]:
    total_tokens = sum(_usage_total_tokens(r.usage) for r in summary.results)
    avg_execution_time = (
        sum(r.execution_time for r in summary.results) / summary.total
        if summary.total
        else 0.0
    )
    long_context_rate = _pass_rate_for(summary.results, ScenarioCategory.LONG_CONTEXT)
    folding_rate = _pass_rate_for(summary.results, ScenarioCategory.FOLDING)
    memory_rate = _pass_rate_for(summary.results, ScenarioCategory.MEMORY)
    combined_rate = _pass_rate_for(summary.results, ScenarioCategory.COMBINED)

    token_penalty = min(0.10, total_tokens / 1_000_000.0)
    time_penalty = min(0.10, avg_execution_time / 60.0)

    score_total = (
        0.35 * summary.pass_rate
        + 0.20 * long_context_rate
        + 0.15 * folding_rate
        + 0.15 * memory_rate
        + 0.15 * combined_rate
        - token_penalty
        - time_penalty
    )

    if summary.metadata.mode == EvalMode.LIVE:
        invalid_live_results = [
            r
            for r in summary.results
            if (
                r.verdict == Verdict.PASS
                and (
                    _usage_total_tokens(r.usage) <= 0
                    or r.execution_time <= 0
                )
            )
        ]
        if invalid_live_results:
            score_total = 0.0

    return {
        "score_total": score_total,
        "pass_rate": summary.pass_rate,
        "long_context_pass_rate": long_context_rate,
        "folding_pass_rate": folding_rate,
        "memory_pass_rate": memory_rate,
        "combined_pass_rate": combined_rate,
        "total_tokens": float(total_tokens),
        "avg_execution_time": avg_execution_time,
    }


class NonExtractingMemoryService(MemoryService):
    """Memory service variant for live evaluation.

    Stores interactions without invoking LLM-based memory extraction on every
    scenario, keeping the live benchmark focused on query execution,
    retrieval, and folding behavior.
    """

    def store_interaction(
        self,
        query: str,
        response: str,
        user_id: str | None,
        session_id: str | None,
    ) -> StoredMemoryResult:
        memories = self.manager.add(
            messages=[
                {"role": "user", "content": query},
                {"role": "assistant", "content": response},
            ],
            query=query,
            user_id=user_id,
            session_id=session_id,
            extract=False,
        )
        return StoredMemoryResult(memories_added=len(memories))


@dataclass
class LiveThesisRunner:
    run_id: str
    model: str
    api_base: str
    backend: str = "vllm"
    max_iterations: int = 4
    scenario_timeout_seconds: float = 45.0
    memory_storage_path: str = "./artifacts/thesis2-live-memory"

    def _make_live_context(self, scenario_input: ScenarioInput) -> ScenarioInput:
        scenario_id = scenario_input.scenario.scenario_id

        if scenario_id == "baseline-multi-hop":
            return replace(
                scenario_input,
                context=(
                    "Alice works at Acme Corp. "
                    "Acme Corp is headquartered in Berlin. "
                    "Berlin is in Germany."
                ),
            )

        if scenario_id == "folding-above-threshold":
            context = (
                _live_filler(12)
                + "\nThe secret project code is FOLD-9921.\n"
                + _live_filler(12)
            )
            return replace(scenario_input, context=context)

        if scenario_id == "combined-folding-memory-long-context":
            context = (
                _live_filler(10)
                + "\nThe deployment target is cluster PROD-WEST-3.\n"
                + _live_filler(10)
            )
            return replace(scenario_input, context=context)

        if scenario_id == "long-context-middle-position-degradation":
            context = "\n\n".join([
                _live_filler(10),
                "The decommission key for legacy cluster is KILO-9938.",
                _live_filler(10),
            ])
            return replace(scenario_input, context=context)

        if scenario_id == "long-context-structured-data-reasoning":
            context = "\n\n".join([
                _live_filler(5),
                (
                    '[{"employee":"Alice","department":"Engineering","salary":95000},'
                    '{"employee":"Carol","department":"Engineering","salary":105000},'
                    '{"employee":"Eve","department":"Engineering","salary":110000}]'
                ),
                _live_filler(5),
            ])
            return replace(scenario_input, context=context)

        if scenario_id == "memory-quality-preference-update":
            return replace(
                scenario_input,
                context="Project Atlas uses Spark and ETL jobs.",
                memory_context=(
                    "User preference (latest): preferred output format is Parquet."
                ),
            )

        return scenario_input

    def _build_service(self) -> QueryService:
        settings = Settings(VLLM_BASE_URL=self.api_base)
        legacy_executor = LegacyRlmQueryExecutor(settings=settings)
        memory_manager = MemoryManager(
            config=MemoryConfig(storage_path=self.memory_storage_path)
        )
        memory_service = NonExtractingMemoryService(memory_manager)
        return QueryService(
            executor=legacy_executor,
            memory_service=memory_service,
        )

    def _reset_scope(self, manager: MemoryManager, scenario_input: ScenarioInput) -> None:
        if scenario_input.user_id:
            manager.delete_all(user_id=scenario_input.user_id)
        if scenario_input.session_id:
            manager.delete_all(session_id=scenario_input.session_id)

    def _seed_memory(self, manager: MemoryManager, scenario_input: ScenarioInput) -> None:
        self._reset_scope(manager, scenario_input)
        if not scenario_input.memory_enabled or not scenario_input.memory_context:
            return

        memory_type = MemoryType.CONTEXT
        if "preferred output format" in scenario_input.memory_context.lower():
            memory_type = MemoryType.PREFERENCE
        elif "previously recommended" in scenario_input.memory_context.lower():
            memory_type = MemoryType.INSIGHT

        manager.add_memory(
            content=scenario_input.memory_context,
            memory_type=memory_type,
            user_id=scenario_input.user_id,
            session_id=scenario_input.session_id,
            importance=0.95,
        )

    async def run(self, inputs: list[ScenarioInput]) -> EvalRunSummary:
        metadata = RunMetadata.capture(run_id=self.run_id, mode=EvalMode.LIVE)
        service = self._build_service()
        results: list[EvalResult] = []
        memory_service = service.memory_service
        assert memory_service is not None
        manager = memory_service.manager

        for scenario_input in inputs:
            scenario_input = self._make_live_context(scenario_input)
            self._seed_memory(manager, scenario_input)
            request = QueryRequest(
                context=scenario_input.context,
                query=scenario_input.query,
                model=self.model,
                backend=self.backend,
                fold_enabled=scenario_input.fold_enabled,
                fold_workflow=scenario_input.fold_workflow,
                max_iterations=self.max_iterations,
                max_tokens=1000 if scenario_input.fold_enabled else 128000,
                user_id=scenario_input.user_id,
                session_id=scenario_input.session_id,
                memory_enabled=scenario_input.memory_enabled,
                verbose=False,
            )

            trace_steps = [
                f"Scenario: {scenario_input.scenario.title}",
                f"Backend: {self.backend}",
                f"Model: {self.model}",
                "Execution path: legacy RLM direct executor",
            ]

            try:
                response = await asyncio.wait_for(
                    service.execute(request),
                    timeout=self.scenario_timeout_seconds,
                )
                integrity_error = validate_live_response_integrity(response)
                if integrity_error is not None:
                    raise ValueError(integrity_error)
                verdict = (
                    Verdict.PASS
                    if scenario_input.expected_substring.lower() in response.result.lower()
                    else Verdict.FAIL
                )
                if verdict == Verdict.PASS:
                    trace_steps.append("PASS: expected substring found in live response")
                else:
                    trace_steps.append(
                        f"FAIL: expected '{scenario_input.expected_substring}' not found"
                    )

                folding = None
                if response.folding is not None:
                    folding = FoldingRecord(
                        sessions_used=response.folding.sessions_used,
                        total_original_tokens=response.folding.total_original_tokens,
                        current_tokens=response.folding.current_tokens,
                        compression_ratio=response.folding.compression_ratio,
                        summaries_count=response.folding.summaries_count,
                    )
                    trace_steps.append(
                        "Folding stats captured from live execution"
                    )

                memory = None
                if response.memory is not None:
                    scope = (
                        f"user={scenario_input.user_id}"
                        if scenario_input.user_id
                        else f"session={scenario_input.session_id}"
                    )
                    memory = MemoryRecord(
                        memories_retrieved=response.memory.memories_retrieved,
                        memories_added=response.memory.memories_added,
                        memory_context_tokens=response.memory.memory_context_tokens,
                        scope=scope,
                    )
                    trace_steps.append("Memory stats captured from live execution")

                append_governance_trace_steps(trace_steps, response.governance)

                results.append(
                    EvalResult(
                        scenario=scenario_input.scenario,
                        run_id=self.run_id,
                        mode=EvalMode.LIVE,
                        verdict=verdict,
                        execution_time=response.execution_time,
                        usage=UsageRecord(
                            model_usage=response.usage.model_usage_summaries
                        ),
                        folding=folding,
                        memory=memory,
                        trace=TraceSummary(steps=trace_steps),
                        notes=response.result,
                    )
                )
            except Exception as exc:  # pragma: no cover - exercised only in live mode
                trace_steps.append(f"ERROR: {type(exc).__name__}: {exc}")
                results.append(
                    EvalResult(
                        scenario=scenario_input.scenario,
                        run_id=self.run_id,
                        mode=EvalMode.LIVE,
                        verdict=Verdict.ERROR,
                        execution_time=0.0,
                        trace=TraceSummary(steps=trace_steps),
                        notes=f"{type(exc).__name__}: {exc}",
                    )
                )

        return EvalRunSummary(metadata=metadata, results=results)


def _write_score_file(output_dir: Path, metrics: dict[str, float]) -> Path:
    path = output_dir / "score.json"
    path.write_text(json.dumps(metrics, indent=2) + "\n")
    return path


def _print_metrics(metrics: dict[str, float]) -> None:
    ordered_keys = (
        "score_total",
        "pass_rate",
        "long_context_pass_rate",
        "folding_pass_rate",
        "memory_pass_rate",
        "combined_pass_rate",
        "total_tokens",
        "avg_execution_time",
    )
    for key in ordered_keys:
        value = metrics[key]
        if key == "total_tokens":
            print(f"{key}: {int(value)}")
        else:
            print(f"{key}: {value:.6f}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run thesis2 architecture evaluation.",
        prog="python -m benchmarks.thesis2_eval",
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "live"),
        default="offline",
        help="Execution mode for thesis2 evaluation.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Custom run identifier.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Artifact output directory.",
    )
    parser.add_argument(
        "--model",
        default="openai/thesis2-qwen",
        help="Model identifier for live mode.",
    )
    parser.add_argument(
        "--api-base",
        default="http://127.0.0.1:8012/v1",
        help="OpenAI-compatible API base for live mode.",
    )
    parser.add_argument(
        "--backend",
        default="vllm",
        choices=("vllm", "openai", "anthropic", "openrouter"),
        help="Backend identifier for live mode.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=4,
        help="Legacy RLM max_iterations for live mode.",
    )
    parser.add_argument(
        "--scenario-timeout-seconds",
        type=float,
        default=45.0,
        help="Per-scenario timeout for live mode.",
    )
    parser.add_argument(
        "--memory-storage-path",
        default="./artifacts/thesis2-live-memory",
        help="Live memory-store directory.",
    )
    parser.add_argument(
        "--tables",
        action="store_true",
        default=False,
        help="Export CSV/Markdown/LaTeX tables.",
    )
    parser.add_argument(
        "--traces",
        action="store_true",
        default=False,
        help="Export structured traces.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_id = args.run_id or generate_run_id()
    output_dir = Path(args.output_dir) if args.output_dir else _DEFAULT_ARTIFACT_ROOT / run_id

    if args.mode == "offline":
        summary = asyncio.run(
            run_evaluation(
                scenario_ids=set(THESIS2_CORE_SCENARIO_IDS),
                run_id=run_id,
                mode=EvalMode.OFFLINE,
            )
        )
    else:
        runner = LiveThesisRunner(
            run_id=run_id,
            model=args.model,
            api_base=args.api_base,
            backend=args.backend,
            max_iterations=args.max_iterations,
            scenario_timeout_seconds=args.scenario_timeout_seconds,
            memory_storage_path=args.memory_storage_path,
        )
        summary = asyncio.run(runner.run(_collect_thesis2_inputs(run_id)))

    paths = write_artifacts(output_dir, summary)
    metrics = compute_thesis2_score(summary)
    score_path = _write_score_file(output_dir, metrics)
    paths["score.json"] = score_path

    if args.tables:
        table_paths = export_all_tables(
            [result.to_dict() for result in summary.results],
            output_dir / "tables",
        )
        for name, path in table_paths.items():
            paths[f"tables/{name}"] = path

    if args.traces:
        trace_paths = export_traces(
            build_traces_from_results(summary.results, run_id),
            output_dir,
        )
        for name, path in trace_paths.items():
            paths[name] = path

    print(f"Run ID: {run_id}")
    print(f"Mode: {summary.metadata.mode.value}")
    print(f"Artifacts written to: {output_dir}")
    for name, path in sorted(paths.items()):
        print(f"  {name}: {path}")
    _print_metrics(metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
