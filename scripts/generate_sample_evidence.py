#!/usr/bin/env python3
"""Generate deterministic sample artifacts for the research evidence suite.

Produces:
  artifacts/evaluation/sample-research-evidence/
    full-offline/          — full offline evaluation (all categories)
    ablation/              — ablation study (baseline + long_context)
    review-packet.json     — sample review packet

All runs use fixed run IDs for reproducibility.
"""

import asyncio
import sys
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.eval_runner import run_evaluation, write_artifacts
from benchmarks.review_packets import build_review_packet_from_summary, export_review_packet

OUTPUT_ROOT = Path("artifacts/evaluation/sample-research-evidence")


async def main() -> int:
    # 1. Full offline evaluation
    print("=== Generating full offline evaluation ===")
    full_summary = await run_evaluation(run_id="sample-full-offline")
    full_dir = OUTPUT_ROOT / "full-offline"
    write_artifacts(full_dir, full_summary)
    print(f"  Written to {full_dir}")
    print(f"  Scenarios: {full_summary.total}, Pass rate: {full_summary.pass_rate * 100:.1f}%")

    # 2. Ablation study (baseline + long_context for manageable size)
    print("\n=== Generating ablation study ===")
    from benchmarks.eval_models import ScenarioCategory

    ablation_summary = await run_evaluation(
        categories={ScenarioCategory.BASELINE, ScenarioCategory.LONG_CONTEXT},
        run_id="sample-ablation",
        ablation=True,
    )
    ablation_dir = OUTPUT_ROOT / "ablation"
    write_artifacts(ablation_dir, ablation_summary)
    print(f"  Written to {ablation_dir}")
    print(f"  Scenarios: {ablation_summary.total}, Pass rate: {ablation_summary.pass_rate * 100:.1f}%")

    # 3. Review packet from full evaluation
    print("\n=== Generating review packet ===")
    packet = build_review_packet_from_summary(full_summary, packet_id="sample-review-packet")
    packet_path = OUTPUT_ROOT / "review-packet.json"
    export_review_packet(packet, packet_path)
    print(f"  Written to {packet_path}")
    print(f"  Items: {packet.total_items}")

    # 4. Structured traces from full evaluation
    print("\n=== Generating structured traces ===")
    from benchmarks.tracing import build_traces_from_results, export_traces

    trace_collection = build_traces_from_results(
        full_summary.results, "sample-full-offline"
    )
    trace_paths = export_traces(trace_collection, full_dir)
    print(f"  Written to {full_dir}")
    print(f"  Traces: {trace_collection.total_traces}")
    for name, path in trace_paths.items():
        print(f"    {name}: {path}")

    print(f"\nAll sample artifacts written to {OUTPUT_ROOT}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
