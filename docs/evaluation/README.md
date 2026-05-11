# Evaluation Methodology

This document describes the evaluation infrastructure for the thesis implementation. The system supports two execution modes: **offline** (deterministic, default) and **live** (manual, provider-dependent).

## Evaluation Modes

### Offline Mode (Default)

Offline evaluation uses deterministic fakes (`benchmarks/fakes.py`) to exercise the real `QueryService` execution path without calling external model providers. No API keys, network access, or paid credits are required.

Run the full offline evaluation:

```bash
.venv/bin/python -m benchmarks.eval_runner
```

Filter by scenario category:

```bash
.venv/bin/python -m benchmarks.eval_runner --category baseline folding
```

Filter by specific scenario IDs:

```bash
.venv/bin/python -m benchmarks.eval_runner --scenario baseline-simple-qa folding-above-threshold
```

Custom output directory and run ID:

```bash
.venv/bin/python -m benchmarks.eval_runner --output-dir ./my-run --run-id my-experiment-001
```

**What offline mode proves:**

- The `QueryService` correctly orchestrates memory retrieval, context merging, query execution, and memory storage in the expected order.
- Folding statistics flow through the execution pipeline and are captured in result artifacts.
- Memory scoping (user vs. session) works as designed.
- Failure modes produce structured error records, not crashes.
- All scenario categories produce valid, serializable evidence artifacts.

**What offline mode does not prove:**

- Actual LLM answer quality (that requires live provider calls).
- Real-world latency and token consumption.
- Provider-specific error behavior.

### Live Mode (Manual Only)

Live evaluation requires real provider credentials (OpenAI, Anthropic, OpenRouter, or vLLM) and is **never executed by automated pipelines**. The CLI rejects `--mode live` by design:

```bash
# This intentionally exits with error code 1
.venv/bin/python -m benchmarks.eval_runner --mode live
```

To run live benchmarks, configure the appropriate environment variables (see `.env.example`), then execute scenarios manually through the API or custom scripts. Live mode is reserved for final thesis evidence collection by the project owner.

**Overnight automation does not execute paid live benchmarks.** All automated CI and agent-driven evaluation uses offline mode exclusively.

## Scenario Categories

The evaluation suite covers ten categories, each with dedicated scenario definitions:

| Category | Module | Scenarios | Purpose |
|----------|--------|-----------|---------|
| `baseline` | `benchmarks/scenarios.py` | 3 | Simple QA, multi-fact extraction, multi-hop reasoning |
| `long_context` | `benchmarks/scenarios.py`, `scenarios_long_context_advanced.py` | 8 | Needle-in-haystack positions + multi-hop, aggregation, conflicting facts, middle-position degradation, structured-data reasoning |
| `folding` | `benchmarks/scenarios_folding.py` | 4 | Disabled, below-threshold, above-threshold, workflow-specific |
| `memory` | `benchmarks/scenarios_memory.py`, `scenarios_memory_quality.py` | 10 | Disabled, user-scope, session-scope, multi-session + preference update, contradiction, stale, forgetting, cross-session, full-context vs retrieval |
| `combined` | `benchmarks/scenarios_combined.py` | 2 | Folding + memory interaction on long-context and multi-session tasks |
| `robustness` | `benchmarks/scenarios_robustness.py` | 7 | Missing credentials, invalid URLs, malformed payloads, provider exceptions, disabled subsystems |
| `tool_agent` | `benchmarks/scenarios_tool_agent.py` | 6 | Single calculation, file search, multi-step todo, policy compliance, invalid tool handling, multi-tool orchestration |
| `swe_task` | `benchmarks/scenarios_swe_tasks.py` | 6 | Bug fix, test addition, refactor, API change, docs correction, regression diagnosis |

Total: **46+ deterministic scenarios**.

### Additional Evaluation Modes

| Mode | Module | Description |
|------|--------|-------------|
| Ablation study | `benchmarks/ablations.py` | Runs standard scenarios under 4 subsystem configs (baseline, folding-only, memory-only, full) |
| Failure analysis | `benchmarks/failure_analysis.py` | Classifies failed results into 8 root-cause categories |
| Human review | `benchmarks/review_packets.py`, `tools/reviewer_ui/` | Rubric-based manual scoring with local UI |
| Live benchmarking | `benchmarks/live_runner.py` | Guarded live provider configuration (manual-only) |

See the dedicated documentation for each mode:

- [Ablation Study](ablation-study.md)
- [Live Benchmarking](live-benchmarking.md)
- [Failure Analysis](failure-analysis.md)
- [Human Review](human-review.md)

## Evidence Artifacts

Each evaluation run produces four artifact files in `artifacts/evaluation/<run-id>/`:

| File | Format | Content |
|------|--------|---------|
| `results.json` | JSON | Full run: metadata + all result records |
| `results.jsonl` | JSONL | One result record per line (streaming/analysis) |
| `metadata.json` | JSON | Run metadata only: run ID, git SHA, dirty state, Python version, platform |
| `summary.md` | Markdown | Human-readable results table |

### Artifact Schema

Each result record contains:

- **scenario**: ID, title, category, description, tags
- **verdict**: `pass`, `fail`, or `error`
- **execution_time**: wall-clock seconds
- **usage**: token counts keyed by model name
- **folding**: sessions used, original/current tokens, compression ratio, summaries count (when applicable)
- **memory**: memories retrieved/added, context token estimate, scope identifier (when applicable)
- **trace**: step-by-step execution log and notes
- **ablation**: subsystem configuration used (when running ablation study)
- **failure_analysis**: root-cause category, evidence, and suggested mitigation (for failed/error results)
- **human_review**: reviewer scores for correctness, grounding, completeness, conciseness, and trace usefulness (when reviewed)

### Reproducibility

Artifacts are fully deterministic in offline mode. The same scenario set produces identical verdicts across runs (timestamps and run IDs will differ). The `metadata.json` file captures the environment snapshot for auditability:

- Git commit SHA and dirty state
- Python version and platform
- Evaluation mode and timestamp

## Citing Artifacts in the Thesis

Generated evaluation artifacts can be referenced in the thesis as follows:

1. **Run the offline evaluation** to generate a timestamped artifact set.

2. **Reference the run ID** in thesis text when discussing evaluation results. Example: "The offline evaluation run `20260429T120000Z-a1b2c3d4` produced 23 scenarios with a 100% pass rate (see Appendix B)."

3. **Include `summary.md`** content as a formatted table in the thesis appendix for the human-readable overview.

4. **Reference `results.json`** for detailed per-scenario evidence. Individual result records can be cited by `result_id` (a deterministic content hash).

5. **Use `metadata.json`** to document the exact environment (git SHA, Python version, platform) in the thesis methodology section, establishing reproducibility.

6. **Attach `results.jsonl`** as supplementary material for machine-readable analysis or re-processing.

### Recommended Thesis References

- Methodology chapter: describe the offline/live evaluation design, scenario categories, and the `QueryService` execution path being exercised.
- Results chapter: present `summary.md` tables, ablation deltas, failure category distributions, and human review scores.
- Appendix: include full `results.json` or `summary.md` output, and cite the git SHA from `metadata.json`.
- See also: [Research Mapping](research-mapping.md) for concept-to-implementation mapping.
