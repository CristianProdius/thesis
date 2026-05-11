# Research Evidence Suite Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or the Ralph loop in `scripts/ralph/` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a second research evidence layer that supports ablations, guarded live benchmark plumbing, richer long-context/memory/tool/SWE scenarios, failure analysis, and human-review evidence.

**Architecture:** Keep `QueryService` and existing offline fake boundaries as the integration core. Extend the benchmark layer with focused modules and optional evidence fields so existing artifacts remain valid while new evidence types can be serialized.

**Tech Stack:** Python 3.12, FastAPI for the local reviewer UI server, dataclasses for benchmark evidence, pytest, ruff, compileall, existing deterministic fake services.

---

### Task 1: Evaluation Schema

**Files:**
- Modify: `benchmarks/eval_models.py`
- Test: `tests/test_eval_models.py`

- [ ] Add scenario categories: `ablation`, `tool_agent`, `swe_task`, `human_review`.
- [ ] Add dataclasses: `AblationConfig`, `FailureAnalysisRecord`, `HumanReviewRecord`.
- [ ] Add enum `FailureCategory` with: `lost_in_middle`, `bad_retrieval`, `over_compression`, `memory_pollution`, `tool_misuse`, `provider_error`, `validation_error`, `unknown`.
- [ ] Extend `EvalResult` serialization with optional `ablation`, `failure_analysis`, and `human_review`.
- [ ] Add tests for backward-compatible serialization and JSONL output.
- [ ] Run focused tests and full gates.
- [ ] Commit `feat: RS-001 - Extend evaluation schema for research evidence`.

### Task 2: Ablation Runner

**Files:**
- Create: `benchmarks/ablations.py`
- Modify: `benchmarks/eval_runner.py`
- Test: `tests/test_ablations.py`, `tests/test_eval_runner.py`

- [ ] Implement four ablation configs: `baseline_dspy`, `folding_only`, `memory_only`, `folding_memory`.
- [ ] Execute selected scenarios under every config using deterministic fakes.
- [ ] Add `--ablation` runner flag.
- [ ] Add summary output with pass-rate, token, folding, memory, and timing comparisons.
- [ ] Commit `feat: RS-002 - Add ablation study runner`.

### Task 3: Guarded Live Plumbing

**Files:**
- Create: `benchmarks/live_runner.py`
- Modify: `benchmarks/eval_runner.py`
- Test: `tests/test_live_runner.py`

- [ ] Add live config validation with explicit `--allow-live` and positive `--max-budget-usd`.
- [ ] Keep automated live execution blocked by default.
- [ ] Add tests proving live mode is rejected without all explicit guards.
- [ ] Commit `feat: RS-003 - Add guarded live benchmark plumbing`.

### Task 4: Advanced Long-Context Scenarios

**Files:**
- Create: `benchmarks/scenarios_long_context_advanced.py`
- Modify: `benchmarks/eval_runner.py`
- Test: `tests/test_scenarios_long_context_advanced.py`

- [ ] Add deterministic multi-hop tracing, aggregation, conflicting facts, position-sensitive, and structured-data scenarios.
- [ ] Tag scenarios with RULER/LongBench-v2-inspired labels.
- [ ] Integrate into offline runner without removing existing needle tests.
- [ ] Commit `feat: RS-004 - Add advanced long-context scenarios`.

### Task 5: Memory Quality Scenarios

**Files:**
- Create: `benchmarks/scenarios_memory_quality.py`
- Modify: `benchmarks/eval_runner.py`
- Test: `tests/test_scenarios_memory_quality.py`

- [ ] Add preference update, contradiction, stale memory, selective forgetting, cross-session recall, and retrieval-vs-full-context scenarios.
- [ ] Record trace notes distinguishing retrieval success from answer correctness.
- [ ] Commit `feat: RS-005 - Add memory quality scenarios`.

### Task 6: Tool-Agent Scenarios

**Files:**
- Create: `benchmarks/scenarios_tool_agent.py`
- Modify: `benchmarks/eval_runner.py`
- Test: `tests/test_scenarios_tool_agent.py`

- [ ] Add deterministic fake tools: calculator, file search, todo API, mock ticketing API.
- [ ] Add scenarios for tool order, policy compliance, invalid tool handling, and trace capture.
- [ ] Commit `feat: RS-006 - Add deterministic tool agent scenarios`.

### Task 7: Mini SWE-Style Scenarios

**Files:**
- Create: `benchmarks/scenarios_swe_tasks.py`
- Create/modify fixtures under `tests/fixtures/swe_tasks/`
- Modify: `benchmarks/eval_runner.py`
- Test: `tests/test_scenarios_swe_tasks.py`

- [ ] Add local deterministic tasks for bug fix, test addition, refactor, API behavior change, docs correction, and regression diagnosis.
- [ ] Capture expected patch/test outcome metadata in traces.
- [ ] Commit `feat: RS-007 - Add mini SWE task scenarios`.

### Task 8: Failure Analysis

**Files:**
- Create: `benchmarks/failure_analysis.py`
- Modify: `benchmarks/eval_runner.py`
- Test: `tests/test_failure_analysis.py`

- [ ] Map failed/error results to the failure taxonomy.
- [ ] Attach `FailureAnalysisRecord` where trace/metadata supports classification.
- [ ] Add aggregate failure tables to `summary.md`.
- [ ] Commit `feat: RS-008 - Add failure analysis classification`.

### Task 9: Human Review UI

**Files:**
- Create: `benchmarks/review_packets.py`
- Create: `tools/reviewer_ui/server.py`
- Create: `tools/reviewer_ui/static/index.html`
- Create: `tools/reviewer_ui/static/styles.css`
- Create: `tools/reviewer_ui/static/app.js`
- Test: `tests/test_review_packets.py`, `tests/test_reviewer_ui.py`

- [ ] Export review packets from evaluation artifacts.
- [ ] Serve local UI for scenario/result/trace display and rubric scoring.
- [ ] Save reviewer JSON locally with reviewer id, timestamp, score fields, and notes.
- [ ] Commit `feat: RS-009 - Add human review UI`.

### Task 10: Docs And Final Verification

**Files:**
- Create: `docs/evaluation/ablation-study.md`
- Create: `docs/evaluation/live-benchmarking.md`
- Create: `docs/evaluation/failure-analysis.md`
- Create: `docs/evaluation/human-review.md`
- Modify: `docs/evaluation/README.md`, `docs/evaluation/research-mapping.md`, `.github/workflows/ci.yml`
- Test: sample artifact validation tests as needed

- [ ] Update docs for every new research evidence category.
- [ ] Generate deterministic sample artifacts under `artifacts/evaluation/sample-research-evidence/`.
- [ ] Add offline CI smoke coverage for the expanded suite.
- [ ] Run full final verification and mark all RS stories true.
- [ ] Commit `feat: RS-010 - Finalize research evidence suite`.
