# Research Hardening Suite Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development inside each Ralph story where available. Each story must include implementer work plus research-methods, spec-compliance, code-quality, and artifact-auditor self-review before commit.

**Goal:** Turn the thesis implementation into a reproducible, statistically defensible, externally comparable research platform.

**Architecture:** Extend the existing benchmark/evidence layer with deterministic local adapters, analysis/export utilities, structured traces, and report generation. Keep CI/Ralph offline-only and preserve existing artifact compatibility.

**Tech Stack:** Python 3.12, Make, Docker/DevContainer, FastAPI/static tools, dataclasses, pytest, ruff, standard-library statistics/SVG/CSV generation.

---

### Task 1: Reproducible Research Environment

- [ ] Add `Makefile` targets: `setup`, `test`, `lint`, `compile`, `eval-offline`, `sample-evidence`, `verify-research`.
- [ ] Add `Dockerfile` and `.devcontainer/devcontainer.json`.
- [ ] Add `docs/reproducibility.md`.
- [ ] Add tests/smoke checks for command presence and offline-only flags.
- [ ] Commit `feat: RH-001 - Add reproducible research environment`.

### Task 2: Statistical Analysis And Table Export

- [ ] Add `benchmarks/statistics.py`.
- [ ] Add `benchmarks/report_tables.py`.
- [ ] Export CSV, Markdown, and LaTeX from `results.json`.
- [ ] Add tests for confidence intervals, paired deltas, effect sizes, and formatting.
- [ ] Commit `feat: RH-002 - Add statistical analysis and thesis table export`.

### Task 3: Terminal-Bench-Lite Adapter

- [ ] Add `benchmarks/scenarios_terminal_bench_lite.py`.
- [ ] Cover command sequencing, file inspection, patch reasoning, log diagnosis, and test selection.
- [ ] Integrate into `benchmarks/eval_runner.py`.
- [ ] Add deterministic/no-destructive-command tests.
- [ ] Commit `feat: RH-003 - Add Terminal-Bench lite adapter`.

### Task 4: BrowseComp-Lite Adapter

- [ ] Add `benchmarks/scenarios_browsecomp_lite.py`.
- [ ] Use local document fixtures with distractors, ambiguity, timestamps, and evidence chains.
- [ ] Add leakage checks separating gold answers from prompt-visible fields.
- [ ] Integrate into `benchmarks/eval_runner.py`.
- [ ] Commit `feat: RH-004 - Add BrowseComp lite retrieval benchmark`.

### Task 5: OSWorld-Lite Adapter

- [ ] Add `benchmarks/scenarios_osworld_lite.py`.
- [ ] Model UI workflows as deterministic JSON/state transitions.
- [ ] Cover form filling, settings, navigation, invalid state recovery, and completion checks.
- [ ] Integrate into `benchmarks/eval_runner.py`.
- [ ] Commit `feat: RH-005 - Add OSWorld lite workflow benchmark`.

### Task 6: Tool Governance And Safety

- [ ] Add `benchmarks/scenarios_tool_safety.py`.
- [ ] Include prompt injection, over-permission, wrong tool, unsafe chain, and sentinel-secret exfiltration scenarios.
- [ ] Add deterministic policy evaluator and redaction checks.
- [ ] Integrate with failure analysis where applicable.
- [ ] Commit `feat: RH-006 - Add tool governance safety evaluation`.

### Task 7: Structured Tracing And Trace Viewer

- [ ] Add `benchmarks/tracing.py`.
- [ ] Export trace JSON/JSONL artifacts with spans for retrieval, folding, executor, tools, memory, cost, and failure analysis.
- [ ] Add `tools/trace_viewer/` static/local viewer.
- [ ] Integrate into evaluation runner without breaking existing artifacts.
- [ ] Commit `feat: RH-007 - Add structured tracing and trace viewer`.

### Task 8: Research Report Generator

- [ ] Add `scripts/generate_research_report.py`.
- [ ] Generate Markdown, CSV, LaTeX tables, and deterministic SVG charts under `artifacts/research-report/`.
- [ ] Include ablations, categories, failure taxonomy, reviewer summaries, reproducibility metadata.
- [ ] Update docs and CI/offline smoke coverage.
- [ ] Run final gates and mark all RH stories complete.
- [ ] Commit `feat: RH-008 - Add research report generator`.
