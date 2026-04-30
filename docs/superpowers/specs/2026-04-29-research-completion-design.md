# Research-Grade Thesis Implementation Completion Design

## Purpose

Complete the local thesis implementation as a research-grade software artifact without running paid live-model benchmarks overnight. The overnight Ralph run must implement the full execution and evaluation infrastructure implied by the thesis and recent literature, produce deterministic evidence artifacts, harden the codebase, and leave the repository locally merge-ready. Live benchmark execution remains a manual step for the project owner.

## Current State

The implementation already has a FastAPI surface, a DSPy-first query path, context folding, persistent memory, and explicit API dependency wiring. The remaining gap is not another API refactor; it is a complete reproducibility and research-evidence layer around the system. The codebase also has known full-repo lint issues in older memory modules and only a prototype benchmark harness.

The overnight run starts from local `main`, after locally merging `feat/api-integration`. No remote pushes are allowed during the run.

## Research Anchors

The implementation should encode mechanisms and evaluation distinctions from these sources:

- Recursive Language Models: recursive/environment-based processing, selective context manipulation, sub-call accounting, and long-context task framing.
- Scaling Long-Horizon LLM Agent via Context-Folding: threshold-triggered folding, session compression, continuation state, and compression/effectiveness statistics.
- MemGPT: virtual-context style memory separation between active context and longer-term stores.
- Mem0 and A-MEM: scoped long-term memory, extraction from interactions, retrieval before execution, post-response memory updates, importance/confidence metadata, and multi-session continuity.
- Lost in the Middle: long-context evaluation should include answer position sensitivity rather than only short-context QA.

## Non-Goals

- Do not run live paid model benchmarks overnight.
- Do not push to GitHub.
- Do not fabricate history or backdate commits.
- Do not depend on nested upstream repositories for normal execution.
- Do not expand into a UI or unrelated product surface.

## Target Architecture

The final artifact should have the following boundaries:

- API layer: FastAPI routes and dependency wiring only.
- Query execution layer: DSPy-first executor plus legacy-compatible routing only where the public contract requires it.
- Folding layer: standalone policy/service with threshold decisions, workflow prompts, folded state recovery, and stats.
- Memory layer: service boundary for retrieval-before-execution, extraction-after-execution, direct CRUD/search, and scoped storage.
- Evaluation layer: deterministic offline harness that drives the actual service interfaces without external model calls.
- Evidence layer: JSON/JSONL outputs, run metadata, trace summaries, and thesis-ready markdown summaries.
- Operations layer: setup, smoke, benchmark, cleanup, and release scripts.

## Evaluation Requirements

The deterministic evaluation harness must cover:

- baseline query without folding or memory;
- folding-only long-context scenario;
- memory-only retrieval and storage scenario;
- combined folding and memory scenario;
- long-context needle-in-haystack with answer positions at start, middle, and end;
- multi-session continuity using persistent memory scope;
- disabled memory and disabled folding behavior;
- failure handling for missing credentials, missing or invalid storage path, provider failure, malformed requests, and unsupported backend configuration.

Each evaluation run must emit:

- run identifier and timestamp;
- git commit SHA and dirty-state marker;
- Python and platform metadata;
- scenario config;
- pass/fail result;
- execution time;
- token or token-estimate usage;
- folding stats when applicable;
- memory stats when applicable;
- compact trace summary;
- deterministic output suitable for thesis citation.

## Offline-First Constraint

All automated overnight tests and benchmarks must use deterministic fakes, local stubs, or dependency injection. They must not call OpenAI, Anthropic, OpenRouter, vLLM, Chroma telemetry, or any paid provider. Optional live benchmark entrypoints may be added, but they must be disabled by default and clearly marked as manual.

## Quality Requirements

The final local repository state must pass:

- full pytest suite;
- full ruff check over `src`, `tests`, `benchmarks`, and scripts where applicable;
- compileall over `src` and `benchmarks`;
- API import/app boot smoke test;
- deterministic offline benchmark smoke test;
- CI workflow consistency check.

Known lint debt in memory modules must be fixed as part of the run.

## Ralph Execution Model

Ralph will execute one story per iteration with Claude Code in a tmux session. Each story must:

- start from the highest-priority incomplete PRD item;
- implement only that story;
- run focused tests and required quality checks;
- commit local changes;
- mark the story `passes: true` only after verification;
- append reusable learnings to `scripts/ralph/progress.txt`;
- never push.

## Acceptance Criteria

The run is complete when:

- every story in `scripts/ralph/prd.json` has `passes: true`;
- `scripts/ralph/progress.txt` contains an iteration log and reusable codebase patterns;
- `docs/evaluation/` explains deterministic and live evaluation modes;
- `artifacts/evaluation/` contains deterministic sample outputs or generated outputs from the offline smoke run;
- CI and local verification commands are documented and pass locally;
- `main` contains all local commits, with no pending feature branch merge required;
- the only remaining untracked files are intentional local environment artifacts, if any.

