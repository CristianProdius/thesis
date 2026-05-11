# Thesis2 Governance-Orchestrator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a first-class governance layer with typed control and reflective policy selection, then run thesis-aligned and broader benchmarks on the H100.

**Architecture:** Introduce a governance package that owns state construction, policy selection, and action execution while reusing the current RLM, folding, memory, and executor mechanisms underneath. Integrate governance into the query service boundary and expose governance traces in responses and benchmarks.

**Tech Stack:** Python 3.12 local dev, Pydantic schemas, existing RLM/folding/memory stack, pytest, H100 live benchmark harness.

---

### Task 1: Define governance domain models

**Files:**
- Create: `src/governance/models.py`
- Test: `tests/test_governance_models.py`

- [ ] **Step 1: Write the failing model tests**

Add tests for typed enums/dataclasses covering:
- governance action types;
- governance state fields;
- governance decision structure.

- [ ] **Step 2: Run the new tests to verify they fail**

Run: `cd /Users/cristian/Development/Thesis/implementation && .venv/bin/python -m pytest tests/test_governance_models.py -q`

- [ ] **Step 3: Implement the models**

Create:
- `GovernanceActionType`
- `GovernanceStage`
- `GovernanceState`
- `GovernanceAction`
- `GovernanceDecision`
- `GovernanceTrace`

- [ ] **Step 4: Re-run the tests**

Run: `cd /Users/cristian/Development/Thesis/implementation && .venv/bin/python -m pytest tests/test_governance_models.py -q`

- [ ] **Step 5: Commit**

Commit message: `Add governance domain models`

### Task 2: Implement rule-based reflective policy selector

**Files:**
- Create: `src/governance/policy.py`
- Test: `tests/test_governance_policy.py`

- [ ] **Step 1: Write failing policy tests**

Cover:
- direct-answer path;
- memory-first path;
- fold-before-execute path;
- recurse-required path;
- combined fold+memory path.

- [ ] **Step 2: Run the new tests to verify they fail**

Run: `cd /Users/cristian/Development/Thesis/implementation && .venv/bin/python -m pytest tests/test_governance_policy.py -q`

- [ ] **Step 3: Implement minimal policy selector**

Add a rule-based `ReflectivePolicySelector` that returns typed `GovernanceDecision` objects with rationale strings.

- [ ] **Step 4: Re-run the tests**

Run: `cd /Users/cristian/Development/Thesis/implementation && .venv/bin/python -m pytest tests/test_governance_policy.py -q`

- [ ] **Step 5: Commit**

Commit message: `Add reflective governance policy selector`

### Task 3: Build the governance orchestrator boundary

**Files:**
- Create: `src/governance/orchestrator.py`
- Modify: `src/services/query_service.py`
- Test: `tests/test_query_service.py`
- Test: `tests/test_governance_orchestrator.py`

- [ ] **Step 1: Write failing orchestrator tests**

Add tests that assert:
- query execution flows through governance;
- policy traces are produced;
- memory/folding decisions are explicit and ordered.

- [ ] **Step 2: Run the target tests to verify they fail**

Run: `cd /Users/cristian/Development/Thesis/implementation && .venv/bin/python -m pytest tests/test_governance_orchestrator.py tests/test_query_service.py -q`

- [ ] **Step 3: Implement orchestrator integration**

Refactor `QueryService` so governance owns:
- state construction;
- policy selection;
- memory retrieval triggering;
- fold triggering;
- executor dispatch.

- [ ] **Step 4: Re-run the tests**

Run: `cd /Users/cristian/Development/Thesis/implementation && .venv/bin/python -m pytest tests/test_governance_orchestrator.py tests/test_query_service.py -q`

- [ ] **Step 5: Commit**

Commit message: `Route query execution through governance orchestrator`

### Task 4: Add governance-aware request and response schemas

**Files:**
- Modify: `src/api/schemas.py`
- Test: `tests/test_api.py`
- Test: `tests/test_api_dependencies.py`

- [ ] **Step 1: Write failing schema/API tests**

Cover:
- governance request flags;
- governance trace in response;
- backward compatibility for existing callers.

- [ ] **Step 2: Run the target tests to verify they fail**

Run: `cd /Users/cristian/Development/Thesis/implementation && .venv/bin/python -m pytest tests/test_api.py tests/test_api_dependencies.py -q`

- [ ] **Step 3: Implement schema changes**

Add governance-related request flags and response payloads with safe defaults.

- [ ] **Step 4: Re-run the tests**

Run: `cd /Users/cristian/Development/Thesis/implementation && .venv/bin/python -m pytest tests/test_api.py tests/test_api_dependencies.py -q`

- [ ] **Step 5: Commit**

Commit message: `Expose governance controls in API schemas`

### Task 5: Integrate governance into executor routing

**Files:**
- Modify: `src/query/routing_executor.py`
- Modify: `src/query/legacy_executor.py`
- Test: `tests/test_query_executors.py`

- [ ] **Step 1: Write failing routing tests**

Cover:
- governance-enabled requests;
- typed recurse vs direct paths;
- no shortcut bypasses;
- policy-driven dispatch to legacy execution.

- [ ] **Step 2: Run the target tests to verify they fail**

Run: `cd /Users/cristian/Development/Thesis/implementation && .venv/bin/python -m pytest tests/test_query_executors.py -q`

- [ ] **Step 3: Implement routing changes**

Make executors act as execution adapters under governance decisions rather than implicit policy engines.

- [ ] **Step 4: Re-run the tests**

Run: `cd /Users/cristian/Development/Thesis/implementation && .venv/bin/python -m pytest tests/test_query_executors.py -q`

- [ ] **Step 5: Commit**

Commit message: `Make executor routing governance-aware`

### Task 6: Add governance benchmark traces and controls

**Files:**
- Modify: `benchmarks/thesis2_eval.py`
- Modify: `tests/test_thesis2_eval.py`

- [ ] **Step 1: Write failing benchmark tests**

Add tests for:
- governance trace capture;
- governance-enabled live requests;
- benchmark integrity under governance mode.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cd /Users/cristian/Development/Thesis/implementation && .venv/bin/python -m pytest tests/test_thesis2_eval.py -q`

- [ ] **Step 3: Implement governance benchmark support**

Extend thesis2 benchmark output so governance decisions are observable in artifacts.

- [ ] **Step 4: Re-run the tests**

Run: `cd /Users/cristian/Development/Thesis/implementation && .venv/bin/python -m pytest tests/test_thesis2_eval.py -q`

- [ ] **Step 5: Commit**

Commit message: `Add governance traces to thesis2 benchmark`

### Task 7: Run the local verification suite

**Files:**
- Modify: none unless failures require follow-up

- [ ] **Step 1: Run focused governance and query tests**

Run: `cd /Users/cristian/Development/Thesis/implementation && .venv/bin/python -m pytest tests/test_governance_models.py tests/test_governance_policy.py tests/test_governance_orchestrator.py tests/test_query_service.py tests/test_query_executors.py tests/test_thesis2_eval.py -q`

- [ ] **Step 2: Run broader regression checks**

Run: `cd /Users/cristian/Development/Thesis/implementation && .venv/bin/python -m pytest tests/test_api.py tests/test_api_dependencies.py tests/test_eval_runner.py -q`

- [ ] **Step 3: Commit stabilization fixes if needed**

Commit message: `Stabilize governance refactor tests`

### Task 8: Push to H100 and run real benchmarks

**Files:**
- Modify remote working copy under `/home/prodius/projects/thesis2-implementation`

- [ ] **Step 1: Push or sync the implementation to the H100**

Use the existing `gpu-server` workflow and sync the changed files.

- [ ] **Step 2: Run thesis benchmark**

Run the live thesis2 benchmark on the H100.

- [ ] **Step 3: Run broader benchmark layer**

Run:
- `tool_agent`
- `swe_task`
- `terminal_bench_lite`

- [ ] **Step 4: Archive results for slides**

Copy benchmark artifacts into `thesis2/artifacts/` with permanent run IDs.

- [ ] **Step 5: Commit benchmark configuration updates if required**

Commit message: `Configure governance benchmark rollout`
