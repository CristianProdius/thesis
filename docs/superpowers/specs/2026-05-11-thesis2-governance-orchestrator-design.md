# Thesis2 Governance-Orchestrator Design

## Goal

Implement the missing thesis-title architecture as a first-class runtime:

- typed control over recursive behavior;
- reflective policy selection for direct answer vs recurse vs fold vs memory retrieval;
- a distinct context-governance boundary that owns these decisions instead of leaving them implicit inside the current composed stack.

## Current State

The current implementation already provides:

- recursive execution through the legacy RLM path;
- context folding;
- persistent memory retrieval and storage;
- benchmark harnesses, including the thesis2 live benchmark.

What is missing is not the raw mechanisms, but the architecture that coordinates them explicitly. Right now:

- `QueryService` orchestrates memory injection only;
- `RoutingQueryExecutor` switches between DSPy and legacy execution with simple heuristics;
- folding decisions are local to the folding engine;
- recursion depth, folding, and memory are not governed by a typed policy layer.

## Recommended Architecture

Introduce a `governance` package centered around a `GovernanceOrchestrator`.

The orchestrator will:

- build a typed `GovernanceState` from the request, context, memory status, and token estimates;
- run a reflective `PolicySelector` that emits a typed `GovernanceDecision`;
- execute that decision through existing mechanisms;
- record a transparent policy trace for benchmarks and debugging.

This preserves the existing recursion, folding, and memory components as sub-engines, but moves the decision boundary above them.

## New Core Types

### Typed state

`GovernanceState` will represent:

- request shape;
- context type and token estimate;
- memory scope and retrieval status;
- folding eligibility;
- recursion budget;
- current execution stage.

### Typed actions

`GovernanceActionType` will include:

- `direct_answer`
- `retrieve_memory`
- `fold_context`
- `recurse`
- `abort`

`GovernanceAction` will carry typed parameters rather than free-form strings.

### Typed decisions

`GovernanceDecision` will include:

- chosen primary action;
- ordered supporting actions;
- rationale string;
- policy label;
- guardrail flags.

## Reflective Policy Selection

The first implementation should use a rule-based reflective selector, not a learned one.

The selector should answer these questions in order:

1. Is memory retrieval needed and scoped?
2. Is folding needed given token pressure?
3. Is recursion justified by task shape or iteration budget?
4. Can the system answer directly after memory/folding preparation?

The selector must emit:

- the chosen action sequence;
- a policy rationale;
- rejection reasons for skipped alternatives.

This makes policy behavior inspectable and benchmarkable.

## Runtime Flow

New query flow:

1. `QueryService` receives `QueryRequest`
2. `GovernanceOrchestrator` builds `GovernanceState`
3. `PolicySelector` emits `GovernanceDecision`
4. Orchestrator executes supporting actions in order:
   - retrieve memory
   - fold context
   - recurse or direct answer
5. Response includes:
   - result
   - usage
   - folding stats
   - memory stats
   - governance trace

## Integration Boundaries

### Query service

`QueryService` should stop deciding memory implicitly and instead delegate full execution preparation to the governance layer.

### Executors

`RoutingQueryExecutor` becomes a lower-level execution adapter, not the main policy boundary.

### Folding

`ContextFoldingEngine` remains the folding mechanism, but folding is triggered through governance decisions rather than purely local threshold checks.

### Memory

Memory retrieval remains in `MemoryService`, but the decision to retrieve becomes explicit in policy selection.

## Public API Changes

Extend request/response schemas to support governance-aware execution.

Add optional request knobs:

- `governance_enabled`
- `governance_policy`
- `typed_control_enabled`
- `reflective_policy_enabled`

Add response payload:

- `governance`:
  - state summary
  - action trace
  - chosen policy
  - rationale

## Benchmark Strategy

Benchmarks should be run in three layers:

1. `thesis2_eval`
   - primary thesis benchmark
2. `tool_agent`, `swe_task`, `terminal_bench_lite`
   - broader execution evidence
3. optional `browsecomp_lite`, `osworld_lite`
   - future-work generalization

The benchmark harness should be able to compare:

- governance disabled;
- governance enabled with typed control;
- governance enabled with reflective policy.

## Risks

- Over-refactoring the recursion core could destabilize the existing working path.
- Policy logic may overfit the thesis2 benchmark if hidden holdouts are not added later.
- Schema changes may ripple through API and tests if not staged carefully.

## Chosen Implementation Scope

The implementation should be staged as a deep but bounded refactor:

- create the governance layer as the new top-level decision boundary;
- thread typed state/action/decision models through the execution path;
- preserve the current RLM, folding, and memory subsystems underneath;
- add benchmark-visible governance traces;
- then run the broader benchmark stack on the H100.

