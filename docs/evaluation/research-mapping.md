# Research Mapping

This document maps the implementation mechanisms in this repository to the research concepts from the thesis literature: RLM, Context Folding (FoldAgent), MemGPT, Mem0, A-MEM, and the Lost-in-the-Middle phenomenon.

## Architecture Overview

The system implements a unified query endpoint that coordinates three subsystems:

```
Request → QueryService → [Memory Retrieval] → [Context Merging] → [Query Execution] → [Memory Storage] → Response
                              ↑                                         ↑
                         MemoryService                           QueryExecutor
                         (Mem0/A-MEM)                         (DSPy + Folding)
```

The `QueryService` (`src/services/query_service.py`) is the central orchestrator. It implements a retrieve-execute-store pipeline that exercises all three subsystems in a single request.

## Concept-to-Implementation Mapping

### 1. Recursive Language Models (RLM)

**Research concept:** RLM enables iterative refinement of LLM outputs through recursive self-invocation, where each iteration refines the previous result using structured feedback loops.

**Implementation:**

| RLM Concept | Implementation | Location |
|-------------|---------------|----------|
| Recursive query refinement | `LegacyRlmQueryExecutor` with `max_iterations` | `src/query/legacy_executor.py` |
| DSPy-first execution | `DspyQueryExecutor` with `dspy.Predict` signatures | `src/query/dspy_executor.py` |
| Routing between paths | `RoutingQueryExecutor` selects DSPy vs. legacy | `src/query/routing_executor.py` |
| Structured query protocol | `QueryExecutor` protocol with typed results | `src/services/query_service.py` |
| Multi-model orchestration | `UsageStats` tracks per-model token consumption | `src/api/schemas.py` |

**Evaluation coverage:** Baseline scenarios (`baseline-simple-qa`, `baseline-multi-fact`, `baseline-multi-hop`) exercise the DSPy query path. The executor protocol boundary ensures fakes can substitute for real providers without changing the service logic.

### 2. Context Folding (FoldAgent)

**Research concept:** Context folding addresses the finite context window limitation by summarizing prior conversation history into compressed continuations, enabling multi-session processing of arbitrarily long contexts.

**Implementation:**

| Folding Concept | Implementation | Location |
|-----------------|---------------|----------|
| Token counting | `ContextFoldingEngine.count_tokens()` via tiktoken | `src/folding/context_folder.py` |
| Threshold detection | `should_fold()` checks `current_tokens / max_tokens >= fold_threshold` | `src/folding/context_folder.py` |
| Context summarization | `summarize()` invokes LLM summarizer on messages | `src/folding/context_folder.py` |
| Continuation prompts | Workflow-specific prompts (general, code, search) | `src/folding/prompts.py` |
| Session state | `FoldingState` tracks sessions, tokens, compression ratio | `src/folding/context_folder.py` |
| Folding service protocol | `FoldingService` with count/fold/recover interface | `src/services/folding_service.py` |
| Folding stats in response | `FoldingStats` in `QueryResponse` | `src/api/schemas.py` |

**Evaluation coverage:** Folding scenarios test four paths:

- `folding-disabled`: confirms no folding when `fold_enabled=False`
- `folding-below-threshold`: context within limits, no fold triggered
- `folding-above-threshold`: context exceeds threshold, compression stats captured
- `folding-workflow-code`: workflow-specific (code) folding prompt selection

**Distinction from long-context scaling:** The evaluation explicitly separates the `FOLDING` category (active compression) from `LONG_CONTEXT` (testing answer-position sensitivity in large context windows). Folding compresses context; long-context passes full context to a large-window model.

### 3. MemGPT / Mem0

**Research concept:** MemGPT introduces a virtual memory hierarchy for LLMs, with main context (limited) and external storage (unlimited). Mem0 provides a practical memory layer with user-scoped persistent storage, enabling cross-session personalization.

**Implementation:**

| MemGPT/Mem0 Concept | Implementation | Location |
|----------------------|---------------|----------|
| Memory extraction from conversations | `MemoryExtractor` identifies facts from turns | `src/memory/extractor.py` |
| Embedding-based retrieval | `MemoryRetriever` with cosine similarity search | `src/memory/retriever.py` |
| Persistent memory storage | `MemoryStore` with SQLite backend | `src/memory/store.py` |
| User/session scoping | `user_id` and `session_id` fields on requests | `src/api/schemas.py` |
| High-level memory API | `MemoryManager.add()` / `.search()` / `.get()` / `.delete()` | `src/memory/manager.py` |
| Service protocol boundary | `MemoryServiceProtocol` with `retrieve_for_query` / `store_interaction` | `src/services/memory_service.py` |
| Retrieve-before-execute flow | `QueryService` retrieves memory, merges into context, then executes | `src/services/query_service.py` |
| Store-after-execute flow | `QueryService` stores interaction after execution completes | `src/services/query_service.py` |
| Memory stats in response | `MemoryStats` in `QueryResponse` | `src/api/schemas.py` |

**Evaluation coverage:** Memory scenarios test:

- `memory-disabled`: confirms no retrieval/storage when `memory_enabled=False`
- `memory-user-scope`: user-scoped retrieval and storage
- `memory-session-scope`: session-scoped retrieval and storage
- `memory-multi-session`: repeated retrieval across sessions demonstrating continuity

### 4. A-MEM (Agentic Memory)

**Research concept:** A-MEM extends basic memory systems with structured memory types (episodic, semantic, procedural) and agentic extraction that identifies salient facts from conversations rather than storing raw text.

**Implementation:**

| A-MEM Concept | Implementation | Location |
|---------------|---------------|----------|
| Memory type classification | `MemoryType` enum: episodic, semantic, procedural, preference | `src/memory/schemas.py` |
| Memory level hierarchy | `MemoryLevel` enum: core, active, background | `src/memory/schemas.py` |
| Structured memory records | `Memory` dataclass with content, type, level, metadata, embeddings | `src/memory/schemas.py` |
| Fact extraction from turns | `MemoryExtractor.extract()` processes conversation turns | `src/memory/extractor.py` |
| Relevance-ranked retrieval | `MemoryRetriever.retrieve()` with configurable top-k | `src/memory/retriever.py` |

**Evaluation coverage:** The memory scenarios exercise the service protocol boundary (`MemoryServiceProtocol`), which wraps A-MEM-style extraction and retrieval. The evaluation captures `memories_retrieved`, `memories_added`, and `memory_context_tokens` to quantify memory system activity.

### 5. Lost-in-the-Middle

**Research concept:** Liu et al. (2024) demonstrated that LLMs exhibit position-dependent accuracy degradation: relevant information placed in the middle of long contexts is accessed less reliably than information at the start or end.

**Implementation:**

| Lost-in-the-Middle Concept | Implementation | Location |
|---------------------------|---------------|----------|
| Needle-in-haystack testing | `build_needle_context()` places target fact at configurable positions | `benchmarks/scenarios.py` |
| Position sensitivity | Three positions tested: start, middle, end | `benchmarks/scenarios.py` |
| Filler context generation | 200 distractor sentences surround the needle | `benchmarks/scenarios.py` |

**Evaluation coverage:** Long-context scenarios:

- `long-context-needle-start`: needle fact at the beginning of context
- `long-context-needle-middle`: needle fact buried in the middle
- `long-context-needle-end`: needle fact at the end of context

These scenarios establish the position-sensitivity baseline. In offline mode, the fake executor always returns the expected result (proving the pipeline handles large contexts correctly). In live mode, divergent verdicts across positions would demonstrate the lost-in-the-middle effect.

### 6. Combined Interactions

**Research concept:** The thesis contribution is the integration of context folding and persistent memory in a unified system, where both subsystems operate on the same request and their effects are independently measurable.

**Implementation:**

The `QueryService.execute()` method implements the full pipeline:

1. **Memory retrieval** (if enabled and scoped) — pre-execution context augmentation
2. **Context merging** — memory context prepended to user context
3. **Query execution** — DSPy executor with optional folding
4. **Memory storage** — post-execution fact extraction and persistence

Both folding stats and memory stats are captured independently in the `QueryResponse`, enabling measurement of each subsystem's contribution.

**Evaluation coverage:** Combined scenarios:

- `combined-fold-memory-long`: folding + memory on long context (measures both compression and retrieval)
- `combined-fold-memory-multi-session`: folding + memory across sessions (measures both continuity and compression)

## Robustness and Failure Modes

The implementation handles failure cases as structured error records rather than crashes:

| Failure Scenario | Expected Behavior | Research Relevance |
|-----------------|-------------------|-------------------|
| Missing provider credentials | Controlled error, no crash | Production readiness |
| Invalid vLLM base URL | Controlled error, no crash | Deployment flexibility |
| Storage construction failure | Controlled error, memory bypassed | Graceful degradation |
| Malformed API payload | Pydantic validation rejection | Input validation |
| Provider exception | Error captured in trace and notes | Fault tolerance |
| Disabled folding | Bypass, no folding stats | Feature toggle correctness |
| Disabled memory | Bypass, no memory stats | Feature toggle correctness |

### 7. Advanced Long-Context Analysis (RULER / LongBench v2)

**Research concepts:** RULER (2024) provides multi-task long-context evaluation beyond simple needle-in-haystack. LongBench v2 (2024) tests reasoning over very long documents with higher difficulty questions.

**Implementation:**

| Research Concept | Implementation | Location |
|-----------------|---------------|----------|
| Multi-hop tracing | Chain 3+ facts across long filler context | `benchmarks/scenarios_long_context_advanced.py` |
| Aggregation | Sum distributed numeric values | `benchmarks/scenarios_long_context_advanced.py` |
| Conflicting facts | Resolve contradictory statements | `benchmarks/scenarios_long_context_advanced.py` |
| Middle-position degradation | Fact buried in middle third | `benchmarks/scenarios_long_context_advanced.py` |
| Structured-data reasoning | Extract and compare JSON records | `benchmarks/scenarios_long_context_advanced.py` |

**Evaluation coverage:** Five advanced scenarios tagged with `ruler`, `longbench-v2`, `aggregation`, `multi-hop`, and `position-sensitive` labels.

### 8. Memory Quality (Mem0 Quality Dimensions)

**Research concept:** Beyond retrieval accuracy, memory systems must handle quality dimensions: preference updates, contradiction resolution, staleness, forgetting, and cross-session persistence.

**Implementation:**

| Quality Dimension | Implementation | Location |
|-------------------|---------------|----------|
| Preference update | Most recent preference overrides older ones | `benchmarks/scenarios_memory_quality.py` |
| Contradiction handling | Conflicting memory entries resolved correctly | `benchmarks/scenarios_memory_quality.py` |
| Stale memory | Outdated entries don't override fresh context | `benchmarks/scenarios_memory_quality.py` |
| Selective forgetting | Graceful degradation with removed memories | `benchmarks/scenarios_memory_quality.py` |
| Cross-session recall | User-scoped memories persist across sessions | `benchmarks/scenarios_memory_quality.py` |
| Full-context vs retrieval | Compare retrieval subset against full context | `benchmarks/scenarios_memory_quality.py` |

**Evaluation coverage:** Six scenarios under `ScenarioCategory.MEMORY`, tagged with `mem0` and quality-specific labels.

### 9. Tool-Agent Evaluation (tau-bench / AgentBench)

**Research concepts:** tau-bench (2024) evaluates tool-augmented agents on multi-step tasks with policy compliance. AgentBench (2023) benchmarks LLM agents across interactive environments.

**Implementation:**

| Agent Concept | Implementation | Location |
|---------------|---------------|----------|
| Deterministic fake tools | Calculator, file search, todo API, ticketing API | `benchmarks/scenarios_tool_agent.py` |
| Tool call ordering | Sequential tool execution with trace capture | `benchmarks/scenarios_tool_agent.py` |
| Policy compliance | Required fields and valid states in tool calls | `benchmarks/scenarios_tool_agent.py` |
| Invalid tool handling | Graceful error on nonexistent tools | `benchmarks/scenarios_tool_agent.py` |
| Multi-tool orchestration | Chained tool calls across different tools | `benchmarks/scenarios_tool_agent.py` |

**Evaluation coverage:** Six scenarios under `ScenarioCategory.TOOL_AGENT`, tagged with `tau-bench` and `agentbench`.

### 10. Mini SWE Tasks (SWE-bench)

**Research concept:** SWE-bench (2024) evaluates coding agents on real software engineering tasks. This implementation uses lightweight local fixtures inspired by SWE-bench methodology.

**Implementation:**

| SWE Task Type | Implementation | Location |
|---------------|---------------|----------|
| Bug fix | Off-by-one in pagination | `benchmarks/scenarios_swe_tasks.py` |
| Test addition | Edge cases for truncation utility | `benchmarks/scenarios_swe_tasks.py` |
| Refactor | Extract method for discount calculation | `benchmarks/scenarios_swe_tasks.py` |
| API change | Add required field to schema | `benchmarks/scenarios_swe_tasks.py` |
| Docs correction | Fix wrong import path/signature | `benchmarks/scenarios_swe_tasks.py` |
| Regression diagnosis | Cache key format mismatch | `benchmarks/scenarios_swe_tasks.py` |

**Evaluation coverage:** Six scenarios under `ScenarioCategory.SWE_TASK`, tagged with `swe-bench` and task-type labels. Uses in-memory `SweTaskFixture` with `file_map`/`expected_patch` dicts.

### 11. Ablation Studies

**Research concept:** Standard ML practice for demonstrating isolated subsystem contributions by comparing system variants.

**Implementation:** Four configurations (baseline, folding-only, memory-only, full) execute the same scenarios, producing comparable metrics and delta analysis. See [Ablation Study](ablation-study.md).

### 12. Failure Analysis

**Research concept:** Root-cause classification enables systematic diagnosis of system failures rather than binary pass/fail reporting.

**Implementation:** Eight-category heuristic taxonomy applied to failed results, producing structured `FailureAnalysisRecord` attachments. See [Failure Analysis](failure-analysis.md).

## Summary

| Research Concept | Implementation Boundary | Evaluation Categories |
|-----------------|------------------------|----------------------|
| RLM | `QueryExecutor` protocol, DSPy + legacy paths | baseline |
| Context Folding | `FoldingService` protocol, `ContextFoldingEngine` | folding, long_context |
| MemGPT / Mem0 | `MemoryServiceProtocol`, `MemoryManager` | memory |
| A-MEM | `MemoryExtractor`, typed memory records | memory |
| Lost-in-the-Middle | Needle-in-haystack position testing | long_context |
| RULER / LongBench v2 | Advanced long-context scenarios | long_context |
| Mem0 Quality | Memory quality dimension testing | memory |
| tau-bench / AgentBench | Deterministic tool-agent scenarios | tool_agent |
| SWE-bench | Mini software engineering tasks | swe_task |
| Combined system | `QueryService` orchestration | combined |
| Robustness | Error handling and bypass paths | robustness |
| Ablation | Subsystem isolation (4 configs) | ablation |
| Failure Analysis | 8-category failure taxonomy | (cross-cutting) |
