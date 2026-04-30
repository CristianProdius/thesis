# Evaluation Run Summary

- **Run ID:** sample-ablation
- **Mode:** offline
- **Timestamp:** 2026-04-30T13:08:14.044739+00:00
- **Git SHA:** 3af8901
- **Git dirty:** True
- **Python:** 3.12.13
- **Platform:** macOS-26.4.1-arm64-arm-64bit

## Results

| Total | Passed | Failed | Errors | Pass Rate |
|-------|--------|--------|--------|-----------|
| 44 | 44 | 0 | 0 | 100.0% |

## Scenarios

| Scenario | Category | Verdict | Time (s) |
|----------|----------|---------|----------|
| Simple QA | baseline | pass | 0.0000 |
| Multi-fact extraction | baseline | pass | 0.0000 |
| Multi-hop reasoning | baseline | pass | 0.0000 |
| Needle at start | long_context | pass | 0.0000 |
| Needle at middle | long_context | pass | 0.0000 |
| Needle at end | long_context | pass | 0.0000 |
| Multi-hop tracing in long context | long_context | pass | 0.0000 |
| Aggregation across long context | long_context | pass | 0.0000 |
| Conflicting facts resolution | long_context | pass | 0.0000 |
| Middle-position degradation label | long_context | pass | 0.0000 |
| Structured-data reasoning in long context | long_context | pass | 0.0000 |
| Simple QA | baseline | pass | 0.0000 |
| Multi-fact extraction | baseline | pass | 0.0000 |
| Multi-hop reasoning | baseline | pass | 0.0000 |
| Needle at start | long_context | pass | 0.0000 |
| Needle at middle | long_context | pass | 0.0000 |
| Needle at end | long_context | pass | 0.0000 |
| Multi-hop tracing in long context | long_context | pass | 0.0000 |
| Aggregation across long context | long_context | pass | 0.0000 |
| Conflicting facts resolution | long_context | pass | 0.0000 |
| Middle-position degradation label | long_context | pass | 0.0000 |
| Structured-data reasoning in long context | long_context | pass | 0.0000 |
| Simple QA | baseline | pass | 0.0000 |
| Multi-fact extraction | baseline | pass | 0.0000 |
| Multi-hop reasoning | baseline | pass | 0.0000 |
| Needle at start | long_context | pass | 0.0000 |
| Needle at middle | long_context | pass | 0.0000 |
| Needle at end | long_context | pass | 0.0000 |
| Multi-hop tracing in long context | long_context | pass | 0.0000 |
| Aggregation across long context | long_context | pass | 0.0000 |
| Conflicting facts resolution | long_context | pass | 0.0000 |
| Middle-position degradation label | long_context | pass | 0.0000 |
| Structured-data reasoning in long context | long_context | pass | 0.0000 |
| Simple QA | baseline | pass | 0.0000 |
| Multi-fact extraction | baseline | pass | 0.0000 |
| Multi-hop reasoning | baseline | pass | 0.0000 |
| Needle at start | long_context | pass | 0.0000 |
| Needle at middle | long_context | pass | 0.0000 |
| Needle at end | long_context | pass | 0.0000 |
| Multi-hop tracing in long context | long_context | pass | 0.0000 |
| Aggregation across long context | long_context | pass | 0.0000 |
| Conflicting facts resolution | long_context | pass | 0.0000 |
| Middle-position degradation label | long_context | pass | 0.0000 |
| Structured-data reasoning in long context | long_context | pass | 0.0000 |

## Ablation Study

### Aggregate Metrics

| Config | Total | Passed | Pass Rate | Avg Time (s) | Tokens | Folding Ratio | Mem Retrievals |
|--------|-------|--------|-----------|--------------|--------|---------------|----------------|
| baseline_dspy | 11 | 11 | 100.0% | 0.0000 | 1661 | 1.00 | 0 |
| folding_only | 11 | 11 | 100.0% | 0.0000 | 1661 | 1.00 | 0 |
| memory_only | 11 | 11 | 100.0% | 0.0000 | 1661 | 1.00 | 33 |
| folding_memory | 11 | 11 | 100.0% | 0.0000 | 1661 | 1.00 | 33 |

### Deltas vs Baseline (baseline_dspy)

| Config | Pass Rate | Avg Time (s) | Tokens | Folding Ratio | Mem Retrievals |
|--------|-----------|--------------|--------|---------------|----------------|
| folding_only | +0.0pp | -0.0000 | +0 | +0.00 | +0 |
| memory_only | +0.0pp | +0.0000 | +0 | +0.00 | +33 |
| folding_memory | +0.0pp | -0.0000 | +0 | +0.00 | +33 |


