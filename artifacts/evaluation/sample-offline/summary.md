# Evaluation Run Summary

- **Run ID:** sample-offline
- **Mode:** offline
- **Timestamp:** 2026-04-29T20:02:03.994573+00:00
- **Git SHA:** 5cbe39f
- **Git dirty:** True
- **Python:** 3.12.13
- **Platform:** macOS-26.4.1-arm64-arm-64bit

## Results

| Total | Passed | Failed | Errors | Pass Rate |
|-------|--------|--------|--------|-----------|
| 23 | 18 | 0 | 5 | 78.3% |

## Scenarios

| Scenario | Category | Verdict | Time (s) |
|----------|----------|---------|----------|
| Simple QA | baseline | pass | 0.0000 |
| Multi-fact extraction | baseline | pass | 0.0000 |
| Multi-hop reasoning | baseline | pass | 0.0000 |
| Needle at start | long_context | pass | 0.0000 |
| Needle at middle | long_context | pass | 0.0000 |
| Needle at end | long_context | pass | 0.0000 |
| Folding disabled | folding | pass | 0.0000 |
| Folding below threshold | folding | pass | 0.0000 |
| Folding above threshold | folding | pass | 0.0000 |
| Workflow-specific folding (code) | folding | pass | 0.0000 |
| Memory disabled | memory | pass | 0.0000 |
| Memory with user scope | memory | pass | 0.0000 |
| Memory with session scope | memory | pass | 0.0000 |
| Multi-session memory continuity | memory | pass | 0.0000 |
| Folding + memory on long context | combined | pass | 0.0000 |
| Folding + memory multi-session | combined | pass | 0.0000 |
| Missing provider credentials | robustness | error | 0.0000 |
| Invalid vLLM base URL | robustness | error | 0.0000 |
| Storage construction failure | robustness | error | 0.0000 |
| Provider exception during execution | robustness | error | 0.0000 |
| Disabled folding bypass | robustness | pass | 0.0000 |
| Disabled memory bypass | robustness | pass | 0.0000 |
| Malformed API payload | robustness | error | 0.0000 |

