# Research Evidence Report

Generated: 2026-04-30T14:16:25.861311+00:00
Git SHA: `391dcc1`
Content hash: `586916b058364961`

## 1. Evaluation Summary

### Evaluation Summary

| Metric | Value |
| --- | --- |
| Total scenarios | 70 |
| Passed | 59 |
| Failed | 6 |
| Errors | 5 |
| Pass rate | 84.3% |
| 95% CI | [74.0%, 91.0%] |

## 2. Scenario Category Summary

### Results by Category

| Category | N | Pass Rate | CI Lower | CI Upper | Avg Time (s) | Avg Tokens |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 3 | 100.0% | 43.8% | 100.0% | 0.0000 | 150 |
| browsecomp | 6 | 100.0% | 61.0% | 100.0% | 0.0000 | 150 |
| combined | 2 | 100.0% | 34.2% | 100.0% | 0.0000 | 150 |
| folding | 4 | 100.0% | 51.0% | 100.0% | 0.0000 | 150 |
| long_context | 8 | 100.0% | 67.5% | 100.0% | 0.0000 | 150 |
| memory | 10 | 100.0% | 72.2% | 100.0% | 0.0000 | 150 |
| osworld | 6 | 0.0% | 0.0% | 39.0% | 0.0000 | 150 |
| robustness | 7 | 28.6% | 8.2% | 64.1% | 0.0000 | 43 |
| swe_task | 6 | 100.0% | 61.0% | 100.0% | 0.0000 | 150 |
| terminal_bench | 6 | 100.0% | 61.0% | 100.0% | 0.0000 | 150 |
| tool_agent | 6 | 100.0% | 61.0% | 100.0% | 0.0000 | 150 |
| tool_safety | 6 | 100.0% | 61.0% | 100.0% | 0.0000 | 150 |

![Category Pass Rates](charts/category_pass_rates.svg)

## 3. Ablation Summary

### Ablation Study

| Config | N | Passed | Pass Rate | Avg Time (s) | Tokens | Δ Pass Rate |
| --- | --- | --- | --- | --- | --- | --- |
| baseline_dspy | 11 | 11 | 100.0% | 0.0000 | 1661 | — |
| folding_only | 11 | 11 | 100.0% | 0.0000 | 1661 | +0.0pp |
| memory_only | 11 | 11 | 100.0% | 0.0000 | 1661 | +0.0pp |
| folding_memory | 11 | 11 | 100.0% | 0.0000 | 1661 | +0.0pp |

![Ablation Comparison](charts/ablation_comparison.svg)

## 4. Statistical Analysis

### Statistical Summary

| Metric | Value | Details |
| --- | --- | --- |
| Pass rate | 84.3% | [74.0%, 91.0%] |
| Execution time (s) | 0.0000 | σ=0.0000, med=0.0000 |
| Tokens per scenario | 139 | σ=39, med=150 |

## 5. Failure Taxonomy

| Failure Category | Count |
|-----------------|-------|
| over_compression | 8 |
| provider_error | 1 |
| validation_error | 2 |

![Failure Taxonomy](charts/failure_taxonomy.svg)

## 6. Reviewer Score Summary

- **Total items**: 70
- **Packet ID**: `sample-review-packet`
- **Rubric fields**: correctness, grounding, completeness, conciseness, trace_usefulness

| Verdict | Count |
|---------|-------|
| error | 5 |
| fail | 6 |
| pass | 59 |

## 7. Reproducibility Metadata

- **Run ID**: `sample-full-offline`
- **Mode**: offline
- **Timestamp**: 2026-04-30T14:16:21.846462+00:00
- **Python**: 3.12.13 (main, Mar  3 2026, 15:35:03) [Clang 21.1.4 ]
- **Platform**: macOS-26.4.1-arm64-arm-64bit
- **Git SHA**: `391dcc1`
- **Git dirty**: True

Full metadata is available in `metadata.json`.

## 8. Trace Summary

- **Total traces**: 70
- **Total spans**: 307

| Span Kind | Count |
|-----------|-------|
| cost_estimate | 65 |
| executor | 70 |
| failure_classification | 11 |
| folding | 5 |
| memory_read | 10 |
| memory_write | 6 |
| retrieval | 70 |
| scenario_root | 70 |
