# Failure Analysis

The failure analysis module classifies failed and errored evaluation results into a taxonomy of root causes, enabling the thesis to report **why** scenarios fail rather than only **whether** they fail.

## Failure Taxonomy

| Category | Description | Example Signals |
|----------|-------------|-----------------|
| `validation_error` | Schema or input validation rejected the request | `malformed`, `schema`, `validation` |
| `provider_error` | Upstream provider/API failure | `timeout`, `rate limit`, `500`, `503` |
| `tool_misuse` | Wrong tool, wrong order, or invalid tool call | `invalid tool`, `wrong tool`, `policy` |
| `memory_pollution` | Stale, contradictory, or irrelevant memories injected | `stale`, `contradiction`, `outdated` |
| `bad_retrieval` | Memory retrieval returned insufficient or wrong data | `no memories`, `empty retrieval` |
| `over_compression` | Folding compressed away the answer-bearing segment | `compression`, `folding`, `high compression` |
| `lost_in_middle` | Answer degradation due to mid-context position | `middle`, `position-sensitive`, `degradation` |
| `unknown` | No matching signals in traces/metadata | (fallback) |

Categories are checked in priority order (validation first, unknown last).

## How Classification Works

The heuristic classifier in `benchmarks/failure_analysis.py`:

1. **Collects signals** — gathers lowercase text from scenario tags, trace steps, trace notes, result notes, and scenario category.
2. **Matches keywords** — checks each category's keyword set against the collected signals.
3. **Returns first match** — priority ordering ensures the most specific category is chosen.
4. **Stat-based checks** — additional checks for memory scenarios with zero retrievals (bad retrieval) and folding with compression ratio below 0.3 (over-compression).

## Integration

Failure analysis is automatically attached to failed/error results during evaluation:

```
run_evaluation()
  → ScenarioRunner executes scenarios
  → attach_failure_analysis() classifies failures in-place
  → Results include failure_analysis field
```

Results that already have a `failure_analysis` (e.g., manually set) are not overwritten.

## Artifact Output

When failures with analysis exist, `summary.md` includes:

### Category Distribution Table

Shows the count of failures per category.

### Failure Details Table

Shows per-failure information:

| Column | Content |
|--------|---------|
| Scenario | Scenario title |
| Category | Failure category |
| Evidence | Signal that triggered the classification |
| Mitigation | Suggested fix or investigation step |

## Usage

```bash
# Run full evaluation — failure analysis is automatic
.venv/bin/python -m benchmarks.eval_runner

# Failure analysis appears in summary.md and in each result's failure_analysis field
```

## Thesis Usage

1. Include the category distribution table in the results chapter to show failure patterns.
2. Use the per-failure details to discuss root causes and suggest system improvements.
3. Reference specific failure categories when arguing for subsystem design decisions.
4. Compare failure distributions across ablation configs to show how subsystems reduce specific failure types.
