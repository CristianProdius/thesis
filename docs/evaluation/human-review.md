# Human Review

The human review system provides a rubric-based scoring workflow for manual evaluation of scenario outputs. It bridges automated evidence with expert judgment for thesis quality claims.

## Components

### Review Packets (`benchmarks/review_packets.py`)

Review packets extract the information a human reviewer needs from evaluation artifacts:

- Scenario title, category, and tags
- Context excerpt (truncated to 500 chars)
- Result verdict and execution time
- Trace steps and notes
- Rubric field definitions

#### Generating Packets

```python
from benchmarks.review_packets import build_review_packet, export_review_packet
from pathlib import Path

packet = build_review_packet(results=eval_results, run_id="my-run")
export_review_packet(packet, Path("review-packet.json"))
```

Or from an `EvalRunSummary`:

```python
from benchmarks.review_packets import build_review_packet_from_summary

packet = build_review_packet_from_summary(summary)
```

### Rubric

Each scenario is scored on five dimensions (0-5 integer scale):

| Field | Description |
|-------|-------------|
| `correctness` | Is the answer factually correct given the context? |
| `grounding` | Is the answer grounded in the provided context/evidence? |
| `completeness` | Does the answer address all parts of the question? |
| `conciseness` | Is the answer appropriately concise without losing information? |
| `trace_usefulness` | Is the execution trace useful for understanding what happened? |

### Reviewer UI (`tools/reviewer_ui/`)

A lightweight local HTTP server serves a static HTML/CSS/JS interface for scoring:

```bash
# Start the reviewer UI server
.venv/bin/python -m tools.reviewer_ui.server \
  --packet review-packet.json \
  --scores-dir ./review-scores
```

The UI:

- Loads the review packet JSON from the server
- Displays each scenario with context excerpt, trace, tags, and verdict
- Renders rubric fields as sliders (0-5 scale)
- Saves reviewer scores locally via POST to `/api/scores`

**No external network calls are made.** The server is local-only.

### Score Validation

Scores are validated before saving:

- `reviewer_id` — required, non-empty string
- `result_id` — required, non-empty string
- `timestamp` — required, valid ISO 8601 format
- Rubric fields — required, integer 0-5
- `notes` — optional string

```python
from benchmarks.review_packets import validate_score

errors = validate_score(score_dict)
if not errors:
    # Score is valid
```

### Score Persistence

Scores are saved as JSON arrays and can be loaded back:

```python
from benchmarks.review_packets import save_scores, load_scores
from pathlib import Path

save_scores(score_list, Path("scores.json"))
loaded = load_scores(Path("scores.json"))
```

### Conversion to HumanReviewRecord

Validated scores can be converted to `HumanReviewRecord` instances for attachment to `EvalResult`:

```python
from benchmarks.review_packets import score_to_human_review_record

record = score_to_human_review_record(validated_score)
result.human_review = record
```

## Thesis Usage

1. Run the offline evaluation to produce artifacts.
2. Generate a review packet from the results.
3. Use the reviewer UI to score a representative sample of scenarios.
4. Save scores and convert to `HumanReviewRecord` instances.
5. Report inter-rater agreement and average scores in the thesis results chapter.
6. Include score distributions as evidence for output quality claims.
