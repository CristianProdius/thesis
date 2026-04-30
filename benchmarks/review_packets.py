"""
Review packet generation and score validation for human review UI.

Exports review packets from evaluation artifacts and validates reviewer
scores against the HumanReviewRecord rubric schema.

A review packet is a JSON-serializable dict containing the information
a human reviewer needs to evaluate a single scenario result: scenario
metadata, prompt/context excerpt, result verdict, trace, and rubric
field definitions.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmarks.eval_models import (
    EvalResult,
    EvalRunSummary,
    HumanReviewRecord,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_CONTEXT_EXCERPT_MAX = 500  # chars to include as context excerpt
_RUBRIC_FIELDS: tuple[dict[str, Any], ...] = (
    {"name": "correctness", "label": "Correctness", "min": 0, "max": 5,
     "description": "Is the answer factually correct given the context?"},
    {"name": "grounding", "label": "Grounding", "min": 0, "max": 5,
     "description": "Is the answer grounded in the provided context/evidence?"},
    {"name": "completeness", "label": "Completeness", "min": 0, "max": 5,
     "description": "Does the answer address all parts of the question?"},
    {"name": "conciseness", "label": "Conciseness", "min": 0, "max": 5,
     "description": "Is the answer appropriately concise without losing information?"},
    {"name": "trace_usefulness", "label": "Trace Usefulness", "min": 0, "max": 5,
     "description": "Is the execution trace useful for understanding what happened?"},
)

RUBRIC_FIELD_NAMES = tuple(f["name"] for f in _RUBRIC_FIELDS)


# ---------------------------------------------------------------------------
# Review packet dataclass
# ---------------------------------------------------------------------------


@dataclass
class ReviewPacketItem:
    """Single item in a review packet, corresponding to one EvalResult."""

    result_id: str
    scenario_id: str
    scenario_title: str
    category: str
    tags: list[str]
    verdict: str
    execution_time: float
    context_excerpt: str
    notes: str
    trace_steps: list[str]
    trace_notes: str
    rubric: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ReviewPacket:
    """Complete review packet for a set of evaluation results."""

    packet_id: str
    run_id: str
    generated_at: str
    total_items: int
    rubric_definition: list[dict[str, Any]]
    items: list[ReviewPacketItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)


# ---------------------------------------------------------------------------
# Packet generation
# ---------------------------------------------------------------------------


def _excerpt_context(result: EvalResult) -> str:
    """Extract a context excerpt from the result's notes or trace."""
    # Notes often contain the query/context summary
    text = result.notes or ""
    if not text and result.trace.notes:
        text = result.trace.notes
    if not text and result.trace.steps:
        text = " | ".join(result.trace.steps)
    if len(text) > _CONTEXT_EXCERPT_MAX:
        text = text[:_CONTEXT_EXCERPT_MAX] + "..."
    return text


def build_review_packet(
    results: list[EvalResult],
    run_id: str,
    packet_id: str | None = None,
) -> ReviewPacket:
    """Build a review packet from a list of EvalResult records."""
    if packet_id is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        packet_id = f"review-{ts}"

    items: list[ReviewPacketItem] = []
    for r in results:
        items.append(
            ReviewPacketItem(
                result_id=r.result_id,
                scenario_id=r.scenario.scenario_id,
                scenario_title=r.scenario.title,
                category=r.scenario.category.value,
                tags=list(r.scenario.tags),
                verdict=r.verdict.value,
                execution_time=r.execution_time,
                context_excerpt=_excerpt_context(r),
                notes=r.notes,
                trace_steps=list(r.trace.steps),
                trace_notes=r.trace.notes,
                rubric=list(_RUBRIC_FIELDS),
            )
        )

    return ReviewPacket(
        packet_id=packet_id,
        run_id=run_id,
        generated_at=datetime.now(timezone.utc).isoformat(),
        total_items=len(items),
        rubric_definition=list(_RUBRIC_FIELDS),
        items=items,
    )


def build_review_packet_from_summary(
    summary: EvalRunSummary,
    packet_id: str | None = None,
) -> ReviewPacket:
    """Build a review packet from an EvalRunSummary."""
    return build_review_packet(
        results=summary.results,
        run_id=summary.metadata.run_id,
        packet_id=packet_id,
    )


def export_review_packet(
    packet: ReviewPacket,
    output_path: Path,
) -> Path:
    """Write a review packet to a JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(packet.to_json(indent=2) + "\n")
    return output_path


# ---------------------------------------------------------------------------
# Score validation
# ---------------------------------------------------------------------------


def validate_score(score: dict[str, Any]) -> list[str]:
    """Validate a reviewer score dict. Returns list of error messages (empty = valid)."""
    errors: list[str] = []

    # Required fields
    if not score.get("reviewer_id"):
        errors.append("reviewer_id is required and must be non-empty.")
    if not score.get("result_id"):
        errors.append("result_id is required and must be non-empty.")

    # Timestamp
    ts = score.get("timestamp")
    if not ts:
        errors.append("timestamp is required.")
    elif isinstance(ts, str):
        try:
            datetime.fromisoformat(ts)
        except ValueError:
            errors.append(f"timestamp is not a valid ISO format: {ts}")

    # Rubric fields: must be int 0-5
    for fname in RUBRIC_FIELD_NAMES:
        val = score.get(fname)
        if val is None:
            errors.append(f"{fname} is required.")
        elif not isinstance(val, int):
            errors.append(f"{fname} must be an integer, got {type(val).__name__}.")
        elif not (0 <= val <= 5):
            errors.append(f"{fname} must be 0-5, got {val}.")

    # Notes — optional string
    notes = score.get("notes")
    if notes is not None and not isinstance(notes, str):
        errors.append(f"notes must be a string, got {type(notes).__name__}.")

    return errors


def score_to_human_review_record(score: dict[str, Any]) -> HumanReviewRecord:
    """Convert a validated score dict to a HumanReviewRecord.

    Raises ValueError if the score dict is invalid.
    """
    errors = validate_score(score)
    if errors:
        raise ValueError(f"Invalid score: {'; '.join(errors)}")

    return HumanReviewRecord(
        reviewer_id=score["reviewer_id"],
        correctness=score["correctness"],
        grounding=score["grounding"],
        completeness=score["completeness"],
        conciseness=score["conciseness"],
        trace_usefulness=score["trace_usefulness"],
        notes=score.get("notes", ""),
        timestamp=score["timestamp"],
    )


# ---------------------------------------------------------------------------
# Score save / load
# ---------------------------------------------------------------------------


def save_scores(scores: list[dict[str, Any]], output_path: Path) -> Path:
    """Save reviewer scores to a JSON file after validation.

    Raises ValueError if any score is invalid.
    """
    for i, score in enumerate(scores):
        errors = validate_score(score)
        if errors:
            raise ValueError(f"Score at index {i} is invalid: {'; '.join(errors)}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(scores, indent=2) + "\n")
    return output_path


def load_scores(input_path: Path) -> list[dict[str, Any]]:
    """Load reviewer scores from a JSON file."""
    text = input_path.read_text()
    data = json.loads(text)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array, got {type(data).__name__}.")
    return data
