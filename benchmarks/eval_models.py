"""
Deterministic evaluation data model for thesis evidence artifacts.

Provides typed, serializable structures for scenario definitions,
run metadata, result records, and trace summaries. All models serialize
to JSON and JSONL-compatible dictionaries for reproducible evidence.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class EvalMode(str, Enum):
    """Evaluation execution mode."""

    OFFLINE = "offline"
    LIVE = "live"


class ScenarioCategory(str, Enum):
    """High-level scenario category for grouping results."""

    BASELINE = "baseline"
    LONG_CONTEXT = "long_context"
    FOLDING = "folding"
    MEMORY = "memory"
    COMBINED = "combined"
    ROBUSTNESS = "robustness"
    ABLATION = "ablation"
    TOOL_AGENT = "tool_agent"
    SWE_TASK = "swe_task"
    TERMINAL_BENCH = "terminal_bench"
    BROWSECOMP = "browsecomp"
    OSWORLD = "osworld"
    TOOL_SAFETY = "tool_safety"
    HUMAN_REVIEW = "human_review"


class Verdict(str, Enum):
    """Pass / fail / error for a single result."""

    PASS = "pass"
    FAIL = "fail"
    ERROR = "error"


# ---------------------------------------------------------------------------
# Scenario definition
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScenarioDefinition:
    """Immutable definition of an evaluation scenario."""

    scenario_id: str
    title: str
    category: ScenarioCategory
    description: str = ""
    tags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["category"] = self.category.value
        d["tags"] = list(self.tags)
        return d


# ---------------------------------------------------------------------------
# Run metadata  (environment snapshot at execution time)
# ---------------------------------------------------------------------------


def _git_sha() -> str:
    """Return short git SHA or 'unknown'."""
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def _git_dirty() -> bool:
    """Return True if the working tree has uncommitted changes."""
    try:
        result = subprocess.run(
            ["git", "diff", "--quiet"],
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return result.returncode != 0
    except Exception:
        return False


@dataclass(frozen=True)
class RunMetadata:
    """Snapshot of the execution environment for a single evaluation run."""

    run_id: str
    mode: EvalMode
    timestamp: str
    git_sha: str
    git_dirty: bool
    python_version: str
    platform: str

    @classmethod
    def capture(cls, run_id: str, mode: EvalMode = EvalMode.OFFLINE) -> RunMetadata:
        """Create metadata from the current environment."""
        return cls(
            run_id=run_id,
            mode=mode,
            timestamp=datetime.now(timezone.utc).isoformat(),
            git_sha=_git_sha(),
            git_dirty=_git_dirty(),
            python_version=sys.version,
            platform=platform.platform(),
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["mode"] = self.mode.value
        return d


# ---------------------------------------------------------------------------
# Stats sub-records (mirror API schema shapes for consistency)
# ---------------------------------------------------------------------------


@dataclass
class UsageRecord:
    """Token usage keyed by model name."""

    model_usage: dict[str, dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FoldingRecord:
    """Folding statistics captured during evaluation."""

    sessions_used: int = 1
    total_original_tokens: int = 0
    current_tokens: int = 0
    compression_ratio: float = 1.0
    summaries_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MemoryRecord:
    """Memory statistics captured during evaluation."""

    memories_retrieved: int = 0
    memories_added: int = 0
    memory_context_tokens: int = 0
    scope: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Trace summary
# ---------------------------------------------------------------------------


@dataclass
class TraceSummary:
    """Human-readable trace of what happened during a scenario run."""

    steps: list[str] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Ablation configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AblationConfig:
    """Configuration label for an ablation study run."""

    config_name: str  # e.g. "baseline_dspy", "folding_only", etc.
    folding_enabled: bool = False
    memory_enabled: bool = False
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Failure analysis
# ---------------------------------------------------------------------------


class FailureCategory(str, Enum):
    """Taxonomy of failure root causes."""

    LOST_IN_MIDDLE = "lost_in_middle"
    BAD_RETRIEVAL = "bad_retrieval"
    OVER_COMPRESSION = "over_compression"
    MEMORY_POLLUTION = "memory_pollution"
    TOOL_MISUSE = "tool_misuse"
    PROVIDER_ERROR = "provider_error"
    VALIDATION_ERROR = "validation_error"
    UNKNOWN = "unknown"


@dataclass
class FailureAnalysisRecord:
    """Root-cause classification attached to a failed result."""

    category: FailureCategory
    evidence: str = ""
    suggested_mitigation: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["category"] = self.category.value
        return d


# ---------------------------------------------------------------------------
# Human review
# ---------------------------------------------------------------------------


@dataclass
class HumanReviewRecord:
    """Scores and notes from a human reviewer."""

    reviewer_id: str
    correctness: int = 0  # 0-5 scale
    grounding: int = 0
    completeness: int = 0
    conciseness: int = 0
    trace_usefulness: int = 0
    notes: str = ""
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Result record  (one per scenario execution)
# ---------------------------------------------------------------------------


@dataclass
class EvalResult:
    """Single evaluation result — the core evidence record."""

    scenario: ScenarioDefinition
    run_id: str
    mode: EvalMode
    verdict: Verdict
    execution_time: float
    usage: UsageRecord = field(default_factory=UsageRecord)
    folding: FoldingRecord | None = None
    memory: MemoryRecord | None = None
    trace: TraceSummary = field(default_factory=TraceSummary)
    notes: str = ""
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    ablation: AblationConfig | None = None
    failure_analysis: FailureAnalysisRecord | None = None
    human_review: HumanReviewRecord | None = None

    # -- derived helpers --

    @property
    def passed(self) -> bool:
        return self.verdict == Verdict.PASS

    @property
    def result_id(self) -> str:
        """Deterministic content-hash for deduplication."""
        raw = f"{self.scenario.scenario_id}:{self.run_id}:{self.timestamp}"
        return hashlib.sha256(raw.encode()).hexdigest()[:12]

    # -- serialization --

    def to_dict(self) -> dict[str, Any]:
        """Flat JSON-serializable dictionary (JSONL-compatible)."""
        d: dict[str, Any] = {
            "result_id": self.result_id,
            "scenario": self.scenario.to_dict(),
            "run_id": self.run_id,
            "mode": self.mode.value,
            "verdict": self.verdict.value,
            "passed": self.passed,
            "execution_time": self.execution_time,
            "usage": self.usage.to_dict(),
            "folding": self.folding.to_dict() if self.folding else None,
            "memory": self.memory.to_dict() if self.memory else None,
            "trace": self.trace.to_dict(),
            "notes": self.notes,
            "timestamp": self.timestamp,
        }
        # New evidence fields: serialize only when present to preserve
        # backward compatibility with old artifact readers.
        if self.ablation is not None:
            d["ablation"] = self.ablation.to_dict()
        if self.failure_analysis is not None:
            d["failure_analysis"] = self.failure_analysis.to_dict()
        if self.human_review is not None:
            d["human_review"] = self.human_review.to_dict()
        return d

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def to_jsonl_line(self) -> str:
        """Single compact JSON line (no trailing newline)."""
        return json.dumps(self.to_dict(), separators=(",", ":"))


# ---------------------------------------------------------------------------
# Run summary  (aggregates results for a complete run)
# ---------------------------------------------------------------------------


@dataclass
class EvalRunSummary:
    """Aggregate summary of an evaluation run."""

    metadata: RunMetadata
    results: list[EvalResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if r.verdict == Verdict.FAIL)

    @property
    def errors(self) -> int:
        return sum(1 for r in self.results if r.verdict == Verdict.ERROR)

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata.to_dict(),
            "summary": {
                "total": self.total,
                "passed": self.passed,
                "failed": self.failed,
                "errors": self.errors,
                "pass_rate": self.pass_rate,
            },
            "results": [r.to_dict() for r in self.results],
        }

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    def to_jsonl(self) -> str:
        """JSONL: one line per result."""
        return "\n".join(r.to_jsonl_line() for r in self.results)
