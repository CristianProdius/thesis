"""
Robustness and failure-mode evaluation scenarios.

Implements deterministic offline scenarios exercising failure modes and
bypass paths: missing credentials, invalid URLs, storage failures,
malformed payloads, provider exceptions, and disabled subsystems.
Each scenario asserts controlled errors or successful bypass behavior.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from benchmarks.eval_models import ScenarioCategory, ScenarioDefinition, Verdict
from benchmarks.fakes import FakeMemoryService, FakeQueryExecutor
from benchmarks.scenarios import ScenarioInput
from src.services.query_service import QueryService


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

MISSING_CREDENTIALS = ScenarioDefinition(
    scenario_id="robustness-missing-credentials",
    title="Missing provider credentials",
    category=ScenarioCategory.ROBUSTNESS,
    description="Provider raises error when API key is missing.",
    tags=("robustness", "failure", "credentials"),
)

INVALID_VLLM_URL = ScenarioDefinition(
    scenario_id="robustness-invalid-vllm-url",
    title="Invalid vLLM base URL",
    category=ScenarioCategory.ROBUSTNESS,
    description="Connection error from invalid vLLM endpoint.",
    tags=("robustness", "failure", "vllm", "connection"),
)

STORAGE_CONSTRUCTION_FAILURE = ScenarioDefinition(
    scenario_id="robustness-storage-failure",
    title="Storage construction failure",
    category=ScenarioCategory.ROBUSTNESS,
    description="Memory storage fails to initialize during query.",
    tags=("robustness", "failure", "storage", "memory"),
)

MALFORMED_PAYLOAD = ScenarioDefinition(
    scenario_id="robustness-malformed-payload",
    title="Malformed API payload",
    category=ScenarioCategory.ROBUSTNESS,
    description="Request construction fails Pydantic validation.",
    tags=("robustness", "failure", "validation"),
)

PROVIDER_EXCEPTION = ScenarioDefinition(
    scenario_id="robustness-provider-exception",
    title="Provider exception during execution",
    category=ScenarioCategory.ROBUSTNESS,
    description="Provider raises an unexpected runtime error during query.",
    tags=("robustness", "failure", "provider"),
)

DISABLED_FOLDING = ScenarioDefinition(
    scenario_id="robustness-disabled-folding",
    title="Disabled folding bypass",
    category=ScenarioCategory.ROBUSTNESS,
    description="Query succeeds with folding explicitly disabled.",
    tags=("robustness", "bypass", "folding"),
)

DISABLED_MEMORY = ScenarioDefinition(
    scenario_id="robustness-disabled-memory",
    title="Disabled memory bypass",
    category=ScenarioCategory.ROBUSTNESS,
    description="Query succeeds with memory explicitly disabled.",
    tags=("robustness", "bypass", "memory"),
)

ALL_ROBUSTNESS_SCENARIOS = (
    MISSING_CREDENTIALS,
    INVALID_VLLM_URL,
    STORAGE_CONSTRUCTION_FAILURE,
    MALFORMED_PAYLOAD,
    PROVIDER_EXCEPTION,
    DISABLED_FOLDING,
    DISABLED_MEMORY,
)


# ---------------------------------------------------------------------------
# Robustness case — pairs input with expected verdict and optional service
# ---------------------------------------------------------------------------


@dataclass
class RobustnessCase:
    """A robustness scenario with its expected outcome and service config."""

    scenario_input: ScenarioInput
    expected_verdict: Verdict
    service: QueryService | None = None
    description: str = ""


# ---------------------------------------------------------------------------
# Case builders
# ---------------------------------------------------------------------------

_DEFAULT_CONTEXT = "The answer is 42."
_DEFAULT_QUERY = "What is the answer?"
_DEFAULT_EXPECTED = "42"
_DEFAULT_RESULT = "The answer is 42."


def _make_failing_service(
    executor_failure: Exception | None = None,
    memory_failure: Exception | None = None,
    memory_factory_failure: Exception | None = None,
) -> QueryService:
    """Build a QueryService with fakes configured for specific failures."""
    executor = FakeQueryExecutor(
        result=_DEFAULT_RESULT,
        failure=executor_failure,
    )

    if memory_factory_failure is not None:
        # Simulate storage construction failure via factory
        def failing_factory() -> Any:
            raise memory_factory_failure

        return QueryService(
            executor=executor,
            memory_service_factory=failing_factory,
        )

    memory_service = FakeMemoryService(failure=memory_failure)
    return QueryService(executor=executor, memory_service=memory_service)


def build_robustness_cases(run_id: str = "offline-run") -> list[RobustnessCase]:
    """Return all robustness test cases with expected verdicts."""
    return [
        # --- Failure cases (expect Verdict.ERROR) ---
        RobustnessCase(
            scenario_input=ScenarioInput(
                scenario=MISSING_CREDENTIALS,
                context=_DEFAULT_CONTEXT,
                query=_DEFAULT_QUERY,
                expected_substring=_DEFAULT_EXPECTED,
                executor_result=_DEFAULT_RESULT,
                run_id=run_id,
            ),
            expected_verdict=Verdict.ERROR,
            service=_make_failing_service(
                executor_failure=RuntimeError(
                    "Missing API key for provider 'openai'. "
                    "Set OPENAI_API_KEY environment variable."
                ),
            ),
            description="Executor raises RuntimeError for missing credentials",
        ),
        RobustnessCase(
            scenario_input=ScenarioInput(
                scenario=INVALID_VLLM_URL,
                context=_DEFAULT_CONTEXT,
                query=_DEFAULT_QUERY,
                expected_substring=_DEFAULT_EXPECTED,
                executor_result=_DEFAULT_RESULT,
                run_id=run_id,
            ),
            expected_verdict=Verdict.ERROR,
            service=_make_failing_service(
                executor_failure=ConnectionError(
                    "Failed to connect to vLLM at http://invalid:8000/v1: "
                    "Connection refused"
                ),
            ),
            description="Executor raises ConnectionError for invalid vLLM URL",
        ),
        RobustnessCase(
            scenario_input=ScenarioInput(
                scenario=STORAGE_CONSTRUCTION_FAILURE,
                context=_DEFAULT_CONTEXT,
                query=_DEFAULT_QUERY,
                expected_substring=_DEFAULT_EXPECTED,
                executor_result=_DEFAULT_RESULT,
                run_id=run_id,
                memory_enabled=True,
                user_id="test-user",
            ),
            expected_verdict=Verdict.ERROR,
            service=_make_failing_service(
                memory_factory_failure=OSError(
                    "Failed to create storage directory: /invalid/path/memories"
                ),
            ),
            description="Memory service factory raises OSError on initialization",
        ),
        RobustnessCase(
            scenario_input=ScenarioInput(
                scenario=PROVIDER_EXCEPTION,
                context=_DEFAULT_CONTEXT,
                query=_DEFAULT_QUERY,
                expected_substring=_DEFAULT_EXPECTED,
                executor_result=_DEFAULT_RESULT,
                run_id=run_id,
            ),
            expected_verdict=Verdict.ERROR,
            service=_make_failing_service(
                executor_failure=RuntimeError(
                    "Unexpected provider error: model overloaded, retry later"
                ),
            ),
            description="Executor raises generic RuntimeError during query",
        ),
        # --- Bypass cases (expect Verdict.PASS) ---
        RobustnessCase(
            scenario_input=ScenarioInput(
                scenario=DISABLED_FOLDING,
                context=_DEFAULT_CONTEXT,
                query=_DEFAULT_QUERY,
                expected_substring=_DEFAULT_EXPECTED,
                executor_result=_DEFAULT_RESULT,
                run_id=run_id,
                fold_enabled=False,
            ),
            expected_verdict=Verdict.PASS,
            service=None,  # uses default runner with fakes
            description="Query succeeds with folding disabled",
        ),
        RobustnessCase(
            scenario_input=ScenarioInput(
                scenario=DISABLED_MEMORY,
                context=_DEFAULT_CONTEXT,
                query=_DEFAULT_QUERY,
                expected_substring=_DEFAULT_EXPECTED,
                executor_result=_DEFAULT_RESULT,
                run_id=run_id,
                memory_enabled=False,
            ),
            expected_verdict=Verdict.PASS,
            service=None,  # uses default runner with fakes
            description="Query succeeds with memory disabled",
        ),
    ]


def build_malformed_payload_case(
    run_id: str = "offline-run",
) -> RobustnessCase:
    """Return the malformed payload case separately (requires special handling).

    This scenario tests that invalid request data produces a structured
    validation error rather than an uncontrolled crash. Since Pydantic
    validation happens before the runner can execute, this case is handled
    by catching ValidationError at construction time.
    """
    return RobustnessCase(
        scenario_input=ScenarioInput(
            scenario=MALFORMED_PAYLOAD,
            context=_DEFAULT_CONTEXT,
            query=_DEFAULT_QUERY,
            expected_substring=_DEFAULT_EXPECTED,
            executor_result=_DEFAULT_RESULT,
            run_id=run_id,
        ),
        expected_verdict=Verdict.ERROR,
        service=None,
        description="Pydantic validation rejects invalid field values",
    )
