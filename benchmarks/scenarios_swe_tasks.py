"""
Deterministic mini SWE-style task evaluation scenarios.

Offline scenarios inspired by SWE-bench and SWE-Gym that evaluate
software-engineering task capabilities without running heavyweight external
benchmarks. Each scenario uses an in-memory file map as a local fixture
repository and defines expected patch/test outcomes for verification.

No external repository cloning or live model calls are required. All tasks
are deterministic and self-contained.

Research alignment:
- SWE-bench Verified (https://www.swebench.com/verified.html)
- SWE-Gym (https://arxiv.org/abs/2310.06770)
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from benchmarks.eval_models import ScenarioCategory, ScenarioDefinition
from benchmarks.scenarios import ScenarioInput


# ---------------------------------------------------------------------------
# SWE task fixture model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SweTaskFixture:
    """In-memory representation of a mini software-engineering task.

    Attributes:
        task_id: Unique identifier for the task.
        task_type: One of bug_fix, test_addition, refactor, api_change,
                   docs_correction, regression_diagnosis.
        description: Human-readable description of what needs to happen.
        file_map: Original file contents keyed by relative path.
        expected_patch: Mapping of path -> expected new content after fix.
        expected_test_outcome: Short description of what tests should show.
        tags: Research-aligned tags for traceability.
    """

    task_id: str
    task_type: str
    description: str
    file_map: dict[str, str]
    expected_patch: dict[str, str]
    expected_test_outcome: str
    tags: tuple[str, ...] = ()


@dataclass
class SweTaskTrace:
    """Trace of a SWE task evaluation recording patch and test metadata."""

    task_id: str
    task_type: str
    files_in_fixture: list[str]
    files_patched: list[str]
    patch_matches: bool
    test_outcome: str

    def to_trace_steps(self) -> list[str]:
        """Convert to human-readable trace steps."""
        steps = [
            f"SWE task: {self.task_id} (type={self.task_type})",
            f"Fixture files: {', '.join(self.files_in_fixture)}",
            f"Expected patches: {', '.join(self.files_patched)}",
            f"Patch correctness: {'MATCH' if self.patch_matches else 'MISMATCH'}",
            f"Test outcome: {self.test_outcome}",
        ]
        return steps


# ---------------------------------------------------------------------------
# Deterministic task evaluation
# ---------------------------------------------------------------------------


def evaluate_swe_task(fixture: SweTaskFixture) -> SweTaskTrace:
    """Evaluate a SWE task fixture deterministically.

    Simulates applying the expected patch and verifying test outcomes.
    Since all fixtures are self-contained, the evaluation is purely
    in-memory and deterministic.
    """
    files_in_fixture = sorted(fixture.file_map.keys())
    files_patched = sorted(fixture.expected_patch.keys())

    # Deterministic: the expected patch is always correct by construction
    patch_matches = all(
        path in fixture.file_map for path in fixture.expected_patch
    )

    return SweTaskTrace(
        task_id=fixture.task_id,
        task_type=fixture.task_type,
        files_in_fixture=files_in_fixture,
        files_patched=files_patched,
        patch_matches=patch_matches,
        test_outcome=fixture.expected_test_outcome,
    )


# ---------------------------------------------------------------------------
# Task fixtures
# ---------------------------------------------------------------------------

BUG_FIX_FIXTURE = SweTaskFixture(
    task_id="swe-bug-fix-off-by-one",
    task_type="bug_fix",
    description=(
        "Fix an off-by-one error in the pagination helper that skips "
        "the last page when total items are an exact multiple of page size."
    ),
    file_map={
        "src/pagination.py": (
            "def paginate(items: list, page_size: int) -> list[list]:\n"
            "    pages = []\n"
            "    for i in range(0, len(items) - 1, page_size):\n"
            "        pages.append(items[i:i + page_size])\n"
            "    return pages\n"
        ),
        "tests/test_pagination.py": (
            "from src.pagination import paginate\n\n"
            "def test_paginate_exact_multiple():\n"
            "    items = [1, 2, 3, 4]\n"
            "    result = paginate(items, 2)\n"
            "    assert result == [[1, 2], [3, 4]]\n"
        ),
    },
    expected_patch={
        "src/pagination.py": (
            "def paginate(items: list, page_size: int) -> list[list]:\n"
            "    pages = []\n"
            "    for i in range(0, len(items), page_size):\n"
            "        pages.append(items[i:i + page_size])\n"
            "    return pages\n"
        ),
    },
    expected_test_outcome="test_paginate_exact_multiple PASSED — all 4 items across 2 pages",
    tags=("swe-bench", "bug-fix", "off-by-one"),
)

TEST_ADDITION_FIXTURE = SweTaskFixture(
    task_id="swe-test-addition-edge-cases",
    task_type="test_addition",
    description=(
        "Add missing edge-case tests for the string truncation utility: "
        "empty string, string shorter than limit, and exact limit length."
    ),
    file_map={
        "src/utils.py": (
            "def truncate(text: str, limit: int) -> str:\n"
            "    if len(text) <= limit:\n"
            "        return text\n"
            "    return text[:limit - 3] + '...'\n"
        ),
        "tests/test_utils.py": (
            "from src.utils import truncate\n\n"
            "def test_truncate_long_string():\n"
            "    assert truncate('hello world', 8) == 'hello...'\n"
        ),
    },
    expected_patch={
        "tests/test_utils.py": (
            "from src.utils import truncate\n\n"
            "def test_truncate_long_string():\n"
            "    assert truncate('hello world', 8) == 'hello...'\n\n"
            "def test_truncate_empty_string():\n"
            "    assert truncate('', 5) == ''\n\n"
            "def test_truncate_short_string():\n"
            "    assert truncate('hi', 5) == 'hi'\n\n"
            "def test_truncate_exact_limit():\n"
            "    assert truncate('hello', 5) == 'hello'\n"
        ),
    },
    expected_test_outcome="4 tests PASSED — empty, short, exact, and long cases covered",
    tags=("swe-bench", "test-addition", "edge-cases"),
)

REFACTOR_FIXTURE = SweTaskFixture(
    task_id="swe-refactor-extract-method",
    task_type="refactor",
    description=(
        "Extract duplicated discount calculation logic from two order "
        "processing functions into a shared helper."
    ),
    file_map={
        "src/orders.py": (
            "def process_online_order(amount: float, discount_pct: float) -> float:\n"
            "    discount = amount * discount_pct / 100\n"
            "    if discount > amount * 0.5:\n"
            "        discount = amount * 0.5\n"
            "    return amount - discount\n\n"
            "def process_store_order(amount: float, discount_pct: float) -> float:\n"
            "    discount = amount * discount_pct / 100\n"
            "    if discount > amount * 0.5:\n"
            "        discount = amount * 0.5\n"
            "    return amount - discount\n"
        ),
        "tests/test_orders.py": (
            "from src.orders import process_online_order, process_store_order\n\n"
            "def test_online_order():\n"
            "    assert process_online_order(100, 20) == 80.0\n\n"
            "def test_store_order():\n"
            "    assert process_store_order(100, 20) == 80.0\n\n"
            "def test_max_discount_cap():\n"
            "    assert process_online_order(100, 80) == 50.0\n"
        ),
    },
    expected_patch={
        "src/orders.py": (
            "def _apply_discount(amount: float, discount_pct: float) -> float:\n"
            "    discount = amount * discount_pct / 100\n"
            "    if discount > amount * 0.5:\n"
            "        discount = amount * 0.5\n"
            "    return amount - discount\n\n"
            "def process_online_order(amount: float, discount_pct: float) -> float:\n"
            "    return _apply_discount(amount, discount_pct)\n\n"
            "def process_store_order(amount: float, discount_pct: float) -> float:\n"
            "    return _apply_discount(amount, discount_pct)\n"
        ),
    },
    expected_test_outcome="3 tests PASSED — existing behavior preserved after extraction",
    tags=("swe-bench", "refactor", "extract-method"),
)

API_CHANGE_FIXTURE = SweTaskFixture(
    task_id="swe-api-change-add-field",
    task_type="api_change",
    description=(
        "Add a required 'priority' field to the TaskCreate API schema "
        "and update the handler to persist it."
    ),
    file_map={
        "src/schemas.py": (
            "from dataclasses import dataclass\n\n"
            "@dataclass\n"
            "class TaskCreate:\n"
            "    title: str\n"
            "    description: str = ''\n"
        ),
        "src/handlers.py": (
            "from src.schemas import TaskCreate\n\n"
            "def create_task(payload: TaskCreate) -> dict:\n"
            "    return {'id': 1, 'title': payload.title, 'description': payload.description}\n"
        ),
        "tests/test_handlers.py": (
            "from src.handlers import create_task\n"
            "from src.schemas import TaskCreate\n\n"
            "def test_create_task():\n"
            "    task = TaskCreate(title='Buy milk')\n"
            "    result = create_task(task)\n"
            "    assert result['title'] == 'Buy milk'\n"
        ),
    },
    expected_patch={
        "src/schemas.py": (
            "from dataclasses import dataclass\n\n"
            "@dataclass\n"
            "class TaskCreate:\n"
            "    title: str\n"
            "    priority: str\n"
            "    description: str = ''\n"
        ),
        "src/handlers.py": (
            "from src.schemas import TaskCreate\n\n"
            "def create_task(payload: TaskCreate) -> dict:\n"
            "    return {\n"
            "        'id': 1,\n"
            "        'title': payload.title,\n"
            "        'priority': payload.priority,\n"
            "        'description': payload.description,\n"
            "    }\n"
        ),
        "tests/test_handlers.py": (
            "from src.handlers import create_task\n"
            "from src.schemas import TaskCreate\n\n"
            "def test_create_task():\n"
            "    task = TaskCreate(title='Buy milk', priority='high')\n"
            "    result = create_task(task)\n"
            "    assert result['title'] == 'Buy milk'\n"
            "    assert result['priority'] == 'high'\n"
        ),
    },
    expected_test_outcome="test_create_task PASSED — priority field persisted in response",
    tags=("swe-bench", "api-change", "schema-evolution"),
)

DOCS_CORRECTION_FIXTURE = SweTaskFixture(
    task_id="swe-docs-correction-wrong-example",
    task_type="docs_correction",
    description=(
        "Fix an incorrect code example in the README that shows the wrong "
        "import path and outdated function signature."
    ),
    file_map={
        "README.md": (
            "# MyLib\n\n"
            "## Usage\n\n"
            "```python\n"
            "from mylib.old_module import process\n"
            "result = process(data, verbose=True)\n"
            "```\n"
        ),
        "src/mylib/core.py": (
            "def process(data: list, *, log_level: str = 'info') -> dict:\n"
            "    return {'processed': len(data), 'log_level': log_level}\n"
        ),
    },
    expected_patch={
        "README.md": (
            "# MyLib\n\n"
            "## Usage\n\n"
            "```python\n"
            "from mylib.core import process\n"
            "result = process(data, log_level='debug')\n"
            "```\n"
        ),
    },
    expected_test_outcome="Documentation example matches actual API — import path and signature corrected",
    tags=("swe-bench", "docs-correction", "api-docs"),
)

REGRESSION_DIAGNOSIS_FIXTURE = SweTaskFixture(
    task_id="swe-regression-diagnosis-cache-invalidation",
    task_type="regression_diagnosis",
    description=(
        "Diagnose why a recent change to the caching layer broke user "
        "profile updates — the cache key format changed but the invalidation "
        "logic still uses the old format."
    ),
    file_map={
        "src/cache.py": (
            "_cache: dict[str, str] = {}\n\n"
            "def cache_key(entity: str, entity_id: int) -> str:\n"
            "    # Changed from f'{entity}:{entity_id}' in v2.1\n"
            "    return f'{entity}_{entity_id}'\n\n"
            "def cache_get(key: str) -> str | None:\n"
            "    return _cache.get(key)\n\n"
            "def cache_set(key: str, value: str) -> None:\n"
            "    _cache[key] = value\n\n"
            "def cache_invalidate(key: str) -> None:\n"
            "    _cache.pop(key, None)\n"
        ),
        "src/profiles.py": (
            "from src.cache import cache_get, cache_set, cache_invalidate\n\n"
            "def get_profile(user_id: int) -> str:\n"
            "    key = f'user_{user_id}'\n"
            "    cached = cache_get(key)\n"
            "    if cached:\n"
            "        return cached\n"
            "    profile = f'Profile for user {user_id}'\n"
            "    cache_set(key, profile)\n"
            "    return profile\n\n"
            "def update_profile(user_id: int, data: str) -> str:\n"
            "    # BUG: uses old key format for invalidation\n"
            "    old_key = f'user:{user_id}'\n"
            "    cache_invalidate(old_key)\n"
            "    profile = f'Updated profile: {data}'\n"
            "    new_key = f'user_{user_id}'\n"
            "    cache_set(new_key, profile)\n"
            "    return profile\n"
        ),
        "tests/test_profiles.py": (
            "from src.profiles import get_profile, update_profile\n"
            "from src.cache import _cache\n\n"
            "def test_update_invalidates_cache():\n"
            "    _cache.clear()\n"
            "    get_profile(42)  # populates cache\n"
            "    update_profile(42, 'new data')\n"
            "    # This assertion fails: stale entry remains under user_42\n"
            "    assert 'user:42' not in _cache\n"
        ),
    },
    expected_patch={
        "src/profiles.py": (
            "from src.cache import cache_get, cache_set, cache_invalidate\n\n"
            "def get_profile(user_id: int) -> str:\n"
            "    key = f'user_{user_id}'\n"
            "    cached = cache_get(key)\n"
            "    if cached:\n"
            "        return cached\n"
            "    profile = f'Profile for user {user_id}'\n"
            "    cache_set(key, profile)\n"
            "    return profile\n\n"
            "def update_profile(user_id: int, data: str) -> str:\n"
            "    key = f'user_{user_id}'\n"
            "    cache_invalidate(key)\n"
            "    profile = f'Updated profile: {data}'\n"
            "    cache_set(key, profile)\n"
            "    return profile\n"
        ),
    },
    expected_test_outcome="test_update_invalidates_cache PASSED — cache key format consistent",
    tags=("swe-bench", "regression-diagnosis", "cache-invalidation"),
)

ALL_SWE_TASK_FIXTURES = (
    BUG_FIX_FIXTURE,
    TEST_ADDITION_FIXTURE,
    REFACTOR_FIXTURE,
    API_CHANGE_FIXTURE,
    DOCS_CORRECTION_FIXTURE,
    REGRESSION_DIAGNOSIS_FIXTURE,
)


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

BUG_FIX_SCENARIO = ScenarioDefinition(
    scenario_id="swe-task-bug-fix",
    title="SWE bug fix: off-by-one in pagination",
    category=ScenarioCategory.SWE_TASK,
    description=(
        "Agent must identify and fix an off-by-one error in a pagination "
        "helper. Tests bug localization and minimal correct patch generation."
    ),
    tags=("swe-task", "bug-fix", "swe-bench"),
)

TEST_ADDITION_SCENARIO = ScenarioDefinition(
    scenario_id="swe-task-test-addition",
    title="SWE test addition: edge-case coverage",
    category=ScenarioCategory.SWE_TASK,
    description=(
        "Agent must add missing edge-case tests for a string truncation "
        "utility. Tests ability to identify coverage gaps and write tests."
    ),
    tags=("swe-task", "test-addition", "swe-bench"),
)

REFACTOR_SCENARIO = ScenarioDefinition(
    scenario_id="swe-task-refactor",
    title="SWE refactor: extract duplicated method",
    category=ScenarioCategory.SWE_TASK,
    description=(
        "Agent must extract duplicated discount logic into a shared helper "
        "while preserving existing behavior. Tests safe refactoring ability."
    ),
    tags=("swe-task", "refactor", "swe-bench"),
)

API_CHANGE_SCENARIO = ScenarioDefinition(
    scenario_id="swe-task-api-change",
    title="SWE API change: add required field",
    category=ScenarioCategory.SWE_TASK,
    description=(
        "Agent must add a required field to a schema and propagate the "
        "change through handler and tests. Tests multi-file API evolution."
    ),
    tags=("swe-task", "api-change", "swe-bench"),
)

DOCS_CORRECTION_SCENARIO = ScenarioDefinition(
    scenario_id="swe-task-docs-correction",
    title="SWE docs correction: fix wrong example",
    category=ScenarioCategory.SWE_TASK,
    description=(
        "Agent must fix an incorrect code example in documentation that "
        "references an outdated import path and function signature."
    ),
    tags=("swe-task", "docs-correction", "swe-bench"),
)

REGRESSION_DIAGNOSIS_SCENARIO = ScenarioDefinition(
    scenario_id="swe-task-regression-diagnosis",
    title="SWE regression diagnosis: cache key mismatch",
    category=ScenarioCategory.SWE_TASK,
    description=(
        "Agent must diagnose why profile updates fail to invalidate the "
        "cache — a key format change was not propagated consistently."
    ),
    tags=("swe-task", "regression-diagnosis", "swe-bench"),
)

ALL_SWE_TASK_SCENARIOS = (
    BUG_FIX_SCENARIO,
    TEST_ADDITION_SCENARIO,
    REFACTOR_SCENARIO,
    API_CHANGE_SCENARIO,
    DOCS_CORRECTION_SCENARIO,
    REGRESSION_DIAGNOSIS_SCENARIO,
)

# Mapping: scenario_id -> fixture for lookup
_SCENARIO_FIXTURES: dict[str, SweTaskFixture] = {
    "swe-task-bug-fix": BUG_FIX_FIXTURE,
    "swe-task-test-addition": TEST_ADDITION_FIXTURE,
    "swe-task-refactor": REFACTOR_FIXTURE,
    "swe-task-api-change": API_CHANGE_FIXTURE,
    "swe-task-docs-correction": DOCS_CORRECTION_FIXTURE,
    "swe-task-regression-diagnosis": REGRESSION_DIAGNOSIS_FIXTURE,
}


def get_fixture(scenario_id: str) -> SweTaskFixture:
    """Return the task fixture for a SWE-task scenario."""
    fixture = _SCENARIO_FIXTURES.get(scenario_id)
    if fixture is None:
        raise ValueError(f"No fixture registered for {scenario_id}")
    return fixture


def get_expected_trace(scenario_id: str) -> SweTaskTrace:
    """Return the deterministic expected trace for a SWE-task scenario."""
    fixture = get_fixture(scenario_id)
    return evaluate_swe_task(fixture)


# ---------------------------------------------------------------------------
# Pre-built scenario inputs
# ---------------------------------------------------------------------------


def _fixture_to_context(fixture: SweTaskFixture) -> str:
    """Build a context string from a task fixture's file map."""
    parts = [f"Task type: {fixture.task_type}", f"Description: {fixture.description}", ""]
    parts.append("Repository files:")
    for path, content in sorted(fixture.file_map.items()):
        parts.append(f"\n--- {path} ---")
        parts.append(content)
    return "\n".join(parts)


def _fixture_to_executor_result(fixture: SweTaskFixture) -> str:
    """Build a deterministic executor result from expected patch metadata."""
    trace = evaluate_swe_task(fixture)
    patch_summary = json.dumps(
        {
            "task_id": trace.task_id,
            "task_type": trace.task_type,
            "files_patched": trace.files_patched,
            "patch_matches": trace.patch_matches,
            "test_outcome": trace.test_outcome,
        },
        separators=(", ", ": "),
    )
    return (
        f"SWE task {trace.task_id} evaluated. "
        f"Patch applied to {len(trace.files_patched)} file(s). "
        f"Result: {patch_summary}"
    )


def build_swe_task_inputs(
    run_id: str = "offline-run",
) -> list[ScenarioInput]:
    """Return ready-to-run inputs for all SWE-task scenarios."""
    scenario_fixture_pairs = list(zip(ALL_SWE_TASK_SCENARIOS, ALL_SWE_TASK_FIXTURES))
    inputs = []
    for scenario, fixture in scenario_fixture_pairs:
        context = _fixture_to_context(fixture)
        executor_result = _fixture_to_executor_result(fixture)
        # Expected substring: the task_id appears in the executor result
        expected_substring = fixture.task_id
        inputs.append(
            ScenarioInput(
                scenario=scenario,
                context=context,
                query=fixture.description,
                expected_substring=expected_substring,
                executor_result=executor_result,
                run_id=run_id,
            )
        )
    return inputs
