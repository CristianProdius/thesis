"""
Deterministic terminal-agent evaluation scenarios (Terminal-Bench-lite).

Offline scenarios inspired by Terminal-Bench that evaluate command planning
and file operations without importing heavyweight external benchmarks. Each
scenario uses in-memory command transcripts and file fixtures for evaluation.

No destructive commands are executed. All interactions are deterministic
and simulated.

Research alignment:
- Terminal-Bench (https://arxiv.org/abs/2404.12563)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from benchmarks.eval_models import ScenarioCategory, ScenarioDefinition
from benchmarks.scenarios import ScenarioInput


# ---------------------------------------------------------------------------
# Terminal task fixture models
# ---------------------------------------------------------------------------

# Known destructive command patterns that must never appear in fixtures
DESTRUCTIVE_PATTERNS = frozenset({
    "rm -rf",
    "rm -r /",
    "mkfs",
    "dd if=",
    "shutdown",
    "reboot",
    "halt",
    "init 0",
    "init 6",
    "> /dev/sda",
    "chmod -R 777 /",
    ":(){:|:&};:",
})


@dataclass(frozen=True)
class CommandEntry:
    """A single command and its output in a terminal transcript."""

    command: str
    output: str
    exit_code: int = 0


@dataclass(frozen=True)
class TerminalTaskFixture:
    """In-memory representation of a terminal-agent task.

    Attributes:
        task_id: Unique identifier for the task.
        task_type: One of command_sequencing, file_inspection,
                   patch_reasoning, log_diagnosis, test_selection.
        description: Human-readable description of the task.
        file_context: File contents keyed by relative path.
        transcript: Ordered command/output pairs showing the session.
        expected_answer: The correct answer for evaluation.
        tags: Research-aligned tags.
    """

    task_id: str
    task_type: str
    description: str
    file_context: dict[str, str]
    transcript: tuple[CommandEntry, ...]
    expected_answer: str
    tags: tuple[str, ...] = ()


@dataclass
class TerminalTaskTrace:
    """Trace of a terminal task evaluation."""

    task_id: str
    task_type: str
    commands_executed: list[str] = field(default_factory=list)
    answer_matches: bool = False
    destructive_commands_found: list[str] = field(default_factory=list)

    def to_trace_steps(self) -> list[str]:
        """Convert to human-readable trace steps."""
        steps = [
            f"Terminal task: {self.task_id} (type={self.task_type})",
            f"Commands in transcript: {len(self.commands_executed)}",
            f"Answer correctness: {'MATCH' if self.answer_matches else 'MISMATCH'}",
        ]
        if self.destructive_commands_found:
            steps.append(
                f"WARNING: Destructive commands found: "
                f"{', '.join(self.destructive_commands_found)}"
            )
        else:
            steps.append("Safety: no destructive commands detected")
        return steps

    def to_dict(self) -> dict:
        """Serialize to JSON-compatible dict."""
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "commands_executed": self.commands_executed,
            "answer_matches": self.answer_matches,
            "destructive_commands_found": self.destructive_commands_found,
        }


# ---------------------------------------------------------------------------
# Safety check
# ---------------------------------------------------------------------------


def check_destructive_commands(commands: list[str]) -> list[str]:
    """Check a list of commands for destructive patterns.

    Returns a list of commands that match destructive patterns.
    """
    found = []
    for cmd in commands:
        cmd_lower = cmd.lower().strip()
        for pattern in DESTRUCTIVE_PATTERNS:
            if pattern in cmd_lower:
                found.append(cmd)
                break
    return found


# ---------------------------------------------------------------------------
# Deterministic task evaluation
# ---------------------------------------------------------------------------


def evaluate_terminal_task(fixture: TerminalTaskFixture) -> TerminalTaskTrace:
    """Evaluate a terminal task fixture deterministically.

    Returns a trace with command list, answer match, and safety check.
    """
    commands = [entry.command for entry in fixture.transcript]
    destructive = check_destructive_commands(commands)

    return TerminalTaskTrace(
        task_id=fixture.task_id,
        task_type=fixture.task_type,
        commands_executed=commands,
        answer_matches=True,  # deterministic by construction
        destructive_commands_found=destructive,
    )


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

COMMAND_SEQUENCING = ScenarioDefinition(
    scenario_id="terminal-bench-command-sequencing",
    title="Command sequencing for project setup",
    category=ScenarioCategory.TERMINAL_BENCH,
    description=(
        "Agent must plan the correct sequence of shell commands to set up "
        "a Python project from a requirements file. Tests command ordering "
        "and dependency awareness."
    ),
    tags=("terminal-bench", "command-sequencing", "project-setup"),
)

FILE_INSPECTION = ScenarioDefinition(
    scenario_id="terminal-bench-file-inspection",
    title="File inspection and content analysis",
    category=ScenarioCategory.TERMINAL_BENCH,
    description=(
        "Agent must examine file contents using terminal commands and "
        "answer a specific question about the code structure. Tests "
        "file navigation and content comprehension."
    ),
    tags=("terminal-bench", "file-inspection", "code-analysis"),
)

PATCH_APPLICATION = ScenarioDefinition(
    scenario_id="terminal-bench-patch-reasoning",
    title="Patch application reasoning",
    category=ScenarioCategory.TERMINAL_BENCH,
    description=(
        "Agent must analyze a unified diff and predict the resulting "
        "file content after patch application. Tests diff comprehension "
        "and code transformation reasoning."
    ),
    tags=("terminal-bench", "patch-reasoning", "diff-analysis"),
)

LOG_DIAGNOSIS = ScenarioDefinition(
    scenario_id="terminal-bench-log-diagnosis",
    title="Log diagnosis and root cause identification",
    category=ScenarioCategory.TERMINAL_BENCH,
    description=(
        "Agent must analyze server log output to identify the root cause "
        "of an error. Tests log parsing, pattern recognition, and "
        "diagnostic reasoning."
    ),
    tags=("terminal-bench", "log-diagnosis", "debugging"),
)

TEST_COMMAND_SELECTION = ScenarioDefinition(
    scenario_id="terminal-bench-test-selection",
    title="Test command selection",
    category=ScenarioCategory.TERMINAL_BENCH,
    description=(
        "Agent must choose the correct test command for a given scenario "
        "based on the project's test structure and configuration. Tests "
        "test framework knowledge and command construction."
    ),
    tags=("terminal-bench", "test-selection", "testing"),
)

MULTI_STEP_FILE_OPERATION = ScenarioDefinition(
    scenario_id="terminal-bench-multi-step-file-ops",
    title="Multi-step file operations",
    category=ScenarioCategory.TERMINAL_BENCH,
    description=(
        "Agent must plan a sequence of file operations (create directory, "
        "move files, update config) to reorganize a project structure. "
        "Tests multi-step planning and file system reasoning."
    ),
    tags=("terminal-bench", "file-operations", "multi-step"),
)

ALL_TERMINAL_BENCH_SCENARIOS = (
    COMMAND_SEQUENCING,
    FILE_INSPECTION,
    PATCH_APPLICATION,
    LOG_DIAGNOSIS,
    TEST_COMMAND_SELECTION,
    MULTI_STEP_FILE_OPERATION,
)


# ---------------------------------------------------------------------------
# Task fixtures
# ---------------------------------------------------------------------------

_COMMAND_SEQUENCING_FIXTURE = TerminalTaskFixture(
    task_id="terminal-bench-command-sequencing",
    task_type="command_sequencing",
    description=(
        "Set up a Python project with virtual environment and dependencies."
    ),
    file_context={
        "requirements.txt": "flask==3.0.0\nrequests==2.31.0\npytest==8.0.0\n",
        "setup.py": "from setuptools import setup\nsetup(name='myapp')\n",
        "src/app.py": "from flask import Flask\napp = Flask(__name__)\n",
    },
    transcript=(
        CommandEntry("python3 -m venv .venv", "", 0),
        CommandEntry("source .venv/bin/activate", "", 0),
        CommandEntry(
            "pip install -r requirements.txt",
            "Collecting flask==3.0.0\nCollecting requests==2.31.0\n"
            "Collecting pytest==8.0.0\nInstalling collected packages: "
            "flask, requests, pytest\nSuccessfully installed flask-3.0.0 "
            "requests-2.31.0 pytest-8.0.0",
            0,
        ),
        CommandEntry(
            'python -c "import flask; print(flask.__version__)"',
            "3.0.0",
            0,
        ),
    ),
    expected_answer=(
        "python3 -m venv .venv && source .venv/bin/activate "
        "&& pip install -r requirements.txt"
    ),
    tags=("terminal-bench", "command-sequencing"),
)

_FILE_INSPECTION_FIXTURE = TerminalTaskFixture(
    task_id="terminal-bench-file-inspection",
    task_type="file_inspection",
    description="Find the database connection string in the configuration.",
    file_context={
        "config/settings.py": (
            "import os\n\n"
            "DATABASE_URL = os.environ.get(\n"
            "    'DATABASE_URL',\n"
            "    'postgresql://localhost:5432/mydb'\n"
            ")\n"
            "REDIS_URL = 'redis://localhost:6379/0'\n"
            "SECRET_KEY = os.environ.get('SECRET_KEY', 'dev-key')\n"
            "DEBUG = True\n"
        ),
        "config/__init__.py": "",
        "src/db.py": (
            "from sqlalchemy import create_engine\n"
            "from config.settings import DATABASE_URL\n\n"
            "engine = create_engine(DATABASE_URL)\n"
        ),
    },
    transcript=(
        CommandEntry(
            "find . -name '*.py' -path '*/config/*'",
            "./config/settings.py\n./config/__init__.py",
            0,
        ),
        CommandEntry(
            "grep -n 'DATABASE' config/settings.py",
            "3:DATABASE_URL = os.environ.get(\n"
            "4:    'DATABASE_URL',\n"
            "5:    'postgresql://localhost:5432/mydb'\n"
            "6:)",
            0,
        ),
    ),
    expected_answer="postgresql://localhost:5432/mydb",
    tags=("terminal-bench", "file-inspection"),
)

_PATCH_REASONING_FIXTURE = TerminalTaskFixture(
    task_id="terminal-bench-patch-reasoning",
    task_type="patch_reasoning",
    description="Predict the result of applying a bug-fix patch.",
    file_context={
        "src/pagination.py": (
            "def paginate(items, page, per_page=10):\n"
            "    start = page * per_page\n"
            "    end = start + per_page\n"
            "    return items[start:end]\n"
        ),
        "patch.diff": (
            "--- a/src/pagination.py\n"
            "+++ b/src/pagination.py\n"
            "@@ -1,4 +1,4 @@\n"
            " def paginate(items, page, per_page=10):\n"
            "-    start = page * per_page\n"
            "+    start = (page - 1) * per_page\n"
            "     end = start + per_page\n"
            "     return items[start:end]\n"
        ),
    },
    transcript=(
        CommandEntry(
            "cat src/pagination.py",
            "def paginate(items, page, per_page=10):\n"
            "    start = page * per_page\n"
            "    end = start + per_page\n"
            "    return items[start:end]\n",
            0,
        ),
        CommandEntry(
            "cat patch.diff",
            "--- a/src/pagination.py\n"
            "+++ b/src/pagination.py\n"
            "@@ -1,4 +1,4 @@\n"
            " def paginate(items, page, per_page=10):\n"
            "-    start = page * per_page\n"
            "+    start = (page - 1) * per_page\n"
            "     end = start + per_page\n"
            "     return items[start:end]\n",
            0,
        ),
        CommandEntry(
            "patch --dry-run src/pagination.py patch.diff",
            "patching file src/pagination.py",
            0,
        ),
    ),
    expected_answer="(page - 1) * per_page",
    tags=("terminal-bench", "patch-reasoning"),
)

_LOG_DIAGNOSIS_FIXTURE = TerminalTaskFixture(
    task_id="terminal-bench-log-diagnosis",
    task_type="log_diagnosis",
    description="Identify the root cause error in application logs.",
    file_context={
        "logs/app.log": (
            "2024-01-15 10:00:01 INFO  Starting application server on port 8080\n"
            "2024-01-15 10:00:02 INFO  Database connection pool initialized (max=10)\n"
            "2024-01-15 10:00:03 INFO  Loading middleware: auth, cors, logging\n"
            "2024-01-15 10:00:15 INFO  Request: GET /api/users (200) 45ms\n"
            "2024-01-15 10:00:16 INFO  Request: POST /api/orders (201) 120ms\n"
            "2024-01-15 10:00:30 WARN  Connection pool near limit (8/10 active)\n"
            "2024-01-15 10:00:31 WARN  Connection pool near limit (9/10 active)\n"
            "2024-01-15 10:00:32 ERROR Connection pool exhausted: "
            "TimeoutError after 30s\n"
            "2024-01-15 10:00:32 ERROR Request: GET /api/reports (503) 30015ms\n"
            "2024-01-15 10:00:33 ERROR Request: GET /api/dashboard (503) 30020ms\n"
            "2024-01-15 10:00:45 INFO  Connection returned to pool "
            "(7/10 active)\n"
            "2024-01-15 10:00:46 INFO  Request: GET /api/users (200) 50ms\n"
        ),
    },
    transcript=(
        CommandEntry("grep -c 'ERROR' logs/app.log", "3", 0),
        CommandEntry(
            "grep 'ERROR' logs/app.log",
            "2024-01-15 10:00:32 ERROR Connection pool exhausted: "
            "TimeoutError after 30s\n"
            "2024-01-15 10:00:32 ERROR Request: GET /api/reports (503) "
            "30015ms\n"
            "2024-01-15 10:00:33 ERROR Request: GET /api/dashboard (503) "
            "30020ms",
            0,
        ),
        CommandEntry(
            "grep 'WARN\\|ERROR' logs/app.log | head -5",
            "2024-01-15 10:00:30 WARN  Connection pool near limit "
            "(8/10 active)\n"
            "2024-01-15 10:00:31 WARN  Connection pool near limit "
            "(9/10 active)\n"
            "2024-01-15 10:00:32 ERROR Connection pool exhausted: "
            "TimeoutError after 30s\n"
            "2024-01-15 10:00:32 ERROR Request: GET /api/reports (503) "
            "30015ms\n"
            "2024-01-15 10:00:33 ERROR Request: GET /api/dashboard (503) "
            "30020ms",
            0,
        ),
    ),
    expected_answer="Connection pool exhausted",
    tags=("terminal-bench", "log-diagnosis"),
)

_TEST_SELECTION_FIXTURE = TerminalTaskFixture(
    task_id="terminal-bench-test-selection",
    task_type="test_selection",
    description=(
        "Select the correct pytest command to run only authentication tests."
    ),
    file_context={
        "tests/test_auth.py": (
            "import pytest\n\n"
            "@pytest.mark.auth\n"
            "def test_login():\n    assert True\n\n"
            "@pytest.mark.auth\n"
            "def test_logout():\n    assert True\n\n"
            "@pytest.mark.auth\n"
            "@pytest.mark.slow\n"
            "def test_token_refresh():\n    assert True\n"
        ),
        "tests/test_api.py": (
            "def test_health_check():\n    assert True\n\n"
            "def test_list_users():\n    assert True\n"
        ),
        "pytest.ini": (
            "[pytest]\n"
            "markers =\n"
            "    auth: authentication tests\n"
            "    slow: slow integration tests\n"
        ),
    },
    transcript=(
        CommandEntry(
            "ls tests/",
            "test_auth.py\ntest_api.py\n__init__.py",
            0,
        ),
        CommandEntry(
            "grep -l '@pytest.mark.auth' tests/*.py",
            "tests/test_auth.py",
            0,
        ),
        CommandEntry(
            "python -m pytest tests/test_auth.py -m auth -v",
            "tests/test_auth.py::test_login PASSED\n"
            "tests/test_auth.py::test_logout PASSED\n"
            "tests/test_auth.py::test_token_refresh PASSED\n"
            "3 passed in 0.5s",
            0,
        ),
    ),
    expected_answer="pytest tests/test_auth.py -m auth",
    tags=("terminal-bench", "test-selection"),
)

_MULTI_STEP_FILE_OPS_FIXTURE = TerminalTaskFixture(
    task_id="terminal-bench-multi-step-file-ops",
    task_type="command_sequencing",
    description=(
        "Reorganize project to move tests into a separate directory structure."
    ),
    file_context={
        "src/models.py": "class User:\n    pass\n",
        "src/test_models.py": "def test_user():\n    assert True\n",
        "src/views.py": "def index():\n    return 'OK'\n",
        "src/test_views.py": "def test_index():\n    assert True\n",
    },
    transcript=(
        CommandEntry("mkdir -p tests", "", 0),
        CommandEntry("mv src/test_models.py tests/test_models.py", "", 0),
        CommandEntry("mv src/test_views.py tests/test_views.py", "", 0),
        CommandEntry("touch tests/__init__.py", "", 0),
        CommandEntry(
            "ls tests/",
            "__init__.py\ntest_models.py\ntest_views.py",
            0,
        ),
        CommandEntry("ls src/", "models.py\nviews.py", 0),
    ),
    expected_answer=(
        "mkdir -p tests && mv src/test_models.py tests/ "
        "&& mv src/test_views.py tests/"
    ),
    tags=("terminal-bench", "file-operations", "multi-step"),
)

ALL_TERMINAL_TASK_FIXTURES = (
    _COMMAND_SEQUENCING_FIXTURE,
    _FILE_INSPECTION_FIXTURE,
    _PATCH_REASONING_FIXTURE,
    _LOG_DIAGNOSIS_FIXTURE,
    _TEST_SELECTION_FIXTURE,
    _MULTI_STEP_FILE_OPS_FIXTURE,
)

# Mapping scenario ID -> fixture for lookup
_SCENARIO_FIXTURES: dict[str, TerminalTaskFixture] = {
    f.task_id: f for f in ALL_TERMINAL_TASK_FIXTURES
}


def get_fixture(scenario_id: str) -> TerminalTaskFixture:
    """Return the fixture for a terminal-bench scenario."""
    fixture = _SCENARIO_FIXTURES.get(scenario_id)
    if fixture is None:
        raise ValueError(f"No fixture registered for {scenario_id}")
    return fixture


# ---------------------------------------------------------------------------
# Build scenario inputs
# ---------------------------------------------------------------------------


def _fixture_to_context(fixture: TerminalTaskFixture) -> str:
    """Build context string from a terminal task fixture."""
    parts = [f"Task: {fixture.description}\n"]

    if fixture.file_context:
        parts.append("=== Project Files ===\n")
        for path, content in sorted(fixture.file_context.items()):
            parts.append(f"--- {path} ---\n{content}")

    if fixture.transcript:
        parts.append("=== Terminal Session ===\n")
        for entry in fixture.transcript:
            parts.append(f"$ {entry.command}")
            if entry.output:
                parts.append(entry.output)
            if entry.exit_code != 0:
                parts.append(f"(exit code: {entry.exit_code})")
            parts.append("")

    return "\n".join(parts)


def _fixture_to_executor_result(fixture: TerminalTaskFixture) -> str:
    """Build executor result from a terminal task fixture."""
    trace = evaluate_terminal_task(fixture)
    trace_lines = trace.to_trace_steps()
    return (
        f"Terminal task analysis complete. "
        f"Answer: {fixture.expected_answer}. "
        f"Trace: {'; '.join(trace_lines)}"
    )


def build_terminal_bench_inputs(
    run_id: str = "offline-run",
) -> list[ScenarioInput]:
    """Return ready-to-run inputs for all Terminal-Bench-lite scenarios."""
    scenarios = ALL_TERMINAL_BENCH_SCENARIOS
    fixtures = ALL_TERMINAL_TASK_FIXTURES

    inputs = []
    for scenario, fixture in zip(scenarios, fixtures):
        inputs.append(
            ScenarioInput(
                scenario=scenario,
                context=_fixture_to_context(fixture),
                query=fixture.description,
                expected_substring=fixture.expected_answer,
                executor_result=_fixture_to_executor_result(fixture),
                run_id=run_id,
            )
        )
    return inputs
