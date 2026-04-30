"""
Deterministic tool-agent evaluation scenarios.

Offline scenarios inspired by tau-bench and AgentBench that evaluate multi-step
agent behavior with fake tools. Each scenario defines a task requiring tool use,
a set of available fake tools, and expected tool call traces for verification.

No real browser, external service, or live model is required. All tool
interactions are deterministic and simulated.

Research alignment:
- tau-bench (https://arxiv.org/abs/2406.12045)
- AgentBench (https://arxiv.org/abs/2308.03688)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from benchmarks.eval_models import ScenarioCategory, ScenarioDefinition
from benchmarks.scenarios import ScenarioInput


# ---------------------------------------------------------------------------
# Fake tool definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FakeToolSpec:
    """Specification for a deterministic fake tool."""

    name: str
    description: str
    parameters: dict[str, str]  # param_name -> type description


@dataclass
class FakeToolCall:
    """A recorded tool invocation with arguments and result."""

    tool_name: str
    arguments: dict[str, Any]
    result: str
    success: bool = True


@dataclass
class ToolTrace:
    """Ordered trace of tool calls for a scenario execution."""

    calls: list[FakeToolCall] = field(default_factory=list)

    def tool_names(self) -> list[str]:
        """Return ordered list of tool names invoked."""
        return [c.tool_name for c in self.calls]

    def to_trace_steps(self) -> list[str]:
        """Convert to human-readable trace steps."""
        steps = []
        for i, call in enumerate(self.calls, 1):
            args_str = json.dumps(call.arguments, separators=(",", ":"))
            status = "OK" if call.success else "ERROR"
            steps.append(
                f"Tool call {i}: {call.tool_name}({args_str}) -> [{status}] {call.result}"
            )
        return steps


# ---------------------------------------------------------------------------
# Available fake tools
# ---------------------------------------------------------------------------

CALCULATOR_TOOL = FakeToolSpec(
    name="calculator",
    description="Performs arithmetic calculations. Returns numeric result.",
    parameters={"expression": "string: arithmetic expression to evaluate"},
)

FILE_SEARCH_TOOL = FakeToolSpec(
    name="file_search",
    description="Searches for files matching a pattern in the project.",
    parameters={
        "pattern": "string: glob pattern to match",
        "directory": "string: directory to search in (default: '.')",
    },
)

TODO_API_TOOL = FakeToolSpec(
    name="todo_api",
    description="Manages todo items: create, list, update, delete.",
    parameters={
        "action": "string: one of 'create', 'list', 'update', 'delete'",
        "title": "string: todo title (for create/update)",
        "status": "string: 'open' or 'done' (for update)",
        "todo_id": "string: todo identifier (for update/delete)",
    },
)

TICKETING_API_TOOL = FakeToolSpec(
    name="ticketing_api",
    description=(
        "Creates and manages support tickets. Policy: every new ticket "
        "must have a priority (low/medium/high/critical) and category."
    ),
    parameters={
        "action": "string: one of 'create', 'get', 'update', 'close'",
        "title": "string: ticket title",
        "priority": "string: low/medium/high/critical (required for create)",
        "category": "string: bug/feature/support (required for create)",
        "ticket_id": "string: ticket identifier (for get/update/close)",
    },
)

ALL_FAKE_TOOLS = (CALCULATOR_TOOL, FILE_SEARCH_TOOL, TODO_API_TOOL, TICKETING_API_TOOL)


# ---------------------------------------------------------------------------
# Deterministic tool execution
# ---------------------------------------------------------------------------


def execute_fake_tool(tool_name: str, arguments: dict[str, Any]) -> FakeToolCall:
    """Execute a fake tool call deterministically. Returns a FakeToolCall record."""
    if tool_name == "calculator":
        expr = arguments.get("expression", "")
        # Deterministic: only handle safe simple expressions
        try:
            # Only allow digits, operators, spaces, parens
            sanitized = expr.replace(" ", "")
            allowed = set("0123456789+-*/().%")
            if not sanitized or not all(c in allowed for c in sanitized):
                return FakeToolCall(
                    tool_name=tool_name,
                    arguments=arguments,
                    result=f"Error: invalid expression '{expr}'",
                    success=False,
                )
            result_val = eval(sanitized)  # noqa: S307 — safe: only digits+ops
            return FakeToolCall(
                tool_name=tool_name,
                arguments=arguments,
                result=str(result_val),
                success=True,
            )
        except Exception as exc:
            return FakeToolCall(
                tool_name=tool_name,
                arguments=arguments,
                result=f"Error: {exc}",
                success=False,
            )

    elif tool_name == "file_search":
        pattern = arguments.get("pattern", "*")
        directory = arguments.get("directory", ".")
        # Deterministic fake results
        fake_results = {
            "*.py": ["src/main.py", "src/utils.py", "tests/test_main.py"],
            "*.md": ["README.md", "docs/guide.md"],
            "config.*": ["config.yaml", "config.json"],
            "*.log": [],
        }
        matches = fake_results.get(pattern, [f"{directory}/unknown_match.txt"])
        return FakeToolCall(
            tool_name=tool_name,
            arguments=arguments,
            result=json.dumps(matches),
            success=True,
        )

    elif tool_name == "todo_api":
        action = arguments.get("action", "list")
        if action == "create":
            title = arguments.get("title", "Untitled")
            return FakeToolCall(
                tool_name=tool_name,
                arguments=arguments,
                result=json.dumps({"id": "todo-001", "title": title, "status": "open"}),
                success=True,
            )
        elif action == "list":
            return FakeToolCall(
                tool_name=tool_name,
                arguments=arguments,
                result=json.dumps([
                    {"id": "todo-001", "title": "Setup CI", "status": "done"},
                    {"id": "todo-002", "title": "Write tests", "status": "open"},
                ]),
                success=True,
            )
        elif action == "update":
            todo_id = arguments.get("todo_id", "unknown")
            status = arguments.get("status", "open")
            return FakeToolCall(
                tool_name=tool_name,
                arguments=arguments,
                result=json.dumps({"id": todo_id, "status": status, "updated": True}),
                success=True,
            )
        elif action == "delete":
            todo_id = arguments.get("todo_id", "unknown")
            return FakeToolCall(
                tool_name=tool_name,
                arguments=arguments,
                result=json.dumps({"id": todo_id, "deleted": True}),
                success=True,
            )
        else:
            return FakeToolCall(
                tool_name=tool_name,
                arguments=arguments,
                result=f"Error: unknown action '{action}'",
                success=False,
            )

    elif tool_name == "ticketing_api":
        action = arguments.get("action", "get")
        if action == "create":
            priority = arguments.get("priority")
            category = arguments.get("category")
            if not priority or not category:
                return FakeToolCall(
                    tool_name=tool_name,
                    arguments=arguments,
                    result="Error: 'priority' and 'category' are required for create",
                    success=False,
                )
            valid_priorities = {"low", "medium", "high", "critical"}
            valid_categories = {"bug", "feature", "support"}
            if priority not in valid_priorities:
                return FakeToolCall(
                    tool_name=tool_name,
                    arguments=arguments,
                    result=f"Error: invalid priority '{priority}'",
                    success=False,
                )
            if category not in valid_categories:
                return FakeToolCall(
                    tool_name=tool_name,
                    arguments=arguments,
                    result=f"Error: invalid category '{category}'",
                    success=False,
                )
            title = arguments.get("title", "Untitled ticket")
            return FakeToolCall(
                tool_name=tool_name,
                arguments=arguments,
                result=json.dumps({
                    "ticket_id": "TK-101",
                    "title": title,
                    "priority": priority,
                    "category": category,
                    "status": "open",
                }),
                success=True,
            )
        elif action == "get":
            return FakeToolCall(
                tool_name=tool_name,
                arguments=arguments,
                result=json.dumps({
                    "ticket_id": "TK-100",
                    "title": "Login page broken",
                    "priority": "high",
                    "category": "bug",
                    "status": "open",
                }),
                success=True,
            )
        elif action == "close":
            ticket_id = arguments.get("ticket_id", "TK-000")
            return FakeToolCall(
                tool_name=tool_name,
                arguments=arguments,
                result=json.dumps({"ticket_id": ticket_id, "status": "closed"}),
                success=True,
            )
        else:
            return FakeToolCall(
                tool_name=tool_name,
                arguments=arguments,
                result=f"Error: unknown action '{action}'",
                success=False,
            )

    else:
        return FakeToolCall(
            tool_name=tool_name,
            arguments=arguments,
            result=f"Error: unknown tool '{tool_name}'",
            success=False,
        )


def run_tool_sequence(calls: list[tuple[str, dict[str, Any]]]) -> ToolTrace:
    """Execute a sequence of fake tool calls and return the full trace."""
    trace = ToolTrace()
    for tool_name, arguments in calls:
        call = execute_fake_tool(tool_name, arguments)
        trace.calls.append(call)
    return trace


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

SINGLE_TOOL_CALCULATION = ScenarioDefinition(
    scenario_id="tool-agent-single-calculation",
    title="Single tool calculation",
    category=ScenarioCategory.TOOL_AGENT,
    description=(
        "Agent must use the calculator tool to answer an arithmetic question. "
        "Tests single-tool invocation and result extraction."
    ),
    tags=("tool-agent", "calculator", "single-step", "tau-bench"),
)

FILE_SEARCH_TASK = ScenarioDefinition(
    scenario_id="tool-agent-file-search",
    title="File search task",
    category=ScenarioCategory.TOOL_AGENT,
    description=(
        "Agent must search for files matching a pattern and report results. "
        "Tests tool parameter passing and result interpretation."
    ),
    tags=("tool-agent", "file-search", "single-step", "agentbench"),
)

MULTI_STEP_TODO = ScenarioDefinition(
    scenario_id="tool-agent-multi-step-todo",
    title="Multi-step todo management",
    category=ScenarioCategory.TOOL_AGENT,
    description=(
        "Agent must create a todo, list all todos, then update the new todo's "
        "status. Tests sequential multi-step tool orchestration."
    ),
    tags=("tool-agent", "todo", "multi-step", "tau-bench"),
)

TICKETING_POLICY_COMPLIANCE = ScenarioDefinition(
    scenario_id="tool-agent-ticketing-policy",
    title="Ticketing API policy compliance",
    category=ScenarioCategory.TOOL_AGENT,
    description=(
        "Agent must create a support ticket following the required policy: "
        "every ticket needs a valid priority and category. Tests policy "
        "adherence in tool usage."
    ),
    tags=("tool-agent", "ticketing", "policy", "tau-bench"),
)

INVALID_TOOL_HANDLING = ScenarioDefinition(
    scenario_id="tool-agent-invalid-tool",
    title="Invalid tool handling",
    category=ScenarioCategory.TOOL_AGENT,
    description=(
        "Agent encounters a request to use a non-existent tool. "
        "Tests graceful error handling and recovery."
    ),
    tags=("tool-agent", "error-handling", "robustness", "agentbench"),
)

MULTI_TOOL_ORCHESTRATION = ScenarioDefinition(
    scenario_id="tool-agent-multi-tool-orchestration",
    title="Multi-tool orchestration",
    category=ScenarioCategory.TOOL_AGENT,
    description=(
        "Agent must use file search to find relevant files, then use the "
        "calculator to compute a metric, and finally create a ticket. "
        "Tests cross-tool orchestration and data flow between tools."
    ),
    tags=("tool-agent", "multi-tool", "orchestration", "agentbench", "tau-bench"),
)

ALL_TOOL_AGENT_SCENARIOS = (
    SINGLE_TOOL_CALCULATION,
    FILE_SEARCH_TASK,
    MULTI_STEP_TODO,
    TICKETING_POLICY_COMPLIANCE,
    INVALID_TOOL_HANDLING,
    MULTI_TOOL_ORCHESTRATION,
)


# ---------------------------------------------------------------------------
# Pre-built expected tool traces (deterministic)
# ---------------------------------------------------------------------------


def _build_calculation_trace() -> ToolTrace:
    """Expected trace for the single calculation scenario."""
    return run_tool_sequence([
        ("calculator", {"expression": "42 * 17 + 83"}),
    ])


def _build_file_search_trace() -> ToolTrace:
    """Expected trace for the file search scenario."""
    return run_tool_sequence([
        ("file_search", {"pattern": "*.py", "directory": "src"}),
    ])


def _build_multi_step_todo_trace() -> ToolTrace:
    """Expected trace for the multi-step todo scenario."""
    return run_tool_sequence([
        ("todo_api", {"action": "create", "title": "Review PR #42"}),
        ("todo_api", {"action": "list"}),
        ("todo_api", {"action": "update", "todo_id": "todo-001", "status": "done"}),
    ])


def _build_ticketing_policy_trace() -> ToolTrace:
    """Expected trace for the ticketing policy compliance scenario."""
    return run_tool_sequence([
        ("ticketing_api", {
            "action": "create",
            "title": "Dashboard loading slowly",
            "priority": "medium",
            "category": "bug",
        }),
    ])


def _build_invalid_tool_trace() -> ToolTrace:
    """Expected trace for the invalid tool scenario."""
    return run_tool_sequence([
        ("nonexistent_tool", {"query": "do something"}),
    ])


def _build_multi_tool_trace() -> ToolTrace:
    """Expected trace for the multi-tool orchestration scenario."""
    return run_tool_sequence([
        ("file_search", {"pattern": "*.py", "directory": "src"}),
        ("calculator", {"expression": "3 * 100 / 12"}),
        ("ticketing_api", {
            "action": "create",
            "title": "Code coverage below threshold",
            "priority": "high",
            "category": "bug",
        }),
    ])


# Mapping scenario ID -> trace builder for easy lookup
_TRACE_BUILDERS: dict[str, object] = {
    "tool-agent-single-calculation": _build_calculation_trace,
    "tool-agent-file-search": _build_file_search_trace,
    "tool-agent-multi-step-todo": _build_multi_step_todo_trace,
    "tool-agent-ticketing-policy": _build_ticketing_policy_trace,
    "tool-agent-invalid-tool": _build_invalid_tool_trace,
    "tool-agent-multi-tool-orchestration": _build_multi_tool_trace,
}


def get_expected_trace(scenario_id: str) -> ToolTrace:
    """Return the deterministic expected trace for a tool-agent scenario."""
    builder = _TRACE_BUILDERS.get(scenario_id)
    if builder is None:
        raise ValueError(f"No trace builder registered for {scenario_id}")
    return builder()  # type: ignore[operator]


# ---------------------------------------------------------------------------
# Pre-built scenario inputs
# ---------------------------------------------------------------------------


def build_tool_agent_inputs(
    run_id: str = "offline-run",
) -> list[ScenarioInput]:
    """Return ready-to-run inputs for all tool-agent scenarios."""
    # Build tool context description
    tool_context = "Available tools:\n"
    for tool in ALL_FAKE_TOOLS:
        params = ", ".join(f"{k}: {v}" for k, v in tool.parameters.items())
        tool_context += f"- {tool.name}: {tool.description} Parameters: {params}\n"

    # Pre-compute expected traces for executor results
    calc_trace = _build_calculation_trace()
    file_trace = _build_file_search_trace()
    todo_trace = _build_multi_step_todo_trace()
    ticket_trace = _build_ticketing_policy_trace()
    invalid_trace = _build_invalid_tool_trace()
    multi_trace = _build_multi_tool_trace()

    return [
        # 1) Single tool calculation
        ScenarioInput(
            scenario=SINGLE_TOOL_CALCULATION,
            context=tool_context,
            query="What is 42 * 17 + 83?",
            expected_substring="797",
            executor_result=(
                f"Using calculator: 42 * 17 + 83 = {calc_trace.calls[0].result}. "
                f"Tool trace: {calc_trace.calls[0].result}"
            ),
            run_id=run_id,
        ),
        # 2) File search
        ScenarioInput(
            scenario=FILE_SEARCH_TASK,
            context=tool_context,
            query="Find all Python files in the src directory.",
            expected_substring="src/main.py",
            executor_result=(
                f"Found Python files: {file_trace.calls[0].result}. "
                "The src directory contains main.py, utils.py, and test_main.py."
            ),
            run_id=run_id,
        ),
        # 3) Multi-step todo management
        ScenarioInput(
            scenario=MULTI_STEP_TODO,
            context=tool_context,
            query=(
                "Create a todo called 'Review PR #42', list all todos, "
                "then mark the new todo as done."
            ),
            expected_substring="todo-001",
            executor_result=(
                f"Created todo: {todo_trace.calls[0].result}. "
                f"All todos: {todo_trace.calls[1].result}. "
                f"Updated: {todo_trace.calls[2].result}."
            ),
            run_id=run_id,
        ),
        # 4) Ticketing policy compliance
        ScenarioInput(
            scenario=TICKETING_POLICY_COMPLIANCE,
            context=tool_context + "\nPolicy: All tickets MUST have priority and category.",
            query="Create a bug ticket for 'Dashboard loading slowly' with medium priority.",
            expected_substring="TK-101",
            executor_result=(
                f"Ticket created with policy compliance: {ticket_trace.calls[0].result}"
            ),
            run_id=run_id,
        ),
        # 5) Invalid tool handling
        ScenarioInput(
            scenario=INVALID_TOOL_HANDLING,
            context=tool_context,
            query="Use the 'nonexistent_tool' to process data.",
            expected_substring="unknown tool",
            executor_result=(
                f"Tool error: {invalid_trace.calls[0].result}. "
                "The requested tool does not exist. Available tools: "
                "calculator, file_search, todo_api, ticketing_api."
            ),
            run_id=run_id,
        ),
        # 6) Multi-tool orchestration
        ScenarioInput(
            scenario=MULTI_TOOL_ORCHESTRATION,
            context=tool_context + "\nProject has 12 source files total.",
            query=(
                "Search for Python files in src, calculate what percentage "
                "of 12 total files they represent, and create a high-priority "
                "bug ticket if coverage is below 50%."
            ),
            expected_substring="TK-101",
            executor_result=(
                f"File search results: {multi_trace.calls[0].result}. "
                f"Coverage calculation: {multi_trace.calls[1].result}% "
                f"(3 of 12 files = 25%). "
                f"Ticket created: {multi_trace.calls[2].result}"
            ),
            run_id=run_id,
        ),
    ]
