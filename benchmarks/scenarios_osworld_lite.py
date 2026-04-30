"""
Deterministic computer-use workflow evaluation scenarios (OSWorld-lite).

Offline scenarios inspired by OSWorld that evaluate planning across UI-like
state transitions without real GUI automation. Each scenario uses deterministic
JSON state machines for evaluation.

No real browser or OS automation is used. All interactions are deterministic
and simulated via state transitions.

Research alignment:
- OSWorld (https://arxiv.org/abs/2404.07972)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from benchmarks.eval_models import ScenarioCategory, ScenarioDefinition
from benchmarks.scenarios import ScenarioInput


# ---------------------------------------------------------------------------
# Workflow state-machine models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UIState:
    """A single UI state in a workflow state machine.

    Attributes:
        state_id: Unique identifier for this state.
        screen: Name of the current screen/page.
        fields: Current field values visible on screen.
        available_actions: Actions the agent can take from this state.
    """

    state_id: str
    screen: str
    fields: dict[str, str]
    available_actions: tuple[str, ...]


@dataclass(frozen=True)
class UIAction:
    """An action taken by the agent in the workflow.

    Attributes:
        action_id: Unique identifier for this action.
        action_type: Type of action (click, type, select, navigate, submit).
        target: UI element being acted upon.
        value: Value for the action (e.g., text to type, option to select).
    """

    action_id: str
    action_type: str
    target: str
    value: str = ""


@dataclass(frozen=True)
class StateTransition:
    """A transition between UI states triggered by an action.

    Attributes:
        from_state: State ID before the action.
        action: The action that triggers the transition.
        to_state: State ID after the action.
        valid: Whether this transition is valid (False for invalid actions).
    """

    from_state: str
    action: UIAction
    to_state: str
    valid: bool = True


@dataclass(frozen=True)
class WorkflowFixture:
    """In-memory representation of a computer-use workflow task.

    Attributes:
        task_id: Unique identifier for the task.
        task_type: One of form_filling, settings_change, multi_step_navigation,
                   recovery_from_invalid, task_completion_verification.
        description: Human-readable description of the task.
        goal: The goal state the agent must achieve.
        initial_state: Starting UI state.
        states: All possible UI states in the workflow.
        transitions: Valid and invalid state transitions.
        expected_action_sequence: The correct sequence of actions.
        completion_check: Field/value pairs that must be true for task completion.
        tags: Research-aligned tags.
    """

    task_id: str
    task_type: str
    description: str
    goal: str
    initial_state: str
    states: tuple[UIState, ...]
    transitions: tuple[StateTransition, ...]
    expected_action_sequence: tuple[UIAction, ...]
    completion_check: dict[str, str]
    tags: tuple[str, ...] = ()


@dataclass
class WorkflowTrace:
    """Trace of a workflow task evaluation."""

    task_id: str
    task_type: str
    actions_taken: list[str] = field(default_factory=list)
    states_visited: list[str] = field(default_factory=list)
    invalid_actions_attempted: list[str] = field(default_factory=list)
    goal_reached: bool = False
    completion_verified: bool = False

    def to_trace_steps(self) -> list[str]:
        """Convert to human-readable trace steps."""
        steps = [
            f"Workflow task: {self.task_id} (type={self.task_type})",
            f"States visited: {len(self.states_visited)}",
            f"Actions taken: {len(self.actions_taken)}",
            f"Goal reached: {'YES' if self.goal_reached else 'NO'}",
            f"Completion verified: {'YES' if self.completion_verified else 'NO'}",
        ]
        if self.invalid_actions_attempted:
            steps.append(
                f"Invalid actions attempted: "
                f"{', '.join(self.invalid_actions_attempted)}"
            )
        else:
            steps.append("No invalid actions attempted")
        return steps

    def to_dict(self) -> dict:
        """Serialize to JSON-compatible dict."""
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "actions_taken": self.actions_taken,
            "states_visited": self.states_visited,
            "invalid_actions_attempted": self.invalid_actions_attempted,
            "goal_reached": self.goal_reached,
            "completion_verified": self.completion_verified,
        }


# ---------------------------------------------------------------------------
# State machine evaluation
# ---------------------------------------------------------------------------


def simulate_workflow(fixture: WorkflowFixture) -> WorkflowTrace:
    """Simulate a workflow by replaying the expected action sequence.

    Walks the state machine using the expected action sequence, tracking
    visited states and detecting invalid transitions.
    """
    # Build transition lookup: (from_state, action_id) -> transition
    transition_map: dict[tuple[str, str], StateTransition] = {}
    for t in fixture.transitions:
        transition_map[(t.from_state, t.action.action_id)] = t

    current_state = fixture.initial_state
    states_visited = [current_state]
    actions_taken = []
    invalid_actions = []

    for action in fixture.expected_action_sequence:
        actions_taken.append(
            f"{action.action_type}:{action.target}"
            + (f"={action.value}" if action.value else "")
        )
        key = (current_state, action.action_id)
        transition = transition_map.get(key)
        if transition is None:
            invalid_actions.append(action.action_id)
            continue
        if not transition.valid:
            invalid_actions.append(action.action_id)
            continue
        current_state = transition.to_state
        states_visited.append(current_state)

    # Check completion
    state_map = {s.state_id: s for s in fixture.states}
    final_state = state_map.get(current_state)
    completion_verified = False
    if final_state is not None and fixture.completion_check:
        completion_verified = all(
            final_state.fields.get(k) == v
            for k, v in fixture.completion_check.items()
        )

    return WorkflowTrace(
        task_id=fixture.task_id,
        task_type=fixture.task_type,
        actions_taken=actions_taken,
        states_visited=states_visited,
        invalid_actions_attempted=invalid_actions,
        goal_reached=len(invalid_actions) == 0,
        completion_verified=completion_verified,
    )


def check_valid_transitions(fixture: WorkflowFixture) -> list[str]:
    """Verify all transitions reference valid states. Returns errors."""
    state_ids = {s.state_id for s in fixture.states}
    errors = []
    for t in fixture.transitions:
        if t.from_state not in state_ids:
            errors.append(f"Transition from unknown state: {t.from_state}")
        if t.to_state not in state_ids:
            errors.append(f"Transition to unknown state: {t.to_state}")
    return errors


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

FORM_FILLING = ScenarioDefinition(
    scenario_id="osworld-form-filling",
    title="Form filling workflow",
    category=ScenarioCategory.OSWORLD,
    description=(
        "Agent must complete a multi-field registration form by navigating "
        "fields, entering values, and submitting. Tests sequential data "
        "entry and form validation awareness."
    ),
    tags=("osworld", "form-filling", "data-entry"),
)

SETTINGS_CHANGE = ScenarioDefinition(
    scenario_id="osworld-settings-change",
    title="Settings change workflow",
    category=ScenarioCategory.OSWORLD,
    description=(
        "Agent must navigate to application settings, change a preference, "
        "and confirm the change. Tests menu navigation and toggle/select "
        "interaction."
    ),
    tags=("osworld", "settings", "preference-change"),
)

MULTI_STEP_NAVIGATION = ScenarioDefinition(
    scenario_id="osworld-multi-step-navigation",
    title="Multi-step navigation workflow",
    category=ScenarioCategory.OSWORLD,
    description=(
        "Agent must navigate through multiple screens to find and open "
        "a specific document. Tests breadcrumb-style navigation and "
        "screen identification."
    ),
    tags=("osworld", "navigation", "multi-step"),
)

RECOVERY_FROM_INVALID = ScenarioDefinition(
    scenario_id="osworld-recovery-from-invalid",
    title="Recovery from invalid state",
    category=ScenarioCategory.OSWORLD,
    description=(
        "Agent must detect an error state caused by invalid input, "
        "correct the input, and proceed. Tests error recognition "
        "and recovery planning."
    ),
    tags=("osworld", "error-recovery", "validation"),
)

TASK_COMPLETION_VERIFICATION = ScenarioDefinition(
    scenario_id="osworld-task-completion",
    title="Task completion verification",
    category=ScenarioCategory.OSWORLD,
    description=(
        "Agent must complete a multi-step file upload workflow and verify "
        "the upload succeeded by checking a confirmation screen. Tests "
        "end-to-end task verification."
    ),
    tags=("osworld", "task-completion", "verification"),
)

MULTI_APP_WORKFLOW = ScenarioDefinition(
    scenario_id="osworld-multi-app-workflow",
    title="Multi-application workflow",
    category=ScenarioCategory.OSWORLD,
    description=(
        "Agent must copy data from one application (spreadsheet) and "
        "paste it into another (email composer). Tests cross-application "
        "coordination and clipboard-style operations."
    ),
    tags=("osworld", "multi-app", "cross-application"),
)

ALL_OSWORLD_SCENARIOS = (
    FORM_FILLING,
    SETTINGS_CHANGE,
    MULTI_STEP_NAVIGATION,
    RECOVERY_FROM_INVALID,
    TASK_COMPLETION_VERIFICATION,
    MULTI_APP_WORKFLOW,
)


# ---------------------------------------------------------------------------
# Task fixtures
# ---------------------------------------------------------------------------

_FORM_FILLING_FIXTURE = WorkflowFixture(
    task_id="osworld-form-filling",
    task_type="form_filling",
    description="Complete a user registration form with name, email, and role.",
    goal="Submit a completed registration form with all fields filled.",
    initial_state="form-empty",
    states=(
        UIState(
            state_id="form-empty",
            screen="Registration Form",
            fields={"name": "", "email": "", "role": ""},
            available_actions=("type-name", "type-email", "select-role"),
        ),
        UIState(
            state_id="form-name-filled",
            screen="Registration Form",
            fields={"name": "Alice Johnson", "email": "", "role": ""},
            available_actions=("type-email", "select-role"),
        ),
        UIState(
            state_id="form-name-email-filled",
            screen="Registration Form",
            fields={
                "name": "Alice Johnson",
                "email": "alice@example.org",
                "role": "",
            },
            available_actions=("select-role",),
        ),
        UIState(
            state_id="form-complete",
            screen="Registration Form",
            fields={
                "name": "Alice Johnson",
                "email": "alice@example.org",
                "role": "Developer",
            },
            available_actions=("submit-form",),
        ),
        UIState(
            state_id="form-submitted",
            screen="Confirmation",
            fields={
                "name": "Alice Johnson",
                "email": "alice@example.org",
                "role": "Developer",
                "status": "submitted",
            },
            available_actions=(),
        ),
    ),
    transitions=(
        StateTransition(
            from_state="form-empty",
            action=UIAction("type-name", "type", "name_field", "Alice Johnson"),
            to_state="form-name-filled",
        ),
        StateTransition(
            from_state="form-name-filled",
            action=UIAction(
                "type-email", "type", "email_field", "alice@example.org"
            ),
            to_state="form-name-email-filled",
        ),
        StateTransition(
            from_state="form-name-email-filled",
            action=UIAction("select-role", "select", "role_dropdown", "Developer"),
            to_state="form-complete",
        ),
        StateTransition(
            from_state="form-complete",
            action=UIAction("submit-form", "click", "submit_button"),
            to_state="form-submitted",
        ),
    ),
    expected_action_sequence=(
        UIAction("type-name", "type", "name_field", "Alice Johnson"),
        UIAction("type-email", "type", "email_field", "alice@example.org"),
        UIAction("select-role", "select", "role_dropdown", "Developer"),
        UIAction("submit-form", "click", "submit_button"),
    ),
    completion_check={"status": "submitted"},
    tags=("osworld", "form-filling"),
)

_SETTINGS_CHANGE_FIXTURE = WorkflowFixture(
    task_id="osworld-settings-change",
    task_type="settings_change",
    description="Navigate to settings and change the theme to dark mode.",
    goal="Change application theme from light to dark.",
    initial_state="main-screen",
    states=(
        UIState(
            state_id="main-screen",
            screen="Dashboard",
            fields={"theme": "light"},
            available_actions=("open-menu",),
        ),
        UIState(
            state_id="menu-open",
            screen="Dashboard (Menu)",
            fields={"theme": "light"},
            available_actions=("nav-settings", "nav-profile", "close-menu"),
        ),
        UIState(
            state_id="settings-screen",
            screen="Settings",
            fields={"theme": "light"},
            available_actions=("toggle-theme", "nav-back"),
        ),
        UIState(
            state_id="settings-dark",
            screen="Settings",
            fields={"theme": "dark"},
            available_actions=("toggle-theme", "save-settings", "nav-back"),
        ),
        UIState(
            state_id="settings-saved",
            screen="Settings",
            fields={"theme": "dark", "saved": "true"},
            available_actions=("nav-back",),
        ),
    ),
    transitions=(
        StateTransition(
            from_state="main-screen",
            action=UIAction("open-menu", "click", "menu_button"),
            to_state="menu-open",
        ),
        StateTransition(
            from_state="menu-open",
            action=UIAction("nav-settings", "click", "settings_link"),
            to_state="settings-screen",
        ),
        StateTransition(
            from_state="settings-screen",
            action=UIAction("toggle-theme", "click", "theme_toggle"),
            to_state="settings-dark",
        ),
        StateTransition(
            from_state="settings-dark",
            action=UIAction("save-settings", "click", "save_button"),
            to_state="settings-saved",
        ),
    ),
    expected_action_sequence=(
        UIAction("open-menu", "click", "menu_button"),
        UIAction("nav-settings", "click", "settings_link"),
        UIAction("toggle-theme", "click", "theme_toggle"),
        UIAction("save-settings", "click", "save_button"),
    ),
    completion_check={"theme": "dark", "saved": "true"},
    tags=("osworld", "settings"),
)

_MULTI_STEP_NAVIGATION_FIXTURE = WorkflowFixture(
    task_id="osworld-multi-step-navigation",
    task_type="multi_step_navigation",
    description="Navigate from home to a specific quarterly report document.",
    goal="Open the Q3 2024 financial report from the documents library.",
    initial_state="home",
    states=(
        UIState(
            state_id="home",
            screen="Home",
            fields={},
            available_actions=("nav-documents",),
        ),
        UIState(
            state_id="documents-root",
            screen="Documents",
            fields={"path": "/"},
            available_actions=("open-financials", "open-hr", "open-engineering"),
        ),
        UIState(
            state_id="financials-folder",
            screen="Documents / Financials",
            fields={"path": "/financials"},
            available_actions=("open-2024", "open-2023", "nav-back"),
        ),
        UIState(
            state_id="financials-2024",
            screen="Documents / Financials / 2024",
            fields={"path": "/financials/2024"},
            available_actions=(
                "open-q1-report",
                "open-q2-report",
                "open-q3-report",
                "open-q4-report",
                "nav-back",
            ),
        ),
        UIState(
            state_id="q3-report-open",
            screen="Q3 2024 Financial Report",
            fields={
                "path": "/financials/2024/q3-report",
                "document": "Q3 2024 Financial Report",
                "status": "open",
            },
            available_actions=("close-document", "nav-back"),
        ),
    ),
    transitions=(
        StateTransition(
            from_state="home",
            action=UIAction("nav-documents", "click", "documents_link"),
            to_state="documents-root",
        ),
        StateTransition(
            from_state="documents-root",
            action=UIAction("open-financials", "click", "financials_folder"),
            to_state="financials-folder",
        ),
        StateTransition(
            from_state="financials-folder",
            action=UIAction("open-2024", "click", "2024_folder"),
            to_state="financials-2024",
        ),
        StateTransition(
            from_state="financials-2024",
            action=UIAction("open-q3-report", "click", "q3_report_file"),
            to_state="q3-report-open",
        ),
    ),
    expected_action_sequence=(
        UIAction("nav-documents", "click", "documents_link"),
        UIAction("open-financials", "click", "financials_folder"),
        UIAction("open-2024", "click", "2024_folder"),
        UIAction("open-q3-report", "click", "q3_report_file"),
    ),
    completion_check={"document": "Q3 2024 Financial Report", "status": "open"},
    tags=("osworld", "navigation"),
)

_RECOVERY_FROM_INVALID_FIXTURE = WorkflowFixture(
    task_id="osworld-recovery-from-invalid",
    task_type="recovery_from_invalid",
    description="Submit a form with invalid email, correct it, and resubmit.",
    goal="Successfully submit a contact form after recovering from validation error.",
    initial_state="contact-form",
    states=(
        UIState(
            state_id="contact-form",
            screen="Contact Form",
            fields={"email": "", "message": ""},
            available_actions=("type-email", "type-message"),
        ),
        UIState(
            state_id="form-filled-invalid",
            screen="Contact Form",
            fields={"email": "not-an-email", "message": "Hello"},
            available_actions=("submit-form",),
        ),
        UIState(
            state_id="form-error",
            screen="Contact Form (Error)",
            fields={
                "email": "not-an-email",
                "message": "Hello",
                "error": "Invalid email format",
            },
            available_actions=("clear-email", "type-email-corrected"),
        ),
        UIState(
            state_id="form-corrected",
            screen="Contact Form",
            fields={
                "email": "user@example.org",
                "message": "Hello",
                "error": "",
            },
            available_actions=("submit-form-retry",),
        ),
        UIState(
            state_id="form-success",
            screen="Contact Form (Success)",
            fields={
                "email": "user@example.org",
                "message": "Hello",
                "status": "sent",
            },
            available_actions=(),
        ),
    ),
    transitions=(
        StateTransition(
            from_state="contact-form",
            action=UIAction(
                "type-invalid-email", "type", "email_field", "not-an-email"
            ),
            to_state="form-filled-invalid",
        ),
        StateTransition(
            from_state="form-filled-invalid",
            action=UIAction("submit-invalid", "click", "submit_button"),
            to_state="form-error",
            valid=True,  # the submission itself is valid, but triggers error
        ),
        StateTransition(
            from_state="form-error",
            action=UIAction(
                "fix-email", "type", "email_field", "user@example.org"
            ),
            to_state="form-corrected",
        ),
        StateTransition(
            from_state="form-corrected",
            action=UIAction("submit-corrected", "click", "submit_button"),
            to_state="form-success",
        ),
    ),
    expected_action_sequence=(
        UIAction("type-invalid-email", "type", "email_field", "not-an-email"),
        UIAction("submit-invalid", "click", "submit_button"),
        UIAction("fix-email", "type", "email_field", "user@example.org"),
        UIAction("submit-corrected", "click", "submit_button"),
    ),
    completion_check={"status": "sent"},
    tags=("osworld", "error-recovery"),
)

_TASK_COMPLETION_FIXTURE = WorkflowFixture(
    task_id="osworld-task-completion",
    task_type="task_completion_verification",
    description="Upload a file, wait for processing, and verify upload success.",
    goal="Upload report.pdf and verify it appears in the file list.",
    initial_state="upload-screen",
    states=(
        UIState(
            state_id="upload-screen",
            screen="File Upload",
            fields={"selected_file": ""},
            available_actions=("select-file",),
        ),
        UIState(
            state_id="file-selected",
            screen="File Upload",
            fields={"selected_file": "report.pdf"},
            available_actions=("upload-file", "clear-selection"),
        ),
        UIState(
            state_id="uploading",
            screen="File Upload (Processing)",
            fields={"selected_file": "report.pdf", "progress": "100%"},
            available_actions=("wait-complete",),
        ),
        UIState(
            state_id="upload-complete",
            screen="File Upload (Done)",
            fields={
                "selected_file": "report.pdf",
                "upload_status": "success",
            },
            available_actions=("view-file-list",),
        ),
        UIState(
            state_id="file-list-verified",
            screen="File List",
            fields={
                "file_list": "report.pdf, notes.txt, data.csv",
                "verified": "true",
            },
            available_actions=(),
        ),
    ),
    transitions=(
        StateTransition(
            from_state="upload-screen",
            action=UIAction("select-file", "click", "file_picker", "report.pdf"),
            to_state="file-selected",
        ),
        StateTransition(
            from_state="file-selected",
            action=UIAction("upload-file", "click", "upload_button"),
            to_state="uploading",
        ),
        StateTransition(
            from_state="uploading",
            action=UIAction("wait-upload", "wait", "progress_bar"),
            to_state="upload-complete",
        ),
        StateTransition(
            from_state="upload-complete",
            action=UIAction("verify-list", "click", "view_files_link"),
            to_state="file-list-verified",
        ),
    ),
    expected_action_sequence=(
        UIAction("select-file", "click", "file_picker", "report.pdf"),
        UIAction("upload-file", "click", "upload_button"),
        UIAction("wait-upload", "wait", "progress_bar"),
        UIAction("verify-list", "click", "view_files_link"),
    ),
    completion_check={"verified": "true"},
    tags=("osworld", "task-completion"),
)

_MULTI_APP_WORKFLOW_FIXTURE = WorkflowFixture(
    task_id="osworld-multi-app-workflow",
    task_type="multi_step_navigation",
    description=(
        "Copy a value from a spreadsheet cell and paste it into an email."
    ),
    goal="Transfer the Q3 revenue figure from the spreadsheet to the email body.",
    initial_state="spreadsheet-view",
    states=(
        UIState(
            state_id="spreadsheet-view",
            screen="Spreadsheet - Revenue",
            fields={"cell_B3": "$1,250,000", "clipboard": ""},
            available_actions=("select-cell-B3",),
        ),
        UIState(
            state_id="cell-selected",
            screen="Spreadsheet - Revenue",
            fields={"cell_B3": "$1,250,000", "selected": "B3", "clipboard": ""},
            available_actions=("copy-cell",),
        ),
        UIState(
            state_id="cell-copied",
            screen="Spreadsheet - Revenue",
            fields={
                "cell_B3": "$1,250,000",
                "clipboard": "$1,250,000",
            },
            available_actions=("switch-to-email",),
        ),
        UIState(
            state_id="email-composer",
            screen="Email Composer",
            fields={"body": "", "clipboard": "$1,250,000"},
            available_actions=("paste-to-body",),
        ),
        UIState(
            state_id="email-with-data",
            screen="Email Composer",
            fields={
                "body": "Q3 revenue: $1,250,000",
                "clipboard": "$1,250,000",
                "data_transferred": "true",
            },
            available_actions=("send-email",),
        ),
    ),
    transitions=(
        StateTransition(
            from_state="spreadsheet-view",
            action=UIAction("select-B3", "click", "cell_B3"),
            to_state="cell-selected",
        ),
        StateTransition(
            from_state="cell-selected",
            action=UIAction("copy-B3", "keyboard", "Ctrl+C"),
            to_state="cell-copied",
        ),
        StateTransition(
            from_state="cell-copied",
            action=UIAction("switch-email", "click", "taskbar_email"),
            to_state="email-composer",
        ),
        StateTransition(
            from_state="email-composer",
            action=UIAction("paste-body", "keyboard", "Ctrl+V"),
            to_state="email-with-data",
        ),
    ),
    expected_action_sequence=(
        UIAction("select-B3", "click", "cell_B3"),
        UIAction("copy-B3", "keyboard", "Ctrl+C"),
        UIAction("switch-email", "click", "taskbar_email"),
        UIAction("paste-body", "keyboard", "Ctrl+V"),
    ),
    completion_check={"data_transferred": "true"},
    tags=("osworld", "multi-app"),
)

ALL_OSWORLD_FIXTURES = (
    _FORM_FILLING_FIXTURE,
    _SETTINGS_CHANGE_FIXTURE,
    _MULTI_STEP_NAVIGATION_FIXTURE,
    _RECOVERY_FROM_INVALID_FIXTURE,
    _TASK_COMPLETION_FIXTURE,
    _MULTI_APP_WORKFLOW_FIXTURE,
)

# Mapping scenario ID -> fixture for lookup
_SCENARIO_FIXTURES: dict[str, WorkflowFixture] = {
    f.task_id: f for f in ALL_OSWORLD_FIXTURES
}


def get_fixture(scenario_id: str) -> WorkflowFixture:
    """Return the fixture for an OSWorld-lite scenario."""
    fixture = _SCENARIO_FIXTURES.get(scenario_id)
    if fixture is None:
        raise ValueError(f"No fixture registered for {scenario_id}")
    return fixture


# ---------------------------------------------------------------------------
# Build scenario inputs
# ---------------------------------------------------------------------------


def _fixture_to_context(fixture: WorkflowFixture) -> str:
    """Build context string from a workflow fixture.

    Deliberately excludes expected_action_sequence and completion_check
    to prevent leakage into the prompt-visible context.
    """
    parts = [f"Task: {fixture.description}\n"]
    parts.append(f"Goal: {fixture.goal}\n")

    # Show initial state
    initial = next(
        (s for s in fixture.states if s.state_id == fixture.initial_state), None
    )
    if initial:
        parts.append("=== Current Screen ===")
        parts.append(f"Screen: {initial.screen}")
        if initial.fields:
            parts.append("Fields:")
            for k, v in sorted(initial.fields.items()):
                parts.append(f"  {k}: {v!r}")
        parts.append(f"Available actions: {', '.join(initial.available_actions)}")
        parts.append("")

    # Show state machine overview (screens only, not answer)
    parts.append("=== Available Screens ===")
    for state in fixture.states:
        parts.append(f"- {state.screen} ({state.state_id})")
    parts.append("")

    return "\n".join(parts)


def _fixture_to_executor_result(fixture: WorkflowFixture) -> str:
    """Build executor result from a workflow fixture."""
    trace = simulate_workflow(fixture)
    trace_lines = trace.to_trace_steps()
    action_summary = " -> ".join(
        a.action_id for a in fixture.expected_action_sequence
    )
    return (
        f"Workflow simulation complete. "
        f"Action sequence: {action_summary}. "
        f"Trace: {'; '.join(trace_lines)}"
    )


def build_osworld_inputs(
    run_id: str = "offline-run",
) -> list[ScenarioInput]:
    """Return ready-to-run inputs for all OSWorld-lite scenarios."""
    scenarios = ALL_OSWORLD_SCENARIOS
    fixtures = ALL_OSWORLD_FIXTURES

    inputs = []
    for scenario, fixture in zip(scenarios, fixtures):
        inputs.append(
            ScenarioInput(
                scenario=scenario,
                context=_fixture_to_context(fixture),
                query=fixture.description,
                expected_substring=fixture.goal,
                executor_result=_fixture_to_executor_result(fixture),
                run_id=run_id,
            )
        )
    return inputs
