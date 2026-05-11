"""
Tests for benchmarks.scenarios_osworld_lite.

Covers:
- UIState, UIAction, StateTransition models
- WorkflowFixture and WorkflowTrace creation/serialization
- State machine simulation and validation
- Scenario definitions and builder
- Scenario execution via ScenarioRunner
- Eval runner integration
- Determinism guarantees
- No live provider usage
- Invalid action handling
"""

from __future__ import annotations

import json

import pytest

from benchmarks.eval_models import EvalMode, ScenarioCategory, Verdict
from benchmarks.scenarios import ScenarioRunner
from benchmarks.scenarios_osworld_lite import (
    ALL_OSWORLD_FIXTURES,
    ALL_OSWORLD_SCENARIOS,
    StateTransition,
    UIAction,
    UIState,
    WorkflowFixture,
    WorkflowTrace,
    build_osworld_inputs,
    check_valid_transitions,
    get_fixture,
    simulate_workflow,
)


# ---------------------------------------------------------------------------
# UIState tests
# ---------------------------------------------------------------------------


class TestUIState:
    def test_creation(self):
        state = UIState(
            state_id="s1",
            screen="Home",
            fields={"name": "Alice"},
            available_actions=("click-btn",),
        )
        assert state.state_id == "s1"
        assert state.screen == "Home"
        assert state.fields == {"name": "Alice"}
        assert state.available_actions == ("click-btn",)

    def test_frozen(self):
        state = UIState(
            state_id="s1",
            screen="Home",
            fields={},
            available_actions=(),
        )
        with pytest.raises(AttributeError):
            state.state_id = "other"  # type: ignore[misc]

    def test_empty_fields(self):
        state = UIState(
            state_id="s2",
            screen="Empty",
            fields={},
            available_actions=(),
        )
        assert state.fields == {}
        assert state.available_actions == ()


# ---------------------------------------------------------------------------
# UIAction tests
# ---------------------------------------------------------------------------


class TestUIAction:
    def test_creation(self):
        action = UIAction("a1", "click", "button", "")
        assert action.action_id == "a1"
        assert action.action_type == "click"
        assert action.target == "button"
        assert action.value == ""

    def test_with_value(self):
        action = UIAction("a2", "type", "input_field", "hello")
        assert action.value == "hello"

    def test_frozen(self):
        action = UIAction("a1", "click", "btn")
        with pytest.raises(AttributeError):
            action.action_id = "other"  # type: ignore[misc]

    def test_default_value(self):
        action = UIAction("a3", "click", "target")
        assert action.value == ""


# ---------------------------------------------------------------------------
# StateTransition tests
# ---------------------------------------------------------------------------


class TestStateTransition:
    def test_creation(self):
        action = UIAction("a1", "click", "btn")
        transition = StateTransition("s1", action, "s2")
        assert transition.from_state == "s1"
        assert transition.action == action
        assert transition.to_state == "s2"
        assert transition.valid is True

    def test_invalid_transition(self):
        action = UIAction("bad", "click", "wrong_btn")
        transition = StateTransition("s1", action, "s1", valid=False)
        assert transition.valid is False

    def test_frozen(self):
        action = UIAction("a1", "click", "btn")
        transition = StateTransition("s1", action, "s2")
        with pytest.raises(AttributeError):
            transition.from_state = "other"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# WorkflowFixture tests
# ---------------------------------------------------------------------------


class TestWorkflowFixture:
    def test_fixture_is_frozen(self):
        fixture = ALL_OSWORLD_FIXTURES[0]
        with pytest.raises(AttributeError):
            fixture.task_id = "other"  # type: ignore[misc]

    def test_all_fixtures_have_required_fields(self):
        for fixture in ALL_OSWORLD_FIXTURES:
            assert fixture.task_id, "Missing task_id"
            assert fixture.task_type, f"Missing task_type for {fixture.task_id}"
            assert fixture.description, (
                f"Missing description for {fixture.task_id}"
            )
            assert fixture.goal, f"Missing goal for {fixture.task_id}"
            assert fixture.initial_state, (
                f"Missing initial_state for {fixture.task_id}"
            )
            assert fixture.states, f"Missing states for {fixture.task_id}"
            assert fixture.transitions, (
                f"Missing transitions for {fixture.task_id}"
            )
            assert fixture.expected_action_sequence, (
                f"Missing expected_action_sequence for {fixture.task_id}"
            )
            assert fixture.completion_check, (
                f"Missing completion_check for {fixture.task_id}"
            )

    def test_fixture_count(self):
        assert len(ALL_OSWORLD_FIXTURES) == 6

    def test_task_types_covered(self):
        types = {f.task_type for f in ALL_OSWORLD_FIXTURES}
        assert "form_filling" in types
        assert "settings_change" in types
        assert "multi_step_navigation" in types
        assert "recovery_from_invalid" in types
        assert "task_completion_verification" in types

    def test_fixture_ids_match_scenario_ids(self):
        fixture_ids = {f.task_id for f in ALL_OSWORLD_FIXTURES}
        scenario_ids = {s.scenario_id for s in ALL_OSWORLD_SCENARIOS}
        assert fixture_ids == scenario_ids

    def test_initial_state_exists_in_states(self):
        for fixture in ALL_OSWORLD_FIXTURES:
            state_ids = {s.state_id for s in fixture.states}
            assert fixture.initial_state in state_ids, (
                f"{fixture.task_id}: initial_state "
                f"'{fixture.initial_state}' not found in states"
            )

    def test_all_fixtures_have_multiple_states(self):
        for fixture in ALL_OSWORLD_FIXTURES:
            assert len(fixture.states) >= 3, (
                f"{fixture.task_id} has fewer than 3 states"
            )

    def test_all_fixtures_have_multiple_transitions(self):
        for fixture in ALL_OSWORLD_FIXTURES:
            assert len(fixture.transitions) >= 2, (
                f"{fixture.task_id} has fewer than 2 transitions"
            )


# ---------------------------------------------------------------------------
# WorkflowTrace tests
# ---------------------------------------------------------------------------


class TestWorkflowTrace:
    def test_creation(self):
        trace = WorkflowTrace(
            task_id="test-task",
            task_type="form_filling",
            actions_taken=["click:btn"],
            states_visited=["s1", "s2"],
            goal_reached=True,
            completion_verified=True,
        )
        assert trace.task_id == "test-task"
        assert trace.task_type == "form_filling"
        assert trace.goal_reached is True
        assert trace.completion_verified is True

    def test_defaults(self):
        trace = WorkflowTrace(task_id="t", task_type="x")
        assert trace.actions_taken == []
        assert trace.states_visited == []
        assert trace.invalid_actions_attempted == []
        assert trace.goal_reached is False
        assert trace.completion_verified is False

    def test_to_trace_steps_clean(self):
        trace = WorkflowTrace(
            task_id="t1",
            task_type="form_filling",
            actions_taken=["click:btn", "type:field=val"],
            states_visited=["s1", "s2", "s3"],
            goal_reached=True,
            completion_verified=True,
        )
        steps = trace.to_trace_steps()
        assert any("t1" in s for s in steps)
        assert any("3" in s for s in steps)  # states visited
        assert any("2" in s for s in steps)  # actions taken
        assert any("YES" in s for s in steps)  # goal reached
        assert any("No invalid" in s for s in steps)

    def test_to_trace_steps_with_invalid(self):
        trace = WorkflowTrace(
            task_id="t2",
            task_type="recovery",
            invalid_actions_attempted=["bad-action"],
            goal_reached=False,
        )
        steps = trace.to_trace_steps()
        assert any("bad-action" in s for s in steps)
        assert any("NO" in s for s in steps)

    def test_to_dict(self):
        trace = WorkflowTrace(
            task_id="t3",
            task_type="settings_change",
            actions_taken=["click:toggle"],
            states_visited=["s1", "s2"],
            invalid_actions_attempted=[],
            goal_reached=True,
            completion_verified=True,
        )
        d = trace.to_dict()
        assert d["task_id"] == "t3"
        assert d["task_type"] == "settings_change"
        assert d["actions_taken"] == ["click:toggle"]
        assert d["states_visited"] == ["s1", "s2"]
        assert d["invalid_actions_attempted"] == []
        assert d["goal_reached"] is True
        assert d["completion_verified"] is True

    def test_to_dict_json_serializable(self):
        trace = WorkflowTrace(
            task_id="json-test",
            task_type="form_filling",
            actions_taken=["click:submit"],
            states_visited=["s1"],
        )
        serialized = json.dumps(trace.to_dict())
        assert isinstance(serialized, str)
        roundtrip = json.loads(serialized)
        assert roundtrip["task_id"] == "json-test"


# ---------------------------------------------------------------------------
# State machine validation tests
# ---------------------------------------------------------------------------


class TestCheckValidTransitions:
    def test_valid_fixture_transitions(self):
        """All fixture transitions reference valid states."""
        for fixture in ALL_OSWORLD_FIXTURES:
            errors = check_valid_transitions(fixture)
            assert errors == [], (
                f"{fixture.task_id} has invalid transitions: {errors}"
            )

    def test_detects_invalid_from_state(self):
        fixture = WorkflowFixture(
            task_id="bad-from",
            task_type="test",
            description="test",
            goal="test",
            initial_state="s1",
            states=(
                UIState("s1", "A", {}, ()),
                UIState("s2", "B", {}, ()),
            ),
            transitions=(
                StateTransition(
                    "nonexistent",
                    UIAction("a1", "click", "btn"),
                    "s2",
                ),
            ),
            expected_action_sequence=(),
            completion_check={},
        )
        errors = check_valid_transitions(fixture)
        assert len(errors) == 1
        assert "nonexistent" in errors[0]

    def test_detects_invalid_to_state(self):
        fixture = WorkflowFixture(
            task_id="bad-to",
            task_type="test",
            description="test",
            goal="test",
            initial_state="s1",
            states=(
                UIState("s1", "A", {}, ()),
            ),
            transitions=(
                StateTransition(
                    "s1",
                    UIAction("a1", "click", "btn"),
                    "missing",
                ),
            ),
            expected_action_sequence=(),
            completion_check={},
        )
        errors = check_valid_transitions(fixture)
        assert len(errors) == 1
        assert "missing" in errors[0]


# ---------------------------------------------------------------------------
# Simulation tests
# ---------------------------------------------------------------------------


class TestSimulateWorkflow:
    def test_basic_simulation(self):
        fixture = ALL_OSWORLD_FIXTURES[0]
        trace = simulate_workflow(fixture)
        assert trace.task_id == fixture.task_id
        assert trace.task_type == fixture.task_type
        assert trace.goal_reached is True
        assert trace.completion_verified is True

    def test_all_fixtures_complete_successfully(self):
        for fixture in ALL_OSWORLD_FIXTURES:
            trace = simulate_workflow(fixture)
            assert trace.goal_reached is True, (
                f"{fixture.task_id}: goal not reached"
            )
            assert trace.completion_verified is True, (
                f"{fixture.task_id}: completion not verified"
            )
            assert trace.invalid_actions_attempted == [], (
                f"{fixture.task_id}: has invalid actions: "
                f"{trace.invalid_actions_attempted}"
            )

    def test_states_visited_count(self):
        for fixture in ALL_OSWORLD_FIXTURES:
            trace = simulate_workflow(fixture)
            # Should visit initial + one state per valid action
            expected = len(fixture.expected_action_sequence) + 1
            assert len(trace.states_visited) == expected, (
                f"{fixture.task_id}: expected {expected} states visited, "
                f"got {len(trace.states_visited)}"
            )

    def test_actions_taken_count(self):
        for fixture in ALL_OSWORLD_FIXTURES:
            trace = simulate_workflow(fixture)
            assert len(trace.actions_taken) == len(
                fixture.expected_action_sequence
            )

    def test_simulation_with_invalid_action(self):
        """Simulation handles actions not in transition map."""
        fixture = WorkflowFixture(
            task_id="invalid-test",
            task_type="test",
            description="test",
            goal="test",
            initial_state="s1",
            states=(
                UIState("s1", "A", {}, ("a1",)),
                UIState("s2", "B", {"done": "yes"}, ()),
            ),
            transitions=(
                StateTransition(
                    "s1",
                    UIAction("a1", "click", "btn"),
                    "s2",
                ),
            ),
            expected_action_sequence=(
                UIAction("unknown", "click", "nothing"),
                UIAction("a1", "click", "btn"),
            ),
            completion_check={"done": "yes"},
        )
        trace = simulate_workflow(fixture)
        assert "unknown" in trace.invalid_actions_attempted
        assert trace.goal_reached is False  # had invalid action

    def test_determinism(self):
        """Two simulations produce identical traces."""
        for fixture in ALL_OSWORLD_FIXTURES:
            a = simulate_workflow(fixture)
            b = simulate_workflow(fixture)
            assert a.to_dict() == b.to_dict()


# ---------------------------------------------------------------------------
# Scenario definition tests
# ---------------------------------------------------------------------------


class TestScenarioDefinitions:
    def test_scenario_count(self):
        assert len(ALL_OSWORLD_SCENARIOS) == 6

    def test_all_scenarios_are_osworld_category(self):
        for scenario in ALL_OSWORLD_SCENARIOS:
            assert scenario.category == ScenarioCategory.OSWORLD

    def test_all_scenarios_have_osworld_tag(self):
        for scenario in ALL_OSWORLD_SCENARIOS:
            assert "osworld" in scenario.tags, (
                f"{scenario.scenario_id} missing osworld tag"
            )

    def test_unique_scenario_ids(self):
        ids = [s.scenario_id for s in ALL_OSWORLD_SCENARIOS]
        assert len(ids) == len(set(ids))

    def test_all_scenarios_have_descriptions(self):
        for scenario in ALL_OSWORLD_SCENARIOS:
            assert scenario.description, (
                f"{scenario.scenario_id} missing description"
            )

    def test_scenario_ids_start_with_osworld(self):
        for scenario in ALL_OSWORLD_SCENARIOS:
            assert scenario.scenario_id.startswith("osworld-"), (
                f"{scenario.scenario_id} doesn't start with osworld-"
            )


# ---------------------------------------------------------------------------
# get_fixture tests
# ---------------------------------------------------------------------------


class TestGetFixture:
    def test_valid_id(self):
        fixture = get_fixture("osworld-form-filling")
        assert fixture.task_id == "osworld-form-filling"

    def test_invalid_id(self):
        with pytest.raises(ValueError, match="No fixture registered"):
            get_fixture("nonexistent-scenario")

    def test_all_scenarios_have_fixtures(self):
        for scenario in ALL_OSWORLD_SCENARIOS:
            fixture = get_fixture(scenario.scenario_id)
            assert fixture.task_id == scenario.scenario_id


# ---------------------------------------------------------------------------
# Builder tests
# ---------------------------------------------------------------------------


class TestBuildOsworldInputs:
    def test_returns_list(self):
        inputs = build_osworld_inputs("test-run")
        assert isinstance(inputs, list)

    def test_count_matches_scenarios(self):
        inputs = build_osworld_inputs("test-run")
        assert len(inputs) == len(ALL_OSWORLD_SCENARIOS)

    def test_all_osworld_category(self):
        inputs = build_osworld_inputs("test-run")
        for inp in inputs:
            assert inp.scenario.category == ScenarioCategory.OSWORLD

    def test_run_id_propagated(self):
        inputs = build_osworld_inputs("custom-run")
        for inp in inputs:
            assert inp.run_id == "custom-run"

    def test_context_does_not_contain_expected_sequence(self):
        """Context must not leak the full ordered action sequence.

        Individual action names may appear in available_actions (intentional —
        they tell the agent what it *can* do). The leakage boundary is the
        ordered sequence that reveals exactly *what to do*.
        """
        inputs = build_osworld_inputs("leakage-test")
        for inp in inputs:
            fixture = get_fixture(inp.scenario.scenario_id)
            # Full ordered sequence string should not appear
            sequence_str = " -> ".join(
                a.action_id for a in fixture.expected_action_sequence
            )
            assert sequence_str not in inp.context, (
                f"LEAKAGE: full action sequence in context "
                f"for {inp.scenario.scenario_id}"
            )

    def test_context_does_not_contain_completion_check(self):
        """Context must not leak completion check criteria."""
        inputs = build_osworld_inputs("leakage-test")
        for inp in inputs:
            fixture = get_fixture(inp.scenario.scenario_id)
            for key, val in fixture.completion_check.items():
                # The completion key=value pair should not appear as-is
                check_str = f"{key}: '{val}'"
                assert check_str not in inp.context, (
                    f"LEAKAGE: completion check '{check_str}' in context "
                    f"for {inp.scenario.scenario_id}"
                )

    def test_executor_result_contains_trace(self):
        """Executor result (simulated output) should contain trace info."""
        inputs = build_osworld_inputs("result-test")
        for inp in inputs:
            assert "Workflow simulation complete" in inp.executor_result

    def test_expected_substring_matches_goal(self):
        inputs = build_osworld_inputs("substr-test")
        for inp in inputs:
            fixture = get_fixture(inp.scenario.scenario_id)
            assert inp.expected_substring == fixture.goal

    def test_determinism(self):
        """Two calls produce identical inputs."""
        a = build_osworld_inputs("det-run")
        b = build_osworld_inputs("det-run")
        assert len(a) == len(b)
        for ia, ib in zip(a, b):
            assert ia.scenario.scenario_id == ib.scenario.scenario_id
            assert ia.context == ib.context
            assert ia.query == ib.query
            assert ia.expected_substring == ib.expected_substring
            assert ia.executor_result == ib.executor_result


# ---------------------------------------------------------------------------
# ScenarioRunner integration tests
# ---------------------------------------------------------------------------


class TestScenarioRunnerIntegration:
    @pytest.mark.asyncio
    async def test_run_all_osworld_scenarios(self):
        runner = ScenarioRunner(run_id="ow-runner-test", mode=EvalMode.OFFLINE)
        inputs = build_osworld_inputs("ow-runner-test")
        for inp in inputs:
            await runner.run(inp)
        assert len(runner.results) == len(ALL_OSWORLD_SCENARIOS)
        for result in runner.results:
            assert result.scenario.category == ScenarioCategory.OSWORLD
            assert result.verdict in {Verdict.PASS, Verdict.FAIL, Verdict.ERROR}
            assert result.mode == EvalMode.OFFLINE

    @pytest.mark.asyncio
    async def test_results_json_serializable(self):
        runner = ScenarioRunner(run_id="ow-serial-test", mode=EvalMode.OFFLINE)
        inputs = build_osworld_inputs("ow-serial-test")
        for inp in inputs:
            await runner.run(inp)
        for result in runner.results:
            serialized = json.dumps(result.to_dict())
            assert isinstance(serialized, str)
            roundtrip = json.loads(serialized)
            assert roundtrip["scenario"]["category"] == "osworld"


# ---------------------------------------------------------------------------
# Eval runner integration tests
# ---------------------------------------------------------------------------


class TestEvalRunnerIntegration:
    @pytest.mark.asyncio
    async def test_osworld_category_filter(self):
        from benchmarks.eval_runner import run_evaluation

        summary = await run_evaluation(
            categories={ScenarioCategory.OSWORLD},
            run_id="ow-filter-test",
        )
        assert summary.total == len(ALL_OSWORLD_SCENARIOS)
        for result in summary.results:
            assert result.scenario.category == ScenarioCategory.OSWORLD

    @pytest.mark.asyncio
    async def test_osworld_in_full_run(self):
        from benchmarks.eval_runner import run_evaluation

        summary = await run_evaluation(run_id="ow-full-test")
        categories = {r.scenario.category for r in summary.results}
        assert ScenarioCategory.OSWORLD in categories
        ow_results = [
            r for r in summary.results
            if r.scenario.category == ScenarioCategory.OSWORLD
        ]
        assert len(ow_results) == len(ALL_OSWORLD_SCENARIOS)


# ---------------------------------------------------------------------------
# No live provider tests
# ---------------------------------------------------------------------------


class TestNoLiveProvider:
    def test_no_network_imports(self):
        """Module should not import network or provider libraries."""
        import benchmarks.scenarios_osworld_lite as mod
        source = open(mod.__file__).read()
        for lib in [
            "requests", "httpx", "urllib", "aiohttp", "openai", "anthropic",
        ]:
            assert f"import {lib}" not in source, (
                f"Network library {lib} imported in osworld module"
            )

    def test_no_live_flags_in_fixtures(self):
        """Fixture data should not contain live execution flags."""
        for fixture in ALL_OSWORLD_FIXTURES:
            combined = fixture.description + fixture.goal
            for state in fixture.states:
                combined += state.screen
                for v in state.fields.values():
                    combined += v
            assert "--live" not in combined
            assert "--provider" not in combined
            assert "api_key" not in combined.lower()


# ---------------------------------------------------------------------------
# Workflow type coverage tests
# ---------------------------------------------------------------------------


class TestWorkflowTypeCoverage:
    def test_form_filling_has_field_entries(self):
        fixture = get_fixture("osworld-form-filling")
        type_actions = [
            a for a in fixture.expected_action_sequence
            if a.action_type == "type"
        ]
        assert len(type_actions) >= 2, (
            "Form filling should have at least 2 type actions"
        )

    def test_settings_change_has_toggle(self):
        fixture = get_fixture("osworld-settings-change")
        has_toggle = any(
            "toggle" in a.target or "toggle" in a.action_id
            for a in fixture.expected_action_sequence
        )
        assert has_toggle, "Settings change should have a toggle action"

    def test_multi_step_navigation_depth(self):
        fixture = get_fixture("osworld-multi-step-navigation")
        assert len(fixture.expected_action_sequence) >= 3, (
            "Multi-step navigation should have at least 3 steps"
        )

    def test_recovery_has_error_state(self):
        fixture = get_fixture("osworld-recovery-from-invalid")
        error_states = [
            s for s in fixture.states
            if "error" in s.state_id.lower() or "error" in s.screen.lower()
        ]
        assert len(error_states) >= 1, (
            "Recovery fixture should have at least one error state"
        )

    def test_task_completion_has_verification(self):
        fixture = get_fixture("osworld-task-completion")
        # Should have a verification/confirmed final state
        assert fixture.completion_check, (
            "Task completion fixture must have completion_check"
        )
        # Last state should indicate verification
        final_actions = fixture.expected_action_sequence[-1]
        assert "verify" in final_actions.action_id or "view" in final_actions.target

    def test_multi_app_has_cross_app_actions(self):
        fixture = get_fixture("osworld-multi-app-workflow")
        screens = {s.screen for s in fixture.states}
        assert len(screens) >= 2, (
            "Multi-app workflow should span at least 2 different screens"
        )
