"""
Tests for benchmarks.scenarios_browsecomp_lite.

Covers:
- Document and RetrievalTaskFixture models
- RetrievalTaskTrace creation and serialization
- Gold answer leakage detection
- Deterministic task evaluation
- Scenario definitions and builder
- Scenario execution via ScenarioRunner
- Eval runner integration
- Determinism guarantees
- No live provider usage
- Artifact serialization
"""

from __future__ import annotations

import json

import pytest

from benchmarks.eval_models import EvalMode, ScenarioCategory, Verdict
from benchmarks.scenarios import ScenarioRunner
from benchmarks.scenarios_browsecomp_lite import (
    ALL_BROWSECOMP_FIXTURES,
    ALL_BROWSECOMP_SCENARIOS,
    Document,
    EvidenceLink,
    RetrievalTaskTrace,
    build_browsecomp_inputs,
    check_gold_leakage,
    evaluate_retrieval_task,
    get_fixture,
)


# ---------------------------------------------------------------------------
# Document tests
# ---------------------------------------------------------------------------


class TestDocument:
    def test_creation(self):
        doc = Document(
            doc_id="test-1",
            title="Test Document",
            content="Some content here.",
            timestamp="2024-01-01",
            source="Test Source",
        )
        assert doc.doc_id == "test-1"
        assert doc.title == "Test Document"
        assert doc.content == "Some content here."
        assert doc.timestamp == "2024-01-01"
        assert doc.source == "Test Source"
        assert doc.is_distractor is False

    def test_frozen(self):
        doc = Document(doc_id="d1", title="T", content="C")
        with pytest.raises(AttributeError):
            doc.doc_id = "other"  # type: ignore[misc]

    def test_distractor_flag(self):
        doc = Document(
            doc_id="d2", title="T", content="C", is_distractor=True
        )
        assert doc.is_distractor is True

    def test_default_fields(self):
        doc = Document(doc_id="d3", title="T", content="C")
        assert doc.timestamp == ""
        assert doc.source == ""
        assert doc.is_distractor is False


# ---------------------------------------------------------------------------
# EvidenceLink tests
# ---------------------------------------------------------------------------


class TestEvidenceLink:
    def test_creation(self):
        link = EvidenceLink(
            doc_id="doc-1",
            excerpt="some excerpt",
            reasoning="because it answers the question",
        )
        assert link.doc_id == "doc-1"
        assert link.excerpt == "some excerpt"
        assert link.reasoning == "because it answers the question"

    def test_frozen(self):
        link = EvidenceLink(doc_id="d", excerpt="e")
        with pytest.raises(AttributeError):
            link.doc_id = "other"  # type: ignore[misc]

    def test_default_reasoning(self):
        link = EvidenceLink(doc_id="d", excerpt="e")
        assert link.reasoning == ""


# ---------------------------------------------------------------------------
# RetrievalTaskFixture tests
# ---------------------------------------------------------------------------


class TestRetrievalTaskFixture:
    def test_fixture_is_frozen(self):
        fixture = ALL_BROWSECOMP_FIXTURES[0]
        with pytest.raises(AttributeError):
            fixture.task_id = "other"  # type: ignore[misc]

    def test_all_fixtures_have_required_fields(self):
        for fixture in ALL_BROWSECOMP_FIXTURES:
            assert fixture.task_id, "Missing task_id"
            assert fixture.task_type, f"Missing task_type for {fixture.task_id}"
            assert fixture.question, f"Missing question for {fixture.task_id}"
            assert fixture.gold_answer, (
                f"Missing gold_answer for {fixture.task_id}"
            )
            assert fixture.corpus, f"Missing corpus for {fixture.task_id}"
            assert fixture.evidence_chain, (
                f"Missing evidence_chain for {fixture.task_id}"
            )
            assert fixture.required_doc_ids, (
                f"Missing required_doc_ids for {fixture.task_id}"
            )

    def test_fixture_count(self):
        assert len(ALL_BROWSECOMP_FIXTURES) == 6

    def test_task_types_covered(self):
        types = {f.task_type for f in ALL_BROWSECOMP_FIXTURES}
        assert "multi_hop" in types
        assert "disambiguation" in types
        assert "temporal" in types
        assert "evidence_chain" in types
        assert "distractor_resistance" in types
        assert "conflicting_sources" in types

    def test_fixture_ids_match_scenario_ids(self):
        fixture_ids = {f.task_id for f in ALL_BROWSECOMP_FIXTURES}
        scenario_ids = {s.scenario_id for s in ALL_BROWSECOMP_SCENARIOS}
        assert fixture_ids == scenario_ids

    def test_all_fixtures_have_distractors_or_multiple_docs(self):
        """Every fixture should have at least 2 documents (non-trivial)."""
        for fixture in ALL_BROWSECOMP_FIXTURES:
            assert len(fixture.corpus) >= 2, (
                f"{fixture.task_id} has fewer than 2 documents"
            )

    def test_required_doc_ids_exist_in_corpus(self):
        """All required_doc_ids must reference actual documents in corpus."""
        for fixture in ALL_BROWSECOMP_FIXTURES:
            corpus_ids = {d.doc_id for d in fixture.corpus}
            for req_id in fixture.required_doc_ids:
                assert req_id in corpus_ids, (
                    f"{fixture.task_id}: required doc {req_id} not in corpus"
                )

    def test_evidence_chain_doc_ids_exist_in_corpus(self):
        """All evidence chain doc_ids must reference actual documents."""
        for fixture in ALL_BROWSECOMP_FIXTURES:
            corpus_ids = {d.doc_id for d in fixture.corpus}
            for link in fixture.evidence_chain:
                assert link.doc_id in corpus_ids, (
                    f"{fixture.task_id}: evidence doc {link.doc_id} "
                    f"not in corpus"
                )


# ---------------------------------------------------------------------------
# RetrievalTaskTrace tests
# ---------------------------------------------------------------------------


class TestRetrievalTaskTrace:
    def test_creation(self):
        trace = RetrievalTaskTrace(
            task_id="test-task",
            task_type="multi_hop",
            corpus_size=5,
            distractor_count=2,
            evidence_chain_length=3,
            answer_matches=True,
            leakage_detected=False,
        )
        assert trace.task_id == "test-task"
        assert trace.corpus_size == 5
        assert trace.distractor_count == 2
        assert trace.evidence_chain_length == 3
        assert trace.answer_matches is True
        assert trace.leakage_detected is False

    def test_defaults(self):
        trace = RetrievalTaskTrace(task_id="t", task_type="x")
        assert trace.corpus_size == 0
        assert trace.distractor_count == 0
        assert trace.evidence_chain_length == 0
        assert trace.answer_matches is False
        assert trace.leakage_detected is False

    def test_to_trace_steps_clean(self):
        trace = RetrievalTaskTrace(
            task_id="t1",
            task_type="multi_hop",
            corpus_size=4,
            distractor_count=1,
            evidence_chain_length=2,
            answer_matches=True,
        )
        steps = trace.to_trace_steps()
        assert any("t1" in s for s in steps)
        assert any("4 documents" in s for s in steps)
        assert any("1 distractors" in s for s in steps)
        assert any("2 links" in s for s in steps)
        assert any("MATCH" in s for s in steps)
        assert any("CLEAN" in s for s in steps)

    def test_to_trace_steps_leakage(self):
        trace = RetrievalTaskTrace(
            task_id="t2",
            task_type="temporal",
            leakage_detected=True,
        )
        steps = trace.to_trace_steps()
        assert any("leakage" in s.lower() for s in steps)

    def test_to_dict(self):
        trace = RetrievalTaskTrace(
            task_id="t3",
            task_type="evidence_chain",
            corpus_size=3,
            distractor_count=1,
            evidence_chain_length=2,
            answer_matches=True,
            leakage_detected=False,
        )
        d = trace.to_dict()
        assert d["task_id"] == "t3"
        assert d["task_type"] == "evidence_chain"
        assert d["corpus_size"] == 3
        assert d["distractor_count"] == 1
        assert d["evidence_chain_length"] == 2
        assert d["answer_matches"] is True
        assert d["leakage_detected"] is False

    def test_to_dict_json_serializable(self):
        trace = RetrievalTaskTrace(
            task_id="json-test",
            task_type="multi_hop",
            corpus_size=2,
        )
        serialized = json.dumps(trace.to_dict())
        assert isinstance(serialized, str)
        roundtrip = json.loads(serialized)
        assert roundtrip["task_id"] == "json-test"


# ---------------------------------------------------------------------------
# Leakage detection tests
# ---------------------------------------------------------------------------


class TestLeakageDetection:
    def test_no_leakage(self):
        assert check_gold_leakage("Some document text", "secret answer") is False

    def test_leakage_detected(self):
        assert check_gold_leakage(
            "The secret answer is here", "secret answer"
        ) is True

    def test_case_insensitive(self):
        assert check_gold_leakage(
            "The SECRET ANSWER is here", "secret answer"
        ) is True

    def test_empty_context(self):
        assert check_gold_leakage("", "answer") is False

    def test_empty_gold(self):
        assert check_gold_leakage("some text", "") is True  # "" in anything

    def test_no_leakage_in_fixtures(self):
        """CRITICAL: Gold answers must NOT appear verbatim in corpus content.

        This is the primary leakage guard test. For each fixture, the
        gold_answer must not appear in the prompt-visible context built
        from the corpus documents.
        """
        from benchmarks.scenarios_browsecomp_lite import _fixture_to_context

        for fixture in ALL_BROWSECOMP_FIXTURES:
            context = _fixture_to_context(fixture)
            assert not check_gold_leakage(context, fixture.gold_answer), (
                f"LEAKAGE: gold answer '{fixture.gold_answer}' found in "
                f"context for {fixture.task_id}"
            )

    def test_gold_answers_not_in_individual_documents(self):
        """Gold answers must not appear in any individual document content."""
        for fixture in ALL_BROWSECOMP_FIXTURES:
            for doc in fixture.corpus:
                assert fixture.gold_answer.lower() not in doc.content.lower(), (
                    f"LEAKAGE: gold answer '{fixture.gold_answer}' found in "
                    f"document {doc.doc_id} for {fixture.task_id}"
                )

    def test_gold_answers_not_in_document_titles(self):
        """Gold answers must not appear in document titles."""
        for fixture in ALL_BROWSECOMP_FIXTURES:
            for doc in fixture.corpus:
                assert fixture.gold_answer.lower() not in doc.title.lower(), (
                    f"LEAKAGE: gold answer '{fixture.gold_answer}' found in "
                    f"title of {doc.doc_id} for {fixture.task_id}"
                )


# ---------------------------------------------------------------------------
# Evaluation tests
# ---------------------------------------------------------------------------


class TestEvaluateRetrievalTask:
    def test_basic_evaluation(self):
        fixture = ALL_BROWSECOMP_FIXTURES[0]
        trace = evaluate_retrieval_task(fixture)
        assert trace.task_id == fixture.task_id
        assert trace.task_type == fixture.task_type
        assert trace.corpus_size == len(fixture.corpus)
        assert trace.answer_matches is True

    def test_distractor_count(self):
        for fixture in ALL_BROWSECOMP_FIXTURES:
            trace = evaluate_retrieval_task(fixture)
            expected = sum(1 for d in fixture.corpus if d.is_distractor)
            assert trace.distractor_count == expected, (
                f"{fixture.task_id}: expected {expected} distractors, "
                f"got {trace.distractor_count}"
            )

    def test_evidence_chain_length(self):
        for fixture in ALL_BROWSECOMP_FIXTURES:
            trace = evaluate_retrieval_task(fixture)
            assert trace.evidence_chain_length == len(fixture.evidence_chain)

    def test_no_leakage_in_evaluation(self):
        for fixture in ALL_BROWSECOMP_FIXTURES:
            trace = evaluate_retrieval_task(fixture)
            assert trace.leakage_detected is False, (
                f"Leakage detected in {fixture.task_id}"
            )

    def test_all_fixtures_have_at_least_one_distractor(self):
        """Every fixture should include distractors for research validity."""
        for fixture in ALL_BROWSECOMP_FIXTURES:
            distractor_count = sum(
                1 for d in fixture.corpus if d.is_distractor
            )
            assert distractor_count >= 1, (
                f"{fixture.task_id} has no distractors"
            )


# ---------------------------------------------------------------------------
# Scenario definition tests
# ---------------------------------------------------------------------------


class TestScenarioDefinitions:
    def test_scenario_count(self):
        assert len(ALL_BROWSECOMP_SCENARIOS) == 6

    def test_all_scenarios_are_browsecomp_category(self):
        for scenario in ALL_BROWSECOMP_SCENARIOS:
            assert scenario.category == ScenarioCategory.BROWSECOMP

    def test_all_scenarios_have_browsecomp_tag(self):
        for scenario in ALL_BROWSECOMP_SCENARIOS:
            assert "browsecomp" in scenario.tags, (
                f"{scenario.scenario_id} missing browsecomp tag"
            )

    def test_unique_scenario_ids(self):
        ids = [s.scenario_id for s in ALL_BROWSECOMP_SCENARIOS]
        assert len(ids) == len(set(ids))

    def test_all_scenarios_have_descriptions(self):
        for scenario in ALL_BROWSECOMP_SCENARIOS:
            assert scenario.description, (
                f"{scenario.scenario_id} missing description"
            )

    def test_scenario_ids_start_with_browsecomp(self):
        for scenario in ALL_BROWSECOMP_SCENARIOS:
            assert scenario.scenario_id.startswith("browsecomp-"), (
                f"{scenario.scenario_id} doesn't start with browsecomp-"
            )


# ---------------------------------------------------------------------------
# get_fixture tests
# ---------------------------------------------------------------------------


class TestGetFixture:
    def test_valid_id(self):
        fixture = get_fixture("browsecomp-multi-hop-retrieval")
        assert fixture.task_id == "browsecomp-multi-hop-retrieval"

    def test_invalid_id(self):
        with pytest.raises(ValueError, match="No fixture registered"):
            get_fixture("nonexistent-scenario")

    def test_all_scenarios_have_fixtures(self):
        for scenario in ALL_BROWSECOMP_SCENARIOS:
            fixture = get_fixture(scenario.scenario_id)
            assert fixture.task_id == scenario.scenario_id


# ---------------------------------------------------------------------------
# Builder tests
# ---------------------------------------------------------------------------


class TestBuildBrowsecompInputs:
    def test_returns_list(self):
        inputs = build_browsecomp_inputs("test-run")
        assert isinstance(inputs, list)

    def test_count_matches_scenarios(self):
        inputs = build_browsecomp_inputs("test-run")
        assert len(inputs) == len(ALL_BROWSECOMP_SCENARIOS)

    def test_all_browsecomp_category(self):
        inputs = build_browsecomp_inputs("test-run")
        for inp in inputs:
            assert inp.scenario.category == ScenarioCategory.BROWSECOMP

    def test_run_id_propagated(self):
        inputs = build_browsecomp_inputs("custom-run")
        for inp in inputs:
            assert inp.run_id == "custom-run"

    def test_context_does_not_contain_gold(self):
        """Context built for ScenarioInput must not contain gold answers."""
        inputs = build_browsecomp_inputs("leakage-test")
        for inp in inputs:
            fixture = get_fixture(inp.scenario.scenario_id)
            assert fixture.gold_answer.lower() not in inp.context.lower(), (
                f"LEAKAGE: gold answer in context for "
                f"{inp.scenario.scenario_id}"
            )

    def test_executor_result_contains_gold(self):
        """Executor result (simulated model output) should contain answer."""
        inputs = build_browsecomp_inputs("result-test")
        for inp in inputs:
            fixture = get_fixture(inp.scenario.scenario_id)
            assert fixture.gold_answer in inp.executor_result

    def test_expected_substring_matches_gold(self):
        inputs = build_browsecomp_inputs("substr-test")
        for inp in inputs:
            fixture = get_fixture(inp.scenario.scenario_id)
            assert inp.expected_substring == fixture.gold_answer

    def test_determinism(self):
        """Two calls produce identical inputs."""
        a = build_browsecomp_inputs("det-run")
        b = build_browsecomp_inputs("det-run")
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
    async def test_run_all_browsecomp_scenarios(self):
        runner = ScenarioRunner(run_id="bc-runner-test", mode=EvalMode.OFFLINE)
        inputs = build_browsecomp_inputs("bc-runner-test")
        for inp in inputs:
            await runner.run(inp)
        assert len(runner.results) == len(ALL_BROWSECOMP_SCENARIOS)
        for result in runner.results:
            assert result.scenario.category == ScenarioCategory.BROWSECOMP
            assert result.verdict in {Verdict.PASS, Verdict.FAIL, Verdict.ERROR}
            assert result.mode == EvalMode.OFFLINE

    @pytest.mark.asyncio
    async def test_results_json_serializable(self):
        runner = ScenarioRunner(run_id="bc-serial-test", mode=EvalMode.OFFLINE)
        inputs = build_browsecomp_inputs("bc-serial-test")
        for inp in inputs:
            await runner.run(inp)
        for result in runner.results:
            serialized = json.dumps(result.to_dict())
            assert isinstance(serialized, str)
            roundtrip = json.loads(serialized)
            assert roundtrip["scenario"]["category"] == "browsecomp"


# ---------------------------------------------------------------------------
# Eval runner integration tests
# ---------------------------------------------------------------------------


class TestEvalRunnerIntegration:
    @pytest.mark.asyncio
    async def test_browsecomp_category_filter(self):
        from benchmarks.eval_runner import run_evaluation

        summary = await run_evaluation(
            categories={ScenarioCategory.BROWSECOMP},
            run_id="bc-filter-test",
        )
        assert summary.total == len(ALL_BROWSECOMP_SCENARIOS)
        for result in summary.results:
            assert result.scenario.category == ScenarioCategory.BROWSECOMP

    @pytest.mark.asyncio
    async def test_browsecomp_in_full_run(self):
        from benchmarks.eval_runner import run_evaluation

        summary = await run_evaluation(run_id="bc-full-test")
        categories = {r.scenario.category for r in summary.results}
        assert ScenarioCategory.BROWSECOMP in categories
        bc_results = [
            r for r in summary.results
            if r.scenario.category == ScenarioCategory.BROWSECOMP
        ]
        assert len(bc_results) == len(ALL_BROWSECOMP_SCENARIOS)


# ---------------------------------------------------------------------------
# No live provider tests
# ---------------------------------------------------------------------------


class TestNoLiveProvider:
    def test_no_network_imports(self):
        """Module should not import network or provider libraries."""
        import benchmarks.scenarios_browsecomp_lite as mod
        source = open(mod.__file__).read()
        for lib in ["requests", "httpx", "urllib", "aiohttp", "openai", "anthropic"]:
            assert f"import {lib}" not in source, (
                f"Network library {lib} imported in browsecomp module"
            )

    def test_no_live_flags_in_fixtures(self):
        """Fixture data should not contain live execution flags."""
        for fixture in ALL_BROWSECOMP_FIXTURES:
            combined = fixture.question + fixture.gold_answer
            for doc in fixture.corpus:
                combined += doc.content + doc.title
            assert "--live" not in combined
            assert "--provider" not in combined
            assert "api_key" not in combined.lower()


# ---------------------------------------------------------------------------
# Distractor, temporal, disambiguation coverage tests
# ---------------------------------------------------------------------------


class TestTaskTypeCoverage:
    def test_distractors_present(self):
        """At least some fixtures have distractor documents."""
        total_distractors = sum(
            sum(1 for d in f.corpus if d.is_distractor)
            for f in ALL_BROWSECOMP_FIXTURES
        )
        assert total_distractors >= 6, (
            f"Expected >= 6 distractors total, got {total_distractors}"
        )

    def test_ambiguous_entity_names(self):
        """Disambiguation fixture has same-named entities in multiple docs."""
        fixture = get_fixture("browsecomp-disambiguation")
        # Both documents mention "Dr. James Chen"
        docs_mentioning_chen = [
            d for d in fixture.corpus
            if "James Chen" in d.content and not d.is_distractor
        ]
        assert len(docs_mentioning_chen) >= 2

    def test_timestamp_sensitive_documents(self):
        """Temporal fixture has documents with different timestamps."""
        fixture = get_fixture("browsecomp-temporal")
        timestamps = [d.timestamp for d in fixture.corpus if d.timestamp]
        assert len(set(timestamps)) >= 3, (
            "Temporal fixture needs >= 3 distinct timestamps"
        )

    def test_evidence_chain_multi_doc(self):
        """Evidence chain fixture requires following references across docs."""
        fixture = get_fixture("browsecomp-evidence-chain")
        assert len(fixture.evidence_chain) >= 2
        assert len(fixture.required_doc_ids) >= 2

    def test_conflicting_sources_has_disagreement(self):
        """Conflicting sources fixture has docs with different answers."""
        fixture = get_fixture("browsecomp-conflicting-sources")
        non_distractor_docs = [
            d for d in fixture.corpus if not d.is_distractor
        ]
        assert len(non_distractor_docs) >= 2
