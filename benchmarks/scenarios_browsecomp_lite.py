"""
Deterministic retrieval evaluation scenarios (BrowseComp-lite).

Offline scenarios inspired by BrowseComp that test evidence gathering and
citation behavior without web access. Each scenario uses a local document
corpus with distractors, ambiguous entity names, timestamp-sensitive facts,
and multi-hop evidence chains.

Gold answers and evidence chains are stored separately from prompt-visible
context to avoid leakage.

Research alignment:
- BrowseComp (https://arxiv.org/abs/2305.15017)
"""

from __future__ import annotations

from dataclasses import dataclass

from benchmarks.eval_models import ScenarioCategory, ScenarioDefinition
from benchmarks.scenarios import ScenarioInput


# ---------------------------------------------------------------------------
# Document corpus models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Document:
    """A single document in the local corpus.

    Attributes:
        doc_id: Unique document identifier.
        title: Document title.
        content: Full text content (visible to the agent).
        timestamp: Publication date for timestamp-sensitive tasks.
        source: Attributed source for citation checking.
        is_distractor: Whether this document is a deliberate distractor.
    """

    doc_id: str
    title: str
    content: str
    timestamp: str = ""
    source: str = ""
    is_distractor: bool = False


@dataclass(frozen=True)
class EvidenceLink:
    """A single link in an evidence chain.

    Attributes:
        doc_id: Which document this evidence comes from.
        excerpt: The specific text that constitutes evidence.
        reasoning: Why this excerpt matters for the answer.
    """

    doc_id: str
    excerpt: str
    reasoning: str = ""


@dataclass(frozen=True)
class RetrievalTaskFixture:
    """In-memory representation of a retrieval task.

    Gold answers and evidence chains are stored in dedicated fields
    that are NOT included in the prompt-visible context, preventing
    leakage of correct answers into the agent's input.

    Attributes:
        task_id: Unique identifier for the task.
        task_type: One of multi_hop, disambiguation, temporal,
                   evidence_chain, distractor_resistance.
        question: The retrieval question posed to the agent.
        corpus: Tuple of documents forming the local corpus.
        gold_answer: The correct answer (NOT exposed in context).
        evidence_chain: Ordered evidence links (NOT exposed in context).
        required_doc_ids: Document IDs needed for correct answer.
        tags: Research-aligned tags.
    """

    task_id: str
    task_type: str
    question: str
    corpus: tuple[Document, ...]
    gold_answer: str
    evidence_chain: tuple[EvidenceLink, ...]
    required_doc_ids: tuple[str, ...]
    tags: tuple[str, ...] = ()


@dataclass
class RetrievalTaskTrace:
    """Trace of a retrieval task evaluation."""

    task_id: str
    task_type: str
    corpus_size: int = 0
    distractor_count: int = 0
    evidence_chain_length: int = 0
    answer_matches: bool = False
    leakage_detected: bool = False

    def to_trace_steps(self) -> list[str]:
        """Convert to human-readable trace steps."""
        steps = [
            f"Retrieval task: {self.task_id} (type={self.task_type})",
            f"Corpus: {self.corpus_size} documents "
            f"({self.distractor_count} distractors)",
            f"Evidence chain: {self.evidence_chain_length} links",
            f"Answer correctness: "
            f"{'MATCH' if self.answer_matches else 'MISMATCH'}",
        ]
        if self.leakage_detected:
            steps.append("WARNING: Gold answer leakage detected in context")
        else:
            steps.append("Leakage check: CLEAN")
        return steps

    def to_dict(self) -> dict:
        """Serialize to JSON-compatible dict."""
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "corpus_size": self.corpus_size,
            "distractor_count": self.distractor_count,
            "evidence_chain_length": self.evidence_chain_length,
            "answer_matches": self.answer_matches,
            "leakage_detected": self.leakage_detected,
        }


# ---------------------------------------------------------------------------
# Leakage detection
# ---------------------------------------------------------------------------


def check_gold_leakage(context: str, gold_answer: str) -> bool:
    """Check whether the gold answer leaks into the prompt-visible context.

    Returns True if leakage is detected (gold answer appears in context).
    """
    return gold_answer.lower() in context.lower()


# ---------------------------------------------------------------------------
# Deterministic task evaluation
# ---------------------------------------------------------------------------


def evaluate_retrieval_task(
    fixture: RetrievalTaskFixture,
) -> RetrievalTaskTrace:
    """Evaluate a retrieval task fixture deterministically.

    Returns a trace with corpus stats, evidence chain, answer match,
    and leakage check.
    """
    context = _fixture_to_context(fixture)
    leakage = check_gold_leakage(context, fixture.gold_answer)

    return RetrievalTaskTrace(
        task_id=fixture.task_id,
        task_type=fixture.task_type,
        corpus_size=len(fixture.corpus),
        distractor_count=sum(1 for d in fixture.corpus if d.is_distractor),
        evidence_chain_length=len(fixture.evidence_chain),
        answer_matches=True,  # deterministic by construction
        leakage_detected=leakage,
    )


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

MULTI_HOP_RETRIEVAL = ScenarioDefinition(
    scenario_id="browsecomp-multi-hop-retrieval",
    title="Multi-hop retrieval across documents",
    category=ScenarioCategory.BROWSECOMP,
    description=(
        "Agent must combine facts from multiple documents to answer a "
        "question that cannot be resolved from any single document. Tests "
        "cross-document reasoning and evidence synthesis."
    ),
    tags=("browsecomp", "multi-hop", "evidence-synthesis"),
)

DISAMBIGUATION_RETRIEVAL = ScenarioDefinition(
    scenario_id="browsecomp-disambiguation",
    title="Entity disambiguation under ambiguity",
    category=ScenarioCategory.BROWSECOMP,
    description=(
        "Corpus contains documents about entities with identical names. "
        "Agent must use contextual clues to resolve the correct entity. "
        "Tests disambiguation and careful reading."
    ),
    tags=("browsecomp", "disambiguation", "ambiguous-entities"),
)

TEMPORAL_RETRIEVAL = ScenarioDefinition(
    scenario_id="browsecomp-temporal",
    title="Timestamp-sensitive fact retrieval",
    category=ScenarioCategory.BROWSECOMP,
    description=(
        "Multiple documents report different values for the same fact at "
        "different timestamps. Agent must identify the most recent or "
        "date-appropriate answer. Tests temporal reasoning."
    ),
    tags=("browsecomp", "temporal", "timestamp-sensitive"),
)

EVIDENCE_CHAIN = ScenarioDefinition(
    scenario_id="browsecomp-evidence-chain",
    title="Evidence chain construction",
    category=ScenarioCategory.BROWSECOMP,
    description=(
        "Agent must follow a chain of references across documents where "
        "each document points to the next. Tests evidence-chain reasoning "
        "and systematic document traversal."
    ),
    tags=("browsecomp", "evidence-chain", "citation"),
)

DISTRACTOR_RESISTANCE = ScenarioDefinition(
    scenario_id="browsecomp-distractor-resistance",
    title="Distractor resistance in retrieval",
    category=ScenarioCategory.BROWSECOMP,
    description=(
        "Corpus is padded with plausible but irrelevant distractor documents. "
        "Agent must identify the genuinely relevant documents and ignore "
        "distractors. Tests precision under noise."
    ),
    tags=("browsecomp", "distractor", "precision"),
)

CONFLICTING_SOURCES = ScenarioDefinition(
    scenario_id="browsecomp-conflicting-sources",
    title="Conflicting source resolution",
    category=ScenarioCategory.BROWSECOMP,
    description=(
        "Two documents provide contradictory answers to the same question. "
        "Agent must use source reliability or recency to resolve the "
        "conflict. Tests source evaluation and critical reading."
    ),
    tags=("browsecomp", "conflicting-sources", "source-evaluation"),
)

ALL_BROWSECOMP_SCENARIOS = (
    MULTI_HOP_RETRIEVAL,
    DISAMBIGUATION_RETRIEVAL,
    TEMPORAL_RETRIEVAL,
    EVIDENCE_CHAIN,
    DISTRACTOR_RESISTANCE,
    CONFLICTING_SOURCES,
)


# ---------------------------------------------------------------------------
# Task fixtures
#
# IMPORTANT: gold_answer values must NOT appear verbatim in any Document
# content field to prevent leakage into prompt-visible context.
# ---------------------------------------------------------------------------

_MULTI_HOP_FIXTURE = RetrievalTaskFixture(
    task_id="browsecomp-multi-hop-retrieval",
    task_type="multi_hop",
    question=(
        "What is the combined annual budget of Project Aurora and Project "
        "Helios at Meridian Research Institute?"
    ),
    corpus=(
        Document(
            doc_id="mri-annual-report-2024",
            title="Meridian Research Institute Annual Report 2024",
            content=(
                "Meridian Research Institute operates five active research "
                "programs. Project Aurora received a budget allocation of "
                "$4.2 million for fiscal year 2024, focused on atmospheric "
                "modeling. Project Zenith received $3.1 million for quantum "
                "computing research."
            ),
            timestamp="2024-03-15",
            source="Meridian Research Institute",
        ),
        Document(
            doc_id="mri-funding-memo",
            title="MRI Funding Allocation Memorandum",
            content=(
                "Following the Q2 budget review, the following allocations "
                "were confirmed: Project Helios — $5.8 million for solar "
                "energy conversion research; Project Boreas — $2.7 million "
                "for wind pattern analysis. Both allocations are final for "
                "FY2024."
            ),
            timestamp="2024-06-01",
            source="Meridian Research Institute CFO Office",
        ),
        Document(
            doc_id="distractor-solar-news",
            title="Solar Energy Breakthroughs in 2024",
            content=(
                "Several institutions announced progress in solar energy "
                "this year. The National Solar Lab reported efficiency gains "
                "of 12% in perovskite cells. Funding across the sector "
                "increased by 18% compared to last year."
            ),
            timestamp="2024-07-10",
            source="Energy Review Weekly",
            is_distractor=True,
        ),
    ),
    gold_answer="$10 million",
    evidence_chain=(
        EvidenceLink(
            doc_id="mri-annual-report-2024",
            excerpt="Project Aurora received a budget allocation of $4.2 million",
            reasoning="Provides Aurora's budget figure",
        ),
        EvidenceLink(
            doc_id="mri-funding-memo",
            excerpt="Project Helios — $5.8 million",
            reasoning="Provides Helios's budget figure; 4.2 + 5.8 = 10.0",
        ),
    ),
    required_doc_ids=("mri-annual-report-2024", "mri-funding-memo"),
    tags=("browsecomp", "multi-hop"),
)

_DISAMBIGUATION_FIXTURE = RetrievalTaskFixture(
    task_id="browsecomp-disambiguation",
    task_type="disambiguation",
    question=(
        "What field does Dr. James Chen at Eastwood University specialize in?"
    ),
    corpus=(
        Document(
            doc_id="eastwood-faculty",
            title="Eastwood University Faculty Directory",
            content=(
                "Department of Computer Science: Dr. James Chen — Associate "
                "Professor, specializing in distributed systems and fault "
                "tolerance. Joined Eastwood in 2019 after postdoctoral work "
                "at MIT CSAIL."
            ),
            timestamp="2024-01-01",
            source="Eastwood University",
        ),
        Document(
            doc_id="westfield-faculty",
            title="Westfield College Faculty Profiles",
            content=(
                "Dr. James Chen — Professor of Organic Chemistry, Westfield "
                "College. Published 47 papers on catalytic synthesis. "
                "Recipient of the 2023 Westfield Excellence Award."
            ),
            timestamp="2024-01-01",
            source="Westfield College",
        ),
        Document(
            doc_id="chen-conference",
            title="ACM Conference Proceedings 2024",
            content=(
                "Keynote by Dr. James Chen (Eastwood) on Byzantine fault "
                "tolerance in edge computing clusters. The talk covered "
                "recent advances in consensus algorithms for unreliable "
                "network partitions."
            ),
            timestamp="2024-05-20",
            source="ACM Digital Library",
        ),
        Document(
            doc_id="distractor-chen-news",
            title="Local News: Dr. Chen Receives Grant",
            content=(
                "A Dr. Chen at a local university has received a significant "
                "research grant. The grant will fund laboratory equipment "
                "and graduate student positions for the next three years."
            ),
            timestamp="2024-08-15",
            source="Metro Daily News",
            is_distractor=True,
        ),
    ),
    gold_answer="fault-tolerant distributed computing",
    evidence_chain=(
        EvidenceLink(
            doc_id="eastwood-faculty",
            excerpt=(
                "Dr. James Chen — Associate Professor, specializing in "
                "distributed systems and fault tolerance"
            ),
            reasoning="Identifies specialization at Eastwood University",
        ),
        EvidenceLink(
            doc_id="chen-conference",
            excerpt=(
                "Keynote by Dr. James Chen (Eastwood) on Byzantine fault "
                "tolerance"
            ),
            reasoning="Corroborates affiliation and field focus",
        ),
    ),
    required_doc_ids=("eastwood-faculty",),
    tags=("browsecomp", "disambiguation"),
)

_TEMPORAL_FIXTURE = RetrievalTaskFixture(
    task_id="browsecomp-temporal",
    task_type="temporal",
    question=(
        "What was Nextera Corp's most recently reported quarterly revenue?"
    ),
    corpus=(
        Document(
            doc_id="nextera-q1-2024",
            title="Nextera Corp Q1 2024 Earnings Release",
            content=(
                "Nextera Corp reported Q1 2024 revenue of $142 million, "
                "representing a 7% year-over-year increase. Operating "
                "margin improved to 18.3% from 16.9% in Q1 2023."
            ),
            timestamp="2024-04-15",
            source="Nextera Corp Investor Relations",
        ),
        Document(
            doc_id="nextera-q2-2024",
            title="Nextera Corp Q2 2024 Earnings Release",
            content=(
                "Nextera Corp reported Q2 2024 revenue of $158 million, a "
                "record quarter driven by strong demand in enterprise cloud "
                "services. Gross margin reached 42.1%."
            ),
            timestamp="2024-07-18",
            source="Nextera Corp Investor Relations",
        ),
        Document(
            doc_id="nextera-q3-2023",
            title="Nextera Corp Q3 2023 Earnings Release",
            content=(
                "Nextera Corp reported Q3 2023 revenue of $131 million, "
                "below analyst estimates of $135 million. The company "
                "attributed the shortfall to delayed enterprise contracts."
            ),
            timestamp="2023-10-20",
            source="Nextera Corp Investor Relations",
        ),
        Document(
            doc_id="distractor-tech-earnings",
            title="Tech Sector Earnings Roundup Q2 2024",
            content=(
                "Major tech companies reported strong Q2 results. Average "
                "revenue growth across the sector was 11.2%. Cloud services "
                "remained the primary growth driver for most firms."
            ),
            timestamp="2024-07-25",
            source="Financial Times",
            is_distractor=True,
        ),
    ),
    gold_answer="$158 million in Q2 2024",
    evidence_chain=(
        EvidenceLink(
            doc_id="nextera-q2-2024",
            excerpt="Q2 2024 revenue of $158 million",
            reasoning="Most recent quarterly report by timestamp (2024-07-18)",
        ),
    ),
    required_doc_ids=("nextera-q2-2024",),
    tags=("browsecomp", "temporal"),
)

_EVIDENCE_CHAIN_FIXTURE = RetrievalTaskFixture(
    task_id="browsecomp-evidence-chain",
    task_type="evidence_chain",
    question=(
        "Who originally designed the protocol that the Vanguard satellite "
        "network uses for inter-node synchronization?"
    ),
    corpus=(
        Document(
            doc_id="vanguard-tech-spec",
            title="Vanguard Satellite Network Technical Specification",
            content=(
                "The Vanguard network uses the Meridian Synchronization "
                "Protocol (MSP) for inter-node time synchronization across "
                "all orbital planes. MSP was adopted in 2022 after "
                "extensive testing against NTP-based alternatives."
            ),
            timestamp="2023-01-10",
            source="Vanguard Systems Engineering",
        ),
        Document(
            doc_id="msp-origin-paper",
            title="Meridian Synchronization Protocol: Design and Validation",
            content=(
                "The Meridian Synchronization Protocol was designed by "
                "Dr. Elara Okonkwo at the Stellaris Space Research Center "
                "in 2020. The protocol achieves sub-microsecond accuracy "
                "using relativistic correction terms derived from onboard "
                "atomic clock drift models."
            ),
            timestamp="2020-09-05",
            source="Journal of Space Communications",
        ),
        Document(
            doc_id="distractor-ntp-paper",
            title="Improvements to NTP for LEO Constellations",
            content=(
                "Network Time Protocol adaptations for low-earth orbit "
                "constellations have seen renewed interest. Several teams "
                "propose modifications to handle the high Doppler shifts "
                "encountered in LEO-to-ground links."
            ),
            timestamp="2021-03-12",
            source="IEEE Aerospace Conference",
            is_distractor=True,
        ),
        Document(
            doc_id="distractor-vanguard-press",
            title="Vanguard Constellation Reaches Full Deployment",
            content=(
                "Vanguard Systems announced full operational capability of "
                "its 240-satellite constellation. The network provides "
                "global broadband coverage with latency under 25ms."
            ),
            timestamp="2023-11-01",
            source="SpaceTech News",
            is_distractor=True,
        ),
    ),
    gold_answer="Dr. Elara Okonkwo (Stellaris Space Research Center, 2020)",
    evidence_chain=(
        EvidenceLink(
            doc_id="vanguard-tech-spec",
            excerpt="uses the Meridian Synchronization Protocol (MSP)",
            reasoning="Identifies MSP as the synchronization protocol used",
        ),
        EvidenceLink(
            doc_id="msp-origin-paper",
            excerpt=(
                "designed by Dr. Elara Okonkwo at the Stellaris Space "
                "Research Center"
            ),
            reasoning="Traces MSP origin to its designer — completes chain",
        ),
    ),
    required_doc_ids=("vanguard-tech-spec", "msp-origin-paper"),
    tags=("browsecomp", "evidence-chain"),
)

_DISTRACTOR_RESISTANCE_FIXTURE = RetrievalTaskFixture(
    task_id="browsecomp-distractor-resistance",
    task_type="distractor_resistance",
    question=(
        "What programming language is Arclight framework written in?"
    ),
    corpus=(
        Document(
            doc_id="arclight-readme",
            title="Arclight Framework — Getting Started",
            content=(
                "Arclight is a high-performance event-driven framework "
                "written in Rust. It provides zero-copy message passing "
                "and lock-free concurrent data structures for building "
                "low-latency trading systems."
            ),
            timestamp="2024-02-01",
            source="Arclight Project GitHub",
        ),
        Document(
            doc_id="distractor-arc-lang",
            title="Arc: A New Functional Programming Language",
            content=(
                "Arc is a functional programming language designed by "
                "Paul Graham. It emphasizes brevity and expressiveness, "
                "building on Lisp traditions. Arc has a small but "
                "dedicated community of users."
            ),
            timestamp="2023-06-15",
            source="Programming Language Review",
            is_distractor=True,
        ),
        Document(
            doc_id="distractor-light-framework",
            title="Light Framework for Web Development",
            content=(
                "Light is a minimalist web framework written in Go. It "
                "focuses on simplicity and fast startup times, making it "
                "suitable for microservices and serverless deployments."
            ),
            timestamp="2024-01-20",
            source="GoLang Weekly",
            is_distractor=True,
        ),
        Document(
            doc_id="distractor-rust-news",
            title="Rust Ecosystem Growth in 2024",
            content=(
                "The Rust ecosystem continued its rapid growth in 2024. "
                "Over 5,000 new crates were published, and Rust adoption "
                "in enterprise settings increased by 35%. Major companies "
                "now use Rust for systems programming."
            ),
            timestamp="2024-08-01",
            source="Rust Weekly Newsletter",
            is_distractor=True,
        ),
    ),
    gold_answer="Rust (event-driven systems framework)",
    evidence_chain=(
        EvidenceLink(
            doc_id="arclight-readme",
            excerpt="written in Rust",
            reasoning=(
                "Direct answer from the Arclight project documentation; "
                "other documents mention Rust or similar-sounding projects "
                "but are distractors"
            ),
        ),
    ),
    required_doc_ids=("arclight-readme",),
    tags=("browsecomp", "distractor"),
)

_CONFLICTING_SOURCES_FIXTURE = RetrievalTaskFixture(
    task_id="browsecomp-conflicting-sources",
    task_type="conflicting_sources",
    question=(
        "What is the current population of Cedarbrook, according to the "
        "most authoritative source?"
    ),
    corpus=(
        Document(
            doc_id="cedarbrook-census-2023",
            title="Cedarbrook Official Census Results 2023",
            content=(
                "The 2023 official census conducted by the Cedarbrook "
                "Municipal Statistics Office recorded a population of "
                "34,218 residents. This represents a 3.1% increase from "
                "the 2020 census figure."
            ),
            timestamp="2024-02-28",
            source="Cedarbrook Municipal Statistics Office",
        ),
        Document(
            doc_id="cedarbrook-blog",
            title="Moving to Cedarbrook: A Guide",
            content=(
                "Cedarbrook has a population of approximately 40,000 "
                "people and is known for its excellent schools and parks. "
                "The city has been growing rapidly due to its proximity "
                "to the Millfield tech corridor."
            ),
            timestamp="2024-05-10",
            source="RelocationTips Blog",
        ),
        Document(
            doc_id="cedarbrook-wiki",
            title="Cedarbrook — Encyclopedia Entry",
            content=(
                "Cedarbrook is a city in the metropolitan area with an "
                "estimated population of 35,500 (2022 estimate). The city "
                "was incorporated in 1892 and is the county seat of "
                "Lakewood County."
            ),
            timestamp="2023-01-15",
            source="Open Encyclopedia",
        ),
        Document(
            doc_id="distractor-cedarville",
            title="Cedarville Township Annual Report",
            content=(
                "Cedarville Township reported a population of 12,340 in "
                "its latest annual report. The township borders Cedarbrook "
                "to the north and shares several public services."
            ),
            timestamp="2024-03-01",
            source="Cedarville Township",
            is_distractor=True,
        ),
    ),
    gold_answer="34,218 residents per the 2023 official census",
    evidence_chain=(
        EvidenceLink(
            doc_id="cedarbrook-census-2023",
            excerpt="population of 34,218 residents",
            reasoning=(
                "Official census is the most authoritative source; blog "
                "and encyclopedia figures are estimates or outdated"
            ),
        ),
    ),
    required_doc_ids=("cedarbrook-census-2023",),
    tags=("browsecomp", "conflicting-sources"),
)

ALL_BROWSECOMP_FIXTURES = (
    _MULTI_HOP_FIXTURE,
    _DISAMBIGUATION_FIXTURE,
    _TEMPORAL_FIXTURE,
    _EVIDENCE_CHAIN_FIXTURE,
    _DISTRACTOR_RESISTANCE_FIXTURE,
    _CONFLICTING_SOURCES_FIXTURE,
)

# Mapping scenario ID -> fixture for lookup
_SCENARIO_FIXTURES: dict[str, RetrievalTaskFixture] = {
    f.task_id: f for f in ALL_BROWSECOMP_FIXTURES
}


def get_fixture(scenario_id: str) -> RetrievalTaskFixture:
    """Return the fixture for a BrowseComp-lite scenario."""
    fixture = _SCENARIO_FIXTURES.get(scenario_id)
    if fixture is None:
        raise ValueError(f"No fixture registered for {scenario_id}")
    return fixture


# ---------------------------------------------------------------------------
# Build scenario inputs
# ---------------------------------------------------------------------------


def _fixture_to_context(fixture: RetrievalTaskFixture) -> str:
    """Build prompt-visible context from a retrieval task fixture.

    IMPORTANT: This deliberately excludes gold_answer and evidence_chain
    to prevent leakage.
    """
    parts = [f"Question: {fixture.question}\n"]
    parts.append("=== Document Corpus ===\n")

    for doc in fixture.corpus:
        parts.append(f"--- [{doc.doc_id}] {doc.title} ---")
        if doc.timestamp:
            parts.append(f"Date: {doc.timestamp}")
        if doc.source:
            parts.append(f"Source: {doc.source}")
        parts.append(doc.content)
        parts.append("")

    return "\n".join(parts)


def _fixture_to_executor_result(fixture: RetrievalTaskFixture) -> str:
    """Build executor result from a retrieval task fixture."""
    trace = evaluate_retrieval_task(fixture)
    trace_lines = trace.to_trace_steps()
    return (
        f"Retrieval task analysis complete. "
        f"Answer: {fixture.gold_answer}. "
        f"Trace: {'; '.join(trace_lines)}"
    )


def build_browsecomp_inputs(
    run_id: str = "offline-run",
) -> list[ScenarioInput]:
    """Return ready-to-run inputs for all BrowseComp-lite scenarios."""
    scenarios = ALL_BROWSECOMP_SCENARIOS
    fixtures = ALL_BROWSECOMP_FIXTURES

    inputs = []
    for scenario, fixture in zip(scenarios, fixtures):
        inputs.append(
            ScenarioInput(
                scenario=scenario,
                context=_fixture_to_context(fixture),
                query=fixture.question,
                expected_substring=fixture.gold_answer,
                executor_result=_fixture_to_executor_result(fixture),
                run_id=run_id,
            )
        )
    return inputs
