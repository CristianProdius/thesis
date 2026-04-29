"""
Context Folding Unit Tests
"""

import pytest
from src.api.schemas import QueryRequest
from src.folding.context_folder import ContextFoldingEngine, FoldingConfig, FoldingState
from src.folding.prompts import (
    SUMMARY_PROMPT_CODE,
    SUMMARY_PROMPT_SEARCH,
    get_summary_prompt,
)
from src.folding.utils import extract_summary, format_continuation_prompt
from src.services.folding_service import ContextFoldingService


class TestFoldingConfig:
    """Test FoldingConfig dataclass."""

    def test_default_values(self):
        config = FoldingConfig()
        assert config.max_tokens == 128000
        assert config.fold_threshold == 0.95
        assert config.max_sessions == 10
        assert config.workflow == "general"

    def test_custom_values(self):
        config = FoldingConfig(
            max_tokens=64000,
            fold_threshold=0.8,
            max_sessions=5,
            workflow="code"
        )
        assert config.max_tokens == 64000
        assert config.fold_threshold == 0.8
        assert config.max_sessions == 5
        assert config.workflow == "code"


class TestFoldingState:
    """Test FoldingState dataclass."""

    def test_default_values(self):
        state = FoldingState()
        assert state.session_count == 0
        assert state.total_original_tokens == 0
        assert state.current_tokens == 0
        assert state.summaries == []
        assert state.fold_events == []


class TestContextFoldingEngine:
    """Test ContextFoldingEngine."""

    @pytest.fixture
    def mock_summarizer(self):
        async def summarizer(messages):
            return "<summary>Test summary of conversation</summary>"
        return summarizer

    @pytest.fixture
    def engine(self, mock_summarizer):
        config = FoldingConfig(max_tokens=1000, fold_threshold=0.8)
        return ContextFoldingEngine(config, mock_summarizer)

    def test_count_tokens(self, engine):
        messages = [
            {"role": "user", "content": "Hello world"},
            {"role": "assistant", "content": "Hi there"}
        ]
        tokens = engine.count_tokens(messages)
        assert tokens > 0
        assert isinstance(tokens, int)

    def test_should_fold_under_threshold(self, engine):
        messages = [{"role": "user", "content": "Short message"}]
        assert not engine.should_fold(messages)

    def test_should_fold_over_threshold(self, engine):
        # Create messages that exceed 80% of 1000 tokens (need >800 tokens)
        # tiktoken encodes "word " as ~1-2 tokens, so need ~1000 words
        long_content = "word " * 1000  # ~1000+ tokens
        messages = [{"role": "user", "content": long_content}]
        assert engine.should_fold(messages)

    def test_should_fold_respects_max_sessions(self, engine):
        engine.state.session_count = 10  # At max
        long_content = "word " * 500
        messages = [{"role": "user", "content": long_content}]
        assert not engine.should_fold(messages)

    @pytest.mark.asyncio
    async def test_fold(self, engine):
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
            {"role": "user", "content": "How are you?"},
        ]

        result = await engine.fold(messages)

        assert len(result) == 2
        assert result[0]["role"] == "assistant"
        assert result[1]["role"] == "user"
        assert "previous session" in result[1]["content"]
        assert engine.state.session_count == 1
        assert len(engine.state.summaries) == 1

    def test_get_stats(self, engine):
        engine.state.session_count = 2
        engine.state.total_original_tokens = 5000
        engine.state.current_tokens = 1000

        stats = engine.get_stats()

        assert stats["sessions_used"] == 3
        assert stats["total_original_tokens"] == 5000
        assert stats["compression_ratio"] == 5.0

    def test_reset(self, engine):
        engine.state.session_count = 5
        engine.state.summaries = ["test"]

        engine.reset()

        assert engine.state.session_count == 0
        assert engine.state.summaries == []


class TestContextFoldingService:
    """Test the query-facing folding service boundary."""

    @pytest.mark.asyncio
    async def test_folds_over_threshold_context_and_returns_public_stats(self):
        summarizer_calls = []

        async def summarizer(messages):
            summarizer_calls.append(messages)
            return "<summary>Short summary</summary>"

        service = ContextFoldingService(summarizer=summarizer)
        request = QueryRequest(
            context="word " * 1500,
            query="query",
            fold_enabled=True,
            max_tokens=1000,
        )

        assert service.count_tokens(request, request.context) > 950
        assert service.should_fold(request, request.context) is True

        folded = await service.fold_context(request, request.context)

        assert "Short summary" in folded.context
        assert "previous session" in folded.context
        assert len(summarizer_calls) == 1
        assert folded.stats is not None
        assert folded.stats.sessions_used == 2
        assert folded.stats.summaries_count == 1
        assert folded.stats.total_original_tokens > folded.stats.current_tokens
        assert folded.stats.compression_ratio > 1.0

    @pytest.mark.asyncio
    async def test_folding_list_context_preserves_rolled_back_latest_messages(self):
        summarizer_calls = []

        async def summarizer(messages):
            summarizer_calls.append(messages)
            return "<summary>Earlier context summary</summary>"

        service = ContextFoldingService(summarizer=summarizer)
        request = QueryRequest(
            context=[
                {"role": "system", "content": "system context"},
                {"role": "user", "content": "word " * 1500},
                {"role": "assistant", "content": "ASSISTANT_TAIL_SENTINEL"},
                {"role": "user", "content": "USER_TAIL_SENTINEL"},
            ],
            query="query",
            fold_enabled=True,
            max_tokens=1000,
        )

        folded = await service.fold_context(request, request.context)

        assert "Earlier context summary" in folded.context
        assert "ASSISTANT_TAIL_SENTINEL" in folded.context
        assert "USER_TAIL_SENTINEL" in folded.context
        assert "ASSISTANT_TAIL_SENTINEL" not in str(summarizer_calls[0])
        assert "USER_TAIL_SENTINEL" not in str(summarizer_calls[0])

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("workflow", "prompt_marker"),
        [
            ("code", "CODE_STATE"),
            ("search", "RESEARCH STATE"),
            ("general", "Original Task"),
        ],
    )
    async def test_summarize_appends_workflow_specific_prompt(self, workflow, prompt_marker):
        summarizer_calls = []

        async def summarizer(messages):
            summarizer_calls.append(messages)
            return "<summary>Prompted summary</summary>"

        service = ContextFoldingService(summarizer=summarizer)
        request = QueryRequest(
            context="word " * 1500,
            query="query",
            fold_enabled=True,
            fold_workflow=workflow,
            max_tokens=1000,
        )

        await service.fold_context(request, request.context)

        assert summarizer_calls
        prompt_message = summarizer_calls[0][-1]
        assert prompt_message["role"] == "user"
        assert prompt_marker in prompt_message["content"]
        assert prompt_message["content"] == get_summary_prompt(workflow)

    @pytest.mark.asyncio
    async def test_fold_enabled_under_threshold_returns_noop_public_stats(self):
        service = ContextFoldingService()
        request = QueryRequest(
            context="short context",
            query="query",
            fold_enabled=True,
            max_tokens=1000,
        )

        folded = await service.fold_context(request, request.context)

        assert folded.context == "short context"
        assert folded.stats is not None
        assert folded.stats.sessions_used == 1
        assert folded.stats.total_original_tokens == folded.stats.current_tokens
        assert folded.stats.compression_ratio == 1.0
        assert folded.stats.summaries_count == 0

    @pytest.mark.asyncio
    async def test_over_threshold_context_without_summarizer_fails_instead_of_truncating(self):
        service = ContextFoldingService()
        request = QueryRequest(
            context=("word " * 1500) + "TAIL_SENTINEL_MUST_NOT_DISAPPEAR",
            query="query",
            fold_enabled=True,
            max_tokens=1000,
        )

        with pytest.raises(RuntimeError, match="summarizer"):
            await service.fold_context(request, request.context)

    @pytest.mark.asyncio
    async def test_service_exposes_explicit_policy_summary_and_recovery_methods(self):
        summarizer_calls = []

        async def summarizer(messages):
            summarizer_calls.append(messages)
            return "<summary>Explicit summary</summary>"

        service = ContextFoldingService(summarizer=summarizer)
        request = QueryRequest(
            context="word " * 1500,
            query="query",
            fold_enabled=True,
            max_tokens=1000,
        )
        messages = service.to_messages(request.context)

        assert service.count_tokens(request, request.context) > 950
        assert service.should_fold(request, request.context) is True
        assert await service.summarize(request, messages) == "<summary>Explicit summary</summary>"
        assert "Original Task" in summarizer_calls[0][-1]["content"]
        recovered = service.recover_folded_state(
            [
                {"role": "assistant", "content": "ack"},
                {"role": "user", "content": "summary"},
            ],
            {
                "sessions_used": 2,
                "total_original_tokens": 1000,
                "current_tokens": 100,
                "compression_ratio": 10.0,
                "summaries_count": 1,
            },
        )

        assert "summary" in recovered.context
        assert recovered.stats is not None
        assert recovered.stats.sessions_used == 2


class TestPrompts:
    """Test prompt utilities."""

    def test_get_summary_prompt_code(self):
        prompt = get_summary_prompt("code")
        assert prompt == SUMMARY_PROMPT_CODE
        assert "CODE_STATE" in prompt

    def test_get_summary_prompt_search(self):
        prompt = get_summary_prompt("search")
        assert prompt == SUMMARY_PROMPT_SEARCH
        assert "RESEARCH STATE" in prompt

    def test_get_summary_prompt_general(self):
        prompt = get_summary_prompt("general")
        assert "Original Task" in prompt

    def test_get_summary_prompt_default(self):
        prompt = get_summary_prompt("unknown")
        assert prompt == get_summary_prompt("general")


class TestUtils:
    """Test utility functions."""

    def test_extract_summary_with_tags(self):
        text = "Some text <summary>This is the summary</summary> more text"
        result = extract_summary(text)
        assert result == "This is the summary"

    def test_extract_summary_multiple_tags(self):
        text = "<summary>First</summary> text <summary>Second</summary>"
        result = extract_summary(text)
        assert result == "Second"  # Returns last match

    def test_extract_summary_no_tags(self):
        text = "Just plain text without tags"
        result = extract_summary(text)
        assert result == "Just plain text without tags"

    def test_format_continuation_prompt(self):
        summary = "Previous work completed X, Y, Z"
        result = format_continuation_prompt(summary)
        assert "previous session" in result
        assert summary in result
        assert "continue" in result.lower()
