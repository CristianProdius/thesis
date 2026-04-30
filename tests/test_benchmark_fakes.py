"""Tests for offline benchmark fakes."""

from __future__ import annotations

import pytest

from benchmarks.fakes import FakeFoldingService, FakeMemoryService, FakeQueryExecutor
from src.api.schemas import FoldingStats, QueryRequest


def _make_request(**overrides: object) -> QueryRequest:
    defaults: dict = {
        "context": "test context",
        "query": "test query",
        "model": "fake-model",
        "backend": "openai",
    }
    defaults.update(overrides)
    return QueryRequest(**defaults)


# -----------------------------------------------------------------------
# FakeQueryExecutor — baseline behavior
# -----------------------------------------------------------------------


class TestFakeQueryExecutorBaseline:
    async def test_returns_fixed_result(self) -> None:
        executor = FakeQueryExecutor(result="deterministic-answer")
        req = _make_request()
        res = await executor.execute(req, "ctx")

        assert res.result == "deterministic-answer"
        assert res.execution_time == 0.42

    async def test_exposes_deterministic_usage(self) -> None:
        executor = FakeQueryExecutor(
            model_name="test-llm", input_tokens=200, output_tokens=80
        )
        res = await executor.execute(_make_request(), "ctx")

        usage = res.usage["test-llm"]
        assert usage.total_calls == 1
        assert usage.total_input_tokens == 200
        assert usage.total_output_tokens == 80

    async def test_tracks_calls(self) -> None:
        executor = FakeQueryExecutor()
        req = _make_request()
        await executor.execute(req, "ctx-a")
        await executor.execute(req, "ctx-b")

        assert len(executor.calls) == 2
        assert executor.calls[0]["context"] == "ctx-a"
        assert executor.calls[1]["context"] == "ctx-b"

    async def test_no_folding_stats_by_default(self) -> None:
        res = await FakeQueryExecutor().execute(_make_request(), "ctx")
        assert res.folding is None


# -----------------------------------------------------------------------
# FakeQueryExecutor — folding stats passthrough
# -----------------------------------------------------------------------


class TestFakeQueryExecutorFolding:
    async def test_returns_folding_stats_when_configured(self) -> None:
        stats = FoldingStats(
            sessions_used=2,
            total_original_tokens=8000,
            current_tokens=3000,
            compression_ratio=0.375,
            summaries_count=3,
        )
        executor = FakeQueryExecutor(folding_stats=stats)
        res = await executor.execute(_make_request(), "ctx")

        assert res.folding is not None
        assert res.folding.sessions_used == 2
        assert res.folding.compression_ratio == 0.375


# -----------------------------------------------------------------------
# FakeQueryExecutor — failure mode
# -----------------------------------------------------------------------


class TestFakeQueryExecutorFailure:
    async def test_raises_configured_exception(self) -> None:
        executor = FakeQueryExecutor(failure=RuntimeError("provider down"))
        with pytest.raises(RuntimeError, match="provider down"):
            await executor.execute(_make_request(), "ctx")

    async def test_records_call_before_failure(self) -> None:
        executor = FakeQueryExecutor(failure=ValueError("bad input"))
        with pytest.raises(ValueError):
            await executor.execute(_make_request(), "ctx")
        assert len(executor.calls) == 1


# -----------------------------------------------------------------------
# FakeFoldingService — no-fold behavior
# -----------------------------------------------------------------------


class TestFakeFoldingServiceNoFold:
    async def test_passthrough_when_should_not_fold(self) -> None:
        svc = FakeFoldingService(should_fold_result=False)
        req = _make_request()
        result = await svc.fold_context(req, "original context")

        assert result.context == "original context"
        assert result.stats is None

    def test_count_tokens_returns_configured_value(self) -> None:
        svc = FakeFoldingService(token_count=1234)
        assert svc.count_tokens(_make_request(), "ctx") == 1234

    def test_should_fold_returns_configured_value(self) -> None:
        assert not FakeFoldingService(should_fold_result=False).should_fold(
            _make_request(), "ctx"
        )
        assert FakeFoldingService(should_fold_result=True).should_fold(
            _make_request(), "ctx"
        )


# -----------------------------------------------------------------------
# FakeFoldingService — folding behavior
# -----------------------------------------------------------------------


class TestFakeFoldingServiceFolding:
    async def test_returns_stats_when_folding(self) -> None:
        svc = FakeFoldingService(
            should_fold_result=True,
            sessions_used=3,
            original_tokens=10000,
            current_tokens=4000,
            compression_ratio=0.4,
            summaries_count=5,
        )
        result = await svc.fold_context(_make_request(), "long context")

        assert result.stats is not None
        assert result.stats.sessions_used == 3
        assert result.stats.total_original_tokens == 10000
        assert result.stats.current_tokens == 4000
        assert result.stats.summaries_count == 5

    async def test_returns_summary_text_as_context(self) -> None:
        svc = FakeFoldingService(
            should_fold_result=True, summary_text="compressed"
        )
        result = await svc.fold_context(_make_request(), "long context")
        assert result.context == "compressed"

    async def test_tracks_fold_calls(self) -> None:
        svc = FakeFoldingService(should_fold_result=True)
        await svc.fold_context(_make_request(), "ctx1")
        await svc.fold_context(_make_request(), "ctx2")
        assert len(svc.calls) == 2

    async def test_summarize_returns_configured_text(self) -> None:
        svc = FakeFoldingService(summary_text="my summary")
        text = await svc.summarize(_make_request(), [{"role": "user", "content": "hi"}])
        assert text == "my summary"

    def test_recover_folded_state(self) -> None:
        svc = FakeFoldingService(
            summary_text="recovered",
            sessions_used=2,
            original_tokens=6000,
            current_tokens=2500,
        )
        result = svc.recover_folded_state([], {})
        assert result.context == "recovered"
        assert result.stats is not None
        assert result.stats.sessions_used == 2


# -----------------------------------------------------------------------
# FakeFoldingService — failure mode
# -----------------------------------------------------------------------


class TestFakeFoldingServiceFailure:
    async def test_fold_context_raises_on_failure(self) -> None:
        svc = FakeFoldingService(failure=RuntimeError("fold crash"))
        with pytest.raises(RuntimeError, match="fold crash"):
            await svc.fold_context(_make_request(), "ctx")


# -----------------------------------------------------------------------
# FakeMemoryService — baseline retrieval and storage
# -----------------------------------------------------------------------


class TestFakeMemoryServiceBaseline:
    def test_retrieve_returns_configured_context(self) -> None:
        svc = FakeMemoryService(
            context="relevant memories",
            memories_retrieved=5,
            memory_context_tokens=200,
        )
        result = svc.retrieve_for_query("q", "user-1", "sess-1")

        assert result.context == "relevant memories"
        assert result.memories_retrieved == 5
        assert result.memory_context_tokens == 200

    def test_store_returns_configured_count(self) -> None:
        svc = FakeMemoryService(memories_added=2)
        result = svc.store_interaction("q", "a", "user-1", "sess-1")
        assert result.memories_added == 2

    def test_tracks_retrieve_calls(self) -> None:
        svc = FakeMemoryService()
        svc.retrieve_for_query("q1", "u1", "s1")
        svc.retrieve_for_query("q2", "u2", None)

        assert len(svc.retrieve_calls) == 2
        assert svc.retrieve_calls[0]["user_id"] == "u1"
        assert svc.retrieve_calls[1]["session_id"] is None

    def test_tracks_store_calls(self) -> None:
        svc = FakeMemoryService()
        svc.store_interaction("q", "a", "u1", "s1")

        assert len(svc.store_calls) == 1
        assert svc.store_calls[0]["query"] == "q"
        assert svc.store_calls[0]["response"] == "a"


# -----------------------------------------------------------------------
# FakeMemoryService — scoped behavior
# -----------------------------------------------------------------------


class TestFakeMemoryServiceScoped:
    def test_user_scope_recorded(self) -> None:
        svc = FakeMemoryService()
        svc.retrieve_for_query("q", user_id="alice", session_id=None)
        assert svc.retrieve_calls[0]["user_id"] == "alice"
        assert svc.retrieve_calls[0]["session_id"] is None

    def test_session_scope_recorded(self) -> None:
        svc = FakeMemoryService()
        svc.retrieve_for_query("q", user_id=None, session_id="sess-42")
        assert svc.retrieve_calls[0]["session_id"] == "sess-42"


# -----------------------------------------------------------------------
# FakeMemoryService — failure mode
# -----------------------------------------------------------------------


class TestFakeMemoryServiceFailure:
    def test_retrieve_raises_on_failure(self) -> None:
        svc = FakeMemoryService(failure=ConnectionError("storage offline"))
        with pytest.raises(ConnectionError, match="storage offline"):
            svc.retrieve_for_query("q", "u", "s")

    def test_store_raises_on_failure(self) -> None:
        svc = FakeMemoryService(failure=IOError("disk full"))
        with pytest.raises(IOError, match="disk full"):
            svc.store_interaction("q", "a", "u", "s")


# -----------------------------------------------------------------------
# Production isolation check
# -----------------------------------------------------------------------


class TestProductionIsolation:
    """Verify that benchmark fakes are NOT imported by production modules."""

    def test_fakes_not_in_src_imports(self) -> None:
        import importlib
        import pkgutil

        import src

        for importer, modname, _ispkg in pkgutil.walk_packages(
            src.__path__, prefix="src."
        ):
            try:
                mod = importlib.import_module(modname)
            except Exception:
                continue
            source_file = getattr(mod, "__file__", "") or ""
            if "benchmarks" in source_file:
                continue
            for attr_name in dir(mod):
                obj = getattr(mod, attr_name, None)
                module = getattr(obj, "__module__", "") or ""
                assert "benchmarks.fakes" not in module, (
                    f"Production module {modname} imports {attr_name} from benchmarks.fakes"
                )
