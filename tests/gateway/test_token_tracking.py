"""Tests for token usage tracking across the observability stack."""

from __future__ import annotations

import pytest

from llm_rosetta_gateway.observability.metrics import MetricsCollector
from llm_rosetta_gateway.observability.request_log import RequestLog, RequestLogEntry


class TestRequestLogEntryTokenFields:
    @pytest.mark.asyncio
    async def test_create_with_tokens(self):
        entry = RequestLogEntry.create(
            model="gpt-4o",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=False,
            status_code=200,
            duration_ms=150.0,
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
        )
        assert entry.input_tokens == 100
        assert entry.output_tokens == 50
        assert entry.total_tokens == 150

    @pytest.mark.asyncio
    async def test_create_without_tokens(self):
        entry = RequestLogEntry.create(
            model="gpt-4o",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=False,
            status_code=200,
            duration_ms=150.0,
        )
        assert entry.input_tokens is None
        assert entry.output_tokens is None
        assert entry.total_tokens is None

    @pytest.mark.asyncio
    async def test_to_dict_includes_tokens(self):
        entry = RequestLogEntry.create(
            model="gpt-4o",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=False,
            status_code=200,
            duration_ms=150.0,
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
        )
        d = entry.to_dict()
        assert d["input_tokens"] == 100
        assert d["output_tokens"] == 50
        assert d["total_tokens"] == 150

    @pytest.mark.asyncio
    async def test_to_dict_omits_none_tokens(self):
        entry = RequestLogEntry.create(
            model="gpt-4o",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=False,
            status_code=200,
            duration_ms=150.0,
        )
        d = entry.to_dict()
        assert "input_tokens" not in d
        assert "output_tokens" not in d
        assert "total_tokens" not in d


class TestRequestLogUpdateUsage:
    @pytest.mark.asyncio
    async def test_finalize_stream_usage_in_memory(self):
        log = RequestLog(persistence=None)
        entry = RequestLogEntry.create(
            model="gpt-4o",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=True,
            status_code=200,
            duration_ms=500.0,
        )
        await log.add(entry)

        await log.finalize_stream(
            entry.id,
            usage={"input_tokens": 200, "output_tokens": 100, "total_tokens": 300},
        )

        d = await log.get_entry(entry.id)
        assert d is not None
        assert d["input_tokens"] == 200
        assert d["output_tokens"] == 100
        assert d["total_tokens"] == 300

    @pytest.mark.asyncio
    async def test_finalize_stream_nonexistent_id(self):
        log = RequestLog(persistence=None)
        await log.finalize_stream(
            "nonexistent",
            usage={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
        )


class TestMetricsCollectorTokenTracking:
    @pytest.mark.asyncio
    async def test_record_request_with_tokens(self):
        m = MetricsCollector()
        m.record_request(
            model="gpt-4o",
            source="openai_chat",
            target="anthropic",
            status_code=200,
            duration_ms=150.0,
            is_stream=False,
            input_tokens=100,
            output_tokens=50,
        )
        assert m.total_input_tokens == 100
        assert m.total_output_tokens == 50
        assert m.by_model_tokens["gpt-4o"]["input_tokens"] == 100
        assert m.by_model_tokens["gpt-4o"]["output_tokens"] == 50

    @pytest.mark.asyncio
    async def test_record_request_counts_the_canonical_total(self):
        """The headline counter is the stored total, not a re-sum.

        Cache tokens are additive for some providers and a subset of the input
        for others, so the subset counters can never be added up into it.
        """
        m = MetricsCollector()
        m.record_request(
            model="claude-opus-4-6",
            source="anthropic",
            target="anthropic",
            status_code=200,
            duration_ms=150.0,
            is_stream=False,
            input_tokens=10,
            output_tokens=5,
            cache_read_tokens=100,
            cache_creation_tokens=7,
            reasoning_tokens=3,
            total_tokens=122,
        )
        assert m.total_tokens == 122
        assert m.total_input_tokens == 10
        assert m.snapshot()["total_tokens"] == 122
        assert m.by_model_tokens["claude-opus-4-6"]["total_tokens"] == 122

    @pytest.mark.asyncio
    async def test_record_usage_counts_the_canonical_total(self):
        m = MetricsCollector()
        m.record_usage(
            model="gpt-4o", input_tokens=500, output_tokens=200, total_tokens=700
        )
        assert m.total_tokens == 700

    @pytest.mark.asyncio
    async def test_record_request_without_tokens(self):
        m = MetricsCollector()
        m.record_request(
            model="gpt-4o",
            source="openai_chat",
            target="anthropic",
            status_code=200,
            duration_ms=150.0,
            is_stream=False,
        )
        assert m.total_input_tokens == 0
        assert m.total_output_tokens == 0
        assert m.by_model_tokens == {}

    @pytest.mark.asyncio
    async def test_token_accumulation(self):
        m = MetricsCollector()
        m.record_request(
            model="gpt-4o",
            source="openai_chat",
            target="anthropic",
            status_code=200,
            duration_ms=100.0,
            is_stream=False,
            input_tokens=100,
            output_tokens=50,
        )
        m.record_request(
            model="gpt-4o",
            source="openai_chat",
            target="anthropic",
            status_code=200,
            duration_ms=200.0,
            is_stream=True,
            input_tokens=200,
            output_tokens=100,
        )
        assert m.total_input_tokens == 300
        assert m.total_output_tokens == 150
        assert m.by_model_tokens["gpt-4o"]["input_tokens"] == 300
        assert m.by_model_tokens["gpt-4o"]["output_tokens"] == 150

    @pytest.mark.asyncio
    async def test_record_usage_separate(self):
        m = MetricsCollector()
        m.record_usage(model="gpt-4o", input_tokens=500, output_tokens=200)
        assert m.total_input_tokens == 500
        assert m.total_output_tokens == 200
        assert m.by_model_tokens["gpt-4o"]["input_tokens"] == 500
        assert m.by_model_tokens["gpt-4o"]["output_tokens"] == 200

    @pytest.mark.asyncio
    async def test_snapshot_includes_tokens(self):
        m = MetricsCollector()
        m.record_request(
            model="gpt-4o",
            source="openai_chat",
            target="anthropic",
            status_code=200,
            duration_ms=100.0,
            is_stream=False,
            input_tokens=1000,
            output_tokens=500,
        )
        snap = m.snapshot(series_seconds=5)
        assert snap["total_input_tokens"] == 1000
        assert snap["total_output_tokens"] == 500
        assert snap["by_model_tokens"]["gpt-4o"]["input_tokens"] == 1000
        assert snap["by_model_tokens"]["gpt-4o"]["output_tokens"] == 500

    @pytest.mark.asyncio
    async def test_export_load_preserves_tokens(self):
        m = MetricsCollector()
        m.record_request(
            model="gpt-4o",
            source="openai_chat",
            target="anthropic",
            status_code=200,
            duration_ms=100.0,
            is_stream=False,
            input_tokens=1000,
            output_tokens=500,
        )
        exported = m.export_counters()

        m2 = MetricsCollector()
        m2.load_counters(exported)
        assert m2.total_input_tokens == 1000
        assert m2.total_output_tokens == 500
        assert m2.by_model_tokens["gpt-4o"]["input_tokens"] == 1000

    @pytest.mark.asyncio
    async def test_rebuild_counters_with_tokens(self):
        m = MetricsCollector()
        rows = [
            {
                "model": "gpt-4o",
                "source_provider": "openai_chat",
                "target_provider": "anthropic",
                "target_provider_name": None,
                "is_stream": False,
                "status_code": 200,
                "input_tokens": 100,
                "output_tokens": 50,
            },
            {
                "model": "gpt-4o",
                "source_provider": "openai_chat",
                "target_provider": "anthropic",
                "target_provider_name": None,
                "is_stream": True,
                "status_code": 200,
                "input_tokens": 200,
                "output_tokens": 100,
            },
        ]
        count = m.rebuild_counters(rows)
        assert count == 2
        assert m.total_input_tokens == 300
        assert m.total_output_tokens == 150
        assert m.by_model_tokens["gpt-4o"]["input_tokens"] == 300


class TestPersistenceTokenColumns:
    @pytest.fixture
    async def pm(self, tmp_path):
        from llm_rosetta_gateway.observability.persistence import PersistenceManager

        return await PersistenceManager.create(data_dir=tmp_path)

    @pytest.mark.asyncio
    async def test_insert_and_query_with_tokens(self, pm):
        entry = RequestLogEntry.create(
            model="gpt-4o",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=False,
            status_code=200,
            duration_ms=150.0,
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
        )
        await pm.insert_log_entries([entry.to_dict()])

        entries, total = await pm.query_log_entries(limit=10)
        assert total == 1
        e = entries[0]
        assert e["input_tokens"] == 100
        assert e["output_tokens"] == 50
        assert e["total_tokens"] == 150

    @pytest.mark.asyncio
    async def test_insert_without_tokens(self, pm):
        entry = RequestLogEntry.create(
            model="gpt-4o",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=False,
            status_code=200,
            duration_ms=150.0,
        )
        await pm.insert_log_entries([entry.to_dict()])

        entries, total = await pm.query_log_entries(limit=10)
        assert total == 1
        e = entries[0]
        assert "input_tokens" not in e
        assert "output_tokens" not in e
        assert "total_tokens" not in e

    @pytest.mark.asyncio
    async def test_finalize_entry_usage(self, pm):
        entry = RequestLogEntry.create(
            model="gpt-4o",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=True,
            status_code=200,
            duration_ms=500.0,
        )
        await pm.insert_log_entries([entry.to_dict()])

        await pm.finalize_entry(
            entry.id,
            usage={"input_tokens": 200, "output_tokens": 100, "total_tokens": 300},
        )

        e = await pm.get_log_entry(entry.id)
        assert e is not None
        assert e["input_tokens"] == 200
        assert e["output_tokens"] == 100
        assert e["total_tokens"] == 300

    @pytest.mark.asyncio
    async def test_migration_adds_token_columns(self, tmp_path):
        """Simulate an old DB without token columns and verify migration."""
        import sqlite3

        db_path = tmp_path / "gateway.db"
        conn = sqlite3.connect(str(db_path))
        conn.executescript("""
            CREATE TABLE request_log (
                id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                model TEXT NOT NULL,
                source_provider TEXT NOT NULL,
                target_provider TEXT NOT NULL,
                is_stream INTEGER NOT NULL,
                status_code INTEGER NOT NULL,
                duration_ms REAL NOT NULL,
                error_detail TEXT,
                api_key_label TEXT,
                target_provider_name TEXT,
                client_ip TEXT,
                profile TEXT
            );
            CREATE TABLE metrics (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        """)
        conn.close()

        from llm_rosetta_gateway.observability.persistence import PersistenceManager

        pm = await PersistenceManager.create(data_dir=tmp_path)

        cursor = await pm._conn.execute("PRAGMA table_info(request_log)")
        columns = {row[1] for row in await cursor.fetchall()}
        assert "input_tokens" in columns
        assert "output_tokens" in columns
        assert "total_tokens" in columns


class TestStreamProcessorUsageTracking:
    @pytest.mark.asyncio
    async def test_get_accumulated_usage_from_ir_event(self):
        from unittest.mock import MagicMock

        from llm_rosetta.pipeline import StreamProcessor

        target_conv = MagicMock()
        source_conv = MagicMock()
        from_ctx = MagicMock()
        to_ctx = MagicMock()

        processor = StreamProcessor(
            target_converter=target_conv,
            source_converter=source_conv,
            from_ctx=from_ctx,
            to_ctx=to_ctx,
        )

        assert processor.get_accumulated_usage() is None

        target_conv.stream_response_from_provider.return_value = [
            {
                "type": "usage",
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "total_tokens": 150,
                },
            }
        ]
        source_conv.stream_response_to_provider.return_value = []
        from_ctx.metadata = {}
        to_ctx.metadata = {}

        processor.process_chunk({"type": "test"})

        usage = processor.get_accumulated_usage()
        assert usage is not None
        assert usage["prompt_tokens"] == 100
        assert usage["completion_tokens"] == 50
        assert usage["total_tokens"] == 150


class TestBaselineStreamProcessorUsage:
    @pytest.mark.asyncio
    async def test_extract_openai_usage(self):
        from llm_rosetta.pipeline import BaselineStreamProcessor

        p = BaselineStreamProcessor()

        p.process_chunk(
            {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "total_tokens": 150,
                },
            }
        )

        usage = p.get_accumulated_usage()
        assert usage is not None
        assert usage["prompt_tokens"] == 100
        assert usage["completion_tokens"] == 50
        assert usage["total_tokens"] == 150

    @pytest.mark.asyncio
    async def test_extract_anthropic_usage(self):
        from llm_rosetta.pipeline import BaselineStreamProcessor

        p = BaselineStreamProcessor()
        p.process_chunk(
            {
                "type": "message_delta",
                "usage": {"input_tokens": 200, "output_tokens": 80},
            }
        )

        usage = p.get_accumulated_usage()
        assert usage is not None
        assert usage["prompt_tokens"] == 200
        assert usage["completion_tokens"] == 80

    @pytest.mark.asyncio
    async def test_extract_google_usage(self):
        from llm_rosetta.pipeline import BaselineStreamProcessor

        p = BaselineStreamProcessor()
        p.process_chunk(
            {
                "usageMetadata": {
                    "promptTokenCount": 300,
                    "candidatesTokenCount": 120,
                    "totalTokenCount": 420,
                }
            }
        )

        usage = p.get_accumulated_usage()
        assert usage is not None
        assert usage["prompt_tokens"] == 300
        assert usage["completion_tokens"] == 120
        assert usage["total_tokens"] == 420

    @pytest.mark.asyncio
    async def test_no_usage_returns_none(self):
        from llm_rosetta.pipeline import BaselineStreamProcessor

        p = BaselineStreamProcessor()
        p.process_chunk({"choices": [{"delta": {"content": "hi"}}]})

        assert p.get_accumulated_usage() is None


class TestPassthroughZeroTokens:
    @pytest.mark.asyncio
    async def test_zero_prompt_tokens_preserved(self):
        from llm_rosetta.pipeline import BaselineStreamProcessor

        p = BaselineStreamProcessor()
        p.process_chunk(
            {
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 50,
                    "total_tokens": 50,
                },
            }
        )
        usage = p.get_accumulated_usage()
        assert usage is not None
        assert usage["prompt_tokens"] == 0
        assert usage["completion_tokens"] == 50
        assert usage["total_tokens"] == 50


# ---- Provider-level token tracking (multi-provider support) ----


class TestProviderTokenTracking:
    """by_provider_tokens aggregation in MetricsCollector."""

    @pytest.mark.asyncio
    async def test_record_request_tracks_provider_tokens(self):
        m = MetricsCollector()
        m.record_request(
            model="gpt-4o",
            source="openai_chat",
            target="openai_chat",
            status_code=200,
            duration_ms=100,
            is_stream=False,
            provider_name="openai_a",
            input_tokens=100,
            output_tokens=50,
        )
        assert m.by_provider_tokens["openai_a"]["input_tokens"] == 100
        assert m.by_provider_tokens["openai_a"]["output_tokens"] == 50

    @pytest.mark.asyncio
    async def test_record_request_without_provider_name(self):
        m = MetricsCollector()
        m.record_request(
            model="gpt-4o",
            source="openai_chat",
            target="openai_chat",
            status_code=200,
            duration_ms=100,
            is_stream=False,
            input_tokens=100,
            output_tokens=50,
        )
        assert m.by_provider_tokens == {}

    @pytest.mark.asyncio
    async def test_provider_token_accumulation(self):
        m = MetricsCollector()
        for _ in range(3):
            m.record_request(
                model="gpt-4o",
                source="openai_chat",
                target="openai_chat",
                status_code=200,
                duration_ms=100,
                is_stream=False,
                provider_name="openai_a",
                input_tokens=100,
                output_tokens=50,
            )
        assert m.by_provider_tokens["openai_a"]["input_tokens"] == 300
        assert m.by_provider_tokens["openai_a"]["output_tokens"] == 150

    @pytest.mark.asyncio
    async def test_multi_provider_separation(self):
        m = MetricsCollector()
        m.record_request(
            model="gpt-4o",
            source="openai_chat",
            target="openai_chat",
            status_code=200,
            duration_ms=100,
            is_stream=False,
            provider_name="openai_a",
            input_tokens=100,
            output_tokens=50,
        )
        m.record_request(
            model="gpt-4o",
            source="openai_chat",
            target="openai_chat",
            status_code=200,
            duration_ms=100,
            is_stream=False,
            provider_name="openai_b",
            input_tokens=200,
            output_tokens=100,
        )
        assert m.by_provider_tokens["openai_a"]["input_tokens"] == 100
        assert m.by_provider_tokens["openai_b"]["input_tokens"] == 200

    @pytest.mark.asyncio
    async def test_record_usage_with_provider_name(self):
        m = MetricsCollector()
        m.record_usage(
            model="gpt-4o",
            input_tokens=500,
            output_tokens=200,
            provider_name="openai_a",
        )
        assert m.by_provider_tokens["openai_a"]["input_tokens"] == 500
        assert m.by_provider_tokens["openai_a"]["output_tokens"] == 200

    @pytest.mark.asyncio
    async def test_record_usage_without_provider_name(self):
        m = MetricsCollector()
        m.record_usage(model="gpt-4o", input_tokens=500, output_tokens=200)
        assert m.by_provider_tokens == {}

    @pytest.mark.asyncio
    async def test_snapshot_includes_provider_tokens(self):
        m = MetricsCollector()
        m.record_request(
            model="gpt-4o",
            source="openai_chat",
            target="openai_chat",
            status_code=200,
            duration_ms=100,
            is_stream=False,
            provider_name="openai_a",
            input_tokens=1000,
            output_tokens=500,
        )
        snap = m.snapshot()
        assert snap["by_provider_tokens"]["openai_a"]["input_tokens"] == 1000

    @pytest.mark.asyncio
    async def test_export_load_preserves_provider_tokens(self):
        m = MetricsCollector()
        m.record_request(
            model="gpt-4o",
            source="openai_chat",
            target="openai_chat",
            status_code=200,
            duration_ms=100,
            is_stream=False,
            provider_name="openai_a",
            input_tokens=1000,
            output_tokens=500,
        )
        exported = m.export_counters()
        m2 = MetricsCollector()
        m2.load_counters(exported)
        assert m2.by_provider_tokens["openai_a"]["input_tokens"] == 1000

    @pytest.mark.asyncio
    async def test_rebuild_counters_with_provider_tokens(self):
        m = MetricsCollector()
        rows = [
            {
                "model": "gpt-4o",
                "source_provider": "openai_chat",
                "target_provider": "openai_chat",
                "target_provider_name": "openai_a",
                "is_stream": False,
                "status_code": 200,
                "duration_ms": 100,
                "input_tokens": 100,
                "output_tokens": 50,
            },
            {
                "model": "gpt-4o",
                "source_provider": "openai_chat",
                "target_provider": "openai_chat",
                "target_provider_name": "openai_b",
                "is_stream": False,
                "status_code": 200,
                "duration_ms": 100,
                "input_tokens": 200,
                "output_tokens": 100,
            },
        ]
        m.rebuild_counters(rows)
        assert m.by_provider_tokens["openai_a"]["input_tokens"] == 100
        assert m.by_provider_tokens["openai_b"]["input_tokens"] == 200


class TestExtendedTokenFields:
    """Tests for cache_read_tokens, cache_creation_tokens, reasoning_tokens."""

    @pytest.mark.asyncio
    async def test_entry_create_with_extended_tokens(self):
        entry = RequestLogEntry.create(
            model="claude-sonnet-4-6",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=False,
            status_code=200,
            duration_ms=200.0,
            input_tokens=1000,
            output_tokens=500,
            total_tokens=1500,
            cache_read_tokens=300,
            cache_creation_tokens=100,
            reasoning_tokens=200,
        )
        assert entry.cache_read_tokens == 300
        assert entry.cache_creation_tokens == 100
        assert entry.reasoning_tokens == 200

    @pytest.mark.asyncio
    async def test_entry_create_without_extended_tokens(self):
        entry = RequestLogEntry.create(
            model="gpt-4o",
            source_provider="openai_chat",
            target_provider="openai_chat",
            is_stream=False,
            status_code=200,
            duration_ms=100.0,
        )
        assert entry.cache_read_tokens is None
        assert entry.cache_creation_tokens is None
        assert entry.reasoning_tokens is None

    @pytest.mark.asyncio
    async def test_to_dict_includes_extended_tokens(self):
        entry = RequestLogEntry.create(
            model="claude-sonnet-4-6",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=False,
            status_code=200,
            duration_ms=200.0,
            cache_read_tokens=300,
            reasoning_tokens=200,
        )
        d = entry.to_dict()
        assert d["cache_read_tokens"] == 300
        assert d["reasoning_tokens"] == 200
        assert "cache_creation_tokens" not in d

    @pytest.mark.asyncio
    async def test_to_dict_omits_none_extended_tokens(self):
        entry = RequestLogEntry.create(
            model="gpt-4o",
            source_provider="openai_chat",
            target_provider="openai_chat",
            is_stream=False,
            status_code=200,
            duration_ms=100.0,
        )
        d = entry.to_dict()
        assert "cache_read_tokens" not in d
        assert "cache_creation_tokens" not in d
        assert "reasoning_tokens" not in d

    @pytest.mark.asyncio
    async def test_finalize_stream_usage_with_extended_tokens(self):
        log = RequestLog(max_entries=10)
        entry = RequestLogEntry.create(
            model="claude-sonnet-4-6",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=True,
            status_code=200,
            duration_ms=500.0,
        )
        await log.add(entry)
        await log.finalize_stream(
            entry.id,
            usage={
                "input_tokens": 1000,
                "output_tokens": 500,
                "total_tokens": 1500,
                "cache_read_tokens": 300,
                "cache_creation_tokens": 100,
                "reasoning_tokens": 200,
            },
        )
        entries, _ = await log.get_entries()
        updated = next(e for e in entries if e["id"] == entry.id)
        assert updated["cache_read_tokens"] == 300
        assert updated["cache_creation_tokens"] == 100
        assert updated["reasoning_tokens"] == 200


class TestMetricsExtendedTokens:
    @pytest.mark.asyncio
    async def test_record_request_with_extended_tokens(self):
        m = MetricsCollector()
        m.record_request(
            model="claude-sonnet-4-6",
            source="openai_chat",
            target="anthropic",
            status_code=200,
            duration_ms=200.0,
            is_stream=False,
            provider_name="Anthropic",
            input_tokens=1000,
            output_tokens=500,
            cache_read_tokens=300,
            cache_creation_tokens=100,
            reasoning_tokens=200,
        )
        assert m.total_cache_read_tokens == 300
        assert m.total_cache_creation_tokens == 100
        assert m.total_reasoning_tokens == 200
        mt = m.by_model_tokens["claude-sonnet-4-6"]
        assert mt["cache_read_tokens"] == 300
        assert mt["reasoning_tokens"] == 200
        pt = m.by_provider_tokens["Anthropic"]
        assert pt["cache_read_tokens"] == 300

    @pytest.mark.asyncio
    async def test_record_usage_with_extended_tokens(self):
        m = MetricsCollector()
        m.record_usage(
            model="claude-sonnet-4-6",
            input_tokens=1000,
            output_tokens=500,
            cache_read_tokens=300,
            reasoning_tokens=200,
            provider_name="Anthropic",
        )
        assert m.total_cache_read_tokens == 300
        assert m.total_reasoning_tokens == 200

    @pytest.mark.asyncio
    async def test_snapshot_includes_extended_tokens(self):
        m = MetricsCollector()
        m.record_request(
            model="claude-sonnet-4-6",
            source="openai_chat",
            target="anthropic",
            status_code=200,
            duration_ms=200.0,
            is_stream=False,
            cache_read_tokens=300,
            cache_creation_tokens=100,
            reasoning_tokens=200,
        )
        snap = m.snapshot()
        assert snap["total_cache_read_tokens"] == 300
        assert snap["total_cache_creation_tokens"] == 100
        assert snap["total_reasoning_tokens"] == 200

    @pytest.mark.asyncio
    async def test_export_load_preserves_extended_tokens(self):
        m = MetricsCollector()
        m.record_request(
            model="claude-sonnet-4-6",
            source="openai_chat",
            target="anthropic",
            status_code=200,
            duration_ms=200.0,
            is_stream=False,
            cache_read_tokens=300,
            reasoning_tokens=200,
        )
        exported = m.export_counters()
        m2 = MetricsCollector()
        m2.load_counters(exported)
        assert m2.total_cache_read_tokens == 300
        assert m2.total_reasoning_tokens == 200

    @pytest.mark.asyncio
    async def test_rebuild_counters_with_extended_tokens(self):
        m = MetricsCollector()
        rows = [
            {
                "model": "claude-sonnet-4-6",
                "source_provider": "openai_chat",
                "target_provider": "anthropic",
                "target_provider_name": "Anthropic",
                "is_stream": False,
                "status_code": 200,
                "input_tokens": 1000,
                "output_tokens": 500,
                "cache_read_tokens": 300,
                "cache_creation_tokens": 100,
                "reasoning_tokens": 200,
            },
            {
                "model": "claude-sonnet-4-6",
                "source_provider": "openai_chat",
                "target_provider": "anthropic",
                "target_provider_name": "Anthropic",
                "is_stream": True,
                "status_code": 200,
                "input_tokens": 500,
                "output_tokens": 250,
                "cache_read_tokens": 150,
                "reasoning_tokens": 100,
            },
        ]
        m.rebuild_counters(rows)
        assert m.total_cache_read_tokens == 450
        assert m.total_cache_creation_tokens == 100
        assert m.total_reasoning_tokens == 300
        mt = m.by_model_tokens["claude-sonnet-4-6"]
        assert mt["cache_read_tokens"] == 450
        assert mt["reasoning_tokens"] == 300


class TestPersistenceExtendedTokenColumns:
    @pytest.fixture
    async def pm(self, tmp_path):
        from llm_rosetta_gateway.observability.persistence import PersistenceManager

        return await PersistenceManager.create(str(tmp_path / "test.db"))

    @pytest.mark.asyncio
    async def test_insert_and_query_with_extended_tokens(self, pm):
        entry = RequestLogEntry.create(
            model="claude-sonnet-4-6",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=False,
            status_code=200,
            duration_ms=200.0,
            input_tokens=1000,
            output_tokens=500,
            total_tokens=1500,
            cache_read_tokens=300,
            cache_creation_tokens=100,
            reasoning_tokens=200,
        )
        await pm.insert_log_entries([entry.to_dict()])
        rows, _ = await pm.query_log_entries(limit=1)
        assert rows[0]["cache_read_tokens"] == 300
        assert rows[0]["cache_creation_tokens"] == 100
        assert rows[0]["reasoning_tokens"] == 200

    @pytest.mark.asyncio
    async def test_finalize_entry_usage_with_extended_tokens(self, pm):
        entry = RequestLogEntry.create(
            model="claude-sonnet-4-6",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=True,
            status_code=200,
            duration_ms=500.0,
        )
        await pm.insert_log_entries([entry.to_dict()])
        await pm.finalize_entry(
            entry.id,
            usage={
                "input_tokens": 1000,
                "output_tokens": 500,
                "total_tokens": 1500,
                "cache_read_tokens": 300,
                "cache_creation_tokens": 100,
                "reasoning_tokens": 200,
            },
        )
        rows, _ = await pm.query_log_entries(limit=1)
        assert rows[0]["cache_read_tokens"] == 300
        assert rows[0]["cache_creation_tokens"] == 100
        assert rows[0]["reasoning_tokens"] == 200

    @pytest.mark.asyncio
    async def test_iter_log_rows_includes_all_token_fields(self, pm):
        entry = RequestLogEntry.create(
            model="claude-sonnet-4-6",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=False,
            status_code=200,
            duration_ms=200.0,
            input_tokens=1000,
            output_tokens=500,
            total_tokens=1500,
            cache_read_tokens=300,
            cache_creation_tokens=100,
            reasoning_tokens=200,
        )
        await pm.insert_log_entries([entry.to_dict()])
        rows = [row async for row in pm.iter_log_rows_for_rebuild()]
        assert len(rows) == 1
        r = rows[0]
        assert r["input_tokens"] == 1000
        assert r["output_tokens"] == 500
        assert r["cache_read_tokens"] == 300
        assert r["cache_creation_tokens"] == 100
        assert r["reasoning_tokens"] == 200

    @pytest.mark.asyncio
    async def test_migration_adds_extended_token_columns(self, tmp_path):
        import sqlite3

        db_path = tmp_path / "gateway.db"
        conn = sqlite3.connect(str(db_path))
        conn.executescript("""
            CREATE TABLE request_log (
                id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                model TEXT NOT NULL,
                source_provider TEXT NOT NULL,
                target_provider TEXT NOT NULL,
                is_stream INTEGER NOT NULL,
                status_code INTEGER NOT NULL,
                duration_ms REAL NOT NULL,
                error_detail TEXT,
                api_key_label TEXT,
                target_provider_name TEXT,
                client_ip TEXT,
                profile TEXT,
                input_tokens INTEGER,
                output_tokens INTEGER,
                total_tokens INTEGER
            );
            CREATE TABLE metrics (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        """)
        conn.close()

        from llm_rosetta_gateway.observability.persistence import PersistenceManager

        pm = await PersistenceManager.create(data_dir=tmp_path)
        cursor = await pm._conn.execute("PRAGMA table_info(request_log)")
        columns = {row[1] for row in await cursor.fetchall()}
        assert "cache_read_tokens" in columns
        assert "cache_creation_tokens" in columns
        assert "reasoning_tokens" in columns


class TestPassthroughExtendedUsageExtraction:
    @pytest.mark.asyncio
    async def test_extract_openai_cache_and_reasoning(self):
        from llm_rosetta.pipeline import BaselineStreamProcessor

        chunk = {
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 500,
                "total_tokens": 1500,
                "prompt_tokens_details": {"cached_tokens": 300},
                "completion_tokens_details": {"reasoning_tokens": 200},
            }
        }
        result = BaselineStreamProcessor._extract_usage(chunk)
        assert result is not None
        assert result["cache_read_tokens"] == 300
        assert result["reasoning_tokens"] == 200

    @pytest.mark.asyncio
    async def test_extract_anthropic_cache_tokens(self):
        from llm_rosetta.pipeline import BaselineStreamProcessor

        chunk = {
            "usage": {
                "input_tokens": 1000,
                "output_tokens": 500,
                "cache_read_input_tokens": 300,
                "cache_creation_input_tokens": 100,
            }
        }
        result = BaselineStreamProcessor._extract_usage(chunk)
        assert result is not None
        assert result["cache_read_tokens"] == 300
        assert result["cache_creation_tokens"] == 100

    @pytest.mark.asyncio
    async def test_extract_anthropic_thinking_tokens(self):
        from llm_rosetta.pipeline import BaselineStreamProcessor

        chunk = {
            "usage": {
                "input_tokens": 1000,
                "output_tokens": 500,
                "output_tokens_details": {"thinking_tokens": 200},
            }
        }
        result = BaselineStreamProcessor._extract_usage(chunk)
        assert result is not None
        assert result["reasoning_tokens"] == 200

    @pytest.mark.asyncio
    async def test_extract_google_cache_and_reasoning(self):
        from llm_rosetta.pipeline import BaselineStreamProcessor

        chunk = {
            "usageMetadata": {
                "promptTokenCount": 1000,
                "candidatesTokenCount": 500,
                "totalTokenCount": 1500,
                "cachedContentTokenCount": 300,
                "thoughtsTokenCount": 200,
            }
        }
        result = BaselineStreamProcessor._extract_usage(chunk)
        assert result is not None
        assert result["cache_read_tokens"] == 300
        assert result["reasoning_tokens"] == 200
