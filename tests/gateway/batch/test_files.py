"""The gateway's copy of a client batch file (#1509 B4)."""

from __future__ import annotations

import json
import os

import pytest

from llm_rosetta_gateway.batch.files import ClientFileStore, ResultTooLarge


@pytest.fixture
def store(tmp_path):
    return ClientFileStore(tmp_path / "batch_files")


class TestRoundTrip:
    def test_put_then_get_and_read(self, store):
        stored = store.put(b'{"a": 1}\n', filename="in.jsonl", purpose="batch")

        assert stored.file_id.startswith("bclf_")
        assert stored.size == 9
        assert store.get(stored.file_id) == stored
        assert store.read(stored.file_id) == b'{"a": 1}\n'

    def test_delete_removes_both_files(self, store):
        stored = store.put(b"x", filename="in.jsonl", purpose="batch")

        assert store.delete(stored.file_id)
        assert store.get(stored.file_id) is None
        assert not store.delete(stored.file_id)
        assert list(store.root.iterdir()) == []

    def test_a_second_store_on_the_same_directory_reads_it(self, store, tmp_path):
        stored = store.put(b"payload", filename="in.jsonl", purpose="batch")

        reopened = ClientFileStore(tmp_path / "batch_files")

        assert reopened.read(stored.file_id) == b"payload"
        assert reopened.get(stored.file_id) == stored


class TestUnknownIds:
    @pytest.mark.parametrize(
        "file_id",
        ["", "bclf_", "bclf_zz", "../gateway", "bcl_" + "0" * 32, "bclf_" + "0" * 31],
    )
    def test_a_malformed_or_unknown_id_names_nothing(self, store, file_id):
        assert store.get(file_id) is None
        assert store.delete(file_id) is False
        with pytest.raises(FileNotFoundError):
            store.read(file_id)

    def test_a_well_formed_but_unknown_id_names_nothing(self, store):
        unknown = "bclf_" + "0" * 32

        assert store.get(unknown) is None
        with pytest.raises(FileNotFoundError):
            store.read(unknown)


class TestStreaming:
    def test_lines_are_written_with_their_own_newlines(self, store):
        stored = store.put_lines(
            "bclf_" + "1" * 32,
            ['{"a": 1}', '{"b": 2}'],
            filename="out.jsonl",
            purpose="batch_output",
        )

        assert stored.size == len(b'{"a": 1}\n{"b": 2}\n')
        assert store.read(stored.file_id) == b'{"a": 1}\n{"b": 2}\n'

    def test_a_body_over_the_ceiling_leaves_nothing(self, store):
        with pytest.raises(ResultTooLarge) as excinfo:
            store.put_lines(
                "bclf_" + "2" * 32,
                ["x" * 20],
                filename="out.jsonl",
                purpose="batch_output",
                max_bytes=10,
            )

        assert excinfo.value.limit == 10
        assert list(store.root.iterdir()) == []

    def test_read_chunks_yields_the_same_bytes(self, store):
        payload = b"x" * 5000
        stored = store.put(payload, filename="out.jsonl", purpose="batch_output")

        chunks = list(store.read_chunks(stored.file_id, chunk_size=1024))

        assert b"".join(chunks) == payload
        assert all(len(chunk) <= 1024 for chunk in chunks)

    @pytest.mark.asyncio
    async def test_aread_chunks_streams_the_file(self, store):
        payload = b"y" * 3000
        stored = store.put(payload, filename="out.jsonl", purpose="batch_output")

        chunks = [chunk async for chunk in store.aread_chunks(stored.file_id, 512)]

        assert b"".join(chunks) == payload


class TestExpiry:
    def test_an_explicit_deadline_round_trips(self, store):
        stored = store.put_as(
            "bclf_" + "3" * 32,
            b"x",
            filename="out.jsonl",
            purpose="batch_output",
            expires_at=1000,
        )

        assert stored.expires_at == 1000
        assert store.get(stored.file_id).expires_at == 1000

    def test_purge_removes_an_expired_file_and_keeps_a_live_one(self, store):
        expired = store.put_as(
            "bclf_" + "4" * 32,
            b"old",
            filename="out.jsonl",
            purpose="batch_output",
            expires_at=1000,
        )
        live = store.put_as(
            "bclf_" + "5" * 32,
            b"new",
            filename="out.jsonl",
            purpose="batch_output",
            expires_at=2000,
        )

        assert store.purge_expired(now=1500) == 1
        assert store.get(expired.file_id) is None
        assert store.get(live.file_id) is not None

    def test_a_legacy_record_uses_the_default_ttl(self, store, tmp_path):
        file_id = "bclf_" + "6" * 32
        record = store.put_as(
            file_id, b"legacy", filename="out.jsonl", purpose="batch_output"
        )
        meta = store._meta(file_id)
        meta.write_text(
            json.dumps(
                {
                    "filename": record.filename,
                    "purpose": record.purpose,
                    "size": record.size,
                    "created_at": 100,
                }
            ),
            encoding="utf-8",
        )

        assert store.purge_expired(now=100 + 30 * 86400, default_ttl_days=30) == 1
        assert store.get(file_id) is None

    def test_an_orphan_content_file_is_swept_once_old(self, store):
        store.root.mkdir(parents=True)
        orphan = store.root / ("bclf_" + "7" * 32 + ".content")
        orphan.write_bytes(b"orphan")
        os.utime(orphan, (0, 0))

        assert store.purge_expired(now=40 * 86400) == 1
        assert not orphan.exists()
