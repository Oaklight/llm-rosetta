"""The gateway's copy of a client batch file (#1509 B4)."""

from __future__ import annotations

import pytest

from llm_rosetta_gateway.batch.files import ClientFileStore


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
