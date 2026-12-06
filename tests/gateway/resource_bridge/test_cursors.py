"""Cursor state: persistence, atomic replace, and directory validation."""

from __future__ import annotations

import json
import stat

import pytest

from llm_rosetta_gateway.resource_bridge.cursors import (
    CursorStoreError,
    FileCursorStore,
    MemoryCursorStore,
)


def test_memory_store_round_trips() -> None:
    store = MemoryCursorStore({"a": "m1"})

    assert store.get("a") == "m1"
    assert store.get("b") is None
    store.set("b", "m2")
    assert store.get("b") == "m2"


def test_file_store_survives_a_new_instance(tmp_path) -> None:
    first = FileCursorStore(tmp_path)
    first.set("resources", "01a00000-0000-7000-8000-000000000001")
    first.set("dm:a:b", "01a00000-0000-7000-8000-000000000002")

    second = FileCursorStore(tmp_path)

    assert second.get("resources") == "01a00000-0000-7000-8000-000000000001"
    assert second.get("dm:a:b") == "01a00000-0000-7000-8000-000000000002"
    mode = stat.S_IMODE((tmp_path / "cursor-state.json").stat().st_mode)
    assert mode == 0o600


def test_file_store_rejects_an_unknown_format(tmp_path) -> None:
    (tmp_path / "cursor-state.json").write_text(
        json.dumps({"version": 99, "channels": {}}), encoding="utf-8"
    )

    with pytest.raises(CursorStoreError, match="unknown format"):
        FileCursorStore(tmp_path)


def test_file_store_rejects_a_group_writable_directory(tmp_path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    state_dir.chmod(0o777)

    with pytest.raises(CursorStoreError, match="writable by group or other"):
        FileCursorStore(state_dir)


def test_file_store_rejects_a_file_in_place_of_the_directory(tmp_path) -> None:
    state_dir = tmp_path / "state"
    state_dir.write_text("not a directory", encoding="utf-8")

    with pytest.raises(CursorStoreError, match="not a directory"):
        FileCursorStore(state_dir)
