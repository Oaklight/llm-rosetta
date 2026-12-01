"""Shared helpers for the batch codec tests (#1509 B2)."""

from __future__ import annotations

from collections.abc import Iterable

from llm_rosetta.batch import BatchReadError
from llm_rosetta.ir.model import BatchItem, BatchResultItem


def ok_items(entries: Iterable[BatchItem | BatchReadError]) -> list[BatchItem]:
    """*entries*, asserting none of them is a read error."""
    out: list[BatchItem] = []
    for entry in entries:
        assert not isinstance(entry, BatchReadError), entry
        out.append(entry)
    return out


def ok_results(
    entries: Iterable[BatchResultItem | BatchReadError],
) -> list[BatchResultItem]:
    """*entries*, asserting none of them is a read error."""
    out: list[BatchResultItem] = []
    for entry in entries:
        assert not isinstance(entry, BatchReadError), entry
        out.append(entry)
    return out
