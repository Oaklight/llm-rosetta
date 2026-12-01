"""The one thing every batch codec can fail with before it reaches an item.

A codec reports a per-item failure as a :class:`~llm_rosetta.ir.model.batch.BatchItemError`
(a result, or a line that could not become one — see :class:`~llm_rosetta.batch.BatchReadError`).
A format with no batch surface at all fails a whole call, not one item, so it
gets its own exception.
"""

from __future__ import annotations


class UnsupportedBatchFormat(ValueError):
    """*format* has no native batch surface — it is unsupported by this format.

    Raised for a format the catalog knows but that owns no
    :class:`~llm_rosetta.formats.batch.BatchSpec` (``google_interactions`` is
    generateContent-only) and for a format the catalog does not know at all.
    Never raised for a malformed item; that is a
    :class:`~llm_rosetta.ir.model.batch.BatchItemError`, reported per item.
    """

    def __init__(self, format: str) -> None:
        self.format = format
        super().__init__(
            f"batch is unsupported by this format: {format!r} has no native "
            "batch surface"
        )


__all__ = ["UnsupportedBatchFormat"]
