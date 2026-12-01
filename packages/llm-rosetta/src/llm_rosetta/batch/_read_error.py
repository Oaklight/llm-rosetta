"""A line a codec could not turn into a ``BatchItem`` / ``BatchResultItem``.

The acceptance rule is that a malformed line, an unknown field, or a missing
``custom_id`` produces a typed error, never a half-built object.  A
:class:`~llm_rosetta.ir.model.batch.BatchItemError` already says what went
wrong; this pairs it with whatever reference the line still let the codec
recover, so a caller that wants to report "item N failed" can, even when the
line never got far enough to be a result for a known item.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_rosetta.ir.model import BatchItemError


@dataclass(frozen=True, slots=True)
class BatchReadError:
    """One line a read-side codec function could not make an item from.

    Attributes:
        client_ref: The id the line carried, when the codec got far enough to
            read one before the line failed; ``""`` otherwise.
        error: What went wrong.
    """

    client_ref: str
    error: BatchItemError

    @classmethod
    def of(
        cls,
        code: str,
        message: str,
        *,
        client_ref: str = "",
        retryable: bool = False,
    ) -> BatchReadError:
        """Build one, the way every codec does.

        ``retryable`` defaults to ``False``: a line a codec could not even
        turn into an item is wrong in a way resubmitting it unchanged will
        not fix.  A codec that knows better (a transient upstream failure
        read as a result, say) passes ``True`` explicitly.
        """
        return cls(
            client_ref=client_ref,
            error=BatchItemError(code=code, message=message, retryable=retryable),
        )


__all__ = ["BatchReadError"]
