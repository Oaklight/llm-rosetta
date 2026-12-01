"""Timestamps the batch job readers accept and the IR stores.

The IR keeps every timestamp as whole Unix seconds (``BatchJob.created_at`` /
``expires_at``), while the dialects disagree: OpenAI sends an integer, and
Anthropic and Gemini send an RFC 3339 string (``2026-12-01T09:00:00.123Z``).
A reader normalises through :func:`epoch_seconds` so nothing downstream has
to know which vendor a job came from.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def epoch_seconds(value: Any) -> int | None:
    """*value* as whole Unix seconds, or ``None`` when it is not a timestamp.

    Args:
        value: An integer/float epoch, an RFC 3339 string (a trailing ``Z`` is
            accepted), or anything else.

    Returns:
        The epoch as an ``int``; ``None`` for a value that is absent, a
        boolean, or a string that does not parse.  A naive string is read as
        UTC — every batch vendor's timestamps are UTC.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return int(parsed.timestamp())
    return None


__all__ = ["epoch_seconds"]
