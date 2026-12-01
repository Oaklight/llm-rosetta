"""Reading and writing one JSONL line at a time.

A batch file dialect (``openai_file``, ``gemini_file``) and the one result
stream every dialect delivers as JSONL (``anthropic_inline``'s results) are
line-oriented: a codec that ``json.loads`` the whole file to get at one line
defeats the point.  :func:`iter_entries` turns an iterable of raw lines (or,
for a caller that already parsed them, an iterable of dicts) into parsed
dicts one at a time, so a 200 MB input is read exactly once and never held
whole.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from typing import Any


def iter_entries(container: Iterable[Any]) -> Iterator[Any]:
    """Parse *container* into one object per entry, lazily.

    Each entry is a raw JSON line (``str`` or ``bytes``, the trailing newline
    tolerated either way) or an already-parsed mapping — a caller that read
    the file itself and a caller that built the lines as dicts both work.  A
    blank line (the common trailing one a file ends with) is skipped, never
    turned into an error.

    A line that is not valid JSON is not raised here: it comes back as the
    ``_MALFORMED`` sentinel, so the codec that knows the dialect's own error
    shape can report it as that dialect's error line instead of raising out
    of a generator a caller may already be iterating lazily over a 200 MB
    file.

    Args:
        container: Raw lines or pre-parsed entries, in order.

    Yields:
        The parsed object for each non-blank entry, or :data:`MALFORMED` for
        one that is not valid JSON or not a mapping.
    """
    for raw in container:
        if isinstance(raw, Mapping):
            yield raw
            continue
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        text = text.strip()
        if not text:
            continue
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            yield MALFORMED
            continue
        yield parsed if isinstance(parsed, Mapping) else MALFORMED


class _Malformed:
    """Sentinel for a line that is not valid JSON or not a JSON object."""

    def __repr__(self) -> str:
        return "MALFORMED"


#: Yielded by :func:`iter_entries` for a line that could not be read at all —
#: not even far enough to find a ``custom_id`` to blame it on.
MALFORMED = _Malformed()


def dump_line(entry: Mapping[str, Any]) -> str:
    """One entry as the JSON text of a line, with no trailing newline.

    The caller writes the newline: a line is a unit a file-writer joins with
    ``"\\n"``, and a caller streaming to a socket or a different line ending
    should not have one imposed on it.
    """
    return json.dumps(dict(entry), ensure_ascii=False)


__all__ = ["MALFORMED", "dump_line", "iter_entries"]
