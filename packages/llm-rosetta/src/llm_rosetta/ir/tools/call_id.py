"""Tool call ID sanitization for provider compatibility.

Ensures ``tool_call_id`` values conform to provider-specific constraints
before they are written into outgoing requests or streaming events.

Provider constraints:
    - OpenAI Chat / Responses: max 64 characters
    - Anthropic Messages: must match ``^[a-zA-Z0-9_-]+$``
    - Google GenAI: generates its own IDs (not affected)

The sanitization is applied at the IR → provider boundary so that the IR
itself preserves the original ID for internal correlation.
"""

from __future__ import annotations

import re

from ..primitives.truncate import truncate_with_digest

_INVALID_CHARS = re.compile(r"[^a-zA-Z0-9_-]")

MAX_TOOL_CALL_ID_LENGTH = 64

#: Argo's Gemini tool-call ids are ``call_g_`` followed by the start of the
#: URL-safe base64 thought signature.  Argo parses everything after the
#: prefix as a signature, so an id shortened to the length budget would
#: replay a cut-off signature and be rejected (#2224).  A shortened id is
#: rewritten to an opaque prefix that Argo does not treat as a signature.
_GEMINI_SIGNATURE_ID_PREFIX = "call_g_"
_OPAQUE_SHORTENED_ID_PREFIX = "call_x_"

#: Prefixes a provider requires on a *server* tool id.  A reader keeps the id
#: it saw, so an id written for one dialect carries that dialect's prefix; a
#: writer for another dialect has to replace it, not stack its own on top.
_SERVER_TOOL_ID_PREFIXES = ("srvtoolu_", "ws_", "ci_", "srv_")


def sanitize_tool_call_id(
    raw_id: str, max_length: int = MAX_TOOL_CALL_ID_LENGTH
) -> str:
    """Sanitize a tool call ID for provider compatibility.

    1. Replace characters outside ``[a-zA-Z0-9_-]`` with ``_``.
    2. If the result exceeds *max_length*, truncate and append a
       deterministic hash suffix to preserve uniqueness.  A shortened
       ``call_g_`` id is re-prefixed to ``call_x_`` so the truncated tail is
       not replayed as a Gemini thought signature.

    The function is pure and deterministic — the same input always
    produces the same output, so tool_call and tool_result pairs
    remain correlated without a lookup table.

    Args:
        raw_id: The original tool call ID (may contain invalid chars
            or exceed length limits).
        max_length: Maximum allowed length (default 64, matching
            OpenAI's constraint).

    Returns:
        A sanitized ID that satisfies both character-set and length
        constraints.  Returns the input unchanged if it already
        conforms.
    """
    if not raw_id:
        return raw_id or ""

    # Hash the sanitized form (not raw) — two raw IDs differing only in
    # which invalid chars they use will collide, but this is acceptable.
    sanitized = _INVALID_CHARS.sub("_", raw_id)
    shortened = truncate_with_digest(sanitized, max_length)
    if shortened != sanitized and shortened.startswith(_GEMINI_SIGNATURE_ID_PREFIX):
        return (
            _OPAQUE_SHORTENED_ID_PREFIX + shortened[len(_GEMINI_SIGNATURE_ID_PREFIX) :]
        )
    return shortened


def prefixed_tool_call_id(raw_id: str, prefix: str) -> str:
    """Sanitize an id and make it start with ``prefix``.

    Some providers require a server-tool id to carry their own prefix
    (Anthropic ``srvtoolu_``, OpenAI ``ws_`` / ``ci_``).  An id that already has
    it is returned unchanged, so a same-dialect replay keeps its original id;
    an id carrying *another* dialect's server-tool prefix has that prefix
    replaced rather than stacked — ``srvtoolu_x`` reaching a Responses target
    used to become ``ws_srvtoolu_x``, and a trip back through Messages added
    ``srvtoolu_`` a second time.  Any other id gets the prefix.  Pure and
    deterministic, so a call and the result that answer it stay paired without
    a lookup table.
    """
    sanitized = sanitize_tool_call_id(raw_id)
    if sanitized.startswith(prefix):
        return sanitized
    for known in _SERVER_TOOL_ID_PREFIXES:
        if sanitized.startswith(known):
            return sanitize_tool_call_id(prefix + sanitized[len(known) :])
    return sanitize_tool_call_id(prefix + sanitized)
