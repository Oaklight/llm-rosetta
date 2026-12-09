"""Read one wire usage payload as the ledger view, dispatched by shape.

The same conversion — a provider's token counters to the six ledger columns —
used to be written by hand wherever a usage object was read: the gateway's
compaction relay, its preflight estimate, its emulated batch, the MCP loop and
the ACP turn.  This module is that conversion, once.  A caller names the shape
(or the API standard, which the format catalog maps to its shape) and gets the
ledger's own names back:

::

    from llm_rosetta.contracts.usage import read_body_usage

    read_body_usage("messages", answer)     # a whole response body
    read_body_usage("google_generate", answer)

The view is ``prompt_tokens``, ``completion_tokens``, ``total_tokens`` and the
cache/reasoning breakdown, holding only the counters the payload actually
carried.  The provider's total is used when it sends one; a dialect that sends
none (the Messages API) leaves it out, and the caller derives it with
:func:`~llm_rosetta.contracts.usage.token_total` or its own historical rule.
Joining the halves of a streamed response is the caller's job: a snapshot is
cumulative for the fields it names, and merging snapshots is not a dialect
fact.

The shapes themselves are declared in
:mod:`llm_rosetta.contracts.usage.semantics`; this module only resolves a name
to one and reads it.  A standard's shape is registered by
:mod:`llm_rosetta.formats` when the catalog is imported.  A caller that names
an API standard must therefore have imported the catalog first; the gateway
does, through :mod:`llm_rosetta.api`, and the package boundary keeps this
module from importing the catalog itself.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .semantics import (
    GOOGLE_METADATA,
    STANDARD_SHAPES,
    UNKNOWN_DIALECT_SHAPES,
    UsageShape,
    _read,
    _SHAPES_BY_KEY,
)

__all__ = [
    "read_body_usage",
    "read_usage",
    "read_usage_any",
    "read_usage_google",
    "usage_object",
]


def _shape(shape: str | UsageShape) -> UsageShape | None:
    """Resolve a shape key or an API standard to its :class:`UsageShape`."""
    if isinstance(shape, UsageShape):
        return shape
    resolved = _SHAPES_BY_KEY.get(shape)
    if resolved is not None:
        return resolved
    return STANDARD_SHAPES.get(shape)


def _at(payload: Mapping[str, Any], path: tuple[str, ...]) -> Any:
    """The value at *path* inside *payload*, or ``None``."""
    current: Any = payload
    for key in path:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return current


def usage_object(
    format: str, body: Mapping[str, Any] | None
) -> Mapping[str, Any] | None:
    """Where a format's response body keeps its usage object.

    ``google_generate`` keeps it under ``usageMetadata`` (or
    ``usage_metadata``); the other LLM formats keep it under ``usage``.  A
    format whose usage is not a body field (ACP's per-turn tally) has no
    location and answers ``None``.

    Args:
        format: The API standard (``chat_completions``, ``messages``, ...).
        body: The parsed response body.

    Returns:
        The usage mapping, or ``None`` when the body carries none.
    """
    shape = STANDARD_SHAPES.get(format)
    if shape is None or not isinstance(body, Mapping):
        return None
    empty: Mapping[str, Any] | None = None
    for path in shape.location:
        value = _at(body, path)
        if isinstance(value, Mapping):
            if value:
                return value
            if empty is None:
                empty = value
    # A body that carries only an empty usage object still carries one (an
    # empty ``usage`` records zeros, not nothing); a non-empty later spelling
    # wins over an empty earlier one, which is what the old ``or`` chain did.
    return empty


def read_usage(
    shape: str | UsageShape, usage: Mapping[str, Any] | None
) -> dict[str, int]:
    """The ledger view of one usage payload under *shape*.

    A numeric string spelling an integer is read as that number, the same
    leniency the stored usage's own total applies.

    Args:
        shape: A shape key (``openai_details``, ``messages_fields``, ...), an
            API standard whose shape the catalog registers (``messages``,
            ``google_generate``, ...), or the :class:`UsageShape` itself.
        usage: The usage object, already located on the wire.

    Returns:
        The counters present in *usage*, in the ledger's IR names.  An unknown
        shape or a payload that is not a mapping answers an empty dict.
    """
    resolved = _shape(shape)
    if resolved is None or not isinstance(usage, Mapping):
        return {}
    return resolved.read(usage, coerce_strings=True)


#: The headline spellings an unnamed payload under ``usage`` has always been
#: read with, and the ledger name each fills.  A later spelling wins, which is
#: the old scan's order; Google's spellings are deliberately absent — the old
#: scan did not read them from a ``usage`` object (a Google chunk carries
#: ``usageMetadata``, read by :func:`read_usage_google`).
_UNNAMED_HEADLINES: tuple[tuple[str, str], ...] = (
    ("prompt_tokens", "prompt_tokens"),
    ("input_tokens", "prompt_tokens"),
    ("completion_tokens", "completion_tokens"),
    ("output_tokens", "completion_tokens"),
    ("total_input_tokens", "prompt_tokens"),
    ("total_output_tokens", "completion_tokens"),
    ("total_tokens", "total_tokens"),
)

#: The Google ``usageMetadata`` headline spellings, in the old scan's order.
_GOOGLE_HEADLINES: tuple[tuple[str, str], ...] = (
    ("promptTokenCount", "prompt_tokens"),
    ("prompt_token_count", "prompt_tokens"),
    ("candidatesTokenCount", "completion_tokens"),
    ("candidates_token_count", "completion_tokens"),
    ("totalTokenCount", "total_tokens"),
    ("total_token_count", "total_tokens"),
)


def _scan_headlines(
    usage: Mapping[str, Any], headlines: tuple[tuple[str, str], ...]
) -> dict[str, int]:
    """Read *headlines* last-wins, the way the baseline record always has."""
    found: dict[str, int] = {}
    for source, column in headlines:
        value = _read(usage, (source,))
        if value is not None:
            found[column] = value
    return found


def read_usage_any(usage: Mapping[str, Any] | None) -> dict[str, int]:
    """The ledger view of a payload whose dialect is not named.

    The baseline stream reader sees one raw chunk and cannot know which
    dialect produced it, so it applies the exact headline spellings it has
    always applied (last spelling wins) plus the extended counters the
    declared shapes expose.  Google's spellings are not tried here; a Google
    chunk is read by :func:`read_usage_google`.  A caller that knows the
    format uses :func:`read_usage` or :func:`read_body_usage` instead; the
    format-directed reader reads a numeric string and a Responses or
    Interactions counter that this fallback deliberately does not.

    Args:
        usage: The usage object, already located on the wire.

    Returns:
        The counters present in *usage*, in the ledger's IR names.
    """
    if not isinstance(usage, Mapping):
        return {}
    found = _scan_headlines(usage, _UNNAMED_HEADLINES)
    for shape in UNKNOWN_DIALECT_SHAPES:
        found.update(shape.extended(usage))
    return found


def read_usage_google(usage: Mapping[str, Any] | None) -> dict[str, int]:
    """The ledger view of a Google ``usageMetadata`` payload.

    The baseline stream reader's Google half: the camelCase and snake_case
    headline spellings, last one present winning, plus the declared Google
    extended counters.  A caller that knows the format uses
    :func:`read_usage` instead.

    Args:
        usage: The usage object, already located on the wire.

    Returns:
        The counters present in *usage*, in the ledger's IR names.
    """
    if not isinstance(usage, Mapping):
        return {}
    found = _scan_headlines(usage, _GOOGLE_HEADLINES)
    found.update(GOOGLE_METADATA.extended(usage))
    return found


def read_body_usage(format: str, body: Mapping[str, Any] | None) -> dict[str, int]:
    """The ledger view of the usage a response body carries.

    The one call a gateway site makes: it names the API standard, never a
    token-field name.

    Args:
        format: The API standard.
        body: The parsed response body.

    Returns:
        The counters present in the body's usage object.  A body with no usage
        object answers an empty dict.
    """
    usage = usage_object(format, body)
    if usage is None:
        return {}
    return read_usage(format, usage)
