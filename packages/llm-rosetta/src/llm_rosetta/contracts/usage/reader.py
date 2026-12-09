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
    STANDARD_SHAPES,
    UNKNOWN_DIALECT_SHAPES,
    UsageShape,
    _read,
    _SHAPES_BY_KEY,
)

__all__ = ["read_body_usage", "read_usage", "read_usage_any", "usage_object"]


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
    for path in shape.location:
        value = _at(body, path)
        if isinstance(value, Mapping):
            return value
    return None


def read_usage(
    shape: str | UsageShape, usage: Mapping[str, Any] | None
) -> dict[str, int]:
    """The ledger view of one usage payload under *shape*.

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
    return resolved.read(usage)


#: The Interactions headline counters an unnamed payload may carry.  The
#: baseline stream reader has always recorded these, and never the dialect's
#: cache or reasoning counters; the format's own shape reads those.
_INTERACTIONS_HEADLINES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("prompt_tokens", ("total_input_tokens",)),
    ("completion_tokens", ("total_output_tokens",)),
)


def read_usage_any(usage: Mapping[str, Any] | None) -> dict[str, int]:
    """The ledger view of a payload whose dialect is not named.

    The baseline stream reader sees one raw chunk and cannot know which
    dialect produced it, so it tries the wire shapes that have always been
    recognised, in the order that keeps its record stable.  A caller that
    knows the format uses :func:`read_usage` or :func:`read_body_usage`
    instead; the format-directed reader also reads counters (a Responses
    cache block, an Interactions reasoning count) that guessing does not.

    Args:
        usage: The usage object, already located on the wire.

    Returns:
        The counters present in *usage*, in the ledger's IR names.
    """
    if not isinstance(usage, Mapping):
        return {}
    found: dict[str, int] = {}
    for shape in UNKNOWN_DIALECT_SHAPES:
        found.update(shape.read(usage))
    for column, path in _INTERACTIONS_HEADLINES:
        value = _read(usage, path)
        if value is not None:
            found[column] = value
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
