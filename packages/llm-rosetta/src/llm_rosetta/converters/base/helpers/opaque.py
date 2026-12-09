"""Provenance helpers for opaque, provider-specific reasoning values.

Opaque reasoning values — Anthropic ``thinking.signature`` /
``redacted_thinking.data``, OpenAI ``encrypted_content``, Google
``thoughtSignature`` / ``function_call.signature`` — are only valid for the
provider that issued them.  The IR stores them under provider-agnostic names
(:pyattr:`~llm_rosetta.ir.model.parts.ReasoningPart.signature` and
``redacted_data``), so a converter must know a value's *origin* before it can
decide whether to emit it.

Origin is recorded under a reserved key inside the IR part's
``provider_metadata``::

    provider_metadata["_opaque_origin"] = {
        "signature": "<converter_tag>",
        "redacted_data": "<converter_tag>",
    }

An absent key (or absent field) means the origin is *unknown*; callers treat
unknown as same-origin so legacy and hand-built IR keeps round-tripping.

Emission policy derived from the origin (issue #881):

- Anthropic / OpenAI targets drop a foreign opaque value.
- Google targets emit the real value when it is Google-origin, otherwise inject
  the documented dummy signature (:data:`DUMMY_THOUGHT_SIGNATURE`) on the first
  ``functionCall`` of a turn.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "CARRIER_KEY",
    "DUMMY_THOUGHT_SIGNATURE",
    "GOOGLE_NS",
    "OPAQUE_ORIGIN_KEY",
    "OPAQUE_SAME_ORIGIN",
    "carrier_metadata",
    "get_opaque_origin",
    "google_thought_signature",
    "inject_google_function_call_signature",
    "inject_interactions_function_call_signature",
    "is_own_origin",
    "set_google_thought_signature",
    "set_opaque_origin",
    "strip_internal_metadata",
]

#: Provider-format key carrying ``provider_metadata`` across an in-process hop.
#: Never wire-legal; :func:`strip_internal_metadata` removes it at the
#: converter boundary.
CARRIER_KEY = "_llm_rosetta_provider_metadata"

#: Reserved ``provider_metadata`` key holding opaque-value provenance.
OPAQUE_ORIGIN_KEY = "_opaque_origin"

#: ``provider_metadata`` namespace used for Google-specific carrier values.
GOOGLE_NS = "google"

#: Key inside the Google namespace holding the thought signature.
GOOGLE_SIGNATURE_FIELD = "thought_signature"

#: Documented Google bypass value for replayed function-call history that has
#: no native Gemini thought signature (cross-model traces).  Google accepts it
#: on both Gemini 2.5 and 3; arbitrary values are rejected.
DUMMY_THOUGHT_SIGNATURE = "skip_thought_signature_validator"

#: Converter tags that share opaque-value semantics (same provider family).
#: A value whose recorded origin is in the emitting converter's family is its
#: own and may be preserved; any other recorded origin is foreign (dropped, or
#: adapted to the Google dummy).
#:
#: These rows are literals rather than a projection of
#: ``formats.catalog``'s ``wire_family``: that field partitions formats by
#: wire shape, and opaque-value provenance is a different partition.
#:
#: * ``messages`` is the only Anthropic chat format, so its row names itself;
#: * ``chat_completions`` and ``open_responses`` are both ``openai`` on the
#:   wire and both write an ``encrypted_content`` field, but the blobs are
#:   bound to different providers: Responses binds its blob to the reasoning
#:   item id, while Chat Completions carries a vendor-extension blob.  A blob
#:   from one is not valid for the other, so each row names itself;
#: * ``google_generate`` and ``google_interactions`` share Gemini thought
#:   signatures, so each row admits both tags.
#:
#: A new format adds a row here; the map stays in ``converters``, below the
#: catalog consumers.
OPAQUE_SAME_ORIGIN: dict[str, frozenset[str]] = {
    "messages": frozenset({"messages"}),
    "open_responses": frozenset({"open_responses"}),
    "chat_completions": frozenset({"chat_completions"}),
    "google_generate": frozenset({"google_generate", "google_interactions"}),
    "google_interactions": frozenset({"google_generate", "google_interactions"}),
}


def _ensure_metadata(part: Any) -> dict[str, Any]:
    """Return a mutable ``provider_metadata`` dict, tolerating ``None``."""
    metadata = part.get("provider_metadata")
    if not isinstance(metadata, dict):
        metadata = {}
        part["provider_metadata"] = metadata
    return metadata


def set_opaque_origin(
    part: Any,
    *,
    signature: str | None = None,
    redacted_data: str | None = None,
) -> None:
    """Record the originating converter tag for an opaque reasoning value.

    Existing origins are **not** overwritten: an origin ferried through a
    converter hop is more authoritative than one re-derived while reading a
    provider payload, so readers only fill in the unknown case.

    Args:
        part: IR reasoning part (or any IR dict carrying ``provider_metadata``).
        signature: Converter tag owning ``part["signature"]``, if set.
        redacted_data: Converter tag owning ``part["redacted_data"]``, if set.
    """
    if signature is None and redacted_data is None:
        return
    origins = _ensure_metadata(part).setdefault(OPAQUE_ORIGIN_KEY, {})
    if signature is not None:
        origins.setdefault("signature", signature)
    if redacted_data is not None:
        origins.setdefault("redacted_data", redacted_data)


def get_opaque_origin(part: Any, field: str) -> str | None:
    """Return the recorded origin tag for ``field`` (``signature``/``redacted_data``).

    Args:
        part: IR part carrying ``provider_metadata``.
        field: ``"signature"`` or ``"redacted_data"``.

    Returns:
        The originating converter tag, or ``None`` when unknown.
    """
    metadata = part.get("provider_metadata") or {}
    origins = metadata.get(OPAQUE_ORIGIN_KEY) or {}
    origin = origins.get(field)
    return origin if isinstance(origin, str) else None


def is_own_origin(origin: str | None, tag: str) -> bool:
    """Whether a value with ``origin`` belongs to the ``tag`` converter's family.

    Unknown origin (``None``) is treated as own for back-compat with legacy and
    hand-built IR that never recorded provenance.

    Args:
        origin: Result of :func:`get_opaque_origin`.
        tag: The emitting converter's own tag (e.g. ``"messages"``).

    Returns:
        ``True`` when the value may be preserved, ``False`` when it is foreign
        and must be dropped or adapted.
    """
    if origin is None:
        return True
    return origin in OPAQUE_SAME_ORIGIN.get(tag, frozenset({tag}))


def carrier_metadata(part: Any) -> dict[str, Any] | None:
    """Return ``provider_metadata`` for the ``_llm_rosetta_provider_metadata`` carrier.

    The reserved :data:`OPAQUE_ORIGIN_KEY` is converter-internal bookkeeping,
    not provider data, so it is filtered out here — it must not ride along into
    a provider payload.  The whole carrier is removed at the converter boundary
    by :func:`strip_internal_metadata`.

    Args:
        part: IR part carrying ``provider_metadata``.

    Returns:
        A copy without the reserved key, or ``None`` when nothing remains.
    """
    metadata = part.get("provider_metadata") or {}
    remaining = {k: v for k, v in metadata.items() if k != OPAQUE_ORIGIN_KEY}
    return remaining or None


def strip_internal_metadata(obj: Any) -> None:
    """Recursively remove the :data:`CARRIER_KEY` from a provider body, in place.

    Converters attach ``_llm_rosetta_provider_metadata`` to provider-format objects so an
    in-process **ops-level** hop (``ir_*_to_p`` → ``p_*_to_ir``) can recover
    provider-specific values.  The key is not part of any provider's schema, so
    it must not reach the wire: Anthropic and Google reject a body that carries
    it, and chat completions silently ignores it.  This runs at the end of the
    top-level ``*_to_provider`` conversions so their output is directly
    sendable; a top-level round trip (``request_to_provider`` →
    ``request_from_provider``) therefore no longer recovers a ferried value.

    :data:`CARRIER_KEY` is treated as reserved: a caller-supplied key of the
    same name is removed wherever it appears, including inside a tool schema or
    tool arguments.

    Operates in-place for zero-copy overhead, walking nested dicts and
    lists with an explicit stack (#1410): a body is mostly scalars, and a
    recursive call per scalar spends more time in the call than in the
    check.  Only containers are pushed.  Their type is compared by identity
    first — what a JSON decoder and the converters produce is always a plain
    ``dict``/``list`` — and anything else that is not a string falls back to
    ``isinstance``, so a container subclass is still walked.

    Args:
        obj: Provider-format value (dict, list, or scalar) to clean.
    """
    containers = (dict, list)
    stack: list[Any] = [obj]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            node.pop(CARRIER_KEY, None)
            for value in node.values():
                value_type = type(value)
                if value_type is dict or value_type is list:
                    stack.append(value)
                elif value_type is not str and isinstance(value, containers):
                    stack.append(value)
        elif isinstance(node, list):
            for item in node:
                item_type = type(item)
                if item_type is dict or item_type is list:
                    stack.append(item)
                elif item_type is not str and isinstance(item, containers):
                    stack.append(item)


def google_thought_signature(part: Any) -> str | None:
    """Read the Google thought signature carried on an IR part, if any."""
    metadata = part.get("provider_metadata") or {}
    value = (metadata.get(GOOGLE_NS) or {}).get(GOOGLE_SIGNATURE_FIELD)
    return value if isinstance(value, str) and value else None


def set_google_thought_signature(part: Any, value: str | None) -> None:
    """Mirror a Google thought signature into ``provider_metadata["google"]``.

    This lets a Google-origin value survive a hop through a foreign converter
    (which drops the flat ``signature`` field but ferries ``provider_metadata``).
    """
    if not value:
        return
    namespace = _ensure_metadata(part).setdefault(GOOGLE_NS, {})
    namespace[GOOGLE_SIGNATURE_FIELD] = value


def inject_google_function_call_signature(
    parts: list[dict[str, Any]],
    *,
    function_key: str = "functionCall",
    signature_key: str = "thoughtSignature",
) -> bool:
    """Inject the dummy thought signature on the first ``functionCall`` part.

    No-op when the turn has no function-call part, or when its first
    function-call already carries a signature (real or previously injected).

    Args:
        parts: Outbound Google ``contents[].parts`` list for one model turn.
        function_key: Part key holding the function call (``functionCall``).
        signature_key: Part key holding the thought signature.

    Returns:
        ``True`` when the dummy was written.
    """
    for part in parts:
        if function_key not in part and "function_call" not in part:
            continue
        if part.get(signature_key) or part.get("thought_signature"):
            return False
        part[signature_key] = DUMMY_THOUGHT_SIGNATURE
        return True
    return False


def inject_interactions_function_call_signature(
    steps: list[dict[str, Any]],
    *,
    step_type: str = "function_call",
    signature_key: str = "signature",
) -> bool:
    """Inject the dummy signature on the first ``function_call`` step.

    No-op when the turn has no function-call step, or when its first
    function-call step already carries a signature.

    Args:
        steps: Outbound Interactions ``steps`` list for one assistant turn.
        step_type: Step type marking a function call.
        signature_key: Step key holding the signature.

    Returns:
        ``True`` when the dummy was written.
    """
    for step in steps:
        if step.get("type") != step_type:
            continue
        if step.get(signature_key):
            return False
        step[signature_key] = DUMMY_THOUGHT_SIGNATURE
        return True
    return False
