"""What each provider's usage payload means, declared once.

Two facts about token counters are asked for in several places, and the answers
have to agree with each other:

**Where a counter sits on the wire.** :class:`~llm_rosetta.pipeline.ConversionPipeline`
reads a raw upstream chunk while a response streams; the converters read a whole
provider response.

**Whether the cache counters add to the input or sit inside it.** Deriving a
total depends on it.  The Messages API reports ``cache_read_input_tokens`` and
``cache_creation_input_tokens`` *on top of* ``input_tokens``, so a total that
leaves them out under-counts; the OpenAI-shaped and Google-shaped APIs report
``cached_tokens`` / ``cachedContentTokenCount`` *inside* the prompt count, so a
total that adds them counts the same tokens twice.

Both are declared here and nowhere else::

    shape               counters                                     cache
    openai-details      prompt_tokens_details.cached_tokens           subset
                        completion_tokens_details.reasoning_tokens
    responses-details   input_tokens_details.cached_tokens            subset
                        output_tokens_details.reasoning_tokens
    messages-fields     cache_read_input_tokens                       additive
                        cache_creation_input_tokens
                        output_tokens_details.thinking_tokens
    google-metadata     cachedContentTokenCount, cached_content_...   subset
                        thoughtsTokenCount, thoughts_token_count
    google-interactions total_cached_tokens, total_thought_tokens     reported
    acp-tokens          cachedReadTokens, cachedWriteTokens           additive

:meth:`UsageShape.read` answers the first question for any payload,
:meth:`UsageShape.extended` the extended half of it,
:func:`cache_is_additive` the second for any API standard, and
:data:`ADDITIVE_CACHE_STANDARDS` is the derived set a repair can key on.

Reasoning counters are declared next to the cache ones because they share the
one property that matters when a total is computed: they are always a *subset*
of the output tokens, and are never added to it.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Set
from dataclasses import dataclass

from types import MappingProxyType
from typing import Any

__all__ = [
    "ACP_TOKENS",
    "ADDITIVE_CACHE_STANDARDS",
    "GOOGLE_INTERACTIONS",
    "GOOGLE_METADATA",
    "MESSAGES_FIELDS",
    "OPENAI_DETAILS",
    "RESPONSES_DETAILS",
    "STANDARD_SHAPES",
    "UNKNOWN_DIALECT_SHAPES",
    "USAGE_SHAPES",
    "UsageShape",
    "cache_is_additive",
    "register_standard_shapes",
    "shape_for",
]


def _read(
    payload: Mapping[str, Any],
    path: tuple[str, ...],
    *,
    coerce: bool = False,
) -> int | None:
    """The non-negative int at *path* inside *payload*, or ``None``.

    With *coerce*, a string that spells an integer and a finite float are
    counts too: ``int(...)`` yielded the same value for the callers that used
    it, and the stored usage's own total applies the string leniency.  The
    baseline stream reader does not coerce, because its record has always
    accepted only a JSON integer.
    """
    current: Any = payload
    for key in path:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    if isinstance(current, bool):
        return None
    if isinstance(current, int):
        return current if current >= 0 else None
    if coerce:
        if isinstance(current, float):
            try:
                value = int(current)
            except (ValueError, OverflowError):
                return None
            return value if value >= 0 else None
        if isinstance(current, str):
            try:
                value = int(current)
            except ValueError:
                return None
            return value if value >= 0 else None
    return None


def _first(
    payload: Mapping[str, Any],
    paths: tuple[tuple[str, ...], ...],
    *,
    coerce: bool = False,
) -> int | None:
    """The first counter *paths* finds in *payload*, or ``None``."""
    for path in paths:
        value = _read(payload, path, coerce=coerce)
        if value is not None:
            return value
    return None


@dataclass(frozen=True)
class UsageShape:
    """Where one dialect keeps its counters, and what they mean.

    Each counter lists candidate paths rather than one path: a dialect may spell
    the same counter two ways (Google's ``camelCase`` and ``snake_case``), and
    the first one present wins.  The prompt, completion and total paths answer
    where the three headline counts sit; the extended paths answer where the
    cache and reasoning breakdown sits (:meth:`extended`).

    ``location`` is where a *body* keeps the usage object, for a caller that
    has the whole response rather than the usage payload already in hand.  A
    shape whose payload is the usage object itself (ACP's turn tally) lists no
    location.
    """

    name: str
    #: Where a response body keeps the usage object, first match wins.
    location: tuple[tuple[str, ...], ...] = (("usage",),)
    prompt: tuple[tuple[str, ...], ...] = ()
    completion: tuple[tuple[str, ...], ...] = ()
    total: tuple[tuple[str, ...], ...] = ()
    cache_read: tuple[tuple[str, ...], ...] = ()
    cache_creation: tuple[tuple[str, ...], ...] = ()
    reasoning: tuple[tuple[str, ...], ...] = ()
    #: Whether the cache counters are *additional* to the input token count.
    cache_additive: bool = False

    def read(
        self,
        payload: Mapping[str, Any] | None,
        *,
        coerce_strings: bool = False,
    ) -> dict[str, int]:
        """The headline counters and the extended ones this shape finds.

        The provider's own total is read when it sends one; a dialect that
        sends none (the Messages API) leaves ``total_tokens`` out, and the
        caller derives it with :func:`~llm_rosetta.contracts.usage.token_total`
        or its own rule.

        Args:
            payload: The usage object, already located on the wire.
            coerce_strings: Read a numeric string or float as the integer it
                yields, in the headline and extended counters alike.  Off for
                the baseline stream record, which has always accepted only a
                JSON integer; on for the format-directed reader.

        Returns:
            A ledger-view dict, holding only the counters that are present.
        """
        if not isinstance(payload, Mapping):
            return {}
        found: dict[str, int] = {}
        for column, paths in (
            ("prompt_tokens", self.prompt),
            ("completion_tokens", self.completion),
            ("total_tokens", self.total),
        ):
            value = _first(payload, paths, coerce=coerce_strings)
            if value is not None:
                found[column] = value
        found.update(self.extended(payload, coerce=coerce_strings))
        return found

    def extended(
        self, payload: Mapping[str, Any], *, coerce: bool = False
    ) -> dict[str, int]:
        """The cache and reasoning counters this shape finds in *payload*.

        Args:
            payload: The usage object, already located on the wire.
            coerce: Read a numeric string or finite float as the integer it
                yields, the same leniency :meth:`read` applies to the headline
                counters when it is directed at a known format.

        Returns:
            A ledger-column dict, holding only the counters that are present.
        """
        found: dict[str, int] = {}
        for column, paths in (
            ("cache_read_tokens", self.cache_read),
            ("cache_creation_tokens", self.cache_creation),
            ("reasoning_tokens", self.reasoning),
        ):
            for path in paths:
                value = _read(payload, path, coerce=coerce)
                if value is not None:
                    found[column] = value
                    break
        return found


#: OpenAI Chat Completions usage: the cache counter is nested inside the prompt
#: details, so it is already part of ``prompt_tokens``.
OPENAI_DETAILS = UsageShape(
    name="openai-details",
    prompt=(("prompt_tokens",),),
    completion=(("completion_tokens",),),
    total=(("total_tokens",),),
    cache_read=(("prompt_tokens_details", "cached_tokens"),),
    reasoning=(("completion_tokens_details", "reasoning_tokens"),),
)

#: OpenAI Responses usage: same counters as Chat, but its detail blocks are
#: named after the input and output halves rather than the prompt.
RESPONSES_DETAILS = UsageShape(
    name="responses-details",
    prompt=(("input_tokens",),),
    completion=(("output_tokens",),),
    total=(("total_tokens",),),
    cache_read=(("input_tokens_details", "cached_tokens"),),
    reasoning=(("output_tokens_details", "reasoning_tokens"),),
)

#: Messages-shaped usage: the API sends no total at all, and both cache counters
#: are additional to ``input_tokens``.
MESSAGES_FIELDS = UsageShape(
    name="messages-fields",
    prompt=(("input_tokens",),),
    completion=(("output_tokens",),),
    cache_read=(("cache_read_input_tokens",),),
    cache_creation=(("cache_creation_input_tokens",),),
    reasoning=(("output_tokens_details", "thinking_tokens"),),
    cache_additive=True,
)

#: Google ``usageMetadata``: the cache counter is part of ``promptTokenCount``.
GOOGLE_METADATA = UsageShape(
    name="google-metadata",
    location=(("usageMetadata",), ("usage_metadata",)),
    prompt=(("promptTokenCount",), ("prompt_token_count",)),
    completion=(("candidatesTokenCount",), ("candidates_token_count",)),
    total=(("totalTokenCount",), ("total_token_count",)),
    cache_read=(("cachedContentTokenCount",), ("cached_content_token_count",)),
    reasoning=(("thoughtsTokenCount",), ("thoughts_token_count",)),
)

#: Google Interactions usage: the counters are named after the whole turn
#: (``total_*``), and the provider sends its own total.
GOOGLE_INTERACTIONS = UsageShape(
    name="google-interactions",
    prompt=(("total_input_tokens",),),
    completion=(("total_output_tokens",),),
    total=(("total_tokens",),),
    cache_read=(("total_cached_tokens",),),
    reasoning=(("total_thought_tokens",),),
)

#: The ACP agent's per-turn tally: its adapter names the halves in camelCase,
#: a v2 agent in snake_case, and the cache counters are additional to the
#: input (a ``usage_update`` reports the context size, not this split).
#:
#: ``cache_additive`` is declared to match the Messages shape this mirrors, but
#: it is intentionally unobserved: ACP is upstream-only, so no API standard is
#: registered against this shape and no repair derives its total.  The
#: transport's own total fallback (prompt + completion + cache) is local to
#: :func:`_usage_chunk_of`.
ACP_TOKENS = UsageShape(
    name="acp-tokens",
    location=(),
    prompt=(("inputTokens",), ("input_tokens",)),
    completion=(("outputTokens",), ("output_tokens",)),
    total=(("totalTokens",), ("total_tokens",)),
    cache_read=(("cachedReadTokens",), ("cache_read_tokens",)),
    cache_creation=(("cachedWriteTokens",), ("cache_creation_tokens",)),
    cache_additive=True,
)

#: Every shape this table declares, for a reader that wants to enumerate them.
USAGE_SHAPES: tuple[UsageShape, ...] = (
    OPENAI_DETAILS,
    RESPONSES_DETAILS,
    MESSAGES_FIELDS,
    GOOGLE_METADATA,
    GOOGLE_INTERACTIONS,
    ACP_TOKENS,
)

#: The shapes an unknown dialect may take, for a reader that has a raw payload
#: and no format name.  Deliberately only the three wire shapes the baseline
#: stream reader has always tried: a shape declared for a known format is read
#: by that format, never guessed at.
UNKNOWN_DIALECT_SHAPES: tuple[UsageShape, ...] = (
    OPENAI_DETAILS,
    MESSAGES_FIELDS,
    GOOGLE_METADATA,
)

#: Shape key -> the shape.  Every key a :class:`FormatSpec` may declare, plus
#: the ACP tally.  ``acp`` has a key but no API standard: the ACP lane is
#: upstream-only, so its usage is the agent protocol's per-turn tally rather
#: than a client response body and no catalog record declares a usage shape
#: for it.  The transport names the key directly.
#:
#: ``google_interactions`` uses ``total_*`` names and is declared here now that
#: its format names the shape; a row under a retired spelling still names no
#: standard until the migrate command rewrites it.
_SHAPES_BY_KEY: Mapping[str, UsageShape] = MappingProxyType(
    {
        "openai_details": OPENAI_DETAILS,
        "responses_details": RESPONSES_DETAILS,
        "messages_fields": MESSAGES_FIELDS,
        "google_metadata": GOOGLE_METADATA,
        "google_interactions": GOOGLE_INTERACTIONS,
        "acp": ACP_TOKENS,
    }
)

#: The shape each registered API standard's usage payload takes.  The format
#: catalog owns the list of standards, so this layer does not read it: ``formats``
#: registers its LLM formats here when it is imported
#: (:func:`register_standard_shapes`).  Filled once, at import, then only read.
_STANDARD_SHAPES: dict[str, UsageShape] = {}

#: API standard -> the shape its usage payload takes, derived from the format
#: catalog.  A row written under a retired spelling (``openai_chat``,
#: ``anthropic``, ...) names no standard here: ``llm-rosetta gateway migrate --db``
#: rewrites such a row to the current name, and until it has run the row is
#: unknown to this table (:func:`shape_for` answers ``None``).  A live, read-only
#: view of what ``formats`` registered.
STANDARD_SHAPES: Mapping[str, UsageShape] = MappingProxyType(_STANDARD_SHAPES)


def register_standard_shapes(shapes: Mapping[str, str]) -> None:
    """Record which usage shape each API standard's payload takes.

    Called by the format catalog when it is imported, with one entry per LLM
    format that declares a usage shape; a host or a shim never calls it.

    Args:
        shapes: API standard to the key of its shape, one of ``openai_details``,
            ``responses_details``, ``messages_fields``, ``google_metadata`` or
            ``google_interactions``.  (``acp`` is a shape key with no API
            standard: the ACP lane is upstream-only, so nothing registers it
            here.  The transport reads it by key.)

    Raises:
        KeyError: A key names no shape.
    """
    _STANDARD_SHAPES.update({std: _SHAPES_BY_KEY[key] for std, key in shapes.items()})


class _AdditiveStandards(Set[str]):
    """The standards in :data:`STANDARD_SHAPES` whose cache counters are additive."""

    def __contains__(self, standard: object) -> bool:
        shape = _STANDARD_SHAPES.get(standard)  # type: ignore[arg-type]
        return shape is not None and shape.cache_additive

    def __iter__(self) -> Iterator[str]:
        return (std for std, shape in _STANDARD_SHAPES.items() if shape.cache_additive)

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def __repr__(self) -> str:
        return f"ADDITIVE_CACHE_STANDARDS({sorted(self)})"


#: The standards whose cache counters are additive, derived from the table above
#: — never listed by hand.
ADDITIVE_CACHE_STANDARDS: Set[str] = _AdditiveStandards()


def shape_for(standard: str) -> UsageShape | None:
    """The usage shape *standard*'s payload takes, or ``None`` if unknown."""
    return STANDARD_SHAPES.get(standard)


def cache_is_additive(standard: str) -> bool:
    """Whether *standard*'s cache counters are additional to its input tokens.

    An unknown standard answers ``False``: a total is only recomputed for a
    standard whose cache semantics are actually known.
    """
    shape = STANDARD_SHAPES.get(standard)
    return bool(shape and shape.cache_additive)
