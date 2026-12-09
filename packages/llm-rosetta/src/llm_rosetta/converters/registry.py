"""The one converter registry, keyed by ``(model_type, format)``.

A converter is identified by the capability category it serves (``llm``,
``embeddings``, ``rerank``, ``decisions``) and the wire dialect within that
category (``chat_completions``, ``openai``, ``jina``, ``systemone``, …).  The
pair matters because format names are namespaced by category: for example
``google_generate`` names both a chat converter and an embedding converter.

The vocabulary itself lives in :mod:`llm_rosetta.model_vocabulary`, a leaf
module the shim loader can import before the converter package is ready.  This
module binds classes to those pairs and checks at import time that the two
cannot drift.

The per-family maps stay in their own pipeline modules — those modules are the
leaf definitions, and importing them from here (rather than the reverse) keeps
the import graph acyclic: a family pipeline importing this module would run
into the parent package's ``__init__``, which imports that same pipeline.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, cast

from llm_rosetta.converters.llm.acp.converter import AcpConverter
from llm_rosetta.converters.llm.chat_completions.converter import (
    ChatCompletionsConverter,
)
from llm_rosetta.converters.decisions.lookup import _DECISION_CONVERTERS
from llm_rosetta.converters.embeddings.lookup import _EMBEDDING_CONVERTERS
from llm_rosetta.converters.llm.google_generate.converter import (
    GoogleGenerateConverter,
)
from llm_rosetta.converters.llm.google_interactions.converter import (
    GoogleInteractionsConverter,
)
from llm_rosetta.converters.llm.messages.converter import MessagesConverter
from llm_rosetta.converters.llm.open_responses.converter import OpenResponsesConverter
from llm_rosetta.converters.rerank.lookup import _RERANK_CONVERTERS
from llm_rosetta.model_vocabulary import FORMATS_BY_TYPE as _DECLARED_FORMATS
from llm_rosetta import retired_names
from llm_rosetta.contracts.resolver import resolve_format
from llm_rosetta.contracts.routing import ProviderType
from llm_rosetta.formats.detect import detect_format as _detect_body
from llm_rosetta.model_vocabulary import MODEL_TYPES

__all__ = [
    "CONVERTER_REGISTRY",
    "FORMATS_BY_TYPE",
    "MODEL_TYPES",
    "clear_converter_cache",
    "detect_provider",
    "formats_for",
    "get_converter_class",
    "get_converter_for_provider",
]

#: ``model_type → format → converter class``.  The binding lives here because
#: only this module names the classes; the format *order* is the catalog's, so
#: the admin payload and the model-type descriptors list formats in the same
#: order everywhere.  The check below refuses a catalog entry with no binding.
_CONVERTER_CLASSES: dict[str, dict[str, type]] = {
    "llm": {
        "chat_completions": ChatCompletionsConverter,
        "messages": MessagesConverter,
        "open_responses": OpenResponsesConverter,
        "google_generate": GoogleGenerateConverter,
        "google_interactions": GoogleInteractionsConverter,
        "acp": AcpConverter,
    },
    "embeddings": cast(dict[str, type], _EMBEDDING_CONVERTERS),
    "rerank": cast(dict[str, type], _RERANK_CONVERTERS),
    "decisions": cast(dict[str, type], _DECISION_CONVERTERS),
}

#: ``model_type → format → converter class``, in catalog (display) order.
CONVERTER_REGISTRY: dict[str, dict[str, type]] = {
    model_type: {
        fmt: _CONVERTER_CLASSES[model_type][fmt]
        for fmt in _DECLARED_FORMATS[model_type]
        if fmt in _CONVERTER_CLASSES[model_type]
    }
    for model_type in MODEL_TYPES
}

#: Membership sets, derived from :data:`CONVERTER_REGISTRY`.  Use
#: :func:`formats_for` when the display order matters.
FORMATS_BY_TYPE: dict[str, frozenset[str]] = {
    model_type: frozenset(converters)
    for model_type, converters in CONVERTER_REGISTRY.items()
}

# The vocabulary module is data-only so the shim loader can use it early; the
# binding above is what makes it real.  A converter added without its
# vocabulary entry (or vice versa) must not silently disappear from one side.
for _model_type in MODEL_TYPES:
    _registered = FORMATS_BY_TYPE.get(_model_type, frozenset())
    _declared = frozenset(_DECLARED_FORMATS[_model_type])
    if _registered != _declared:
        raise RuntimeError(
            f"Converter registry out of sync for model_type={_model_type!r}: "
            f"registered {sorted(_registered)}, declared {sorted(_declared)}"
        )
del _model_type, _registered, _declared


#: The noun each model type is called by in an error message.  The vocabulary
#: words are plural ("embeddings", "decisions"), and "Unknown embeddings format"
#: reads badly, so the one formatter uses the singular family name.  A model
#: type added to the vocabulary must add its noun here.
_MODEL_TYPE_NOUNS: dict[str, str] = {
    "llm": "llm",
    "embeddings": "embedding",
    "rerank": "rerank",
    "decisions": "decision",
}


def _unknown_lookup_message(kind: str, name: str, available: Iterable[str]) -> str:
    """Build the one ``Unknown <kind>`` error text.

    Every unknown-name error this module raises, and every message the family
    getters inherit by delegating to :func:`get_converter_class`, comes from
    here, so the spelling cannot drift between them.
    """
    return f"Unknown {kind}: '{name}'. Available: {', '.join(available)}"


def _unknown_model_type_message(model_type: str) -> str:
    """Build the unknown-model-type error text."""
    return _unknown_lookup_message("model type", model_type, MODEL_TYPES)


def _converter_map(model_type: str) -> Mapping[str, type]:
    """Return the ``format → class`` mapping, or raise the one error.

    Raises:
        ValueError: If *model_type* is not a registered category, or is a
            retired spelling (whose message names the replacement).
    """
    try:
        return CONVERTER_REGISTRY[model_type]
    except KeyError:
        retired_names.check_not_retired(model_type, retired_names.MODEL_TYPE)
        raise ValueError(_unknown_model_type_message(model_type)) from None


def formats_for(model_type: str) -> tuple[str, ...]:
    """Return the formats of *model_type* in registry (display) order.

    Raises:
        ValueError: If *model_type* is not a registered category.
    """
    return tuple(_converter_map(model_type))


def get_converter_class(model_type: str, format_name: str) -> type:
    """Return the converter class for ``(model_type, format_name)``.

    This is the one converter lookup: the family getters
    (:func:`get_embedding_converter` and its siblings) delegate here and only
    instantiate the returned class.

    Raises:
        ValueError: If the pair is not registered; the message names both the
            category and its available formats.  A retired format spelling
            (``google``) gets the retired-names message, which names its
            replacement.
    """
    formats = _converter_map(model_type)
    cls = formats.get(format_name)
    if cls is None:
        retired_names.check_not_retired(format_name, retired_names.PROVIDER_TYPE)
        noun = _MODEL_TYPE_NOUNS.get(model_type, model_type)
        raise ValueError(
            _unknown_lookup_message(f"{noun} format", format_name, formats)
        )
    return cls


def converter_map(model_type: str) -> Mapping[str, type]:
    """Return the ``format → class`` mapping for *model_type*.

    A retired spelling raises, as it does for :func:`formats_for` and
    :func:`get_converter_class`.
    """
    return _converter_map(model_type)


def detect_provider(body: dict[str, Any]) -> ProviderType | None:
    """Auto-detect provider type from request body structure.

    Args:
        body: Provider request body dict.

    Returns:
        Detected provider type, or ``None`` if unrecognised.

    Examples:
        >>> detect_provider({"messages": [{"role": "user", "content": "Hello"}]})
        'chat_completions'
        >>> detect_provider({"input": [{"type": "message", "role": "user"}]})
        'open_responses'
        >>> detect_provider({"messages": [{"role": "user", "content": [{"type": "text"}]}]})
        'messages'
        >>> detect_provider({"contents": [{"role": "user", "parts": [{"text": "Hi"}]}]})
        'google_generate'
    """
    # Detection order (and each predicate) lives in the format catalog; a new
    # format joins it by adding one ``FormatSpec`` there.
    return cast("ProviderType | None", _detect_body(body))


_converter_cache: dict[str, Any] = {}


def clear_converter_cache() -> None:
    """Forget every cached converter.

    The shim registry calls this when it is rebuilt or restored: a cached
    converter was derived from a shim that may no longer exist.
    """
    _converter_cache.clear()


def get_converter_for_provider(provider: str):
    """Get the corresponding converter for a provider type or shim name.

    Converter instances are cached — the same object is returned for the
    same resolved base provider.  This is safe because converters are
    stateless (all per-request state lives in ``ConversionContext``).

    Args:
        provider: Provider type string or registered shim name.

    Returns:
        Corresponding converter instance (cached).

    Raises:
        ValueError: If the provider is not a known type or shim name.  A
            retired spelling gets the retired-names message, which names its
            replacement.
    """
    # The OpenAI Responses profile shim shares the base converter (its traits
    # come from the shim's ``context.options``, not a subclass).  Fold it onto
    # the base so both spellings return the same cached instance, and so the
    # profile resolves without the shim registry.
    if provider == "openai--open_responses":
        provider = "open_responses"
    if provider in _converter_cache:
        return _converter_cache[provider]

    converter_map = CONVERTER_REGISTRY["llm"]

    # Direct match against base converter types
    if provider in converter_map:
        instance = converter_map[provider]()
        _converter_cache[provider] = instance
        return instance

    # Resolve through the shim registry.
    base = resolve_format(provider)
    if base in converter_map:
        instance = converter_map[base]()
        _converter_cache[provider] = instance
        _converter_cache[base] = instance
        return instance

    retired_names.check_not_retired(
        provider, retired_names.PROVIDER_TYPE, retired_names.SHIM
    )
    # A shim whose vendor left core (#1660) is not a typo: say where it went.
    moved = retired_names.moved_shim_message(provider)
    if moved is not None:
        raise ValueError(f"Unsupported provider: {provider}; {moved}")
    raise ValueError(f"Unsupported provider: {provider}")
