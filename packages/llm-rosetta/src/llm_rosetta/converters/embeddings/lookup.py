"""The embedding converters by format, and the usage their responses carry."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from llm_rosetta.converters.base.embedding_converter import BaseEmbeddingConverter
from llm_rosetta.converters.embeddings.cohere import CohereEmbeddingConverter
from llm_rosetta.converters.embeddings.google import GoogleEmbeddingConverter
from llm_rosetta.converters.embeddings.jina import JinaEmbeddingConverter
from llm_rosetta.converters.embeddings.minimax import MiniMaxEmbeddingConverter
from llm_rosetta.converters.embeddings.openai import OpenAIEmbeddingConverter
from llm_rosetta.converters.embeddings.voyage import VoyageEmbeddingConverter

__all__ = [
    "EMBEDDING_FORMATS",
    "get_embedding_converter",
    "response_usage",
]

_EMBEDDING_CONVERTERS: dict[str, type[BaseEmbeddingConverter]] = {
    "openai": OpenAIEmbeddingConverter,
    "cohere": CohereEmbeddingConverter,
    "jina": JinaEmbeddingConverter,
    "voyage": VoyageEmbeddingConverter,
    "google_generate": GoogleEmbeddingConverter,
    "minimax": MiniMaxEmbeddingConverter,
}

EMBEDDING_FORMATS = frozenset(_EMBEDDING_CONVERTERS.keys())


def get_embedding_converter(format_name: str) -> BaseEmbeddingConverter:
    """Return a converter instance for *format_name*.

    The lookup and its error text are the converter registry's; this getter
    only instantiates the class it returns.

    Raises:
        ValueError: If *format_name* is not a known embedding format.  A
            retired spelling (``google``) gets the retired-names message,
            which names its replacement.
    """
    from llm_rosetta import retired_names
    from llm_rosetta.converters.registry import get_converter_class

    try:
        converter_cls = get_converter_class("embeddings", format_name)
    except ValueError:
        # Embedding callers name chat providers ("anthropic", "openai_chat")
        # more often than the other families do, so this getter keeps the
        # retired-names hint its callers have always received.
        retired_names.check_not_retired(format_name, retired_names.PROVIDER_TYPE)
        raise
    return cast(BaseEmbeddingConverter, converter_cls())


def response_usage(
    format_name: str, response_body: Mapping[str, Any] | None
) -> dict[str, Any]:
    """The IR usage of an upstream response, read by *format_name*'s converter.

    The gateway's embedding handler never holds the IR — the conversion
    pipeline goes from the provider's format back to the source format in one
    step, including when both sides are the same format — so the ledger's
    figures are read here, by the converter that would have produced them.

    A body the converter cannot read, or none at all, reports no usage rather
    than raising: a metering gap is not worth failing a response the caller has
    already been given.
    """
    if not response_body:
        return {}
    try:
        converter = get_embedding_converter(format_name)
        ir = converter.response_from_provider(dict(response_body))
    except Exception:
        return {}
    return dict(ir.get("usage") or {})
