"""``declares_typed_endpoint``: what a face key actually declares.

The unified ``providers:`` participation rule asks whether an entry declares a
typed endpoint.  A face ``*_format`` key is a declaration only when the model
type serves the format it names; a typo, a format of another type or a value
that is not a string must not put the entry into a pool nothing can parse.
"""

from __future__ import annotations

import pytest

from llm_rosetta_gateway.config.typed import declares_typed_endpoint
from llm_rosetta_gateway.model_types import ModelTypeDescriptor, get_model_type


def _descriptor(name: str) -> ModelTypeDescriptor:
    """The registered descriptor for *name*; a missing one fails the import."""
    descriptor = get_model_type(name)
    assert descriptor is not None
    return descriptor


EMBEDDINGS = _descriptor("embeddings")
RERANK = _descriptor("rerank")


def test_a_format_the_type_serves_declares_the_endpoint() -> None:
    assert declares_typed_endpoint({"embeddings_format": "openai"}, EMBEDDINGS)


def test_the_face_block_declares_the_endpoint_too() -> None:
    assert declares_typed_endpoint({"embeddings": {"format": "openai"}}, EMBEDDINGS)


def test_a_format_the_type_does_not_serve_is_not_a_declaration() -> None:
    """A typo is not a declaration; the loader's parse reports the reason."""
    assert not declares_typed_endpoint({"embeddings_format": "openaii"}, EMBEDDINGS)


def test_a_format_of_another_type_is_not_a_declaration() -> None:
    """``openai`` is an embeddings dialect; rerank serves no such format."""
    assert declares_typed_endpoint({"embeddings_format": "openai"}, EMBEDDINGS)
    assert not declares_typed_endpoint({"rerank_format": "openai"}, RERANK)


@pytest.mark.parametrize("value", [1, True, ["openai"], {"format": "openai"}])
def test_a_value_that_is_not_a_format_name_is_not_a_declaration(value) -> None:
    assert not declares_typed_endpoint({"embeddings_format": value}, EMBEDDINGS)


def test_a_bogus_format_does_not_fall_back_to_the_provider_shim() -> None:
    """The entry declared something invalid, so it declares nothing.

    Falling through to the provider-wide ``shim`` would put a chat provider
    into the typed pool on the strength of a key the operator got wrong.
    """
    entry = {"embeddings_format": "openaii", "type": "openai--chat_completions"}
    assert not declares_typed_endpoint(entry, EMBEDDINGS)


def test_a_shim_of_the_type_declares_the_endpoint() -> None:
    entry = {"embeddings_shim": "cohere--embedding", "api_key": "k"}
    assert declares_typed_endpoint(entry, EMBEDDINGS)


def test_an_unknown_shim_is_not_a_declaration() -> None:
    assert not declares_typed_endpoint(
        {"embeddings_shim": "nobody--embedding"}, EMBEDDINGS
    )


def test_a_chat_provider_declares_no_typed_endpoint() -> None:
    entry = {
        "type": "openai--chat_completions",
        "base_url": "https://api.openai.com/v1",
    }
    assert not declares_typed_endpoint(entry, EMBEDDINGS)


def test_a_disabled_face_declares_nothing() -> None:
    entry = {"embeddings_format": "openai", "embeddings_enabled": False}
    assert not declares_typed_endpoint(entry, EMBEDDINGS)


def test_a_disabled_provider_declares_nothing() -> None:
    entry = {"embeddings_format": "openai", "enabled": False}
    assert not declares_typed_endpoint(entry, EMBEDDINGS)


def test_an_entry_that_is_not_a_mapping_declares_nothing() -> None:
    assert not declares_typed_endpoint("openai", EMBEDDINGS)
