"""The one batch-surface table, and the rule derived from it (#2020)."""

from __future__ import annotations

from llm_rosetta_gateway.proxy.batch_cross import BATCH_TERMINAL_STATES
from llm_rosetta_gateway.proxy.batch_surfaces import (
    ERROR_FORMAT,
    FILE_SURFACE_FORMATS,
    SURFACE_FORMATS,
    SURFACE_TABLE,
    is_file_surface_format,
)


def test_the_table_names_each_surface_and_its_representative():
    """A literal pin: the derivation tests cannot catch a wrong table entry."""
    assert SURFACE_TABLE == {
        "openai": (("chat_completions", "open_responses"), "chat_completions"),
        "anthropic": (("messages",), "messages"),
        "google": (("google_generate",), "google_generate"),
    }


def test_formats_and_error_format_derive_from_the_table():
    for surface, (formats, representative) in SURFACE_TABLE.items():
        assert SURFACE_FORMATS[surface] == formats
        assert ERROR_FORMAT[surface] == representative
        assert representative in formats


def test_the_file_surface_is_the_openai_format_set():
    assert FILE_SURFACE_FORMATS == frozenset(SURFACE_FORMATS["openai"])
    for client_format in SURFACE_FORMATS["openai"]:
        assert is_file_surface_format(client_format)
    for client_format in ("messages", "google_generate", "unknown"):
        assert not is_file_surface_format(client_format)


def test_terminal_states_are_the_five_finished_states():
    assert BATCH_TERMINAL_STATES == frozenset(
        {"completed", "partially_completed", "cancelled", "expired", "failed"}
    )
