"""One reader per dialect: recorded usage payloads become the ledger view (#2030).

The bodies below are the shapes each wire standard actually answers with.  The
reader is the only place that names their fields, so a change here is a change
to every layer that reads usage — which is why every dialect is pinned.
"""

from __future__ import annotations

from typing import Any, cast

import pytest

import llm_rosetta.formats  # noqa: F401  (registers each standard's shape)
from llm_rosetta.contracts.usage import (
    read_body_usage,
    read_usage,
    token_total,
    usage_object,
)
from llm_rosetta.contracts.usage.reader import read_usage_any, read_usage_google

#: One recorded non-streaming body per dialect, with what the ledger keeps.
_CAPTURES: dict[str, tuple[dict[str, Any], dict[str, int]]] = {
    "chat_completions": (
        {
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 536,
                "total_tokens": 556,
                "prompt_tokens_details": {"cached_tokens": 4},
                "completion_tokens_details": {"reasoning_tokens": 30},
            }
        },
        {
            "prompt_tokens": 20,
            "completion_tokens": 536,
            "total_tokens": 556,
            "cache_read_tokens": 4,
            "reasoning_tokens": 30,
        },
    ),
    "messages": (
        {
            "usage": {
                "input_tokens": 24,
                "output_tokens": 83,
                "cache_read_input_tokens": 6,
                "cache_creation_input_tokens": 2,
                "output_tokens_details": {"thinking_tokens": 5},
            }
        },
        {
            "prompt_tokens": 24,
            "completion_tokens": 83,
            "cache_read_tokens": 6,
            "cache_creation_tokens": 2,
            "reasoning_tokens": 5,
        },
    ),
    "open_responses": (
        {
            "usage": {
                "input_tokens": 11,
                "output_tokens": 3,
                "total_tokens": 14,
                "input_tokens_details": {"cached_tokens": 7},
                "output_tokens_details": {"reasoning_tokens": 2},
            }
        },
        {
            "prompt_tokens": 11,
            "completion_tokens": 3,
            "total_tokens": 14,
            "cache_read_tokens": 7,
            "reasoning_tokens": 2,
        },
    ),
    "google_generate": (
        {
            "usageMetadata": {
                "promptTokenCount": 16,
                "candidatesTokenCount": 149,
                "totalTokenCount": 466,
                "cachedContentTokenCount": 5,
                "thoughtsTokenCount": 3,
            }
        },
        {
            "prompt_tokens": 16,
            "completion_tokens": 149,
            "total_tokens": 466,
            "cache_read_tokens": 5,
            "reasoning_tokens": 3,
        },
    ),
    "google_interactions": (
        {
            "usage": {
                "total_input_tokens": 16,
                "total_output_tokens": 149,
                "total_tokens": 511,
                "total_cached_tokens": 4,
                "total_thought_tokens": 2,
            }
        },
        {
            "prompt_tokens": 16,
            "completion_tokens": 149,
            "total_tokens": 511,
            "cache_read_tokens": 4,
            "reasoning_tokens": 2,
        },
    ),
}


@pytest.mark.parametrize("dialect", sorted(_CAPTURES))
def test_a_recorded_body_reads_as_the_ledger_view(dialect):
    body, expected = _CAPTURES[dialect]

    assert read_body_usage(dialect, body) == expected


@pytest.mark.parametrize("dialect", sorted(_CAPTURES))
def test_a_shape_key_and_its_format_name_read_the_same(dialect):
    body, expected = _CAPTURES[dialect]
    usage = usage_object(dialect, body)

    assert read_usage(dialect, usage) == expected


def test_the_messages_payload_names_no_total_and_the_canonical_one_adds_cache():
    body, _ = _CAPTURES["messages"]
    view = read_body_usage("messages", body)

    assert "total_tokens" not in view
    assert token_total(view, "llm") == 24 + 83 + 6 + 2


def test_the_acp_turn_tally_reads_through_its_shape_key():
    raw = {
        "inputTokens": 120,
        "outputTokens": 34,
        "cachedReadTokens": 500,
        "cachedWriteTokens": 7,
        "totalTokens": 661,
    }

    assert read_usage("acp", raw) == {
        "prompt_tokens": 120,
        "completion_tokens": 34,
        "total_tokens": 661,
        "cache_read_tokens": 500,
        "cache_creation_tokens": 7,
    }


def test_a_v2_acp_agent_may_spell_the_same_tally_in_snake_case():
    raw = {
        "input_tokens": 10,
        "output_tokens": 2,
        "cache_read_tokens": 3,
        "cache_creation_tokens": 1,
        "total_tokens": 16,
    }

    assert read_usage("acp", raw) == {
        "prompt_tokens": 10,
        "completion_tokens": 2,
        "total_tokens": 16,
        "cache_read_tokens": 3,
        "cache_creation_tokens": 1,
    }


def test_google_accepts_either_spelling_in_a_body():
    body = {
        "usage_metadata": {
            "prompt_token_count": 5,
            "candidates_token_count": 2,
            "total_token_count": 7,
        }
    }

    assert read_body_usage("google_generate", body) == {
        "prompt_tokens": 5,
        "completion_tokens": 2,
        "total_tokens": 7,
    }


def test_the_unnamed_dialect_reader_tries_every_headline_spelling():
    """The baseline stream reader has a raw payload and no format name."""
    assert read_usage_any({"prompt_tokens": 1, "completion_tokens": 2}) == {
        "prompt_tokens": 1,
        "completion_tokens": 2,
    }
    assert read_usage_any({"input_tokens": 3, "output_tokens": 4}) == {
        "prompt_tokens": 3,
        "completion_tokens": 4,
    }
    assert read_usage_any({"total_input_tokens": 5, "total_output_tokens": 6}) == {
        "prompt_tokens": 5,
        "completion_tokens": 6,
    }


def test_the_unnamed_dialect_reader_keeps_the_old_last_spelling_preference():
    """A later spelling wins, as the baseline's explicit tuple always did."""
    assert read_usage_any({"prompt_tokens": 5, "input_tokens": 7}) == {
        "prompt_tokens": 7
    }
    assert read_usage_any(
        {"input_tokens": 7, "total_input_tokens": 9, "prompt_tokens": 5}
    ) == {"prompt_tokens": 9}


def test_the_unnamed_dialect_reader_does_not_read_google_from_usage():
    """A Google spelling belongs under ``usageMetadata``, not under ``usage``."""
    assert read_usage_any({"promptTokenCount": 9}) == {}
    assert read_usage_any({"prompt_tokens": 5, "promptTokenCount": 9}) == {
        "prompt_tokens": 5
    }


def test_the_unnamed_dialect_reader_does_not_coerce_a_numeric_string():
    """Its record has always accepted only a JSON integer."""
    assert read_usage_any({"input_tokens": "3"}) == {}


def test_the_unnamed_dialect_reader_does_not_coerce_a_float():
    assert read_usage_any({"prompt_tokens": 12.5}) == {}


def test_the_google_scan_keeps_the_old_last_spelling_preference():
    assert read_usage_google({"promptTokenCount": 5, "prompt_token_count": 9}) == {
        "prompt_tokens": 9
    }


def test_the_format_reader_reads_a_numeric_string_as_its_number():
    """The old preflight and emulated batch coerced with ``int()``."""
    assert read_body_usage("chat_completions", {"usage": {"prompt_tokens": "12"}}) == {
        "prompt_tokens": 12
    }
    assert read_usage("messages", {"input_tokens": "7", "output_tokens": "2"}) == {
        "prompt_tokens": 7,
        "completion_tokens": 2,
    }


def test_the_format_reader_coerces_the_extended_counters_too():
    """``reasoning_tokens: "8"`` was truthy on master's probe."""
    assert read_usage(
        "chat_completions",
        {
            "prompt_tokens_details": {"cached_tokens": "4"},
            "completion_tokens_details": {"reasoning_tokens": "8"},
        },
    ) == {"cache_read_tokens": 4, "reasoning_tokens": 8}


def test_the_format_reader_truncates_a_float_like_int():
    """``int(12.9)`` is 12, which the old callers recorded."""
    assert read_body_usage("chat_completions", {"usage": {"prompt_tokens": 12.9}}) == {
        "prompt_tokens": 12
    }


def test_a_bool_is_never_a_count():
    assert read_usage("chat_completions", {"prompt_tokens": True}) == {}


def test_a_body_with_no_usage_object_reads_empty():
    assert read_body_usage("chat_completions", {}) == {}
    assert read_body_usage("google_generate", {"usage": {"prompt_tokens": 1}}) == {}


def test_an_empty_google_location_falls_through_then_is_absent():
    """The old ``or`` chain: a later spelling wins; all empty means none."""
    body = {"usageMetadata": {}, "usage_metadata": {"promptTokenCount": 5}}

    assert usage_object("google_generate", body) == {"promptTokenCount": 5}
    assert read_body_usage("google_generate", body) == {"prompt_tokens": 5}
    assert usage_object("google_generate", {"usageMetadata": {}}) is None
    assert (
        usage_object("google_generate", {"usageMetadata": {}, "usage_metadata": {}})
        is None
    )


def test_an_empty_usage_object_is_still_an_object():
    """Compact records zeros for an empty usage; do not lose the object."""
    assert usage_object("messages", {"usage": {}}) == {}
    assert read_body_usage("messages", {"usage": {}}) == {}


def test_a_non_mapping_usage_field_is_treated_as_absent():
    """Typed input: a malformed field is not passed through as if it were usage."""
    assert usage_object("messages", {"usage": ["not", "a", "mapping"]}) is None
    assert read_body_usage("messages", {"usage": ["not", "a", "mapping"]}) == {}


def test_an_unknown_format_or_shape_reads_empty():
    assert read_body_usage("no_such_format", {"usage": {"prompt_tokens": 1}}) == {}
    assert read_usage("no_such_shape", {"prompt_tokens": 1}) == {}


def test_a_counter_that_is_not_a_count_is_left_out():
    body = {"usage": {"prompt_tokens": "not a number", "completion_tokens": True}}

    assert read_body_usage("chat_completions", body) == {}


def test_non_mapping_payloads_are_refused():
    assert usage_object("messages", None) is None
    assert read_usage("messages", None) == {}
    assert read_usage("messages", cast(Any, [("input_tokens", 1)])) == {}
