"""Each MCP client adapter finds its own dialect's usage object (#2030).

The loop merges the usage of every step in the client's wire shape, so each
adapter has to locate the object first.  One recorded body per dialect pins
the location; the field names inside it belong to the core reader.
"""

from __future__ import annotations

from typing import Any

import pytest

from llm_rosetta.api import ConversionPipeline  # noqa: F401  (loads the surface)
from llm_rosetta_gateway.proxy.mcp_adapters import (
    GenerateContentAdapter,
    InteractionsAdapter,
    MessagesAdapter,
)
from llm_rosetta_gateway.proxy.mcp_loop import ResponsesAdapter

_CASES = [
    (
        ResponsesAdapter,
        {"usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}},
        {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
    ),
    (
        MessagesAdapter,
        {"usage": {"input_tokens": 3, "output_tokens": 1}},
        {"input_tokens": 3, "output_tokens": 1},
    ),
    (
        InteractionsAdapter,
        {"usage": {"total_input_tokens": 4, "total_output_tokens": 1}},
        {"total_input_tokens": 4, "total_output_tokens": 1},
    ),
    (
        GenerateContentAdapter,
        {
            "usageMetadata": {
                "promptTokenCount": 6,
                "candidatesTokenCount": 2,
                "totalTokenCount": 8,
            }
        },
        {
            "promptTokenCount": 6,
            "candidatesTokenCount": 2,
            "totalTokenCount": 8,
        },
    ),
]


@pytest.mark.parametrize(("adapter", "body", "expected"), _CASES)
def test_the_adapter_finds_its_dialects_usage(
    adapter: Any, body: dict[str, Any], expected: dict[str, Any]
) -> None:
    assert adapter.usage_of(body) == expected


def test_google_accepts_the_snake_case_metadata_key() -> None:
    body = {"usage_metadata": {"prompt_token_count": 6, "total_token_count": 8}}

    assert GenerateContentAdapter.usage_of(body) == {
        "prompt_token_count": 6,
        "total_token_count": 8,
    }


def test_a_body_without_usage_answers_none() -> None:
    assert ResponsesAdapter.usage_of({"output": []}) is None
    assert GenerateContentAdapter.usage_of({"candidates": []}) is None
