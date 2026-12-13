"""Client-executed Responses tool search across a function-only wire (#394)."""

from __future__ import annotations

from typing import Any

from llm_rosetta.pipeline import ConversionPipeline


SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string"}, "limit": {"type": "number"}},
    "required": ["query"],
    "additionalProperties": False,
}
SEARCH = {
    "type": "tool_search",
    "execution": "client",
    "description": "Search deferred tools.",
    "parameters": SCHEMA,
}


def _request(*tools: dict[str, Any]) -> dict[str, Any]:
    return {"model": "m", "input": "Find my orders", "tools": [SEARCH, *tools]}


def test_passthrough_schema_is_kept_with_or_without_a_name():
    # A name is optional on Responses declarations. The fallback text schema
    # is only for a declaration which did not supply one.
    named = {"type": "extension", "name": "lookup", "parameters": SCHEMA}
    pipe = ConversionPipeline("openai--open_responses", "chat_completions")
    chat = pipe.convert_request(_request(named))
    search, other = [t["function"] for t in chat["tools"]]
    assert search == {
        "name": "tool_search",
        "description": SEARCH["description"],
        "parameters": SCHEMA,
    }
    assert other["parameters"] == SCHEMA
    native = ConversionPipeline("open_responses", "openai--open_responses")
    assert native.convert_request(_request(named))["tools"] == [SEARCH, named]
