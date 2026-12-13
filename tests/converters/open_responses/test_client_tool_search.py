"""Client-executed Responses tool search across a function-only wire (#394)."""

from __future__ import annotations

import json
from typing import Any

import pytest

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
ARGS = {"query": "orders", "limit": 3}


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


def _call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "call_1",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def _reply(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [_call(name, arguments)],
    }
    return {
        "id": "chatcmpl-1",
        "model": "m",
        "created": 1,
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
    }


@pytest.mark.parametrize("offer_again", [True, False])
def test_the_client_returns_a_namespace_then_the_model_can_call_its_member(offer_again):
    hit = {
        "type": "function",
        "name": "list_orders",
        "parameters": {"type": "object"},
        "defer_loading": True,
    }
    ns = {"type": "namespace", "name": "shop", "tools": [hit]}
    first = ConversionPipeline("openai--open_responses", "chat_completions")
    body = _request(ns)
    chat = first.convert_request(body)
    assert [t["function"]["name"] for t in chat["tools"]] == ["tool_search"]
    (call,) = first.convert_response(_reply("tool_search", ARGS))["output"]
    assert call["type"] == "tool_search_call"
    assert call["execution"] == "client"
    assert call["call_id"] == "call_1"
    assert call["arguments"] == ARGS

    result = {
        "type": "tool_search_output",
        "execution": "client",
        "call_id": "call_1",
        "tools": [ns],
    }
    second = ConversionPipeline("openai--open_responses", "chat_completions")
    chat = second.convert_request(
        {
            "model": "m",
            "tools": body["tools"] if offer_again else [],
            "input": [
                {"role": "user", "content": body["input"]},
                call,
                result,
            ],
        }
    )
    expected = ["tool_search", "list_orders"] if offer_again else ["list_orders"]
    assert [t["function"]["name"] for t in chat["tools"]] == expected
    user, assistant, tool = chat["messages"]
    assert user["role"] == "user"
    assert assistant["tool_calls"][0]["id"] == tool["tool_call_id"] == "call_1"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == ARGS
    assert tool["role"] == "tool" and "list_orders" in tool["content"]
    (loaded,) = second.convert_response(_reply("list_orders", {}))["output"]
    assert loaded["type"] == "function_call"
    assert (loaded["namespace"], loaded["name"]) == ("shop", "list_orders")


def test_a_real_function_named_tool_search_stays_a_function():
    plain = {
        "type": "function",
        "name": "tool_search",
        "parameters": {"type": "object"},
    }
    pipe = ConversionPipeline("open_responses", "chat_completions")
    chat = pipe.convert_request(_request(plain))
    assert [t["function"]["name"] for t in chat["tools"]] == [
        "tool_search_2",
        "tool_search",
    ]
    (ordinary,) = pipe.convert_response(_reply("tool_search", {}))["output"]
    assert ordinary["type"] == "function_call"


def test_stream_emits_one_search_item_with_object_arguments_and_no_function_deltas():
    pipe = ConversionPipeline("openai--open_responses", "chat_completions")
    pipe.convert_request({**_request(), "stream": True})
    stream = pipe.create_stream_processor()
    start = _call("tool_search", ARGS)
    args = start["function"]["arguments"]
    start["function"]["arguments"] = args[:8]
    deltas = [
        {"role": "assistant", "tool_calls": [{**start, "index": 0}]},
        {"tool_calls": [{"index": 0, "function": {"arguments": args[8:]}}]},
        {},
    ]
    events = []
    for delta in deltas:
        choice = {
            "index": 0,
            "delta": delta,
            "finish_reason": None if delta else "tool_calls",
        }
        events.extend(
            stream.process_chunk(
                {"id": "chatcmpl-1", "model": "m", "created": 1, "choices": [choice]}
            )
        )
    events.extend(stream.process_chunk({"choices": []}))
    assert not any("function_call_arguments" in e["type"] for e in events)
    added, done = [e for e in events if e["type"].startswith("response.output_item.")]
    assert added["type"] == "response.output_item.added"
    assert done["type"] == "response.output_item.done"
    assert added["output_index"] == done["output_index"] == 0
    assert added["item"]["type"] == done["item"]["type"] == "tool_search_call"
    assert added["item"]["id"] == done["item"]["id"]
    assert done["item"]["arguments"] == ARGS
    assert done["item"]["call_id"] == "call_1"
    assert events[-1]["type"] == "response.completed"
    assert events[-1]["response"]["output"] == [done["item"]]
