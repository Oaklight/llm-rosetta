"""A JSON-only transport can feed the existing Chat stream consumer."""

from copy import deepcopy
from typing import Any

import pytest

from llm_rosetta.contracts.transport import BufferedChatStream, UpstreamResponse
from llm_rosetta.converters.llm.chat_completions import ChatCompletionsConverter
from llm_rosetta.ir.context import StreamContext


@pytest.mark.asyncio
async def test_chat_consumer_receives_text_parallel_calls_choices_and_usage():
    calls: list[dict[str, Any]] = [
        {
            "id": name,
            "type": "function",
            "function": {"name": name, "arguments": '{ "n": 1 }'},
        }
        for name in ("one", "two")
    ]
    usage = {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
    body = {
        "id": "test",
        "created": 1,
        "model": "model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": None, "tool_calls": calls},
                "finish_reason": "tool_calls",
            },
            {
                "index": 1,
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop",
            },
        ],
        "usage": usage,
    }
    original = deepcopy(body)
    stream = BufferedChatStream(UpstreamResponse(200, body, b""))
    async with stream:
        chunks = [chunk async for chunk in stream]
    converter, context = ChatCompletionsConverter(), StreamContext()
    events = [
        event
        for chunk in chunks
        for event in converter.stream_response_from_provider(chunk, context)
    ]
    assert [
        (e["choice_index"], e["text"]) for e in events if e["type"] == "text_delta"
    ] == [(1, "hello")]
    assert [
        (e["tool_call_index"], e["tool_call_id"], e["tool_name"])
        for e in events
        if e["type"] == "tool_call_start"
    ] == [(0, "one", "one"), (1, "two", "two")]
    assert [
        (e["tool_call_id"], e["arguments_delta"])
        for e in events
        if e["type"] == "tool_call_delta"
    ] == [(c["id"], c["function"]["arguments"]) for c in calls]
    assert [c["finish_reason"] for c in chunks[1]["choices"]] == ["tool_calls", "stop"]
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"] == usage
    assert body == original


@pytest.mark.asyncio
async def test_error_passthrough():
    async with BufferedChatStream(
        UpstreamResponse(429, None, b"retry later")
    ) as stream:
        assert stream.is_error and stream.status_code == 429
        assert await stream.read_error() == "retry later"
        assert [chunk async for chunk in stream] == []
