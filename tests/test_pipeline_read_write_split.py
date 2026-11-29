"""``convert_request`` is ``read_request`` followed by ``write_request`` (#1862).

The split lets an async caller act on the IR between the two steps.  It must
not change what a conversion does, so the same bodies go through both routes
and everything observable is compared: the target body, the warnings, the IR
the pipeline kept and the tool-name collisions.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from llm_rosetta.pipeline import ConversionPipeline

_USER = {
    "type": "message",
    "role": "user",
    "content": [{"type": "input_text", "text": "hi"}],
}

BODIES: dict[str, tuple[str, dict[str, Any]]] = {
    "responses-mcp": (
        "open_responses",
        {
            "model": "m",
            "input": [
                _USER,
                {
                    "type": "mcp_call",
                    "id": "mcp_1",
                    "server_label": "deepwiki",
                    "name": "ask",
                    "arguments": '{"q": "x"}',
                    "output": "answer",
                },
                {"type": "mcp_list_tools", "id": "l1", "server_label": "deepwiki"},
            ],
            "tools": [
                {"type": "mcp", "server_label": "deepwiki", "server_url": "https://m"},
                {"type": "function", "name": "f", "parameters": {"type": "object"}},
            ],
            "tool_choice": {"type": "function", "name": "f"},
        },
    ),
    "messages-mcp": (
        "messages",
        {
            "model": "m",
            "max_tokens": 10,
            "mcp_servers": [{"type": "url", "url": "https://m", "name": "srv"}],
            "tools": [
                {"type": "mcp_toolset", "mcp_server_name": "srv"},
                {"name": "f", "input_schema": {"type": "object"}},
            ],
            "messages": [{"role": "user", "content": "hi"}],
        },
    ),
    "interactions-mcp": (
        "google_interactions",
        {
            "model": "m",
            "input": "hi",
            "tools": [{"type": "mcp_server", "name": "ex", "url": "https://m"}],
        },
    ),
    "google-mcp": (
        "google_generate",
        {
            "model": "m",
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
            "tools": [
                {
                    "mcpServers": [
                        {"name": "s", "streamableHttpTransport": {"url": "https://m"}}
                    ]
                },
                {
                    "function_declarations": [
                        {"name": "f", "parameters": {"type": "object"}}
                    ]
                },
            ],
        },
    ),
    "chat-tools": (
        "chat_completions",
        {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {"type": "function", "function": {"name": "f", "parameters": {}}},
                {"type": "function", "function": {"name": "f", "parameters": {}}},
            ],
        },
    ),
}
TARGETS = [
    "chat_completions",
    "open_responses",
    "messages",
    "google_generate",
    "google_interactions",
]


def _observed(pipe: ConversionPipeline, body: dict[str, Any]) -> dict[str, Any]:
    return {
        "body": body,
        "warnings": [(w.code, w.leg, w.subject, str(w)) for w in pipe.warnings],
        "ir": pipe.ir_request,
        "collisions": None
        if pipe.context is None
        else pipe.context.metadata.get("_tool_name_collisions"),
    }


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", list(BODIES))
@pytest.mark.parametrize("baseline", [False, True])
def test_convert_request_equals_read_then_write(
    case: str, target: str, baseline: bool
) -> None:
    source, request = BODIES[case]
    whole = ConversionPipeline(source, target, baseline=baseline)
    expected = _observed(whole, whole.convert_request(copy.deepcopy(request)))

    split = ConversionPipeline(source, target, baseline=baseline)
    ir = split.read_request(copy.deepcopy(request))
    actual = _observed(split, split.write_request(ir))

    assert actual == expected


def test_the_ir_between_the_steps_is_what_gets_written() -> None:
    pipe = ConversionPipeline("chat_completions", "messages", baseline=False)
    ir = pipe.read_request(
        {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    )
    ir["tools"] = [
        {
            "type": "function",
            "name": "added_between_the_steps",
            "description": "",
            "parameters": {"type": "object"},
        }
    ]
    written = pipe.write_request(ir)
    assert [t["name"] for t in written["tools"]] == ["added_between_the_steps"]


class TestOrder:
    def test_write_before_read_raises(self) -> None:
        pipe = ConversionPipeline("chat_completions", "messages", baseline=False)
        with pytest.raises(RuntimeError, match="before read_request"):
            pipe.write_request({})

    def test_a_second_read_raises(self) -> None:
        pipe = ConversionPipeline("chat_completions", "messages", baseline=False)
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        pipe.read_request(body)
        with pytest.raises(RuntimeError, match="already"):
            pipe.read_request(body)

    def test_a_second_write_raises(self) -> None:
        pipe = ConversionPipeline("chat_completions", "messages", baseline=False)
        ir = pipe.read_request(
            {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        )
        pipe.write_request(ir)
        with pytest.raises(RuntimeError, match="already"):
            pipe.write_request(ir)

    def test_convert_request_still_refuses_a_second_call(self) -> None:
        pipe = ConversionPipeline("chat_completions", "messages", baseline=False)
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        pipe.convert_request(body)
        with pytest.raises(RuntimeError, match="already"):
            pipe.convert_request(body)
