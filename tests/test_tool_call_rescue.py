"""Hermes response-side tool-call rescue (#2060)."""

from __future__ import annotations

import json

from llm_rosetta.ir.passes.tool_call_rescue import (
    HermesStreamRescuer,
    rescue_hermes_text,
)

TOOLS = [
    {"name": "read", "input_schema": {"type": "object"}},
    {"name": "grep", "input_schema": {"type": "object"}},
]


def _call(name="read", **args):
    return (
        "<tool_call>" + json.dumps({"name": name, "arguments": args}) + "</tool_call>"
    )


def _block(name="read", **args):
    return "\n" + _call(name, **args) + "\n"


class TestBodyRescue:
    def test_a_declared_call_becomes_a_tool_call_and_leaves_text(self):
        out = rescue_hermes_text(f"I will look.{_block(path='x')}", TOOLS)
        assert out.text == "I will look.\n"
        assert out.calls[0]["tool_name"] == "read"
        assert out.calls[0]["tool_input"] == {"path": "x"}

    def test_no_declared_tools_leaves_the_marker_text(self):
        text = _call(path="x")
        out = rescue_hermes_text(text, [])
        assert out.text == text and out.calls == []

    def test_an_undeclared_name_stays_text(self):
        text = _block("delete", path="x")
        out = rescue_hermes_text(text, TOOLS)
        assert out.text == text and out.calls == []

    def test_a_partial_marker_stays_text(self):
        text = '<tool_call>{"name": "read", "arguments": {'
        assert rescue_hermes_text(text, TOOLS).text == text

    def test_an_inline_marker_is_treated_as_prose(self):
        text = 'Use <tool_call>{"name":"read","arguments":{}}</tool_call> like this'
        assert rescue_hermes_text(text, TOOLS).text == text

    def test_an_existing_structured_call_disables_the_pass(self):
        text = _call(path="x")
        assert rescue_hermes_text(text, TOOLS, already_has_call=True).text == text

    def test_a_quoted_example_without_a_declared_name_is_not_a_call(self):
        text = '\n<tool_call>{"name": "other", "arguments": {}}</tool_call>\n'
        assert rescue_hermes_text(text, TOOLS).text == text


class TestStreamRescue:
    def test_a_marker_split_across_chunks_emits_one_call(self):
        r = HermesStreamRescuer(TOOLS)
        events = []
        for chunk in (
            "before\n<tool_",
            'call>{"name":"read",',
            '"arguments":{"path":"x"}}',
            "</tool_call>\nafter",
        ):
            events.extend(r.push(chunk))
        events.extend(r.finish())
        starts = [e for e in events if e["type"] == "tool_call_start"]
        text = "".join(e["text"] for e in events if e["type"] == "text_delta")
        assert len(starts) == 1
        assert starts[0]["tool_name"] == "read"
        deltas = [e for e in events if e["type"] == "tool_call_delta"]
        assert json.loads(deltas[0]["arguments_delta"]) == {"path": "x"}
        assert text == "before\nafter"

    def test_partial_marker_at_end_is_flushed_as_text(self):
        r = HermesStreamRescuer(TOOLS)
        events = r.push('a\n<tool_call>{"name": "read"')
        events.extend(r.finish())
        assert "".join(e["text"] for e in events if e["type"] == "text_delta") == (
            'a\n<tool_call>{"name": "read"'
        )
        assert not [e for e in events if e["type"] == "tool_call_start"]

    def test_an_inline_marker_stays_text_in_the_stream(self):
        r = HermesStreamRescuer(TOOLS)
        events = r.push(
            'use <tool_call>{"name":"read","arguments":{}}</tool_call> here'
        )
        events.extend(r.finish())
        assert "".join(e["text"] for e in events if e["type"] == "text_delta") == (
            'use <tool_call>{"name":"read","arguments":{}}</tool_call> here'
        )
        assert not [e for e in events if e["type"] == "tool_call_start"]

    def test_a_structured_call_bypasses_the_stream_parser(self):
        r = HermesStreamRescuer(TOOLS, already_has_call=True)
        assert r.push("a <tool_call>") == [
            {"type": "text_delta", "text": "a <tool_call>"}
        ]
        assert r.finish() == []


class TestPipelineIntegration:
    @staticmethod
    def _shim():
        from llm_rosetta.contracts.shim import ProviderShim, ToolsConfig

        return ProviderShim(
            name="test--chat_completions",
            format="chat_completions",
            tools=ToolsConfig(tool_call_parser="hermes"),
        )

    @staticmethod
    def _request():
        return {
            "model": "m",
            "system": "s",
            "max_tokens": 100,
            "tools": [
                {
                    "name": "read",
                    "description": "read a file",
                    "input_schema": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                    },
                }
            ],
            "messages": [{"role": "user", "content": "go"}],
        }

    def test_body_response_becomes_a_declared_tool_call(self):
        from llm_rosetta import ConversionPipeline

        pipeline = ConversionPipeline(
            "messages",
            "chat_completions",
            target_shim=self._shim(),
            upstream_model="m",
        )
        pipeline.convert_request(self._request())
        upstream = {
            "id": "x",
            "object": "chat.completion",
            "created": 1,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "I will read.\n" + _block(path="x"),
                    },
                    "finish_reason": "stop",
                }
            ],
        }

        out = pipeline.convert_response(upstream)

        content = out["content"]
        assert content[0]["type"] == "text"
        assert content[0]["text"] == "I will read.\n\n"
        assert content[1]["type"] == "tool_use"
        assert content[1]["name"] == "read"
        assert content[1]["input"] == {"path": "x"}

    def test_an_undeclared_name_stays_text_through_the_pipeline(self):
        from llm_rosetta import ConversionPipeline

        pipeline = ConversionPipeline(
            "messages",
            "chat_completions",
            target_shim=self._shim(),
            upstream_model="m",
        )
        pipeline.convert_request(self._request())
        upstream = {
            "id": "x",
            "object": "chat.completion",
            "created": 1,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": _block("delete", path="x"),
                    },
                    "finish_reason": "stop",
                }
            ],
        }

        out = pipeline.convert_response(upstream)

        content = out["content"]
        assert content[0]["type"] == "text"
        assert content[0]["text"] == _block("delete", path="x")

    def test_stream_response_becomes_a_tool_use_block(self):
        from llm_rosetta import ConversionPipeline

        pipeline = ConversionPipeline(
            "messages",
            "chat_completions",
            target_shim=self._shim(),
            upstream_model="m",
        )
        pipeline.convert_request(self._request())
        processor = pipeline.create_stream_processor()
        chunks = [
            {
                "id": "x",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "content": "I will read.\n<tool_",
                        },
                    }
                ],
            },
            {
                "id": "x",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "content": 'call>{"name":"read","arguments":{"path":"x"}}</tool_'
                        },
                    }
                ],
            },
            {
                "id": "x",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "call>"},
                        "finish_reason": "stop",
                    }
                ],
            },
        ]

        events = []
        for chunk in chunks:
            events.extend(processor.process_chunk(chunk))
        events.extend(processor.process_chunk(None))

        tool_starts = [
            event
            for event in events
            if event["type"] == "content_block_start"
            and event["content_block"]["type"] == "tool_use"
        ]
        assert len(tool_starts) == 1
        assert tool_starts[0]["content_block"]["name"] == "read"
        assert tool_starts[0]["content_block"]["input"] == {}
        deltas = [
            event
            for event in events
            if event["type"] == "content_block_delta"
            and event["delta"]["type"] == "input_json_delta"
        ]
        assert json.loads(deltas[0]["delta"]["partial_json"]) == {"path": "x"}

    def test_a_provider_without_the_declaration_is_unchanged(self):
        from llm_rosetta import ConversionPipeline
        from llm_rosetta.contracts.shim import ProviderShim

        pipeline = ConversionPipeline(
            "messages",
            "chat_completions",
            target_shim=ProviderShim(
                name="plain--chat_completions", format="chat_completions"
            ),
            upstream_model="m",
        )
        pipeline.convert_request(self._request())
        text = _block(path="x")
        upstream = {
            "id": "x",
            "object": "chat.completion",
            "created": 1,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
        }

        out = pipeline.convert_response(upstream)

        assert out["content"][0]["type"] == "text"
        assert out["content"][0]["text"] == text
