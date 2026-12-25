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
    _block = staticmethod(_block)

    @staticmethod
    def _surviving_text():
        return "I will read.\n\n"

    @staticmethod
    def _stream_chunks():
        return [
            "I will read.\n<tool_",
            'call>{"name":"read","arguments":{"path":"x"}}</tool_',
            "call>",
        ]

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
                        "content": "I will read.\n" + self._block(path="x"),
                    },
                    "finish_reason": "stop",
                }
            ],
        }

        out = pipeline.convert_response(upstream)

        content = out["content"]
        assert content[0]["type"] == "text"
        assert content[0]["text"] == self._surviving_text()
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
                        "content": self._block("delete", path="x"),
                    },
                    "finish_reason": "stop",
                }
            ],
        }

        out = pipeline.convert_response(upstream)

        content = out["content"]
        assert content[0]["type"] == "text"
        assert content[0]["text"] == self._block("delete", path="x")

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
                        "delta": {"content": fragment},
                        **({"finish_reason": "stop"} if i == 2 else {}),
                    }
                ],
            }
            for i, fragment in enumerate(self._stream_chunks())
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
        text = self._block(path="x")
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


class TestMistralBodyRescue:
    @staticmethod
    def _block(*calls):
        return "\n[TOOL_CALLS]" + json.dumps(list(calls)) + "\n"

    def test_declared_calls_become_tool_calls_and_leave_text(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_mistral_text

        block = self._block(
            {"name": "read", "arguments": {"path": "x"}},
            {"name": "grep", "arguments": {"pattern": "y"}},
        )
        out = rescue_mistral_text(f"I will look.{block}", TOOLS)
        assert out.text == "I will look.\n"
        assert [call["tool_name"] for call in out.calls] == ["read", "grep"]
        assert out.calls[0]["tool_input"] == {"path": "x"}

    def test_nested_array_arguments_and_split_json_lines(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_mistral_text

        text = (
            '[TOOL_CALLS][\n{"name":"read","arguments":{"path":"x","lines":[1,2]}}\n]\n'
        )
        # A call occupies one physical line, as on the streaming path.
        assert rescue_mistral_text(text, TOOLS).calls == []
        one_line = (
            '[TOOL_CALLS][{"name":"read","arguments":{"path":"x","lines":[1,2]}}]\n'
        )
        out = rescue_mistral_text(one_line, TOOLS)
        assert out.calls[0]["tool_input"]["lines"] == [1, 2]

    def test_safety_gates_leave_text_and_report_a_loss(self, monkeypatch):
        import llm_rosetta.ir.passes.tool_call_rescue as rescue_module
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_mistral_text

        examples = [
            self._block({"name": "delete", "arguments": {}}),
            "[TOOL_CALLS][{]\n",
            "[TOOL_CALLS][]\n",
            '[TOOL_CALLS][{"name":"read","arguments":[]\n',
            'Use [TOOL_CALLS][{"name":"read","arguments":{}}] inline\n',
            "[TOOL_CALLS]",
        ]
        losses = []
        monkeypatch.setattr(rescue_module, "report_loss", losses.append)
        for text in examples:
            out = rescue_mistral_text(text, TOOLS)
            assert out.text == text and out.calls == []
        assert (
            rescue_mistral_text(
                self._block({"name": "read", "arguments": {}}), []
            ).calls
            == []
        )
        assert (
            rescue_mistral_text(
                self._block({"name": "read", "arguments": {}}),
                TOOLS,
                already_has_call=True,
            ).calls
            == []
        )
        assert losses and all("Mistral" in str(loss) for loss in losses)


def _mistral_stream(chunks):
    from llm_rosetta.ir.passes.tool_call_rescue import MistralStreamRescuer

    rescuer = MistralStreamRescuer(TOOLS)
    events = []
    for chunk in chunks:
        events.extend(rescuer.push(chunk))
    events.extend(rescuer.finish())
    return events


def _mistral_stream_result(events):
    text = "".join(e["text"] for e in events if e["type"] == "text_delta")
    calls = [
        (e["tool_name"], e["tool_call_id"])
        for e in events
        if e["type"] == "tool_call_start"
    ]
    arguments = [
        json.loads(e["arguments_delta"])
        for e in events
        if e["type"] == "tool_call_delta"
    ]
    return text, calls, arguments


class TestMistralStreamParity:
    def test_every_split_point_agrees_with_the_body(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_mistral_text

        examples = [
            'before\n[TOOL_CALLS][{"name":"read","arguments":{"path":"x"}}]\nafter',
            'before\n[TOOL_CALLS][{"name":"read","arguments":{"path":"x"}}]',
            '[TOOL_CALLS][{"name":"read","arguments":{"path":"x"}}]\n',
            'before\n[TOOL_CALLS][{"name":"delete","arguments":{}}]\nafter',
            'before\n[TOOL_CALLS][{"name":"read","arguments":\nafter',
            'use [TOOL_CALLS][{"name":"read","arguments":{}}] inline',
            "before\n[TOOL_CAL",
            'before\n[TOOL_CALLS][{"name":"read","arguments":{"path":"x","a":[1,2]}}]\nafter',
        ]
        for text in examples:
            body = rescue_mistral_text(text, TOOLS)
            expected = (
                body.text,
                [(call["tool_name"], call["tool_call_id"]) for call in body.calls],
                [call["tool_input"] for call in body.calls],
            )
            for split in range(len(text) + 1):
                actual = _mistral_stream_result(
                    _mistral_stream([text[:split], text[split:]])
                )
                assert actual == expected, (text, split, actual, expected)
            actual = _mistral_stream_result(_mistral_stream(list(text)))
            assert actual == expected, (text, actual, expected)

    def test_invalid_markers_report_a_loss_at_every_split(self, monkeypatch):
        import llm_rosetta.ir.passes.tool_call_rescue as rescue_module

        examples = [
            'use [TOOL_CALLS][{"name":"read","arguments":{}}] inline',
            '[TOOL_CALLS][{"name":"delete","arguments":{}}]\n',
            "[TOOL_CALLS][{]\n",
            "before\n[TOOL_CAL",
            "before\n[TOOL_CAL\nafter",
        ]
        for text in examples:
            for split in range(len(text) + 1):
                losses = []
                monkeypatch.setattr(rescue_module, "report_loss", losses.append)
                events = _mistral_stream([text[:split], text[split:]])
                assert _mistral_stream_result(events)[0] == text
                assert not [e for e in events if e["type"] == "tool_call_start"]
                assert losses, (text, split)

    def test_a_structured_call_bypasses_the_stream_parser(self):
        from llm_rosetta.ir.passes.tool_call_rescue import MistralStreamRescuer

        rescuer = MistralStreamRescuer(TOOLS, already_has_call=True)
        assert rescuer.push("a [TOOL_CALLS]") == [
            {"type": "text_delta", "text": "a [TOOL_CALLS]"}
        ]
        assert rescuer.finish() == []


def _llama3_stream(chunks):
    from llm_rosetta.ir.passes.tool_call_rescue import Llama3StreamRescuer

    rescuer = Llama3StreamRescuer(TOOLS)
    events = []
    for chunk in chunks:
        events.extend(rescuer.push(chunk))
    events.extend(rescuer.finish())
    return events


class TestLlama3BodyAndStreamParity:
    def test_every_split_point_agrees_with_the_body(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_llama3_text

        examples = [
            'before\n<|python_tag|>{"name":"read","arguments":{"path":"x"}}\nafter',
            'before\n<|python_tag|> \n {"name":"read","arguments":{"path":"x"}}',
            '<|python_tag|>[{"name":"read","arguments":{"path":"x"}},{"name":"grep","arguments":{"pattern":"y"}}]\n',
            '<|python_tag|>\n[\n{"name":"read","arguments":{"path":"x","nested":{"lines":[1,2]}}}\n]\n',
            'before\n<|python_tag|>{"name":"delete","arguments":{}}\nafter',
            'before\n<|python_tag|>{"name":"read","arguments":\nafter',
            'use <|python_tag|>{"name":"read","arguments":{}} inline',
            "before\n<|python_ta",
            'before\nprefix <|python_tag|>{"name":"read","arguments":{}}\nafter',
            "<|python_tag|>[]\n",
        ]
        for text in examples:
            body = rescue_llama3_text(text, TOOLS)
            expected = (
                body.text,
                [(call["tool_name"], call["tool_call_id"]) for call in body.calls],
                [call["tool_input"] for call in body.calls],
            )
            for split in range(len(text) + 1):
                actual = _mistral_stream_result(
                    _llama3_stream([text[:split], text[split:]])
                )
                assert actual == expected, (text, split, actual, expected)
            actual = _mistral_stream_result(_llama3_stream(list(text)))
            assert actual == expected, (text, actual, expected)

    def test_safety_gates_leave_text_and_report_a_loss(self, monkeypatch):
        import llm_rosetta.ir.passes.tool_call_rescue as rescue_module
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_llama3_text

        examples = [
            '<|python_tag|>{"name":"delete","arguments":{}}\n',
            "<|python_tag|>[{\n",
            "<|python_tag|>[]\n",
            'Use <|python_tag|>{"name":"read","arguments":{}} inline\n',
            "<|python_tag|>",
        ]
        losses = []
        monkeypatch.setattr(rescue_module, "report_loss", losses.append)
        for text in examples:
            out = rescue_llama3_text(text, TOOLS)
            assert out.text == text and out.calls == []
        assert rescue_llama3_text(examples[0], []).text == examples[0]
        assert (
            rescue_llama3_text(
                '<|python_tag|>{"name":"read","arguments":{}}',
                TOOLS,
                already_has_call=True,
            ).calls
            == []
        )
        assert losses and all("Llama 3" in str(loss) for loss in losses)

    def test_a_structured_call_bypasses_the_stream_parser(self):
        from llm_rosetta.ir.passes.tool_call_rescue import Llama3StreamRescuer

        rescuer = Llama3StreamRescuer(TOOLS, already_has_call=True)
        assert rescuer.push("a <|python_tag|>") == [
            {"type": "text_delta", "text": "a <|python_tag|>"}
        ]
        assert rescuer.finish() == []


def _qwen3_block(name="read", **params):
    inner = "".join(
        f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in params.items()
    )
    return f"<tool_call>\n<function={name}>\n{inner}</function>\n</tool_call>"


def _qwen3_stream(chunks):
    from llm_rosetta.ir.passes.tool_call_rescue import Qwen3StreamRescuer

    rescuer = Qwen3StreamRescuer(TOOLS)
    events = []
    for chunk in chunks:
        events.extend(rescuer.push(chunk))
    events.extend(rescuer.finish())
    return events


class TestQwen3BodyRescue:
    def test_a_declared_call_becomes_a_tool_call_and_leaves_text(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_qwen3_text

        text = "I will read.\n" + _qwen3_block(path="/tmp/x", offset="3")
        out = rescue_qwen3_text(text, TOOLS)
        assert out.text == "I will read.\n"
        assert out.calls[0]["tool_name"] == "read"
        assert out.calls[0]["tool_input"] == {"path": "/tmp/x", "offset": "3"}

    def test_multiple_function_blocks_become_multiple_calls(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_qwen3_text

        text = (
            "<tool_call>\n"
            "<function=read>\n<parameter=path>\na\n</parameter>\n</function>\n"
            "<function=grep>\n<parameter=pattern>\ny\n</parameter>\n</function>\n"
            "</tool_call>"
        )
        out = rescue_qwen3_text(text, TOOLS)
        assert [(call["tool_name"], call["tool_input"]) for call in out.calls] == [
            ("read", {"path": "a"}),
            ("grep", {"pattern": "y"}),
        ]

    def test_multiple_tool_call_blocks_become_multiple_calls(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_qwen3_text

        text = _qwen3_block(path="a") + "\n" + _qwen3_block(name="grep", pattern="y")
        out = rescue_qwen3_text(text, TOOLS)
        assert [call["tool_name"] for call in out.calls] == ["read", "grep"]

    def test_no_declared_tools_leaves_the_marker_text(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_qwen3_text

        text = _qwen3_block(path="x")
        assert rescue_qwen3_text(text, []).text == text

    def test_an_undeclared_name_stays_text(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_qwen3_text

        text = _qwen3_block(name="delete", path="x")
        assert rescue_qwen3_text(text, TOOLS).text == text

    def test_a_partial_block_stays_text(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_qwen3_text

        text = "<tool_call>\n<function=read>\n<parameter=path>\n/tmp/x"
        assert rescue_qwen3_text(text, TOOLS).text == text

    def test_an_inline_marker_is_treated_as_prose(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_qwen3_text

        text = "Use <tool_call><function=read></function></tool_call> like this"
        assert rescue_qwen3_text(text, TOOLS).text == text

    def test_an_existing_structured_call_disables_the_pass(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_qwen3_text

        text = _qwen3_block(path="x")
        assert rescue_qwen3_text(text, TOOLS, already_has_call=True).text == text


class TestQwen3StreamParity:
    def test_every_split_point_agrees_with_the_body(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_qwen3_text

        examples = [
            "before\n" + _qwen3_block(path="/tmp/x") + "\nafter",
            "before\n" + _qwen3_block(path="/tmp/x"),
            _qwen3_block(path="/tmp/x") + "\n",
            "<tool_call>\n<function=read>\n<parameter=path>\n/tmp/x\n"
            "</parameter>\n</function>\n"
            "<function=grep>\n<parameter=pattern>\ny\n</parameter>\n"
            "</function>\n</tool_call>\n",
            "<tool_call>\n<function=delete>\n<parameter=path>\nx\n"
            "</parameter>\n</function>\n</tool_call>\n",
            "<tool_call>\n<function=read>\n<parameter=path>\n/tmp/x",
            "use <tool_call><function=read></function></tool_call> inline",
            "before\n<tool_cal",
            "<tool_call>\n<function=read>\n<parameter=path>\n"
            "/tmp/x\n</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=grep>\n<parameter=pattern>\n"
            "y\n</parameter>\n</function>\n</tool_call>\n",
        ]
        for text in examples:
            body = rescue_qwen3_text(text, TOOLS)
            expected = (
                body.text,
                [(call["tool_name"], call["tool_call_id"]) for call in body.calls],
                [call["tool_input"] for call in body.calls],
            )
            for split in range(len(text) + 1):
                actual = _mistral_stream_result(
                    _qwen3_stream([text[:split], text[split:]])
                )
                assert actual == expected, (text, split, actual, expected)
            actual = _mistral_stream_result(_qwen3_stream(list(text)))
            assert actual == expected, (text, actual, expected)

    def test_safety_gates_leave_text_and_report_a_loss(self, monkeypatch):
        import llm_rosetta.ir.passes.tool_call_rescue as rescue_module
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_qwen3_text

        examples = [
            _qwen3_block(name="delete"),
            "<tool_call>\n<function=read>\n<parameter=path>\nx\n",
            "<tool_call>\n<function=read>\n<parameter=path>\n/tmp/x\n"
            "</function>\n</tool_call>\n",
            "Use <tool_call><function=read></function></tool_call> inline\n",
            "<tool_call>\n<function=read>\n<parameter=path>\n",
        ]
        losses = []
        monkeypatch.setattr(rescue_module, "report_loss", losses.append)
        for text in examples:
            out = rescue_qwen3_text(text, TOOLS)
            assert out.text == text and out.calls == []
        assert rescue_qwen3_text(examples[0], []).text == examples[0]
        assert (
            rescue_qwen3_text(
                _qwen3_block(path="x"), TOOLS, already_has_call=True
            ).calls
            == []
        )
        assert losses and all("Qwen3 XML" in str(loss) for loss in losses)

    def test_a_structured_call_bypasses_the_stream_parser(self):
        from llm_rosetta.ir.passes.tool_call_rescue import Qwen3StreamRescuer

        rescuer = Qwen3StreamRescuer(TOOLS, already_has_call=True)
        assert rescuer.push("a <tool_call>") == [
            {"type": "text_delta", "text": "a <tool_call>"}
        ]
        assert rescuer.finish() == []


def _kimi_call(name="read", index=0, **arguments):
    return (
        f"<|tool_call_begin|>functions.{name}:{index}"
        f"<|tool_call_argument_begin|>{json.dumps(arguments)}<|tool_call_end|>"
    )


def _kimi_section(*calls):
    return (
        "<|tool_calls_section_begin|>\n"
        + "\n".join(calls)
        + "\n<|tool_calls_section_end|>"
    )


def _kimi_stream(chunks):
    from llm_rosetta.ir.passes.tool_call_rescue import KimiK2StreamRescuer

    rescuer = KimiK2StreamRescuer(TOOLS)
    events = []
    for chunk in chunks:
        events.extend(rescuer.push(chunk))
    events.extend(rescuer.finish())
    return events


class TestKimiK2BodyRescue:
    def test_multiple_calls_and_sections_leave_surrounding_text(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_kimi_k2_text

        text = (
            "before\n"
            + _kimi_section(
                _kimi_call(path="/tmp/x"), _kimi_call("grep", 1, pattern="y")
            )
            + "\nbetween\n"
            + _kimi_section(_kimi_call("read", 2, path="/tmp/z"))
            + "\nafter"
        )
        out = rescue_kimi_k2_text(text, TOOLS)
        assert out.text == "before\nbetween\nafter"
        assert [(call["tool_name"], call["tool_input"]) for call in out.calls] == [
            ("read", {"path": "/tmp/x"}),
            ("grep", {"pattern": "y"}),
            ("read", {"path": "/tmp/z"}),
        ]

    def test_safety_gates_leave_text_and_report_a_loss(self, monkeypatch):
        import llm_rosetta.ir.passes.tool_call_rescue as rescue_module
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_kimi_k2_text

        complete = _kimi_section(_kimi_call(path="x"))
        examples = [
            _kimi_section(_kimi_call("delete", path="x")),
            _kimi_section(_kimi_call(path="x")[:-5]),
            _kimi_section(_kimi_call(path="x").replace('{"path": "x"}', "[]")),
            _kimi_section(),
            _kimi_section(_kimi_call(path="x").replace("functions.read:0", "read")),
            "use " + complete + " inline",
            "<|tool_calls_section_begin|>\n<|tool_call_begin|>",
        ]
        losses = []
        monkeypatch.setattr(rescue_module, "report_loss", losses.append)
        for text in examples:
            out = rescue_kimi_k2_text(text, TOOLS)
            assert out.text == text and out.calls == [], text
        assert rescue_kimi_k2_text(complete, []).text == complete
        assert (
            rescue_kimi_k2_text(complete, TOOLS, already_has_call=True).text == complete
        )
        assert losses and all("Kimi K2" in str(loss) for loss in losses)


class TestKimiK2StreamParity:
    def test_every_split_point_agrees_with_the_body(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_kimi_k2_text

        examples = [
            "before\n" + _kimi_section(_kimi_call(path="/tmp/x")) + "\nafter",
            "before\n" + _kimi_section(_kimi_call(path="/tmp/x")),
            _kimi_section(_kimi_call(path="/tmp/x")) + "\n",
            _kimi_section(
                _kimi_call(path="/tmp/x"),
                _kimi_call("grep", 1, pattern="y", nested={"lines": [1, 2]}),
            ),
            _kimi_section(_kimi_call(path="a"))
            + "\n"
            + _kimi_section(_kimi_call("grep", 1, pattern="b")),
            _kimi_section(_kimi_call("delete", path="x")),
            "use " + _kimi_section(_kimi_call(path="x")) + " inline",
            "<|tool_calls_section_begin|>\n<|tool_call_begin|>functions.read:0",
            "before\n<|tool_calls_section_be",
            _kimi_section(_kimi_call(path="x").replace('{"path": "x"}', "[]")),
        ]
        for text in examples:
            body = rescue_kimi_k2_text(text, TOOLS)
            expected = (
                body.text,
                [(call["tool_name"], call["tool_call_id"]) for call in body.calls],
                [call["tool_input"] for call in body.calls],
            )
            for split in range(len(text) + 1):
                actual = _mistral_stream_result(
                    _kimi_stream([text[:split], text[split:]])
                )
                assert actual == expected, (text, split, actual, expected)
            actual = _mistral_stream_result(_kimi_stream(list(text)))
            assert actual == expected, (text, actual, expected)

    def test_invalid_markers_report_a_loss_at_every_split(self, monkeypatch):
        import llm_rosetta.ir.passes.tool_call_rescue as rescue_module

        examples = [
            _kimi_section(_kimi_call("delete", path="x")),
            "use " + _kimi_section(_kimi_call(path="x")) + " inline",
            "before\n<|tool_calls_section_be",
            "<|tool_calls_section_begin|>\n<|tool_call_begin|>",
        ]
        for text in examples:
            for split in range(len(text) + 1):
                losses = []
                monkeypatch.setattr(rescue_module, "report_loss", losses.append)
                events = _kimi_stream([text[:split], text[split:]])
                assert _mistral_stream_result(events)[0] == text
                assert not [e for e in events if e["type"] == "tool_call_start"]
                assert losses, (text, split)

    def test_a_structured_call_bypasses_the_stream_parser(self):
        from llm_rosetta.ir.passes.tool_call_rescue import KimiK2StreamRescuer

        rescuer = KimiK2StreamRescuer(TOOLS, already_has_call=True)
        assert rescuer.push("a <|tool_calls_section_begin|>") == [
            {"type": "text_delta", "text": "a <|tool_calls_section_begin|>"}
        ]
        assert rescuer.finish() == []


class TestKimiK2PipelineIntegration(TestPipelineIntegration):
    @staticmethod
    def _surviving_text():
        return "I will read.\n"

    _block = staticmethod(
        lambda name="read", **args: _kimi_section(_kimi_call(name, **args))
    )

    @staticmethod
    def _stream_chunks():
        section = TestKimiK2PipelineIntegration._block(path="x")
        return [section[:17], section[17:63], section[63:]]

    @staticmethod
    def _shim():
        from dataclasses import replace

        return replace(
            TestPipelineIntegration._shim(),
            tools=replace(
                TestPipelineIntegration._shim().tools, tool_call_parser="kimi_k2"
            ),
        )


def _xml_invoke(name="read", **params):
    inner = "".join(
        f'<parameter name="{key}">\n{value}\n</parameter>\n'
        for key, value in params.items()
    )
    return f'<invoke name="{name}">\n{inner}</invoke>'


def _xml_block(*invokes):
    return "<function_calls>\n" + "\n".join(invokes) + "\n</function_calls>"


def _xml_stream(chunks):
    from llm_rosetta.ir.passes.tool_call_rescue import XmlInvokeStreamRescuer

    rescuer = XmlInvokeStreamRescuer(TOOLS)
    events = []
    for chunk in chunks:
        events.extend(rescuer.push(chunk))
    events.extend(rescuer.finish())
    return events


class TestXmlInvokeBodyRescue:
    def test_a_declared_call_becomes_a_tool_call_and_leaves_text(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_xml_invoke_text

        text = "I will read.\n" + _xml_block(_xml_invoke(path="/tmp/x", offset="3"))
        out = rescue_xml_invoke_text(text, TOOLS)
        assert out.text == "I will read.\n"
        assert out.calls[0]["tool_name"] == "read"
        assert out.calls[0]["tool_input"] == {"path": "/tmp/x", "offset": "3"}

    def test_multiple_invokes_become_multiple_calls(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_xml_invoke_text

        text = _xml_block(_xml_invoke(path="a"), _xml_invoke(name="grep", pattern="y"))
        out = rescue_xml_invoke_text(text, TOOLS)
        assert [(call["tool_name"], call["tool_input"]) for call in out.calls] == [
            ("read", {"path": "a"}),
            ("grep", {"pattern": "y"}),
        ]

    def test_multiple_blocks_become_multiple_calls(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_xml_invoke_text

        text = (
            _xml_block(_xml_invoke(path="a"))
            + "\n"
            + _xml_block(_xml_invoke(name="grep", pattern="y"))
        )
        out = rescue_xml_invoke_text(text, TOOLS)
        assert [call["tool_name"] for call in out.calls] == ["read", "grep"]

    def test_no_declared_tools_leaves_the_marker_text(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_xml_invoke_text

        text = _xml_block(_xml_invoke(path="x"))
        assert rescue_xml_invoke_text(text, []).text == text

    def test_an_undeclared_name_stays_text(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_xml_invoke_text

        text = _xml_block(_xml_invoke(name="delete", path="x"))
        assert rescue_xml_invoke_text(text, TOOLS).text == text

    def test_a_partial_block_stays_text(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_xml_invoke_text

        text = '<function_calls>\n<invoke name="read">\n<parameter name="path">\nx'
        assert rescue_xml_invoke_text(text, TOOLS).text == text

    def test_an_inline_marker_is_treated_as_prose(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_xml_invoke_text

        text = 'Use <function_calls><invoke name="read"></invoke></function_calls> like this'
        assert rescue_xml_invoke_text(text, TOOLS).text == text

    def test_an_existing_structured_call_disables_the_pass(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_xml_invoke_text

        text = _xml_block(_xml_invoke(path="x"))
        assert rescue_xml_invoke_text(text, TOOLS, already_has_call=True).text == text


class TestXmlInvokeStreamParity:
    def test_every_split_point_agrees_with_the_body(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_xml_invoke_text

        examples = [
            "before\n" + _xml_block(_xml_invoke(path="/tmp/x")) + "\nafter",
            "before\n" + _xml_block(_xml_invoke(path="/tmp/x")),
            _xml_block(_xml_invoke(path="/tmp/x")) + "\n",
            _xml_block(
                _xml_invoke(path="/tmp/x"),
                _xml_invoke(name="grep", pattern="y"),
            ),
            _xml_block(_xml_invoke(path="a"))
            + "\n"
            + _xml_block(_xml_invoke(name="grep", pattern="b")),
            _xml_block(_xml_invoke(name="delete", path="x")),
            "use " + _xml_block(_xml_invoke(path="x")) + " inline",
            '<function_calls>\n<invoke name="read">\n<parameter name="path">\nx',
            "before\n<function_ca",
            _xml_block(_xml_invoke(path="x")).replace("</parameter>", "</parameter"),
        ]
        for text in examples:
            body = rescue_xml_invoke_text(text, TOOLS)
            expected = (
                body.text,
                [(call["tool_name"], call["tool_call_id"]) for call in body.calls],
                [call["tool_input"] for call in body.calls],
            )
            for split in range(len(text) + 1):
                actual = _mistral_stream_result(
                    _xml_stream([text[:split], text[split:]])
                )
                assert actual == expected, (text, split, actual, expected)
            actual = _mistral_stream_result(_xml_stream(list(text)))
            assert actual == expected, (text, actual, expected)

    def test_safety_gates_leave_text_and_report_a_loss(self, monkeypatch):
        import llm_rosetta.ir.passes.tool_call_rescue as rescue_module
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_xml_invoke_text

        complete = _xml_block(_xml_invoke(path="x"))
        examples = [
            _xml_block(_xml_invoke(name="delete")),
            _xml_block(_xml_invoke(path="x")[:-9]),
            _xml_block(_xml_invoke(path="x").replace("</parameter>", "</parameter")),
            "use " + complete + " inline",
            '<function_calls>\n<invoke name="read">',
        ]
        losses = []
        monkeypatch.setattr(rescue_module, "report_loss", losses.append)
        for text in examples:
            out = rescue_xml_invoke_text(text, TOOLS)
            assert out.text == text and out.calls == []
        assert rescue_xml_invoke_text(complete, []).text == complete
        assert (
            rescue_xml_invoke_text(complete, TOOLS, already_has_call=True).calls == []
        )
        assert losses and all("XML invoke" in str(loss) for loss in losses)

    def test_invalid_markers_report_a_loss_at_every_split(self, monkeypatch):
        import llm_rosetta.ir.passes.tool_call_rescue as rescue_module

        examples = [
            _xml_block(_xml_invoke(name="delete", path="x")),
            "use " + _xml_block(_xml_invoke(path="x")) + " inline",
            "before\n<function_ca",
            '<function_calls>\n<invoke name="read">',
            _xml_block(_xml_invoke(path="x")).replace("</parameter>", "</parameter"),
        ]
        for text in examples:
            for split in range(len(text) + 1):
                losses = []
                monkeypatch.setattr(rescue_module, "report_loss", losses.append)
                events = _xml_stream([text[:split], text[split:]])
                assert _mistral_stream_result(events)[0] == text
                assert not [e for e in events if e["type"] == "tool_call_start"]
                assert losses, (text, split)

    def test_a_structured_call_bypasses_the_stream_parser(self):
        from llm_rosetta.ir.passes.tool_call_rescue import XmlInvokeStreamRescuer

        rescuer = XmlInvokeStreamRescuer(TOOLS, already_has_call=True)
        assert rescuer.push("a <function_calls>") == [
            {"type": "text_delta", "text": "a <function_calls>"}
        ]
        assert rescuer.finish() == []


class TestXmlInvokePipelineIntegration(TestPipelineIntegration):
    @staticmethod
    def _surviving_text():
        return "I will read.\n"

    _block = staticmethod(
        lambda name="read", **args: _xml_block(_xml_invoke(name, **args))
    )

    @staticmethod
    def _stream_chunks():
        block = TestXmlInvokePipelineIntegration._block(path="x")
        return [block[:17], block[17:63], block[63:]]

    @staticmethod
    def _shim():
        from dataclasses import replace

        return replace(
            TestPipelineIntegration._shim(),
            tools=replace(
                TestPipelineIntegration._shim().tools, tool_call_parser="xml_invoke"
            ),
        )


def _json_fence_text(name="read", **args):
    return "```json\n" + json.dumps({"name": name, "arguments": args}) + "\n```"


def _json_block(name="read", **args):
    return _json_fence_text(name, **args)


def _json_stream(chunks):
    from llm_rosetta.ir.passes.tool_call_rescue import JsonFenceStreamRescuer

    rescuer = JsonFenceStreamRescuer(TOOLS)
    events = []
    for chunk in chunks:
        events.extend(rescuer.push(chunk))
    events.extend(rescuer.finish())
    return events


class TestJsonFenceBodyRescue:
    def test_a_declared_call_becomes_a_tool_call_and_leaves_text(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_json_fence_text

        text = "I will read.\n" + _json_block(path="/tmp/x")
        out = rescue_json_fence_text(text, TOOLS)
        assert out.text == "I will read.\n"
        assert out.calls[0]["tool_name"] == "read"
        assert out.calls[0]["tool_input"] == {"path": "/tmp/x"}

    def test_uppercase_json_tag_is_accepted(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_json_fence_text

        text = (
            "```JSON\n"
            + json.dumps({"name": "read", "arguments": {"path": "x"}})
            + "\n```\n"
        )
        out = rescue_json_fence_text(text, TOOLS)
        assert [call["tool_name"] for call in out.calls] == ["read"]
        assert out.text == ""

    def test_multiple_blocks_keep_surrounding_text(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_json_fence_text

        text = (
            "before\n"
            + _json_block(path="a")
            + "\nbetween\n"
            + _json_block(name="grep", pattern="y")
            + "\nafter"
        )
        out = rescue_json_fence_text(text, TOOLS)
        assert out.text == "before\nbetween\nafter"
        assert [(call["tool_name"], call["tool_input"]) for call in out.calls] == [
            ("read", {"path": "a"}),
            ("grep", {"pattern": "y"}),
        ]

    def test_an_untagged_fence_stays_text(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_json_fence_text

        text = (
            "```\n"
            + json.dumps({"name": "read", "arguments": {"path": "x"}})
            + "\n```\n"
        )
        out = rescue_json_fence_text(text, TOOLS)
        assert out.text == text and out.calls == []

    def test_no_declared_tools_leaves_the_marker_text(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_json_fence_text

        text = _json_block(path="x")
        out = rescue_json_fence_text(text, [])
        assert out.text == text and out.calls == []

    def test_an_undeclared_name_stays_text(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_json_fence_text

        text = _json_block("delete", path="x")
        out = rescue_json_fence_text(text, TOOLS)
        assert out.text == text and out.calls == []

    def test_a_partial_block_stays_text(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_json_fence_text

        text = '```json\n{"name": "read", "arguments": {'
        assert rescue_json_fence_text(text, TOOLS).text == text

    def test_an_inline_marker_is_treated_as_prose(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_json_fence_text

        text = 'Use ```json\n{"name":"read","arguments":{}}\n``` here\n'
        assert rescue_json_fence_text(text, TOOLS).text == text

    def test_an_existing_structured_call_disables_the_pass(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_json_fence_text

        text = _json_block(path="x")
        assert rescue_json_fence_text(text, TOOLS, already_has_call=True).text == text


class TestJsonFenceStreamParity:
    def test_every_split_point_agrees_with_the_body(self):
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_json_fence_text

        examples = [
            "before\n" + _json_block(path="/tmp/x") + "\nafter",
            "before\n" + _json_block(path="/tmp/x"),
            _json_block(path="/tmp/x") + "\n",
            _json_block(path="/tmp/x", nested={"lines": [1, 2]}),
            "before\n  " + _json_block(path="/tmp/x") + "\nafter",
            "before\n"
            + _json_block(path="a")
            + "\nbetween\n"
            + _json_block(name="grep", pattern="y")
            + "\nafter",
            "```JSON\n"
            + json.dumps({"name": "read", "arguments": {"path": "x"}})
            + "\n```\n",
            _json_block("delete", path="x"),
            "use " + _json_block(path="x") + " inline",
            '```json\n{"name": "read", "arguments": {',
            '```json\n{"name": "read", "arguments": []}\n```\n',
            '```json\n{"name": "read"}\n```\n',
            '```json\n{"arguments": {}}\n```\n',
            "```\n"
            + json.dumps({"name": "read", "arguments": {"path": "x"}})
            + "\n```\n",
            "before\n```js",
        ]
        for text in examples:
            body = rescue_json_fence_text(text, TOOLS)
            expected = (
                body.text,
                [(call["tool_name"], call["tool_call_id"]) for call in body.calls],
                [call["tool_input"] for call in body.calls],
            )
            for split in range(len(text) + 1):
                actual = _mistral_stream_result(
                    _json_stream([text[:split], text[split:]])
                )
                assert actual == expected, (text, split, actual, expected)
            actual = _mistral_stream_result(_json_stream(list(text)))
            assert actual == expected, (text, actual, expected)

    def test_safety_gates_leave_text_and_report_a_loss(self, monkeypatch):
        import llm_rosetta.ir.passes.tool_call_rescue as rescue_module
        from llm_rosetta.ir.passes.tool_call_rescue import rescue_json_fence_text

        examples = [
            _json_block("delete", path="x"),
            '```json\n{"name": "read", "arguments": {]\n```\n',
            '```json\n{"name": "read"}\n```\n',
            '```json\n{"arguments": {}}\n```\n',
            '```json\n{"name": "read", "arguments": []}\n```\n',
            '```json\n["read"]\n```\n',
            "use " + _json_block(path="x") + " inline",
            '```json\n{"name": "read", "arguments": {',
            "before\n```jso",
        ]
        losses = []
        monkeypatch.setattr(rescue_module, "report_loss", losses.append)
        for text in examples:
            out = rescue_json_fence_text(text, TOOLS)
            assert out.text == text and out.calls == [], text
        assert rescue_json_fence_text(examples[0], []).text == examples[0]
        assert (
            rescue_json_fence_text(
                _json_block(path="x"), TOOLS, already_has_call=True
            ).calls
            == []
        )
        assert losses and all("JSON fence" in str(loss) for loss in losses)

    def test_invalid_markers_report_a_loss_at_every_split(self, monkeypatch):
        import llm_rosetta.ir.passes.tool_call_rescue as rescue_module

        examples = [
            _json_block("delete", path="x"),
            '```json\n{"name": "read", "arguments": {]\n```\n',
            '```json\n{"name": "read"}\n```\n',
            '```json\n{"name": "read", "arguments": []}\n```\n',
            "use " + _json_block(path="x") + " inline",
            '```json\n{"name": "read", "arguments": {',
            "before\n```jso",
        ]
        for text in examples:
            for split in range(len(text) + 1):
                losses = []
                monkeypatch.setattr(rescue_module, "report_loss", losses.append)
                events = _json_stream([text[:split], text[split:]])
                assert _mistral_stream_result(events)[0] == text
                assert not [e for e in events if e["type"] == "tool_call_start"]
                assert losses, (text, split)

    def test_a_structured_call_bypasses_the_stream_parser(self):
        from llm_rosetta.ir.passes.tool_call_rescue import JsonFenceStreamRescuer

        rescuer = JsonFenceStreamRescuer(TOOLS, already_has_call=True)
        assert rescuer.push("a ```json") == [
            {"type": "text_delta", "text": "a ```json"}
        ]
        assert rescuer.finish() == []


class TestJsonFencePipelineIntegration(TestPipelineIntegration):
    @staticmethod
    def _surviving_text():
        return "I will read.\n"

    _block = staticmethod(lambda name="read", **args: _json_block(name, **args))

    @staticmethod
    def _stream_chunks():
        text = "I will read.\n" + TestJsonFencePipelineIntegration._block(path="x")
        return [text[:17], text[17:40], text[40:]]

    @staticmethod
    def _shim():
        from dataclasses import replace

        return replace(
            TestPipelineIntegration._shim(),
            tools=replace(
                TestPipelineIntegration._shim().tools, tool_call_parser="json_fence"
            ),
        )
