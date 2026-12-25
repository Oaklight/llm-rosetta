"""Request-side reverse prompt rendering for tool-call text dialects (#2060)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from llm_rosetta.contracts.shim import ProviderShim, ToolsConfig
from llm_rosetta.ir.passes import tool_call_rescue as rescue_module
from llm_rosetta.ir.passes.tool_call_render import (
    TOOL_CALL_DIALECTS,
    render_tool_calls,
)

TOOLS = [
    {"type": "function", "name": "read", "input_schema": {"type": "object"}},
    {"type": "function", "name": "grep", "input_schema": {"type": "object"}},
]

_RESCUE = {
    "hermes": rescue_module.rescue_hermes_text,
    "mistral": rescue_module.rescue_mistral_text,
    "llama3_json": rescue_module.rescue_llama3_text,
    "qwen3_xml": rescue_module.rescue_qwen3_text,
    "kimi_k2": rescue_module.rescue_kimi_k2_text,
    "xml_invoke": rescue_module.rescue_xml_invoke_text,
    "json_fence": rescue_module.rescue_json_fence_text,
}

_XML_DIALECTS = {"qwen3_xml", "xml_invoke"}
_NO_RESULT_MARKUP = {"llama3_json", "json_fence"}


def _call(name: str, arguments: dict[str, Any], call_id: str | None = None) -> dict:
    return {
        "type": "tool_call",
        "tool_call_id": call_id or f"call_{name}",
        "tool_name": name,
        "tool_input": arguments,
        "tool_type": "function",
    }


def _assistant_request(
    calls: list[dict[str, Any]] | None = None, *, text: str = "I will read."
) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    if text:
        content.append({"type": "text", "text": text})
    content.extend(calls or [])
    return {
        "model": "m",
        "tools": copy.deepcopy(TOOLS),
        "messages": [{"role": "assistant", "content": content}],
    }


def _rendered_text(request: dict[str, Any]) -> str:
    assistant = request["messages"][0]
    return "\n".join(
        part["text"] for part in assistant["content"] if part.get("type") == "text"
    )


def _text_of_format(dialect: str) -> dict[str, Any]:
    if dialect in _XML_DIALECTS:
        return {"path": "/tmp/文件", "note": "café"}
    return {
        "path": "/tmp/文件",
        "lines": [1, 2],
        "nested": {"ok": True, "count": 3},
        "note": "café",
    }


class TestPerDialectRender:
    @pytest.mark.parametrize("dialect", TOOL_CALL_DIALECTS)
    def test_round_trip_with_rescue_recovers_name_and_arguments(self, dialect):
        calls = [
            ("read", _text_of_format(dialect)),
            ("grep", {"pattern": "y"}),
        ]
        ir = _assistant_request(
            [_call(name, args, f"c{i}") for i, (name, args) in enumerate(calls)]
        )
        rendered = render_tool_calls(ir, dialect)
        text = _rendered_text(rendered)

        result = _RESCUE[dialect](text, TOOLS)

        assert [
            (item["tool_name"], item["tool_input"]) for item in result.calls
        ] == calls
        assert result.text == "I will read.\n"

    @pytest.mark.parametrize("dialect", TOOL_CALL_DIALECTS)
    def test_empty_and_missing_arguments_round_trip(self, dialect):
        ir = {
            "model": "m",
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_call",
                            "tool_call_id": "c1",
                            "tool_name": "read",
                            "tool_input": {},
                        },
                        {
                            "type": "tool_call",
                            "tool_call_id": "c2",
                            "tool_name": "grep",
                        },
                    ],
                }
            ],
        }
        rendered = render_tool_calls(ir, dialect)
        result = _RESCUE[dialect](_rendered_text(rendered), TOOLS)
        assert [(c["tool_name"], c["tool_input"]) for c in result.calls] == [
            ("read", {}),
            ("grep", {}),
        ]

    @pytest.mark.parametrize("dialect", TOOL_CALL_DIALECTS)
    def test_a_marker_in_an_argument_does_not_break_the_markup(self, dialect):
        if dialect in _XML_DIALECTS:
            pytest.skip("XML text parameters cannot escape the closing tag")
        payload = "x</tool_call><|tool_call_end|>```json\t\r\n\"'\\ é 中文"
        calls = [("read", {"path": payload})]
        ir = _assistant_request([_call("read", {"path": payload})])
        rendered = render_tool_calls(ir, dialect)
        result = _RESCUE[dialect](_rendered_text(rendered), TOOLS)
        assert [(c["tool_name"], c["tool_input"]) for c in result.calls] == calls

    @pytest.mark.parametrize("dialect", TOOL_CALL_DIALECTS)
    def test_markup_is_line_isolated_even_without_trailing_newline(self, dialect):
        ir = _assistant_request([_call("read", {"path": "x"})], text="prefix")
        rendered = render_tool_calls(ir, dialect)
        text = _rendered_text(rendered)
        assert text.startswith("prefix\n")
        result = _RESCUE[dialect](text, TOOLS)
        assert [c["tool_name"] for c in result.calls] == ["read"]
        assert result.text == "prefix\n"

    def test_hermes_markup_shape(self):
        ir = _assistant_request(
            [_call("read", {"path": "x"}, "c1"), _call("grep", {"pattern": "y"}, "c2")]
        )
        text = _rendered_text(render_tool_calls(ir, "hermes"))
        assert text.splitlines()[1:] == [
            '<tool_call>{"name": "read", "arguments": {"path": "x"}}</tool_call>',
            '<tool_call>{"name": "grep", "arguments": {"pattern": "y"}}</tool_call>',
        ]

    def test_mistral_markup_shape(self):
        ir = _assistant_request(
            [_call("read", {"path": "x"}, "c1"), _call("grep", {"pattern": "y"}, "c2")]
        )
        text = _rendered_text(render_tool_calls(ir, "mistral"))
        assert "[TOOL_CALLS]" in text
        array = text.split("[TOOL_CALLS]", 1)[1]
        assert json.loads(array) == [
            {"name": "read", "arguments": {"path": "x"}},
            {"name": "grep", "arguments": {"pattern": "y"}},
        ]

    def test_llama3_markup_shape(self):
        ir = _assistant_request([_call("read", {"path": "x"})])
        text = _rendered_text(render_tool_calls(ir, "llama3_json"))
        assert "<|python_tag|>" in text
        assert json.loads(text.split("<|python_tag|>", 1)[1]) == {
            "name": "read",
            "arguments": {"path": "x"},
        }

    def test_qwen3_xml_markup_shape(self):
        ir = _assistant_request(
            [_call("read", {"path": "x"}, "c1"), _call("grep", {"pattern": "y"}, "c2")]
        )
        text = _rendered_text(render_tool_calls(ir, "qwen3_xml"))
        assert "<tool_call>\n<function=read>\n<parameter=path>\nx\n</parameter>" in text
        assert "<function=grep>\n<parameter=pattern>\ny\n</parameter>" in text
        assert text.endswith("</function>\n</tool_call>")

    def test_kimi_k2_markup_shape(self):
        ir = _assistant_request(
            [_call("read", {"path": "x"}, "c1"), _call("grep", {"pattern": "y"}, "c2")]
        )
        text = _rendered_text(render_tool_calls(ir, "kimi_k2"))
        assert "<|tool_calls_section_begin|>" in text
        assert (
            "<|tool_call_begin|>functions.read:0<|tool_call_argument_begin|>"
            '{"path": "x"}<|tool_call_end|>'
        ) in text
        assert "functions.grep:1" in text
        assert text.endswith("<|tool_calls_section_end|>")

    def test_xml_invoke_markup_shape(self):
        ir = _assistant_request(
            [_call("read", {"path": "x"}, "c1"), _call("grep", {"pattern": "y"}, "c2")]
        )
        text = _rendered_text(render_tool_calls(ir, "xml_invoke"))
        assert '<invoke name="read">' in text
        assert '<parameter name="path">\nx\n</parameter>' in text
        assert '<invoke name="grep">' in text
        assert text.endswith("</function_calls>")

    def test_json_fence_markup_shape(self):
        ir = _assistant_request([_call("read", {"path": "x"})])
        text = _rendered_text(render_tool_calls(ir, "json_fence"))
        assert text == (
            'I will read.\n```json\n{"name": "read", "arguments": {"path": "x"}}\n```'
        )


class TestLossyDialectsAreHonest:
    @pytest.mark.parametrize("dialect", sorted(_XML_DIALECTS))
    def test_non_string_arguments_come_back_as_strings(self, dialect):
        ir = _assistant_request([_call("read", {"offset": 3, "nested": {"a": [1, 2]}})])
        rendered = render_tool_calls(ir, dialect)
        result = _RESCUE[dialect](_rendered_text(rendered), TOOLS)
        assert result.calls[0]["tool_input"] == {
            "offset": "3",
            "nested": '{"a": [1, 2]}',
        }

    @pytest.mark.parametrize("dialect", sorted(_XML_DIALECTS))
    def test_a_value_containing_the_closing_tag_is_not_recovered(self, dialect):
        ir = _assistant_request([_call("read", {"path": "a</parameter>b"})])
        rendered = render_tool_calls(ir, dialect)
        result = _RESCUE[dialect](_rendered_text(rendered), TOOLS)
        assert result.calls == []


class TestToolResults:
    @pytest.mark.parametrize(
        "dialect", [d for d in TOOL_CALL_DIALECTS if d not in _NO_RESULT_MARKUP]
    )
    def test_tool_results_become_user_messages_in_order(self, dialect):
        ir = {
            "model": "m",
            "tools": copy.deepcopy(TOOLS),
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        _call("read", {"path": "a"}, "t1"),
                        _call("grep", {"pattern": "b"}, "t2"),
                    ],
                },
                {
                    "role": "tool",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_call_id": "t1",
                            "result": "file body",
                        },
                        {
                            "type": "tool_result",
                            "tool_call_id": "t2",
                            "result": "match",
                        },
                    ],
                },
                {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
            ],
        }
        rendered = render_tool_calls(ir, dialect)
        messages = rendered["messages"]
        assert [m["role"] for m in messages] == [
            "assistant",
            "user",
            "user",
            "assistant",
        ]
        first = messages[1]["content"][0]["text"]
        second = messages[2]["content"][0]["text"]
        assert "file body" in first and "match" in second
        if dialect in {"kimi_k2", "xml_invoke"}:
            assert "read" in first and "grep" in second
        if dialect == "mistral":
            body_one = json.loads(
                first.removeprefix("[TOOL_RESULTS]").removesuffix("[/TOOL_RESULTS]")
            )
            body_two = json.loads(
                second.removeprefix("[TOOL_RESULTS]").removesuffix("[/TOOL_RESULTS]")
            )
            assert body_one == {
                "content": "file body",
                "name": "read",
                "tool_call_id": "t1",
            }
            assert body_two["name"] == "grep"
        # The original tool message is untouched in the input IR.
        assert ir["messages"][1]["role"] == "tool"

    @pytest.mark.parametrize("dialect", sorted(_NO_RESULT_MARKUP))
    def test_dialects_without_result_markup_leave_tool_messages_alone(self, dialect):
        tool_message = {
            "role": "tool",
            "content": [{"type": "tool_result", "tool_call_id": "t1", "result": "ok"}],
        }
        ir = {
            "model": "m",
            "messages": [
                {"role": "assistant", "content": [_call("read", {}, "t1")]},
                tool_message,
            ],
        }
        rendered = render_tool_calls(ir, dialect)
        assert rendered["messages"][1] is tool_message

    def test_user_message_tool_result_parts_are_rendered_in_place(self):
        ir = {
            "model": "m",
            "messages": [
                {"role": "assistant", "content": [_call("read", {"path": "a"}, "t1")]},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "note"},
                        {"type": "tool_result", "tool_call_id": "t1", "result": "body"},
                    ],
                },
            ],
        }
        rendered = render_tool_calls(ir, "hermes")
        content = rendered["messages"][1]["content"]
        assert content[0] == {"type": "text", "text": "note"}
        assert content[1] == {
            "type": "text",
            "text": "<tool_response>\nbody\n</tool_response>",
        }

    def test_a_structured_result_list_and_unicode_are_deterministic(self):
        ir = {
            "model": "m",
            "messages": [
                {"role": "assistant", "content": [_call("read", {}, "t1")]},
                {
                    "role": "tool",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_call_id": "t1",
                            "result": [
                                {"type": "text", "text": "第一行"},
                                {"type": "text", "text": "café"},
                            ],
                        }
                    ],
                },
            ],
        }
        rendered = render_tool_calls(ir, "hermes")
        assert rendered["messages"][1]["content"][0]["text"] == ("第一行\ncafé").join(
            ["<tool_response>\n", "\n</tool_response>"]
        )

    def test_an_unknown_result_id_falls_back_to_the_id(self):
        ir = {
            "model": "m",
            "messages": [
                {
                    "role": "tool",
                    "content": [
                        {"type": "tool_result", "tool_call_id": "ghost", "result": "x"}
                    ],
                }
            ],
        }
        rendered = render_tool_calls(ir, "xml_invoke")
        assert (
            "<tool_name>ghost</tool_name>"
            in rendered["messages"][0]["content"][0]["text"]
        )


class TestPassInvariants:
    def test_the_input_ir_is_never_mutated(self):
        ir = _assistant_request([_call("read", {"path": "x"})])
        ir["messages"].append(
            {
                "role": "tool",
                "content": [
                    {"type": "tool_result", "tool_call_id": "call_read", "result": "ok"}
                ],
            }
        )
        before = copy.deepcopy(ir)
        rendered = render_tool_calls(ir, "hermes")
        assert ir == before
        assert rendered is not ir
        assert (
            rendered["messages"][0]["content"][0]["text"]
            != before["messages"][0]["content"][0]["text"]
        )

    def test_no_tool_calls_returns_the_same_request(self):
        ir = {
            "model": "m",
            "system_instruction": [{"type": "text", "text": "be nice"}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        }
        assert render_tool_calls(ir, "hermes") is ir

    def test_non_rendered_fields_and_text_are_untouched(self):
        ir = _assistant_request([_call("read", {"path": "x"})], text="")
        ir["system_instruction"] = [{"type": "text", "text": "system"}]
        ir["messages"].insert(
            0, {"role": "user", "content": [{"type": "text", "text": "go"}]}
        )
        rendered = render_tool_calls(ir, "hermes")
        assert rendered["system_instruction"] == [{"type": "text", "text": "system"}]
        assert rendered["tools"] == TOOLS
        assert rendered["messages"][0] == ir["messages"][0]
        assert "<tool_call>" not in json.dumps(rendered["tools"])
        assert "<tool_call>" not in json.dumps(rendered["system_instruction"])

    def test_an_unknown_dialect_is_refused(self):
        with pytest.raises(ValueError, match="unknown tool-call renderer"):
            render_tool_calls(_assistant_request(), "not-a-dialect")


class TestShimDeclaration:
    def test_tools_config_refuses_an_unknown_renderer(self):
        bad: Any = "bogus"
        with pytest.raises(ValueError, match="tool_call_renderer"):
            ToolsConfig(tool_call_renderer=bad)

    def test_loader_reads_every_dialect_and_a_valid_parser_is_independent(
        self, tmp_path: Path
    ):
        from llm_rosetta.contracts.shim import load_providers_from_dir

        for dialect in TOOL_CALL_DIALECTS:
            d = tmp_path / f"r_{dialect}"
            d.mkdir()
            (d / "provider.yaml").write_text(
                f"name: r_{dialect}\nformat: chat_completions\nmodel_type: llm\n"
                f"tools:\n  tool_call_renderer: {dialect}\n"
            )
        plain = tmp_path / "plain"
        plain.mkdir()
        (plain / "provider.yaml").write_text(
            "name: plain\nformat: chat_completions\nmodel_type: llm\n"
        )
        parser_only = tmp_path / "parser_only"
        parser_only.mkdir()
        (parser_only / "provider.yaml").write_text(
            "name: parser_only\nformat: chat_completions\nmodel_type: llm\n"
            "tools:\n  tool_call_parser: hermes\n"
        )
        shims = {s.name: s for s in load_providers_from_dir(tmp_path)}
        for dialect in TOOL_CALL_DIALECTS:
            assert shims[f"r_{dialect}"].tools.tool_call_renderer == dialect
            assert shims[f"r_{dialect}"].tools.tool_call_parser is None
        assert shims["plain"].tools.tool_call_renderer is None
        assert shims["parser_only"].tools.tool_call_renderer is None
        assert shims["parser_only"].tools.tool_call_parser == "hermes"

    def test_loader_refuses_an_unknown_renderer(self, tmp_path: Path):
        from llm_rosetta.contracts.shim import load_providers_from_dir

        d = tmp_path / "bad"
        d.mkdir()
        (d / "provider.yaml").write_text(
            "name: bad\nformat: chat_completions\nmodel_type: llm\n"
            "tools:\n  tool_call_renderer: nope\n"
        )
        with pytest.raises(ValueError, match="tool_call_renderer"):
            load_providers_from_dir(tmp_path, on_error="raise")

    def test_schema_accepts_the_declaration_and_refuses_unknown(self):
        from jsonschema import Draft202012Validator

        import llm_rosetta

        schema = json.loads(
            (
                Path(llm_rosetta.__file__).parent
                / "shims"
                / "_loader"
                / "provider.schema.json"
            ).read_text(encoding="utf-8")
        )
        validator = Draft202012Validator(schema)
        base = {"name": "v", "format": "chat_completions", "model_type": "llm"}
        for dialect in TOOL_CALL_DIALECTS:
            assert not list(
                validator.iter_errors(dict(base, tools={"tool_call_renderer": dialect}))
            )
        assert list(
            validator.iter_errors(dict(base, tools={"tool_call_renderer": "nope"}))
        )


def _shim(dialect: str | None = None, parser: str | None = None) -> ProviderShim:
    kwargs: dict[str, Any] = {}
    if dialect is not None:
        kwargs["tool_call_renderer"] = dialect
    if parser is not None:
        kwargs["tool_call_parser"] = parser
    return ProviderShim(
        name="test--chat_completions",
        format="chat_completions",
        tools=ToolsConfig(**kwargs),
    )


def _client_request() -> dict[str, Any]:
    return {
        "model": "m",
        "max_tokens": 100,
        "system": "s",
        "tools": [
            {
                "name": "read",
                "description": "read a file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                },
            },
            {
                "name": "grep",
                "description": "grep a file",
                "input_schema": {
                    "type": "object",
                    "properties": {"pattern": {"type": "string"}},
                },
            },
        ],
        "messages": [
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "I will read."},
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "read",
                        "input": {"path": "/tmp/a"},
                    },
                    {
                        "type": "tool_use",
                        "id": "t2",
                        "name": "grep",
                        "input": {"pattern": "x"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": "file body",
                    },
                    {"type": "tool_result", "tool_use_id": "t2", "content": "match"},
                ],
            },
        ],
    }


class TestPipelineIntegration:
    def test_a_declared_renderer_rewrites_the_request_but_not_the_ir(self):
        from llm_rosetta import ConversionPipeline

        pipeline = ConversionPipeline(
            "messages",
            "chat_completions",
            target_shim=_shim("qwen3_xml"),
            upstream_model="m",
        )
        ir = pipeline.read_request(_client_request())
        snapshot = copy.deepcopy(ir)

        body = pipeline.write_request(ir)

        assert ir == snapshot
        messages = body["messages"]
        assert [m["role"] for m in messages] == [
            "system",
            "user",
            "assistant",
            "user",
            "user",
        ]
        assistant = messages[2]
        assert "tool_calls" not in assistant
        assert "<function=read>" in assistant["content"]
        assert "<function=grep>" in assistant["content"]
        assert messages[3]["content"] == "<tool_response>\nfile body\n</tool_response>"
        assert messages[4]["content"] == "<tool_response>\nmatch\n</tool_response>"
        # Tool definitions still travel so the upstream knows the schema.
        assert [t["function"]["name"] for t in body["tools"]] == ["read", "grep"]

    def test_a_provider_without_the_declaration_is_unchanged(self):
        from llm_rosetta import ConversionPipeline

        pipeline = ConversionPipeline(
            "messages",
            "chat_completions",
            target_shim=_shim(),
            upstream_model="m",
        )
        body = pipeline.convert_request(_client_request())
        assistant = next(m for m in body["messages"] if m["role"] == "assistant")
        assert [c["function"]["name"] for c in assistant["tool_calls"]] == [
            "read",
            "grep",
        ]
        assert any(m["role"] == "tool" for m in body["messages"])

    def test_a_parser_only_shim_does_not_rewrite_the_request(self):
        from llm_rosetta import ConversionPipeline

        pipeline = ConversionPipeline(
            "messages",
            "chat_completions",
            target_shim=_shim(None, "hermes"),
            upstream_model="m",
        )
        body = pipeline.convert_request(_client_request())
        assistant = next(m for m in body["messages"] if m["role"] == "assistant")
        assert "tool_calls" in assistant
        assert any(m["role"] == "tool" for m in body["messages"])

    def test_a_renderer_only_shim_does_not_rescue_the_response(self):
        from llm_rosetta import ConversionPipeline

        pipeline = ConversionPipeline(
            "messages",
            "chat_completions",
            target_shim=_shim("hermes"),
            upstream_model="m",
        )
        pipeline.convert_request(_client_request())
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
                        "content": '<tool_call>{"name": "read", "arguments": {}}</tool_call>',
                    },
                    "finish_reason": "stop",
                }
            ],
        }
        out = pipeline.convert_response(upstream)
        assert all(part["type"] != "tool_use" for part in out["content"])

    @pytest.mark.parametrize("dialect", TOOL_CALL_DIALECTS)
    def test_request_render_and_response_rescue_round_trip_through_pipeline(
        self, dialect
    ):
        from llm_rosetta import ConversionPipeline

        client_request = _client_request()
        if dialect in _XML_DIALECTS:
            # The XML dialect carries string parameter values only.
            for message in client_request["messages"]:
                if message["role"] == "assistant":
                    for part in message["content"]:
                        if part["type"] == "tool_use":
                            part["input"] = {
                                k: str(v) for k, v in part["input"].items()
                            }
        pipeline = ConversionPipeline(
            "messages",
            "chat_completions",
            target_shim=_shim(dialect, dialect),
            upstream_model="m",
        )
        body = pipeline.convert_request(client_request)
        rendered_response = next(
            m["content"]
            for m in body["messages"]
            if m["role"] == "assistant" and isinstance(m["content"], str)
        )

        upstream = {
            "id": "x",
            "object": "chat.completion",
            "created": 1,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": rendered_response},
                    "finish_reason": "stop",
                }
            ],
        }
        out = pipeline.convert_response(upstream)
        calls = [part for part in out["content"] if part["type"] == "tool_use"]
        assert [(call["name"], call["input"]) for call in calls] == [
            ("read", {"path": "/tmp/a"}),
            ("grep", {"pattern": "x"}),
        ]
