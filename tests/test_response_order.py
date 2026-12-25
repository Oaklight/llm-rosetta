"""The response leg's IR stages: one table, both paths, one order (#1908).

Before this table the body path ran three restore stages inline and the
streaming path ran two, with nothing saying which order they ran in — and the
stream path was in fact missing the third.  These tests pin the table itself,
the order, and that a body-only stage says so instead of being emulated per
chunk.
"""

from __future__ import annotations

from typing import Any

from llm_rosetta.ir.passes import ToolNameMap
from llm_rosetta.pipeline.chat.response_order import (
    RESPONSE_LEG_ORDER,
    RESPONSE_STAGES,
    ResponseState,
    apply_body_stages,
    apply_event_stages,
)
from llm_rosetta.pipeline.enforcement import CustomToolRestorer


class TestTheTable:
    def test_the_stage_order_is_declared_once_and_in_order(self):
        assert [stage.name for stage in RESPONSE_STAGES] == [
            "restore-custom-tool-calls",
            "restore-client-tool-names",
            "restore-mcp-calls",
            "rescue-text-tool-calls",
        ]

    def test_the_leg_order_names_the_ir_slice(self):
        assert "ir-stages" in RESPONSE_LEG_ORDER
        # The IR slice sits between reading the target and writing the source,
        # on both paths.
        order = list(RESPONSE_LEG_ORDER)
        assert order.index("ir-stages") > order.index("target-to-ir")
        assert order.index("ir-stages") < order.index("ir-to-source")

    def test_every_stage_has_a_body_form(self):
        assert all(callable(stage.body) for stage in RESPONSE_STAGES)

    def test_only_the_mcp_stage_is_body_only_and_says_why(self):
        body_only = [s for s in RESPONSE_STAGES if not s.runs_on_stream]
        assert [s.name for s in body_only] == ["restore-mcp-calls"]
        assert body_only[0].body_only_reason
        for stage in RESPONSE_STAGES:
            if stage.runs_on_stream:
                assert stage.body_only_reason == ""


def _state(
    *, custom: frozenset[str] = frozenset(), expanded: frozenset[str] = frozenset()
) -> ResponseState:
    return ResponseState(
        custom_tools=CustomToolRestorer(custom),
        name_map=ToolNameMap(),
        mcp_expanded=expanded,
    )


def _body(*calls: dict[str, Any]) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "assistant", "content": [c for c in calls]},
        ]
    }


class TestTheBodyPath:
    def test_all_three_stages_run_on_one_body(self):
        state = _state(custom=frozenset({"patch"}), expanded=frozenset({"fs"}))
        body = _body(
            {"type": "tool_call", "tool_name": "patch", "tool_call_id": "c1"},
            {
                "type": "tool_call",
                "tool_name": "read",
                "tool_call_id": "c2",
                "tool_group": "fs",
            },
        )

        apply_body_stages(body, state)

        parts = body["messages"][0]["content"]
        assert parts[0]["tool_type"] == "custom"
        assert parts[1]["tool_type"] == "mcp"

    def test_an_empty_state_changes_nothing(self):
        body = _body({"type": "tool_call", "tool_name": "x", "tool_call_id": "c1"})

        apply_body_stages(body, _state())

        assert "tool_type" not in body["messages"][0]["content"][0]

    def test_the_return_value_is_the_same_body(self):
        body = _body()

        assert apply_body_stages(body, _state()) is body


class TestTheStreamPath:
    def test_the_stream_capable_stages_run_and_the_body_only_one_is_skipped(self):
        state = _state(custom=frozenset({"patch"}), expanded=frozenset({"fs"}))
        events = [
            {"type": "tool_call_start", "tool_name": "patch", "tool_call_id": "c1"},
            {
                "type": "tool_call_start",
                "tool_name": "read",
                "tool_call_id": "c2",
                "tool_group": "fs",
            },
        ]

        out = apply_event_stages(events, state)

        assert out[0]["tool_type"] == "custom"
        # The body-only MCP stage was skipped, not emulated: no writer renders
        # an MCP call from a stream event, so the mark would be invisible.
        assert "tool_type" not in out[1]


class TestMistralRescueStage:
    @staticmethod
    def _state(dialect: str) -> ResponseState:
        state = _state()
        state.rescue_dialect = dialect
        state.request_tools = ({"name": "read"},)
        return state

    @staticmethod
    def _response(text: str) -> dict[str, Any]:
        return {"choices": [{"message": {"content": [{"type": "text", "text": text}]}}]}

    def test_body_and_stream_choose_the_declared_dialect(self):
        mistral = '[TOOL_CALLS][{"name":"read","arguments":{"path":"x"}}]\n'
        hermes = '<tool_call>{"name":"read","arguments":{"path":"x"}}</tool_call>\n'
        llama3 = '<|python_tag|>{"name":"read","arguments":{"path":"x"}}\n'
        qwen3 = (
            "<tool_call>\n<function=read>\n<parameter=path>\nx\n"
            "</parameter>\n</function>\n</tool_call>\n"
        )
        xml_invoke = (
            '<function_calls>\n<invoke name="read">\n<parameter name="path">'
            "\nx\n</parameter>\n</invoke>\n</function_calls>\n"
        )
        kimi = (
            "<|tool_calls_section_begin|>\n"
            "<|tool_call_begin|>functions.read:0<|tool_call_argument_begin|>"
            '{"path":"x"}<|tool_call_end|>\n'
            "<|tool_calls_section_end|>"
        )
        json_fence = '```json\n{"name":"read","arguments":{"path":"x"}}\n```\n'
        for dialect, text, rescued in (
            ("xml_invoke", xml_invoke, True),
            ("xml_invoke", kimi, False),
            ("xml_invoke", hermes, False),
            ("xml_invoke", json_fence, False),
            ("kimi_k2", xml_invoke, False),
            ("kimi_k2", kimi, True),
            ("kimi_k2", hermes, False),
            ("kimi_k2", json_fence, False),
            ("json_fence", json_fence, True),
            ("json_fence", kimi, False),
            ("json_fence", xml_invoke, False),
            ("json_fence", hermes, False),
            ("json_fence", mistral, False),
            ("json_fence", llama3, False),
            ("json_fence", qwen3, False),
            ("hermes", kimi, False),
            ("hermes", json_fence, False),
            ("mistral", mistral, True),
            ("mistral", hermes, False),
            ("mistral", llama3, False),
            ("mistral", qwen3, False),
            ("mistral", json_fence, False),
            ("hermes", hermes, True),
            ("hermes", mistral, False),
            ("hermes", llama3, False),
            ("hermes", qwen3, False),
            ("llama3_json", llama3, True),
            ("llama3_json", mistral, False),
            ("llama3_json", hermes, False),
            ("llama3_json", qwen3, False),
            ("llama3_json", json_fence, False),
            ("qwen3_xml", qwen3, True),
            ("qwen3_xml", mistral, False),
            ("qwen3_xml", hermes, False),
            ("qwen3_xml", llama3, False),
            ("qwen3_xml", json_fence, False),
        ):
            body = self._response(text)
            apply_body_stages(body, self._state(dialect))
            parts = body["choices"][0]["message"]["content"]
            assert any(part["type"] == "tool_call" for part in parts) is rescued

            state = self._state(dialect)
            events = apply_event_stages([{"type": "text_delta", "text": text}], state)
            from llm_rosetta.pipeline.chat.response_order import flush_rescue

            events.extend(flush_rescue(state))
            assert any(e["type"] == "tool_call_start" for e in events) is rescued
            assert "".join(e["text"] for e in events if e["type"] == "text_delta") == (
                "" if rescued else text
            )
