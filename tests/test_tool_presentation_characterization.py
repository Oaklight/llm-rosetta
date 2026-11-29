"""Characterization of how a custom tool is presented to each target format.

These tests pin what ``master`` does today, so a change to tool presentation
(#1830's 06/07 tool modelling) shows up as a deliberate diff in this file and
not as a surprise elsewhere.  They assert today's output, including the
behaviour that is known to be wrong.  A test named ``..._KNOWN_WRONG_...`` pins a
defect: the fix that corrects it must flip that assertion, not delete the test.

Three areas:

* (a) a custom tool downgraded to a function for a target that does not take
  custom tools, and the response leg that restores it;
* (b) a custom tool carried to a target that has no such tool type, where the
  grammar goes quietly;
* (c) what reaches ``conversion_warnings`` for tool losses today.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from llm_rosetta.contracts.shim import ProviderShim, ToolsConfig
from llm_rosetta.conversion_warnings import (
    DOWNGRADED,
    DROPPED,
    WarningSink,
    recording_to,
)
from llm_rosetta.converters.llm.chat_completions.tool_ops import ChatCompletionsToolOps
from llm_rosetta.converters.llm.messages.tool_ops import MessagesToolOps
from llm_rosetta.converters.llm.open_responses.tool_ops import OpenResponsesToolOps
from llm_rosetta.ir.tools.intrinsic import make_intrinsic_tool_definition
from llm_rosetta.pipeline import ConversionPipeline
from llm_rosetta.pipeline.enforcement import (
    CustomToolRestorer,
    enforce_custom_tools,
    get_custom_tool_names,
)
from llm_rosetta.shims.provider_shim import register_shim, unregister_shim

PATCH_TEXT = "*** Begin Patch\n*** Add File: a.txt\n+hi\n*** End Patch"
GRAMMAR_DEFINITION = "start: /.+/s"
HINT = "[Output format: grammar, syntax: lark]"
DESCRIPTION = "Apply a V4A patch."
DOWNGRADED_DESCRIPTION = f"{DESCRIPTION}\n\n{HINT}"
SYNTH_PARAMETERS = {
    "type": "object",
    "properties": {
        "input": {"type": "string", "description": "Free-form text input for the tool."}
    },
    "required": ["input"],
}

FORMATS = [
    "chat_completions",
    "messages",
    "google_generate",
    "google_interactions",
    "open_responses",
]

_REQUEST: dict[str, Any] = {
    "model": "test-model",
    "tools": [
        {
            "type": "custom",
            "name": "apply_patch",
            "description": DESCRIPTION,
            "format": {
                "type": "grammar",
                "grammar": {"definition": GRAMMAR_DEFINITION, "syntax": "lark"},
            },
        }
    ],
    "input": [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "create a.txt"}],
        }
    ],
}

#: A target's own reply to the request, calling the tool with the wrapped input.
_RESPONSES: dict[str, dict[str, Any]] = {
    "chat_completions": {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "apply_patch",
                                "arguments": json.dumps({"input": PATCH_TEXT}),
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    },
    "messages": {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "test-model",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "apply_patch",
                "input": {"input": PATCH_TEXT},
            }
        ],
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    },
    "google_generate": {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [
                        {
                            "functionCall": {
                                "name": "apply_patch",
                                "args": {"input": PATCH_TEXT},
                            }
                        }
                    ],
                },
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 1,
            "candidatesTokenCount": 1,
            "totalTokenCount": 2,
        },
        "modelVersion": "test-model",
    },
    "google_interactions": {
        "id": "int_1",
        "model": "test-model",
        "status": "requires_action",
        "steps": [
            {
                "type": "function_call",
                "id": "call_1",
                "name": "apply_patch",
                "arguments": {"input": PATCH_TEXT},
            }
        ],
    },
    "open_responses": {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "test-model",
        "output": [
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "apply_patch",
                "arguments": json.dumps({"input": PATCH_TEXT}),
                "status": "completed",
            }
        ],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    },
}


def _shim_name(fmt: str, supports: bool) -> str:
    return f"__tool_presentation_{fmt}_{'yes' if supports else 'no'}__"


@pytest.fixture
def shims():
    """Register one shim per format with custom tools declared on and off."""
    names = []
    for fmt in FORMATS:
        for supports in (False, True):
            name = _shim_name(fmt, supports)
            register_shim(
                ProviderShim(
                    name=name, format=fmt, tools=ToolsConfig(custom_tools=supports)
                )
            )
            names.append(name)
    yield
    for name in names:
        unregister_shim(name)


def _convert(fmt: str, supports: bool) -> tuple[ConversionPipeline, dict[str, Any]]:
    pipe = ConversionPipeline(
        "openai--open_responses", fmt, target_shim=_shim_name(fmt, supports)
    )
    return pipe, pipe.convert_request(copy.deepcopy(_REQUEST))


def _first_tool(body: dict[str, Any]) -> dict[str, Any]:
    """The one declared tool, flattened out of each target's wrapper."""
    tool = body["tools"][0]
    if "function_declarations" in tool:
        return tool["function_declarations"][0]
    return tool.get("function", tool)


# ---------------------------------------------------------------------------
# (a) the downgrade: request leg
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", FORMATS)
class TestDowngradeRequestLeg:
    def test_the_custom_tool_is_declared_as_a_function_with_the_input_wrapper(
        self, shims, fmt
    ):
        _, body = _convert(fmt, supports=False)
        tool = _first_tool(body)
        assert tool["name"] == "apply_patch"
        schema = tool.get("parameters") or tool.get("input_schema")
        # Google spells the schema types in capitals; the shape is the same.
        assert json.dumps(schema).lower() == json.dumps(SYNTH_PARAMETERS).lower()

    def test_the_description_ends_in_a_hint_line_naming_type_and_syntax(
        self, shims, fmt
    ):
        _, body = _convert(fmt, supports=False)
        assert _first_tool(body)["description"] == DOWNGRADED_DESCRIPTION

    def test_KNOWN_WRONG_the_hint_omits_the_grammar_definition(self, shims, fmt):
        # The hint names the grammar's type and syntax only.  The definition
        # survives in the IR (below) but never reaches the upstream body, so the
        # model is asked for "grammar, syntax: lark" without the grammar.  The
        # fix flips this to assert the definition is in the body.
        pipe, body = _convert(fmt, supports=False)
        assert GRAMMAR_DEFINITION not in json.dumps(body)
        meta = pipe.ir_request["tools"][0]["metadata"]
        assert meta["format"]["grammar"]["definition"] == GRAMMAR_DEFINITION

    def test_the_ir_records_the_downgrade_on_the_tool(self, shims, fmt):
        pipe, _ = _convert(fmt, supports=False)
        tool = pipe.ir_request["tools"][0]
        assert tool["type"] == "function"
        assert tool["metadata"]["_downgraded_from"] == "custom"
        assert get_custom_tool_names(pipe.ir_request) == frozenset({"apply_patch"})

    def test_KNOWN_QUIET_the_downgrade_is_not_reported_as_a_loss(self, shims, fmt):
        # A custom tool becoming a function is a weaker form of what the client
        # declared, and nothing says so.
        pipe, _ = _convert(fmt, supports=False)
        assert list(pipe.warnings) == []


class TestDowngradeToolChoice:
    """A forced custom tool loses its name on the way out (today)."""

    @pytest.mark.parametrize(
        ("fmt", "expected"),
        [
            ("chat_completions", {"tool_choice": "required"}),
            ("messages", {"tool_choice": {"type": "tool"}}),
            ("open_responses", {"tool_choice": "required"}),
            (
                "google_generate",
                {"tool_config": {"function_calling_config": {"mode": "ANY"}}},
            ),
        ],
    )
    def test_KNOWN_WRONG_a_forced_custom_tool_choice_loses_the_tool_name(
        self, shims, fmt, expected
    ):
        # The request forces ``apply_patch``.  Downgrading deletes
        # ``tool_type`` from the IR choice, and the IR choice's ``tool_name`` is
        # empty (the source reader does not fill it for a custom choice), so
        # every target writes "some tool is required", not "this tool".  The
        # Messages spelling, ``{"type": "tool"}`` with no name, is not a valid
        # Anthropic choice.  The fix flips these to carry the name.
        request = copy.deepcopy(_REQUEST)
        request["tool_choice"] = {"type": "custom", "custom": {"name": "apply_patch"}}
        pipe = ConversionPipeline(
            "openai--open_responses", fmt, target_shim=_shim_name(fmt, False)
        )
        body = pipe.convert_request(request)
        assert {k: body[k] for k in expected} == expected
        assert "apply_patch" not in json.dumps({k: body[k] for k in expected})
        assert pipe.ir_request["tool_choice"] == {"mode": "tool", "tool_name": ""}


# ---------------------------------------------------------------------------
# (a) the restore: response leg
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", FORMATS)
def test_the_response_leg_restores_the_custom_call_with_the_unwrapped_input(shims, fmt):
    pipe, _ = _convert(fmt, supports=False)
    out = pipe.convert_response(copy.deepcopy(_RESPONSES[fmt]))
    items = [i for i in out["output"] if i.get("type") == "custom_tool_call"]
    assert len(items) == 1
    assert items[0]["name"] == "apply_patch"
    assert items[0]["input"] == PATCH_TEXT
    assert not [i for i in out["output"] if i.get("type") == "function_call"]


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_call_to_a_tool_that_was_not_downgraded_is_left_a_function_call(shims, fmt):
    # Same response, but the request declared the tool as a plain function.
    request = copy.deepcopy(_REQUEST)
    request["tools"] = [
        {
            "type": "function",
            "name": "apply_patch",
            "description": DESCRIPTION,
            "parameters": copy.deepcopy(SYNTH_PARAMETERS),
        }
    ]
    pipe = ConversionPipeline(
        "openai--open_responses", fmt, target_shim=_shim_name(fmt, False)
    )
    pipe.convert_request(request)
    out = pipe.convert_response(copy.deepcopy(_RESPONSES[fmt]))
    assert [i["type"] for i in out["output"]] == ["function_call"]


class TestRestorerOnTheIr:
    def _ir(self) -> dict[str, Any]:
        return {
            "tools": [
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": DESCRIPTION,
                    "parameters": {},
                    "metadata": {
                        "format": {
                            "type": "grammar",
                            "grammar": {
                                "definition": GRAMMAR_DEFINITION,
                                "syntax": "lark",
                            },
                        }
                    },
                }
            ]
        }

    def test_the_hint_reads_syntax_from_the_nested_grammar_and_drops_the_rest(self):
        out = enforce_custom_tools(self._ir(), config_override=False)
        tool = out["tools"][0]
        assert tool["description"] == DOWNGRADED_DESCRIPTION
        # KNOWN_WRONG: ``definition`` is kept in metadata and never written out.
        assert tool["metadata"]["format"]["grammar"]["definition"] == GRAMMAR_DEFINITION
        assert GRAMMAR_DEFINITION not in tool["description"]

    def test_the_restorer_retags_a_function_call_by_name_and_unwraps_the_input(self):
        ir_response = {
            "choices": [
                {
                    "message": {
                        "content": [
                            {
                                "type": "tool_call",
                                "tool_call_id": "c1",
                                "tool_name": "apply_patch",
                                "tool_input": {"input": PATCH_TEXT},
                            },
                            {
                                "type": "tool_call",
                                "tool_call_id": "c2",
                                "tool_name": "other",
                                "tool_input": {"input": "x"},
                            },
                        ]
                    }
                }
            ]
        }
        CustomToolRestorer(frozenset({"apply_patch"})).restore_calls(ir_response)
        first, second = ir_response["choices"][0]["message"]["content"]
        assert first["tool_type"] == "custom"
        # The input is still the wrapper here; the body writer unwraps it.
        assert first["tool_input"] == {"input": PATCH_TEXT}
        assert "tool_type" not in second


def test_KNOWN_WRONG_google_interactions_forced_choice_loses_the_tool_name(shims):
    request = copy.deepcopy(_REQUEST)
    request["tool_choice"] = {"type": "custom", "custom": {"name": "apply_patch"}}
    pipe = ConversionPipeline(
        "openai--open_responses",
        "google_interactions",
        target_shim=_shim_name("google_interactions", False),
    )
    body = pipe.convert_request(request)
    # Written into ``generation_config`` as "any tool", with no name, like the
    # other targets above; and no warning.
    assert body["generation_config"] == {"tool_choice": "any"}
    assert list(pipe.warnings) == []


# ---------------------------------------------------------------------------
# (b) a custom tool carried to a target with no custom tool type
# ---------------------------------------------------------------------------


class TestCustomToolCarriedWhereTheTargetHasNoSuchType:
    """The shim says custom tools are supported, so nothing is downgraded."""

    @pytest.mark.parametrize("fmt", ["chat_completions", "open_responses"])
    def test_a_target_with_the_native_type_carries_the_grammar(self, shims, fmt):
        # The control: where the type exists, the definition is on the wire.
        pipe, body = _convert(fmt, supports=True)
        assert body["tools"][0]["type"] == "custom"
        assert GRAMMAR_DEFINITION in json.dumps(body)
        assert list(pipe.warnings) == []

    def test_KNOWN_WRONG_messages_drops_the_grammar_and_the_schema_with_no_warning(
        self, shims
    ):
        # Anthropic Messages has no custom tool.  The tool is written as a bare
        # function with an empty object schema; the grammar, its syntax and the
        # input wrapper are gone, and no warning says so.  The fix flips both
        # assertions: the loss is reported, or the tool is downgraded.
        pipe, body = _convert("messages", supports=True)
        assert body["tools"][0]["name"] == "apply_patch"
        assert body["tools"][0]["description"] == DESCRIPTION
        assert body["tools"][0]["input_schema"] == {"type": "object"}
        assert GRAMMAR_DEFINITION not in json.dumps(body)
        assert "lark" not in json.dumps(body)
        assert list(pipe.warnings) == []

    def test_KNOWN_WRONG_google_generate_drops_the_grammar_with_no_warning(self, shims):
        pipe, body = _convert("google_generate", supports=True)
        assert body["tools"] == [
            {
                "function_declarations": [
                    {"name": "apply_patch", "description": DESCRIPTION}
                ]
            }
        ]
        assert GRAMMAR_DEFINITION not in json.dumps(body)
        assert list(pipe.warnings) == []

    def test_KNOWN_WRONG_google_interactions_drops_the_grammar_with_no_warning(
        self, shims
    ):
        pipe, body = _convert("google_interactions", supports=True)
        assert body["tools"] == [
            {"type": "function", "name": "apply_patch", "description": DESCRIPTION}
        ]
        assert GRAMMAR_DEFINITION not in json.dumps(body)
        assert list(pipe.warnings) == []

    def test_the_messages_converter_alone_writes_the_same_bare_function(self):
        ir_tool: Any = {
            "type": "custom",
            "name": "apply_patch",
            "description": DESCRIPTION,
            "parameters": {},
            "metadata": {
                "format": {
                    "type": "grammar",
                    "grammar": {"definition": GRAMMAR_DEFINITION, "syntax": "lark"},
                }
            },
        }
        sink = WarningSink()
        with recording_to(sink):
            out = MessagesToolOps.ir_tool_definition_to_p(ir_tool)
        assert out == {
            "name": "apply_patch",
            "description": DESCRIPTION,
            "input_schema": {"type": "object"},
        }
        # KNOWN_WRONG: silent.
        assert list(sink) == []


# ---------------------------------------------------------------------------
# (c) what reaches conversion_warnings for tool losses today
# ---------------------------------------------------------------------------


def _record(call, *args, **kwargs):
    sink = WarningSink()
    with recording_to(sink):
        out = call(*args, **kwargs)
    return out, [(w.code, w.leg, w.subject) for w in sink], [str(w) for w in sink]


class TestToolLossWarnings:
    def test_an_intrinsic_tool_chat_cannot_declare_is_dropped_with_a_warning(self):
        tool = make_intrinsic_tool_definition("code_execution")
        out, records, messages = _record(
            ChatCompletionsToolOps.ir_tool_definition_to_p, tool
        )
        assert out == {}
        assert records == [(DROPPED, "request", "code_execution")]
        assert "no server tool for intrinsic kind 'code_execution'" in messages[0]

    def test_an_intrinsic_tool_responses_cannot_declare_is_dropped_with_a_warning(self):
        tool = make_intrinsic_tool_definition("code_execution")
        out, records, _ = _record(OpenResponsesToolOps.ir_tool_definition_to_p, tool)
        assert out == {}
        assert records == [(DROPPED, "request", "code_execution")]

    def test_an_intrinsic_kind_messages_knows_is_declared_and_says_nothing(self):
        tool = make_intrinsic_tool_definition("code_execution")
        out, records, _ = _record(MessagesToolOps.ir_tool_definition_to_p, tool)
        assert out == {"type": "code_execution_20250522", "name": "code_execution"}
        assert records == []

    def test_an_unknown_intrinsic_kind_is_dropped_by_messages_with_a_warning(self):
        tool = make_intrinsic_tool_definition("no_such_kind")
        out, records, _ = _record(MessagesToolOps.ir_tool_definition_to_p, tool)
        assert out == {}
        assert records == [(DROPPED, "request", "no_such_kind")]

    @pytest.mark.parametrize(
        ("ops", "written"),
        [
            (ChatCompletionsToolOps, {"type": "function", "function": {"name": "a"}}),
            (MessagesToolOps, {"type": "tool", "name": "a"}),
        ],
    )
    def test_allowed_tools_is_widened_with_a_downgrade_warning(self, ops, written):
        out, records, messages = _record(
            ops.ir_tool_choice_to_p,
            {"mode": "tool", "tool_name": "a", "allowed_tools": ["a", "b"]},
        )
        assert out == written
        assert records == [(DOWNGRADED, "request", "allowed_tools")]
        assert "widened past the restriction to 2 tool(s)" in messages[0]

    def test_a_namespace_tool_choice_falls_back_to_auto_with_a_warning(self):
        out, records, _ = _record(
            OpenResponsesToolOps.p_tool_choice_to_ir, {"type": "namespace", "name": "x"}
        )
        assert out == {"mode": "auto", "tool_name": ""}
        assert records == [(DOWNGRADED, "request", "tool_choice")]

    def test_the_custom_tool_downgrade_reports_nothing_at_the_ir_level_either(self):
        # Pinned with (a): the enforcement pass has no sink call at all.
        ir = {
            "tools": [
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": DESCRIPTION,
                    "parameters": {},
                    "metadata": {"format": {"type": "grammar", "syntax": "lark"}},
                }
            ]
        }
        _, records, _ = _record(enforce_custom_tools, ir, config_override=False)
        assert records == []
