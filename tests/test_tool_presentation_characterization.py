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
    WIDENED,
    DROPPED,
    WarningSink,
    recording_to,
)
from llm_rosetta.converters.llm.chat_completions.tool_ops import ChatCompletionsToolOps
from llm_rosetta.converters.llm.messages.tool_ops import MessagesToolOps
from llm_rosetta.converters.llm.open_responses.tool_ops import OpenResponsesToolOps
from llm_rosetta.ir.tools.intrinsic import make_intrinsic_tool_definition
from llm_rosetta.converters.base.errors import ConversionError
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
DOWNGRADED_DESCRIPTION = (
    f"{DESCRIPTION}\n\n{HINT}\nGrammar definition:\n{GRAMMAR_DEFINITION}"
)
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


def _records(pipe: ConversionPipeline) -> list[tuple[str, str, str]]:
    return [(w.code, w.leg, w.subject) for w in pipe.warnings]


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

    def test_the_grammar_definition_reaches_the_upstream_body(self, shims, fmt):
        pipe, body = _convert(fmt, supports=False)
        assert GRAMMAR_DEFINITION in json.dumps(body)
        meta = pipe.ir_request["tools"][0]["metadata"]
        assert meta["format"]["grammar"]["definition"] == GRAMMAR_DEFINITION

    def test_the_ir_records_the_downgrade_on_the_tool(self, shims, fmt):
        pipe, _ = _convert(fmt, supports=False)
        tool = pipe.ir_request["tools"][0]
        assert tool["type"] == "function"
        assert tool["metadata"]["_downgraded_from"] == "custom"
        assert get_custom_tool_names(pipe.ir_request) == frozenset({"apply_patch"})

    def test_the_downgrade_is_reported_as_a_loss(self, shims, fmt):
        pipe, _ = _convert(fmt, supports=False)
        assert _records(pipe) == [(DOWNGRADED, "request", "apply_patch")]


_FORCED_FUNCTION = {
    "chat_completions": {
        "tool_choice": {"type": "function", "function": {"name": "apply_patch"}}
    },
    "messages": {"tool_choice": {"type": "tool", "name": "apply_patch"}},
    "open_responses": {"tool_choice": {"type": "function", "name": "apply_patch"}},
    "google_generate": {
        "tool_config": {
            "function_calling_config": {
                "mode": "ANY",
                "allowed_function_names": ["apply_patch"],
            }
        }
    },
    "google_interactions": {
        "generation_config": {
            "tool_choice": {"allowed_tools": {"mode": "any", "tools": ["apply_patch"]}}
        }
    },
}

#: The two spellings of a forced custom choice a Responses source may carry:
#: the spec's flat one, and Chat's nested one.
_FORCED_CUSTOM = {
    "flat": {"type": "custom", "name": "apply_patch"},
    "nested": {"type": "custom", "custom": {"name": "apply_patch"}},
}


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("spelling", ["flat", "nested"])
class TestDowngradeToolChoice:
    """A forced custom tool is still forced by name once it is a function."""

    def test_the_downgraded_function_is_forced_by_name(self, shims, fmt, spelling):
        request = copy.deepcopy(_REQUEST)
        request["tool_choice"] = _FORCED_CUSTOM[spelling]
        pipe = ConversionPipeline(
            "openai--open_responses", fmt, target_shim=_shim_name(fmt, False)
        )
        body = pipe.convert_request(request)
        expected = _FORCED_FUNCTION[fmt]
        assert {k: body[k] for k in expected} == expected
        assert pipe.ir_request["tool_choice"] == {
            "mode": "tool",
            "tool_name": "apply_patch",
        }

    def test_a_claim_on_a_target_with_no_custom_type_forces_the_same_way(
        self, shims, fmt, spelling
    ):
        request = copy.deepcopy(_REQUEST)
        request["tool_choice"] = _FORCED_CUSTOM[spelling]
        pipe = ConversionPipeline(
            "openai--open_responses", fmt, target_shim=_shim_name(fmt, True)
        )
        body = pipe.convert_request(request)
        if fmt in ("chat_completions", "open_responses"):
            # The type exists there, so the choice stays a custom one.
            assert "apply_patch" in json.dumps(body["tool_choice"])
            assert pipe.ir_request["tool_choice"]["tool_type"] == "custom"
        else:
            expected = _FORCED_FUNCTION[fmt]
            assert {k: body[k] for k in expected} == expected


@pytest.mark.parametrize("kind", ["custom", "function"])
class TestAForcedChoiceThatNamesNoTool:
    def test_it_is_a_widening_and_is_refused_by_default(self, shims, kind):
        request = copy.deepcopy(_REQUEST)
        request["tool_choice"] = {"type": kind}
        pipe = ConversionPipeline(
            "openai--open_responses",
            "messages",
            target_shim=_shim_name("messages", False),
        )
        with pytest.raises(ConversionError) as caught:
            pipe.convert_request(request)
        assert caught.value.phase == "permission_check"
        assert "names none" in str(caught.value)

    def test_it_is_forwarded_as_any_when_allowed(self, shims, kind):
        request = copy.deepcopy(_REQUEST)
        request["tool_choice"] = {"type": kind}
        pipe = ConversionPipeline(
            "openai--open_responses",
            "messages",
            target_shim=_shim_name("messages", False),
            allow_permission_widening=True,
        )
        body = pipe.convert_request(request)
        assert body["tool_choice"] == {"type": "any"}
        assert WIDENED in [w.code for w in pipe.warnings]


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

    def test_the_hint_reads_syntax_and_definition_from_the_nested_grammar(self):
        out = enforce_custom_tools(self._ir(), config_override=False)
        tool = out["tools"][0]
        assert tool["description"] == DOWNGRADED_DESCRIPTION
        assert tool["metadata"]["format"]["grammar"]["definition"] == GRAMMAR_DEFINITION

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

    @pytest.mark.parametrize(
        "fmt", ["messages", "google_generate", "google_interactions"]
    )
    def test_a_claim_on_a_target_with_no_custom_type_is_downgraded_anyway(
        self, shims, fmt
    ):
        # The shim says custom tools are supported, but the wire has no such
        # type: the tool takes the downgrade path, so the grammar, its syntax
        # and the input wrapper reach the body.  The downgrade itself is not
        # reported like any other downgrade.
        pipe, claimed = _convert(fmt, supports=True)
        _, declined = _convert(fmt, supports=False)
        assert claimed == declined
        tool = _first_tool(claimed)
        assert tool["description"] == DOWNGRADED_DESCRIPTION
        assert GRAMMAR_DEFINITION in json.dumps(claimed)
        assert pipe.ir_request["tools"][0]["metadata"]["_downgraded_from"] == "custom"
        assert _records(pipe) == [(DOWNGRADED, "request", "apply_patch")]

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
    def test_allowed_tools_is_widened_with_a_widened_warning(self, ops, written):
        out, records, messages = _record(
            ops.ir_tool_choice_to_p,
            {"mode": "tool", "tool_name": "a", "allowed_tools": ["a", "b"]},
        )
        assert out == written
        assert records == [(WIDENED, "request", "allowed_tools")]
        assert "widened past the restriction to 2 tool(s)" in messages[0]

    def test_a_namespace_tool_choice_falls_back_to_auto_with_a_warning(self):
        out, records, _ = _record(
            OpenResponsesToolOps.p_tool_choice_to_ir, {"type": "namespace", "name": "x"}
        )
        assert out == {"mode": "auto", "tool_name": ""}
        assert records == [(DOWNGRADED, "request", "tool_choice")]

    def test_the_custom_tool_downgrade_is_reported_at_the_ir_level_too(self):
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
        assert records == [(DOWNGRADED, "request", "apply_patch")]
