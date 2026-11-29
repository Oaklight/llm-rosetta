"""``tool_spec_of``: the ToolSpec a definition declares, read off its fields."""

from __future__ import annotations

from typing import Any

from llm_rosetta.ir.tools import CUSTOM_TOOL_SYNTH_PARAMS, tool_spec_of

SCHEMA: dict[str, Any] = {"type": "object", "properties": {"q": {"type": "string"}}}


def test_a_function_is_its_parameters_schema():
    tool = {"type": "function", "name": "f", "description": "", "parameters": SCHEMA}
    assert tool_spec_of(tool) == {"dialect": "json_schema", "body": SCHEMA}


def test_a_grammar_custom_tool_carries_syntax_and_definition():
    tool = {
        "type": "custom",
        "name": "c",
        "description": "",
        "parameters": {},
        "metadata": {
            "format": {"type": "grammar", "syntax": "lark", "definition": "start: x"}
        },
    }
    assert tool_spec_of(tool) == {
        "dialect": "grammar",
        "body": {"syntax": "lark", "definition": "start: x"},
    }


def test_a_chat_shaped_grammar_reads_the_same_as_the_flat_one():
    nested = {
        "type": "custom",
        "name": "c",
        "description": "",
        "parameters": {},
        "metadata": {
            "format": {
                "type": "grammar",
                "grammar": {"syntax": "regex", "definition": "a+"},
            }
        },
    }
    assert tool_spec_of(nested)["body"] == {"syntax": "regex", "definition": "a+"}


def test_a_text_custom_tool_is_the_input_wrapper_schema():
    tool = {
        "type": "custom",
        "name": "c",
        "description": "",
        "parameters": {},
        "metadata": {"format": {"type": "text"}},
    }
    assert tool_spec_of(tool) == {
        "dialect": "json_schema",
        "body": CUSTOM_TOOL_SYNTH_PARAMS,
    }


def test_an_intrinsic_tool_is_its_native_payload():
    tool = {
        "type": "intrinsic",
        "name": "web_search",
        "description": "",
        "parameters": {},
        "intrinsic_kind": "web_search",
        "metadata": {"_native": {"base": "messages", "tool": {"type": "x", "n": 1}}},
    }
    assert tool_spec_of(tool) == {
        "dialect": "provider_config",
        "body": {"type": "x", "n": 1},
    }


def test_an_intrinsic_tool_without_a_native_payload_has_an_empty_body():
    tool = {"type": "intrinsic", "name": "w", "description": "", "parameters": {}}
    assert tool_spec_of(tool) == {"dialect": "provider_config", "body": {}}


def test_the_body_is_a_copy():
    tool = {"type": "function", "name": "f", "description": "", "parameters": SCHEMA}
    tool_spec_of(tool)["body"]["properties"]["q"]["type"] = "integer"
    assert SCHEMA["properties"]["q"]["type"] == "string"
    tool_spec_of({"type": "custom", "name": "c"})["body"]["required"].append("x")
    assert CUSTOM_TOOL_SYNTH_PARAMS["required"] == ["input"]


def test_the_downgrade_still_wraps_with_the_shared_schema():
    from llm_rosetta.pipeline.enforcement import enforce_custom_tools

    req = {"tools": [{"type": "custom", "name": "c", "description": "d"}]}
    out = enforce_custom_tools(req, config_override=False)
    assert out["tools"][0]["parameters"] == CUSTOM_TOOL_SYNTH_PARAMS


def test_an_mcp_tool_is_its_native_payload():
    tool = {
        "type": "mcp",
        "name": "m",
        "description": "",
        "parameters": SCHEMA,
        "metadata": {"_native": {"base": "open_responses", "tool": {"server": "s"}}},
    }
    assert tool_spec_of(tool) == {
        "dialect": "provider_config",
        "body": {"server": "s"},
    }


def test_a_custom_tool_that_already_has_parameters_keeps_them():
    tool = {"type": "custom", "name": "c", "description": "", "parameters": SCHEMA}
    assert tool_spec_of(tool) == {"dialect": "json_schema", "body": SCHEMA}
