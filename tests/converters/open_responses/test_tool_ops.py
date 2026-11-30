"""
OpenAI Responses ToolOps unit tests.
"""

import json
from typing import Any, cast

import pytest

from llm_rosetta.converters.base.tools import (
    TOOL_ERROR_MARKER,
    make_intrinsic_tool_result,
)
from llm_rosetta.converters.llm.open_responses.tool_ops import OpenResponsesToolOps
from llm_rosetta.ir.model import (
    ToolCallConfig,
    ToolCallPart,
    ToolChoice,
    ToolDefinition,
    ToolResultPart,
)


class TestOpenResponsesToolOps:
    """Unit tests for OpenResponsesToolOps."""

    # ==================== Tool Definition ====================

    def test_ir_tool_definition_to_p(self):
        """Test IR ToolDefinition → OpenAI Responses flat tool definition."""
        ir_tool = cast(
            ToolDefinition,
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get current weather",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"],
                },
                "required_parameters": ["location"],
                "metadata": {},
            },
        )
        result = OpenResponsesToolOps.ir_tool_definition_to_p(ir_tool)
        assert result["type"] == "function"
        assert result["name"] == "get_weather"
        assert result["description"] == "Get current weather"
        assert result["parameters"]["type"] == "object"
        assert result["strict"] is False

    def test_ir_tool_definition_to_p_non_function_without_passthrough(self):
        """Non-function IR tools without _passthrough emit as function.

        After #177, all non-function provider tools entering IR carry
        ``_passthrough`` and are returned as-is.  An IR tool with a
        non-function type but no ``_passthrough`` is technically impossible
        (IR validation rejects it), but the converter defensively emits
        it as ``type: "function"``.
        """
        ir_tool = cast(
            ToolDefinition,
            {
                "type": "web_search",
                "name": "search",
                "description": "Search the web",
                "parameters": {},
                "required_parameters": [],
                "metadata": {},
            },
        )
        result = OpenResponsesToolOps.ir_tool_definition_to_p(ir_tool)
        assert result["type"] == "function"
        assert result["name"] == "search"

    def test_p_tool_definition_to_ir_flat(self):
        """Test OpenAI Responses flat tool definition → IR ToolDefinition."""
        provider_tool = {
            "type": "function",
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }
        result = OpenResponsesToolOps.p_tool_definition_to_ir(provider_tool)
        assert isinstance(result, dict)
        assert result["type"] == "function"
        assert result["name"] == "get_weather"
        assert result["description"] == "Get weather"
        assert result["parameters"]["type"] == "object"
        assert result["required_parameters"] == ["city"]

    def test_p_tool_definition_to_ir_nested(self):
        """Test OpenAI nested format (with function key) → IR ToolDefinition."""
        provider_tool = {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
        result = OpenResponsesToolOps.p_tool_definition_to_ir(provider_tool)
        assert isinstance(result, dict)
        assert result["type"] == "function"
        assert result["name"] == "search"
        assert result["description"] == "Search"
        assert result["required_parameters"] == ["query"]

    def test_p_tool_definition_to_ir_codex_custom_apply_patch(self):
        """Codex ``"custom"`` tools pass through as IR type ``"custom"``.

        Since ``"custom"`` is now a first-class IR type, the source
        converter preserves it directly.  Format info is stored in
        ``metadata["format"]`` for cross-format round-trip.
        """
        provider_tool = {
            "type": "custom",
            "name": "apply_patch",
            "description": "Apply a unified-diff style patch.",
            "format": {
                "type": "grammar",
                "syntax": "lark",
                "definition": "start: ...",
            },
        }
        result = OpenResponsesToolOps.p_tool_definition_to_ir(provider_tool)
        assert isinstance(result, dict)
        assert result["type"] == "custom"
        assert result["name"] == "apply_patch"
        assert result["description"] == "Apply a unified-diff style patch."
        assert result["metadata"]["format"] == provider_tool["format"]
        # Round-trip: IR → provider restores original shape.
        restored = OpenResponsesToolOps.ir_tool_definition_to_p(result)
        assert restored["type"] == "custom"
        assert restored["name"] == "apply_patch"
        assert restored["format"] == provider_tool["format"]

    def test_tool_definition_round_trip(self):
        """Test tool definition round-trip."""
        ir_tool = cast(
            ToolDefinition,
            {
                "type": "function",
                "name": "calculate",
                "description": "Calculate expression",
                "parameters": {"type": "object", "properties": {}},
                "required_parameters": [],
                "metadata": {},
            },
        )
        provider = OpenResponsesToolOps.ir_tool_definition_to_p(ir_tool)
        restored = OpenResponsesToolOps.p_tool_definition_to_ir(provider)
        assert isinstance(restored, dict)
        assert restored["name"] == ir_tool["name"]
        assert restored["description"] == ir_tool["description"]

    def test_tool_definition_preserves_strict(self):
        """Tool definitions preserve the strict field through round-trip."""
        provider_tool = {
            "type": "function",
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
                "additionalProperties": False,
            },
            "strict": True,
        }
        ir = cast(
            ToolDefinition,
            OpenResponsesToolOps.p_tool_definition_to_ir(provider_tool),
        )
        assert ir["strict"] is True
        assert "strict" not in ir["metadata"]
        restored = OpenResponsesToolOps.ir_tool_definition_to_p(ir)
        assert restored["strict"] is True

    def test_tool_definition_reads_legacy_strict_metadata(self):
        """IR built before the strict field existed still round-trips."""
        ir_tool = cast(
            ToolDefinition,
            {
                "type": "function",
                "name": "get_weather",
                "description": "",
                "parameters": {},
                "required_parameters": [],
                "metadata": {"strict": True},
            },
        )
        restored = OpenResponsesToolOps.ir_tool_definition_to_p(ir_tool)
        assert restored["strict"] is True

    def test_tool_definition_preserves_output_schema(self):
        """Tool definitions preserve output_schema through round-trip."""
        provider_tool = {
            "type": "function",
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {"type": "object", "properties": {}},
            "output_schema": {
                "type": "object",
                "properties": {"temp": {"type": "number"}},
            },
        }
        ir = cast(
            ToolDefinition,
            OpenResponsesToolOps.p_tool_definition_to_ir(provider_tool),
        )
        assert ir["metadata"]["output_schema"] == provider_tool["output_schema"]
        restored = OpenResponsesToolOps.ir_tool_definition_to_p(ir)
        assert restored["output_schema"] == provider_tool["output_schema"]

    def test_tool_definition_strict_false_default(self):
        """Tool definitions without strict metadata default to False."""
        ir_tool = cast(
            ToolDefinition,
            {
                "type": "function",
                "name": "test",
                "description": "",
                "parameters": {},
                "required_parameters": [],
                "metadata": {},
            },
        )
        provider = OpenResponsesToolOps.ir_tool_definition_to_p(ir_tool)
        assert provider["strict"] is False

    # ==================== Tool Choice ====================

    def test_ir_tool_choice_none(self):
        """Test mode:none → 'none'."""
        result = OpenResponsesToolOps.ir_tool_choice_to_p(
            cast(ToolChoice, {"mode": "none", "tool_name": ""})
        )
        assert result == "none"

    def test_ir_tool_choice_auto(self):
        """Test mode:auto → 'auto'."""
        result = OpenResponsesToolOps.ir_tool_choice_to_p(
            cast(ToolChoice, {"mode": "auto", "tool_name": ""})
        )
        assert result == "auto"

    def test_ir_tool_choice_any(self):
        """Test mode:any → 'required'."""
        result = OpenResponsesToolOps.ir_tool_choice_to_p(
            cast(ToolChoice, {"mode": "any", "tool_name": ""})
        )
        assert result == "required"

    def test_ir_tool_choice_required(self):
        """Test mode:required → 'required'."""
        result = OpenResponsesToolOps.ir_tool_choice_to_p(
            cast(Any, {"mode": "required", "tool_name": ""})
        )
        assert result == "required"

    def test_ir_tool_choice_specific(self):
        """Test mode:tool → specific function dict."""
        result = OpenResponsesToolOps.ir_tool_choice_to_p(
            cast(ToolChoice, {"mode": "tool", "tool_name": "get_weather"})
        )
        assert result == {"type": "function", "name": "get_weather"}

    def test_ir_tool_choice_legacy_type_field(self):
        """Test legacy 'type' field support."""
        result = OpenResponsesToolOps.ir_tool_choice_to_p(
            cast(Any, {"type": "auto", "tool_name": ""})
        )
        assert result == "auto"

    def test_p_tool_choice_none(self):
        """Test 'none' → mode:none."""
        result = OpenResponsesToolOps.p_tool_choice_to_ir("none")
        assert result["mode"] == "none"

    def test_p_tool_choice_auto(self):
        """Test 'auto' → mode:auto."""
        result = OpenResponsesToolOps.p_tool_choice_to_ir("auto")
        assert result["mode"] == "auto"

    def test_p_tool_choice_required(self):
        """Test 'required' → mode:any."""
        result = OpenResponsesToolOps.p_tool_choice_to_ir("required")
        assert result["mode"] == "any"

    def test_p_tool_choice_specific(self):
        """Test specific function → mode:tool."""
        result = OpenResponsesToolOps.p_tool_choice_to_ir(
            {"type": "function", "function": {"name": "get_weather"}}
        )
        assert result["mode"] == "tool"
        assert result["tool_name"] == "get_weather"

    def test_p_tool_choice_unknown_string(self):
        """Test unknown string → mode:auto fallback."""
        result = OpenResponsesToolOps.p_tool_choice_to_ir("unknown")
        assert result["mode"] == "auto"

    def test_tool_choice_round_trip(self):
        """Test tool choice round-trip."""
        for mode in ["none", "auto"]:
            ir = cast(ToolChoice, {"mode": mode, "tool_name": ""})
            provider = OpenResponsesToolOps.ir_tool_choice_to_p(ir)
            restored = OpenResponsesToolOps.p_tool_choice_to_ir(provider)
            assert restored["mode"] == mode

    def test_tool_choice_any_round_trip(self):
        """Test mode:any round-trip (any → required → any)."""
        ir = cast(ToolChoice, {"mode": "any", "tool_name": ""})
        provider = OpenResponsesToolOps.ir_tool_choice_to_p(ir)
        assert provider == "required"
        restored = OpenResponsesToolOps.p_tool_choice_to_ir(provider)
        assert restored["mode"] == "any"

    def test_p_tool_choice_namespace_warns_and_falls_back(self):
        """A namespace container has no IR slot; the drop is reported."""
        warnings: list[str] = []
        result = OpenResponsesToolOps.p_tool_choice_to_ir(
            {
                "type": "namespace",
                "name": "tasks",
                "tools": [{"type": "function", "name": "wait"}],
            },
            warnings=warnings,
        )
        assert result["mode"] == "auto"
        assert len(warnings) == 1
        assert "namespace" in warnings[0]

    def test_p_tool_choice_namespace_without_a_sink_stays_silent(self):
        """The ops dispatcher calls this with no sink; it must not raise."""
        result = OpenResponsesToolOps.p_tool_choice_to_ir(
            {"type": "namespace", "name": "tasks", "tools": []}
        )
        assert result["mode"] == "auto"

    # ==================== Tool Call ====================

    def test_ir_tool_call_to_p_function(self):
        """Test IR ToolCallPart → OpenAI Responses function_call item."""
        ir_tc = ToolCallPart(
            type="tool_call",
            tool_call_id="call_123",
            tool_name="get_weather",
            tool_input={"city": "Beijing"},
        )
        result = OpenResponsesToolOps.ir_tool_call_to_p(ir_tc)
        assert result["type"] == "function_call"
        assert result["id"] == "fc_123"  # call_ prefix → fc_ prefix for Responses API
        assert result["call_id"] == "call_123"
        assert result["name"] == "get_weather"
        assert json.loads(result["arguments"]) == {"city": "Beijing"}

    def test_ir_tool_call_to_p_mcp(self):
        """Test IR ToolCallPart with mcp tool_type → mcp_call item."""
        ir_tc = ToolCallPart(
            type="tool_call",
            tool_call_id="call_mcp",
            tool_name="mcp://server/tool",
            tool_input={"param": "value"},
            tool_type="mcp",
        )
        result = OpenResponsesToolOps.ir_tool_call_to_p(ir_tc)
        assert result["type"] == "mcp_call"
        assert result["id"] == "call_mcp"

    def test_ir_tool_call_to_p_mcp_by_name(self):
        """Test IR ToolCallPart with mcp:// prefix → mcp_call item."""
        ir_tc = ToolCallPart(
            type="tool_call",
            tool_call_id="call_mcp2",
            tool_name="mcp://myserver/mytool",
            tool_input={},
        )
        result = OpenResponsesToolOps.ir_tool_call_to_p(ir_tc)
        assert result["type"] == "mcp_call"

    def test_ir_tool_call_to_p_web_search(self):
        """Test IR ToolCallPart with intrinsic web_search type."""
        ir_tc = ToolCallPart(
            type="tool_call",
            tool_call_id="call_ws",
            tool_name="web_search",
            tool_input={"query": "test"},
            tool_type="intrinsic",
            provider_metadata={"intrinsic_kind": "web_search"},
        )
        result = OpenResponsesToolOps.ir_tool_call_to_p(ir_tc)
        assert result["type"] == "web_search_call"
        # Native server-item shape: an `action`, no `call_id`/`arguments`.
        assert result["action"]["query"] == "test"
        assert "call_id" not in result

    def test_ir_tool_call_to_p_code_interpreter(self):
        """Test IR ToolCallPart with intrinsic code_interpreter type."""
        ir_tc = ToolCallPart(
            type="tool_call",
            tool_call_id="call_ci",
            tool_name="code_interpreter",
            tool_input={"code": "print('hello')"},
            tool_type="intrinsic",
            provider_metadata={"intrinsic_kind": "code_interpreter"},
        )
        result = OpenResponsesToolOps.ir_tool_call_to_p(ir_tc)
        assert result["type"] == "code_interpreter_call"
        assert result["code"] == "print('hello')"

    def test_p_tool_call_to_ir_function_call(self):
        """Test OpenAI Responses function_call → IR ToolCallPart."""
        provider_tc = {
            "type": "function_call",
            "call_id": "call_456",
            "name": "search",
            "arguments": '{"query": "test"}',
        }
        result = OpenResponsesToolOps.p_tool_call_to_ir(provider_tc)
        assert result["type"] == "tool_call"
        assert result["tool_call_id"] == "call_456"
        assert result["tool_name"] == "search"
        assert result["tool_input"] == {"query": "test"}
        assert result["tool_type"] == "function"

    def test_p_tool_call_to_ir_mcp_call(self):
        """Test OpenAI Responses mcp_call → IR ToolCallPart."""
        provider_tc = {
            "type": "mcp_call",
            "id": "call_mcp",
            "server_label": "myserver",
            "name": "mytool",
            "arguments": '{"key": "val"}',
        }
        result = OpenResponsesToolOps.p_tool_call_to_ir(provider_tc)
        assert result["type"] == "tool_call"
        assert result["tool_type"] == "mcp"
        # Flipped (#1862 E1a): the tool is its ``name`` and the server is the
        # call's ``tool_group``; the invented ``mcp://server/tool`` name is gone.
        assert result["tool_name"] == "mytool"
        assert result["tool_group"] == "myserver"

    def test_p_tool_call_to_ir_shell_call(self):
        """Test OpenAI Responses shell_call → IR ToolCallPart."""
        provider_tc = {
            "type": "shell_call",
            "call_id": "call_sh",
            "name": "shell",
            "arguments": '{"cmd": "ls"}',
        }
        result = OpenResponsesToolOps.p_tool_call_to_ir(provider_tc)
        assert result["type"] == "tool_call"
        assert result["tool_type"] == "intrinsic"
        assert result["intrinsic_kind"] == "shell"

    def test_p_tool_call_to_ir_invalid_json(self):
        """Test p_tool_call_to_ir handles invalid JSON arguments."""
        provider_tc = {
            "type": "function_call",
            "call_id": "call_789",
            "name": "tool",
            "arguments": "not valid json",
        }
        result = OpenResponsesToolOps.p_tool_call_to_ir(provider_tc)
        assert result["tool_input"] == {}
        assert result["raw_arguments"] == "not valid json"

    def test_p_tool_call_to_ir_empty_arguments(self):
        """Test p_tool_call_to_ir handles empty string arguments."""
        provider_tc = {
            "type": "function_call",
            "call_id": "call_empty",
            "name": "tool",
            "arguments": "",
        }
        result = OpenResponsesToolOps.p_tool_call_to_ir(provider_tc)
        assert result["tool_input"] == {}

    def test_p_tool_call_to_ir_dict_arguments(self):
        """Test p_tool_call_to_ir handles dict arguments directly."""
        provider_tc = {
            "type": "function_call",
            "call_id": "call_dict",
            "name": "tool",
            "arguments": {"key": "value"},
        }
        result = OpenResponsesToolOps.p_tool_call_to_ir(provider_tc)
        assert result["tool_input"] == {"key": "value"}

    def test_p_tool_call_to_ir_unsupported_type(self):
        """Test p_tool_call_to_ir raises on unsupported type."""
        import pytest

        with pytest.raises(ValueError, match="Unsupported"):
            OpenResponsesToolOps.p_tool_call_to_ir({"type": "unknown_call"})

    def test_tool_call_round_trip(self):
        """Test tool call round-trip."""
        original = ToolCallPart(
            type="tool_call",
            tool_call_id="call_rt",
            tool_name="func",
            tool_input={"a": 1, "b": "two"},
        )
        provider = OpenResponsesToolOps.ir_tool_call_to_p(original)
        restored = OpenResponsesToolOps.p_tool_call_to_ir(provider)
        assert restored["tool_call_id"] == original["tool_call_id"]
        assert restored["tool_name"] == original["tool_name"]
        assert restored["tool_input"] == original["tool_input"]

    def test_intrinsic_code_interpreter_round_trip(self):
        """Test intrinsic code_interpreter round-trip (Provider → IR → Provider)."""
        provider_tc = {
            "type": "code_interpreter_call",
            "call_id": "call_ci_rt",
            "name": "code_interpreter",
            "arguments": '{"code": "print(42)"}',
        }
        ir = OpenResponsesToolOps.p_tool_call_to_ir(provider_tc)
        assert ir["tool_type"] == "intrinsic"
        assert ir["intrinsic_kind"] == "code_interpreter"

        restored = OpenResponsesToolOps.ir_tool_call_to_p(ir)
        assert restored["type"] == "code_interpreter_call"
        # A native server item identifies itself with `id`, not `call_id`, and
        # the API rejects `call_id`/`arguments` on this item type (#981).
        assert restored["id"] == "ci_" + provider_tc["call_id"]
        assert "call_id" not in restored
        assert "arguments" not in restored

    def test_intrinsic_shell_call_round_trip(self):
        """Test intrinsic shell_call round-trip (Provider → IR → Provider)."""
        provider_tc = {
            "type": "shell_call",
            "call_id": "call_sh_rt",
            "name": "shell",
            "arguments": '{"cmd": "ls"}',
        }
        ir = OpenResponsesToolOps.p_tool_call_to_ir(provider_tc)
        assert ir["tool_type"] == "intrinsic"
        assert ir["intrinsic_kind"] == "shell"

        restored = OpenResponsesToolOps.ir_tool_call_to_p(ir)
        assert restored["type"] == "shell_call"

    # ==================== Custom Tool Call ====================

    def test_ir_tool_call_to_p_custom(self):
        """Test IR ToolCallPart with tool_type="custom" → custom_tool_call."""
        ir_tc = ToolCallPart(
            type="tool_call",
            tool_call_id="call_custom1",
            tool_name="apply_patch",
            tool_input={"input": "--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-old\n+new"},
            tool_type="custom",
        )
        result = OpenResponsesToolOps.ir_tool_call_to_p(ir_tc)
        assert result["type"] == "custom_tool_call"
        assert result["call_id"] == "call_custom1"
        assert result["name"] == "apply_patch"
        # Single "input" key is unwrapped to plain text.
        assert result["input"] == "--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-old\n+new"

    def test_ir_tool_call_to_p_custom_multi_keys(self):
        """Custom tool call with multi-key dict JSON-serializes the full dict."""
        ir_tc = ToolCallPart(
            type="tool_call",
            tool_call_id="call_custom2",
            tool_name="multi_tool",
            tool_input={"a": 1, "b": 2},
            tool_type="custom",
        )
        result = OpenResponsesToolOps.ir_tool_call_to_p(ir_tc)
        assert result["type"] == "custom_tool_call"
        assert json.loads(result["input"]) == {"a": 1, "b": 2}

    def test_p_tool_call_to_ir_custom_tool_call(self):
        """Test custom_tool_call with plain text input → IR ToolCallPart."""
        provider_tc = {
            "type": "custom_tool_call",
            "call_id": "call_custom3",
            "name": "apply_patch",
            "input": "--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-old\n+new",
        }
        result = OpenResponsesToolOps.p_tool_call_to_ir(provider_tc)
        assert result["type"] == "tool_call"
        assert result["tool_call_id"] == "call_custom3"
        assert result["tool_name"] == "apply_patch"
        assert result["tool_type"] == "custom"
        # Plain text input is wrapped as {"input": str}.
        assert result["tool_input"] == {
            "input": "--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-old\n+new"
        }

    def test_p_tool_call_to_ir_custom_tool_call_json_input(self):
        """Custom tool call with valid JSON input parses to dict."""
        provider_tc = {
            "type": "custom_tool_call",
            "call_id": "call_custom4",
            "name": "json_tool",
            "input": '{"key": "value", "count": 42}',
        }
        result = OpenResponsesToolOps.p_tool_call_to_ir(provider_tc)
        assert result["tool_input"] == {"key": "value", "count": 42}
        assert result["tool_type"] == "custom"

    def test_p_tool_call_to_ir_custom_tool_call_empty_input(self):
        """Custom tool call with empty input keeps the empty string (#1720)."""
        provider_tc = {
            "type": "custom_tool_call",
            "call_id": "call_custom5",
            "name": "empty_tool",
            "input": "",
        }
        result = OpenResponsesToolOps.p_tool_call_to_ir(provider_tc)
        assert result["tool_input"] == {"input": ""}

    @pytest.mark.parametrize("text", ["0", "true", "null", "[1, 2]", '"s"', ""])
    def test_custom_tool_call_non_object_text_stays_a_string(self, text):
        """Text that is not a JSON object is wrapped whole, never decoded (#1720)."""
        provider_tc = {
            "type": "custom_tool_call",
            "call_id": "call_custom6",
            "name": "t",
            "input": text,
        }
        result = OpenResponsesToolOps.p_tool_call_to_ir(provider_tc)
        assert result["tool_input"] == {"input": text}
        back = OpenResponsesToolOps.ir_tool_call_to_p(result)
        assert back["input"] == text

    def test_custom_tool_call_round_trip(self):
        """Test custom_tool_call round-trip: provider → IR → provider."""
        original = {
            "type": "custom_tool_call",
            "call_id": "call_rt_custom",
            "name": "apply_patch",
            "input": "--- patch content ---",
        }
        ir = OpenResponsesToolOps.p_tool_call_to_ir(original)
        restored = OpenResponsesToolOps.ir_tool_call_to_p(ir)
        assert restored["type"] == "custom_tool_call"
        assert restored["call_id"] == original["call_id"]
        assert restored["name"] == original["name"]
        assert restored["input"] == original["input"]

    # ==================== Tool Result ====================

    def test_ir_tool_result_to_p(self):
        """Test IR ToolResultPart → OpenAI Responses function_call_output."""
        ir_tr = ToolResultPart(
            type="tool_result",
            tool_call_id="call_123",
            result="Sunny, 25°C",
        )
        result = OpenResponsesToolOps.ir_tool_result_to_p(ir_tr)
        assert result["type"] == "function_call_output"
        assert result["call_id"] == "call_123"
        assert result["output"] == "Sunny, 25°C"

    def test_ir_tool_result_to_p_dict_result(self):
        """Test IR ToolResultPart with dict result → string output."""
        ir_tr = ToolResultPart(
            type="tool_result",
            tool_call_id="call_dict",
            result={"temp": 25, "condition": "sunny"},
        )
        result = OpenResponsesToolOps.ir_tool_result_to_p(ir_tr)
        assert result["type"] == "function_call_output"
        # Dict result is converted to string
        assert isinstance(result["output"], str)

    def test_ir_tool_result_to_p_intrinsic_error_is_warned(self):
        """A native server item has no output payload to carry the marker."""
        warnings: list[str] = []
        ir_tr = make_intrinsic_tool_result(
            tool_call_id="ws_1",
            result="search backend unreachable",
            intrinsic_kind="web_search",
            is_error=True,
        )
        result = OpenResponsesToolOps.ir_tool_result_to_p(
            cast(ToolResultPart, ir_tr), warnings=warnings
        )
        assert result == {}
        assert len(warnings) == 1
        assert "ws_1" in warnings[0]

    def test_ir_tool_result_to_p_intrinsic_success_is_silent(self):
        ir_tr = make_intrinsic_tool_result(
            tool_call_id="ws_1",
            result="no results",
            intrinsic_kind="web_search",
        )
        warnings: list[str] = []
        result = OpenResponsesToolOps.ir_tool_result_to_p(
            cast(ToolResultPart, ir_tr), warnings=warnings
        )
        assert result == {}
        assert warnings == []

    def test_p_tool_result_to_ir(self):
        """Test OpenAI Responses function_call_output → IR ToolResultPart."""
        provider_tr = {
            "type": "function_call_output",
            "call_id": "call_456",
            "output": "Result data",
        }
        result = OpenResponsesToolOps.p_tool_result_to_ir(provider_tr)
        assert result["type"] == "tool_result"
        assert result["tool_call_id"] == "call_456"
        assert result["result"] == "Result data"
        assert "is_error" not in result

    def test_p_tool_result_to_ir_json_output(self):
        """Keep JSON-looking text opaque rather than coercing its type."""
        provider_tr = {
            "type": "function_call_output",
            "call_id": "call_json",
            "output": '{"temp": 25}',
        }
        result = OpenResponsesToolOps.p_tool_result_to_ir(provider_tr)
        assert result["result"] == '{"temp": 25}'

    def test_p_tool_result_to_ir_with_error(self):
        """Test p_tool_result_to_ir with is_error flag."""
        provider_tr = {
            "type": "function_call_output",
            "call_id": "call_err",
            "output": "Error occurred",
            "is_error": True,
        }
        result = OpenResponsesToolOps.p_tool_result_to_ir(provider_tr)
        assert result["is_error"] is True

    def test_p_tool_result_to_ir_preserves_false_is_error(self):
        provider_tr = {
            "type": "function_call_output",
            "call_id": "call_ok",
            "output": "Result data",
            "status": "completed",
            "is_error": False,
        }

        result = OpenResponsesToolOps.p_tool_result_to_ir(provider_tr)

        assert result["is_error"] is False

    def test_p_tool_result_to_ir_incomplete_status_is_error(self):
        """An incomplete Responses tool output represents a failed result."""
        provider_tr = {
            "type": "function_call_output",
            "call_id": "call_incomplete",
            "output": "City not found",
            "status": "incomplete",
        }

        result = OpenResponsesToolOps.p_tool_result_to_ir(provider_tr)

        assert result["is_error"] is True
        # The status rides along so a Responses target can replay it.
        assert result["provider_metadata"] == {"responses_status": "incomplete"}

    def test_p_tool_result_to_ir_incomplete_status_overrides_false_is_error(self):
        provider_tr = {
            "type": "function_call_output",
            "call_id": "call_incomplete",
            "output": "City not found",
            "status": "incomplete",
            "is_error": False,
        }

        result = OpenResponsesToolOps.p_tool_result_to_ir(provider_tr)

        assert result["is_error"] is True

    @pytest.mark.parametrize("status", ["completed", "in_progress", "unexpected"])
    def test_p_tool_result_to_ir_does_not_infer_error_from_other_statuses(self, status):
        provider_tr = {
            "type": "function_call_output",
            "call_id": "call_status",
            "output": "Result data",
            "status": status,
        }

        result = OpenResponsesToolOps.p_tool_result_to_ir(provider_tr)

        assert "is_error" not in result

    def test_ir_client_result_to_p_marks_error_without_status(self):
        """An error flag with no carried status still gets the marker."""
        result = OpenResponsesToolOps.ir_client_result_to_p(
            cast(
                ToolResultPart,
                {
                    "type": "tool_result",
                    "tool_call_id": "call_err",
                    "result": "Error occurred",
                    "is_error": True,
                },
            )
        )

        assert result["output"] == [
            {"type": "input_text", "text": "Error occurred"},
            {"type": "input_text", "text": TOOL_ERROR_MARKER},
        ]
        assert result["status"] == "completed"

    def test_ir_client_result_to_p_replays_incomplete_status(self):
        """A carried incomplete status is replayed without the marker."""
        result = OpenResponsesToolOps.ir_client_result_to_p(
            cast(
                ToolResultPart,
                {
                    "type": "tool_result",
                    "tool_call_id": "call_err",
                    "result": "City not found",
                    "is_error": True,
                    "provider_metadata": {"responses_status": "incomplete"},
                },
            )
        )

        assert result["output"] == "City not found"
        assert result["status"] == "incomplete"

    @pytest.mark.parametrize("malformed", ["true", 1, 0, {}, [], "False"])
    def test_p_tool_result_to_ir_ignores_non_bool_is_error(self, malformed):
        """The IR field is typed bool, so a malformed value must not be copied."""
        result = OpenResponsesToolOps.p_tool_result_to_ir(
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "exit code 1",
                "is_error": malformed,
            }
        )
        assert "is_error" not in result

    def test_tool_result_round_trip(self):
        """Test tool result round-trip."""
        original = ToolResultPart(
            type="tool_result",
            tool_call_id="call_rt",
            result="Sunny, 25°C",
        )
        provider = OpenResponsesToolOps.ir_tool_result_to_p(original)
        restored = OpenResponsesToolOps.p_tool_result_to_ir(provider)
        assert restored["tool_call_id"] == original["tool_call_id"]
        assert restored["result"] == original["result"]

    def test_custom_tool_result_round_trip(self):
        """A custom tool output survives provider → IR → provider.

        The context's tool-type map is only filled while streaming a
        response, so without the IR field this came back as a
        ``function_call_output`` paired with a ``custom_tool_call``.
        """
        original = {
            "type": "custom_tool_call_output",
            "call_id": "call_rt_custom",
            "output": "README.md",
        }
        ir = OpenResponsesToolOps.p_tool_result_to_ir(original)
        assert ir["tool_type"] == "custom"
        restored = OpenResponsesToolOps.ir_tool_result_to_p(ir)
        assert restored["type"] == "custom_tool_call_output"
        assert restored["call_id"] == original["call_id"]
        assert restored["output"] == original["output"]

    def test_p_tool_result_to_ir_function_output_has_no_tool_type(self):
        """The default type stays absent, leaving the context fallback."""
        ir = OpenResponsesToolOps.p_tool_result_to_ir(
            {"type": "function_call_output", "call_id": "call_fn", "output": "ok"}
        )
        assert "tool_type" not in ir

    def test_ir_tool_result_to_p_prefers_ir_tool_type_over_context(self):
        """A context that disagrees does not override the IR part."""

        class _Ctx:
            def get_tool_type(self, call_id: str) -> str:
                return "function"

        ir = cast(
            ToolResultPart,
            {
                "type": "tool_result",
                "tool_call_id": "call_ctx",
                "result": "ok",
                "tool_type": "custom",
            },
        )
        result = OpenResponsesToolOps.ir_tool_result_to_p(ir, context=_Ctx())
        assert result["type"] == "custom_tool_call_output"

    def test_p_tool_result_to_ir_converts_input_image_to_ir(self):
        """Test input_image in an actual output array → IR ImagePart."""
        provider_tr = {
            "type": "function_call_output",
            "call_id": "call_img",
            "output": [
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,AAAA",
                }
            ],
        }
        result = OpenResponsesToolOps.p_tool_result_to_ir(provider_tr)
        assert isinstance(result["result"], list)
        assert len(result["result"]) == 1
        assert result["result"][0]["type"] == "image"
        assert result["result"][0]["image_data"]["data"] == "AAAA"
        assert result["result"][0]["image_data"]["media_type"] == "image/png"

    def test_ir_tool_result_to_p_multimodal_list(self):
        """Test IR blocks → output array format."""
        ir_tr = ToolResultPart(
            type="tool_result",
            tool_call_id="call_multi",
            result=[
                {"type": "text", "text": "Chart description"},
                {
                    "type": "image",
                    "image_data": {"data": "CCCC", "media_type": "image/png"},
                },
            ],
        )
        result = OpenResponsesToolOps.ir_tool_result_to_p(ir_tr)
        assert result["type"] == "function_call_output"
        output = result["output"]
        assert isinstance(output, list)
        assert len(output) == 2
        assert output[0]["type"] == "input_text"
        assert output[0]["text"] == "Chart description"
        assert output[1]["type"] == "input_image"
        assert "base64,CCCC" in output[1]["image_url"]

    def test_ir_tool_result_to_p_is_error_appends_marker(self):
        """Responses has no error field, so the flag rides as a trailing block."""
        ir_tr = ToolResultPart(
            type="tool_result",
            tool_call_id="call_err",
            result="exit code 1",
            is_error=True,
        )
        warnings: list[str] = []
        result = OpenResponsesToolOps.ir_tool_result_to_p(ir_tr, warnings=warnings)
        assert result["output"] == [
            {"type": "input_text", "text": "exit code 1"},
            {"type": "input_text", "text": TOOL_ERROR_MARKER},
        ]
        assert len(warnings) == 1
        assert "call_err" in warnings[0]

    def test_ir_tool_result_to_p_is_error_empty_result(self):
        """A silent failure is the case the flag exists for."""
        ir_tr = ToolResultPart(
            type="tool_result",
            tool_call_id="call_silent",
            result="",
            is_error=True,
        )
        result = OpenResponsesToolOps.ir_tool_result_to_p(ir_tr)
        assert result["output"] == [{"type": "input_text", "text": TOOL_ERROR_MARKER}]

    def test_ir_tool_result_to_p_is_error_false_is_untouched(self):
        """Only ``true`` is re-encoded; ``false`` needs no marker."""
        ir_tr = ToolResultPart(
            type="tool_result",
            tool_call_id="call_ok",
            result="exit code 0",
            is_error=False,
        )
        warnings: list[str] = []
        result = OpenResponsesToolOps.ir_tool_result_to_p(ir_tr, warnings=warnings)
        assert result["output"] == "exit code 0"
        assert warnings == []

    def test_ir_tool_result_to_p_is_error_custom_tool(self):
        """custom_tool_call_output takes the same input_* block list."""
        ir_tr = cast(
            ToolResultPart,
            {
                "type": "tool_result",
                "tool_call_id": "call_custom_err",
                "result": "patch failed",
                "tool_type": "custom",
                "is_error": True,
            },
        )
        result = OpenResponsesToolOps.ir_tool_result_to_p(ir_tr)
        assert result["type"] == "custom_tool_call_output"
        assert result["output"] == [
            {"type": "input_text", "text": "patch failed"},
            {"type": "input_text", "text": TOOL_ERROR_MARKER},
        ]

    # ==================== Tool Config ====================

    def test_ir_tool_config_to_p_disable_parallel(self):
        """Test IR ToolCallConfig disable_parallel → parallel_tool_calls."""
        result = OpenResponsesToolOps.ir_tool_config_to_p(
            cast(ToolCallConfig, {"disable_parallel": True})
        )
        assert result["parallel_tool_calls"] is False

        result = OpenResponsesToolOps.ir_tool_config_to_p(
            cast(ToolCallConfig, {"disable_parallel": False})
        )
        assert result["parallel_tool_calls"] is True

    def test_ir_tool_config_to_p_max_calls(self):
        """Test IR ToolCallConfig max_calls → max_tool_calls."""
        result = OpenResponsesToolOps.ir_tool_config_to_p(
            cast(ToolCallConfig, {"max_calls": 5})
        )
        assert result["max_tool_calls"] == 5

    def test_ir_tool_config_to_p_both(self):
        """Test IR ToolCallConfig with both fields."""
        result = OpenResponsesToolOps.ir_tool_config_to_p(
            cast(ToolCallConfig, {"disable_parallel": True, "max_calls": 3})
        )
        assert result["parallel_tool_calls"] is False
        assert result["max_tool_calls"] == 3

    def test_p_tool_config_to_ir(self):
        """Test OpenAI parallel_tool_calls → IR ToolCallConfig."""
        result = OpenResponsesToolOps.p_tool_config_to_ir(
            {"parallel_tool_calls": False}
        )
        assert result["disable_parallel"] is True

        result = OpenResponsesToolOps.p_tool_config_to_ir({"parallel_tool_calls": True})
        assert result["disable_parallel"] is False

    def test_p_tool_config_to_ir_max_calls(self):
        """Test OpenAI max_tool_calls → IR ToolCallConfig."""
        result = OpenResponsesToolOps.p_tool_config_to_ir({"max_tool_calls": 10})
        assert result["max_calls"] == 10

    def test_p_tool_config_to_ir_non_dict(self):
        """Test p_tool_config_to_ir with non-dict input."""
        result = OpenResponsesToolOps.p_tool_config_to_ir("invalid")
        assert result == {}

    def test_tool_config_round_trip(self):
        """Test tool config round-trip."""
        original = cast(ToolCallConfig, {"disable_parallel": True, "max_calls": 5})
        provider = OpenResponsesToolOps.ir_tool_config_to_p(original)
        restored = OpenResponsesToolOps.p_tool_config_to_ir(provider)
        assert restored["disable_parallel"] == original["disable_parallel"]
        assert restored["max_calls"] == original["max_calls"]


class TestForcedToolChoiceReading:
    """A forced choice keeps its tool, or says that it could not."""

    @pytest.mark.parametrize(
        "wire",
        [
            {"type": "custom", "name": "apply_patch"},
            {"type": "custom", "custom": {"name": "apply_patch"}},
        ],
    )
    def test_a_forced_custom_tool_keeps_its_name_in_either_spelling(self, wire):
        assert OpenResponsesToolOps.p_tool_choice_to_ir(wire) == {
            "mode": "tool",
            "tool_name": "apply_patch",
            "tool_type": "custom",
        }

    @pytest.mark.parametrize(
        "wire",
        [
            {"type": "function", "name": "get_weather"},
            {"type": "function", "function": {"name": "get_weather"}},
        ],
    )
    def test_a_forced_function_keeps_its_name_in_either_spelling(self, wire):
        assert OpenResponsesToolOps.p_tool_choice_to_ir(wire) == {
            "mode": "tool",
            "tool_name": "get_weather",
        }

    @pytest.mark.parametrize("kind", ["custom", "function"])
    def test_a_forced_choice_naming_nothing_is_read_as_any_and_reported(self, kind):
        from llm_rosetta.conversion_warnings import WIDENED, WarningSink, recording_to

        sink = WarningSink()
        with recording_to(sink):
            out = OpenResponsesToolOps.p_tool_choice_to_ir({"type": kind})
        assert out == {"mode": "any", "tool_name": ""}
        assert [(w.code, w.subject) for w in sink] == [(WIDENED, "tool_choice")]
