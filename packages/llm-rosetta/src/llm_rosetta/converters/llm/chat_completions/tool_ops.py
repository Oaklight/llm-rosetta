"""
LLM-Rosetta - OpenAI Chat Tool Operations

OpenAI Chat Completions API tool conversion operations.
Handles bidirectional conversion of tool definitions, calls, results,
choice strategies, and call configurations.

Self-contained: does not depend on utils/ToolCallConverter or utils/ToolConverter.
"""

import json
import logging
from typing import Any, cast

from llm_rosetta.ir.model import (
    ToolCallPart,
    ToolChoice,
    ToolDefinition,
    ToolResultPart,
)
from llm_rosetta.ir.model.tools import ToolCallConfig
from ...base import BaseToolOps
from llm_rosetta.conversion_warnings import WIDENED, report_loss
from ...base.helpers.opaque import (
    CARRIER_KEY,
    google_thought_signature,
    set_google_thought_signature,
)
from llm_rosetta.ir.tools.arguments import (
    arguments_text,
    parse_tool_arguments,
    with_raw_arguments,
)
from ...base.tools import (
    allowed_tool_names,
    intrinsic_kind_of,
    ir_strict,
    make_intrinsic_tool_definition,
    mark_tool_error,
    mark_tool_error_text,
    provider_allowed_tools_to_ir,
    sanitize_tool_call_id,
    sanitize_tool_parameters,
    warn_tool_error,
    write_ir_strict,
)

logger = logging.getLogger(__name__)


def _flatten_tool_result_content(content: Any) -> str:
    """Collapse converted tool-result blocks into one string.

    The Chat wire format permits list-valued tool content, but strict
    upstreams behind it (gRPC lanes, some gateways) accept only a string.
    Text blocks are joined with newlines; anything else — a multimodal block
    that survived packing — is JSON-serialized so no content is silently lost.
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            text = block.get("text")
            if text:
                parts.append(str(text))
        else:
            parts.append(json.dumps(block, ensure_ascii=False))
    return "\n".join(parts)


# ==================== Custom Tool Format Shape ====================
#
# The Responses API flattens grammar fields into ``format``:
#     {"type": "grammar", "syntax": "lark", "definition": "..."}
# Chat Completions nests them under ``format.grammar``:
#     {"type": "grammar", "grammar": {"syntax": "lark", "definition": "..."}}
# IR canonically stores the flat (Responses) shape in ``metadata["format"]``,
# so the Chat boundary has to nest on the way out and flatten on the way in.
# Both helpers are idempotent.


def _custom_format_to_chat(fmt: Any) -> Any:
    """Flat IR/Responses custom-tool ``format`` → nested Chat Completions shape."""
    if not isinstance(fmt, dict) or fmt.get("type") != "grammar":
        return fmt
    if isinstance(fmt.get("grammar"), dict):
        return fmt  # already Chat-shaped
    grammar = {k: fmt[k] for k in ("syntax", "definition") if fmt.get(k) is not None}
    if not grammar:
        return fmt
    return {"type": "grammar", "grammar": grammar}


def _custom_format_to_ir(fmt: Any) -> Any:
    """Nested Chat Completions custom-tool ``format`` → flat IR/Responses shape."""
    if not isinstance(fmt, dict) or fmt.get("type") != "grammar":
        return fmt
    grammar = fmt.get("grammar")
    if not isinstance(grammar, dict):
        return fmt  # already flat
    flat = {"type": "grammar"}
    for k in ("syntax", "definition"):
        if grammar.get(k) is not None:
            flat[k] = grammar[k]
    return flat


# ==================== Orphaned Tool Call Fix ====================


def chat_signature(call: dict) -> str | None:
    extra = call.get("extra_content")
    google = extra.get("google") if isinstance(extra, dict) else None
    signature = google.get("thought_signature") if isinstance(google, dict) else None
    return signature if isinstance(signature, str) and signature else None


def write_chat_signature(call: dict, part: Any) -> None:
    signature = google_thought_signature(part)
    if not signature:
        return
    extra = call.get("extra_content")
    if not isinstance(extra, dict):
        extra = {}
        call["extra_content"] = extra
    google = extra.get("google")
    if not isinstance(google, dict):
        google = {}
        extra["google"] = google
    google["thought_signature"] = signature


class ChatCompletionsToolOps(BaseToolOps):
    """OpenAI Chat Completions tool conversion operations.

    All methods are static and stateless. Handles tool definitions,
    calls, results, choice strategies, and call configurations.
    """

    # ==================== Tool Definition ====================

    @staticmethod
    def ir_tool_definition_to_p(ir_tool: ToolDefinition, **kwargs: Any) -> dict:
        """IR ToolDefinition → OpenAI Chat tool definition.

        Converts flat IR format to nested OpenAI ``{"type":"function","function":{...}}``
        format.  Unsupported JSON Schema keywords (e.g. ``propertyNames``) are
        recursively stripped from ``parameters``.

        Args:
            ir_tool: IR tool definition.

        Returns:
            OpenAI Chat tool definition dict.
        """
        tool_type = ir_tool.get("type", "function")
        metadata = ir_tool.get("metadata") or {}

        # OpenAI Chat has no native server tools: drop client-declared
        # intrinsic definitions (they cannot be expressed here), and say so —
        # a tool the caller asked for disappearing from the body without a
        # word is the silent-loss class the warning sink exists to end.
        if tool_type == "intrinsic":
            kind = intrinsic_kind_of(ir_tool)
            report_loss(
                f"Chat Completions has no server tool for intrinsic kind "
                f"{kind!r}; dropping",
                subject=kind,
                warnings=kwargs.get("warnings"),
            )
            return {}

        if tool_type == "custom" or metadata.get("provider_type") == "custom":
            custom: dict[str, Any] = {
                "name": ir_tool["name"],
            }
            desc = ir_tool.get("description", "")
            if desc:
                custom["description"] = desc
            fmt = metadata.get("format")
            if fmt:
                custom["format"] = _custom_format_to_chat(fmt)
            return {"type": "custom", "custom": custom}

        if tool_type == "function":
            func_def: dict[str, Any] = {
                "name": ir_tool["name"],
                "description": ir_tool.get("description", ""),
            }
            parameters = ir_tool.get("parameters")
            if parameters and isinstance(parameters, dict):
                func_def["parameters"] = sanitize_tool_parameters(
                    parameters,
                    tool=ir_tool,
                    tool_index=kwargs.get("tool_index"),
                    warnings=kwargs.get("warnings"),
                )
            elif parameters:
                func_def["parameters"] = parameters
            strict = ir_strict(ir_tool)
            if strict is not None:
                func_def["strict"] = strict
            return {"type": "function", "function": func_def}

        # Unknown tool types: wrap as Chat Completions function.
        raw_params = ir_tool.get("parameters", {})
        params = (
            sanitize_tool_parameters(
                raw_params,
                tool=ir_tool,
                tool_index=kwargs.get("tool_index"),
                warnings=kwargs.get("warnings"),
            )
            if isinstance(raw_params, dict)
            else raw_params
        )
        return {
            "type": "function",
            "function": {
                "name": ir_tool["name"],
                "description": ir_tool.get("description", ""),
                "parameters": params,
            },
        }

    @staticmethod
    def p_tool_definition_to_ir(provider_tool: Any, **kwargs: Any) -> ToolDefinition:
        """OpenAI Chat tool definition → IR ToolDefinition.

        Converts nested OpenAI format to flat IR format.

        Args:
            provider_tool: OpenAI Chat tool definition dict.

        Returns:
            IR ToolDefinition.
        """
        if provider_tool.get("type") == "intrinsic":
            # Explicit extension form: a client may request a server tool
            # directly.  (OpenAI Chat has no native server tools, so this is
            # an llm-rosetta extension.)
            return cast(
                ToolDefinition,
                make_intrinsic_tool_definition(
                    provider_tool.get("name", ""),
                    description=provider_tool.get("description", ""),
                    parameters=provider_tool.get("parameters", {}),
                ),
            )

        if provider_tool.get("type") == "custom":
            custom = provider_tool.get("custom", {})
            metadata: dict[str, Any] = {}
            fmt = custom.get("format")
            if fmt:
                metadata["format"] = _custom_format_to_ir(fmt)
            return cast(
                ToolDefinition,
                {
                    "type": "custom",
                    "name": custom.get("name", ""),
                    "description": custom.get("description", ""),
                    "parameters": {},
                    "required_parameters": [],
                    "metadata": metadata,
                },
            )

        func = provider_tool.get("function", {})
        result: dict[str, Any] = {
            "type": "function",
            "name": func.get("name", ""),
            "description": func.get("description", ""),
            "parameters": func.get("parameters", {}),
        }

        # Extract required_parameters from JSON Schema if available
        parameters = func.get("parameters", {})
        if isinstance(parameters, dict) and "required" in parameters:
            result["required_parameters"] = parameters["required"]
        else:
            result["required_parameters"] = []

        write_ir_strict(result, func.get("strict"))
        result["metadata"] = {}
        return cast(ToolDefinition, result)

    # ==================== Tool Choice ====================

    @staticmethod
    def ir_tool_choice_to_p(
        ir_tool_choice: ToolChoice,
        *,
        warnings: list[str] | None = None,
        **kwargs: Any,
    ) -> str | dict:
        """IR ToolChoice → OpenAI Chat tool_choice parameter.

        Mapping:
        - ``mode:"none"`` → ``"none"``
        - ``mode:"auto"`` → ``"auto"``
        - ``mode:"any"`` → ``"required"``
        - ``mode:"tool"`` → ``{"type":"function","function":{"name":"..."}}``
        - ``allowed_tools`` with ``mode:"auto"`` or ``"any"`` →
          ``{"type":"allowed_tools","allowed_tools":{"mode":"auto"|"required",
          "tools":[{"type":"function","function":{"name":...}}]}}``

        Args:
            ir_tool_choice: IR tool choice.
            warnings: Optional warning sink.  Receives one entry when an IR
                ``allowed_tools`` restriction Chat cannot state (mode
                ``none``) has to be widened away.

        Returns:
            OpenAI tool_choice value (string or dict).
        """
        mode = ir_tool_choice.get("mode", "auto")

        if ir_tool_choice.get("allowed_tools"):
            names = allowed_tool_names(ir_tool_choice)
            if names and mode in ("auto", "any"):
                # Chat states the restriction nested under ``allowed_tools``
                # (measured on ``api.openai.com``; the flat shape answers 400
                # "Missing required parameter: 'tool_choice.function'").  It
                # takes ``auto`` and ``required`` only, and a function-shaped
                # entry for a custom tool too, so every entry is written the
                # same way.
                return {
                    "type": "allowed_tools",
                    "allowed_tools": {
                        "mode": "required" if mode == "any" else "auto",
                        "tools": [
                            {"type": "function", "function": {"name": name}}
                            for name in names
                        ],
                    },
                }
            # What Chat cannot state (mode ``none``, or a restriction that
            # names nothing writable) goes out as the bare mode: worth a
            # warning, since a *restriction* going away is not the same as an
            # optional field being dropped.
            report_loss(
                "OpenAI Chat states an allowed_tools restriction only with "
                f"mode auto or required, and this choice says {mode!r}, so "
                "the choice was widened past the restriction to "
                f"{len(ir_tool_choice['allowed_tools'])} tool(s): the model "
                "may now call any declared tool, where the source allowed "
                "only the listed ones",
                code=WIDENED,
                subject="allowed_tools",
                warnings=warnings,
            )

        if mode == "none":
            return "none"
        elif mode == "auto":
            return "auto"
        elif mode == "any":
            return "required"
        elif mode == "tool":
            tool_name = ir_tool_choice.get("tool_name")
            if tool_name:
                if ir_tool_choice.get("tool_type") == "custom":
                    return {"type": "custom", "custom": {"name": tool_name}}
                return {"type": "function", "function": {"name": tool_name}}
            return "required"

        return "auto"

    @staticmethod
    def p_tool_choice_to_ir(provider_tool_choice: Any, **kwargs: Any) -> ToolChoice:
        """OpenAI Chat tool_choice → IR ToolChoice.

        Mapping:
        - ``"none"`` → ``mode:"none"``
        - ``"auto"`` → ``mode:"auto"``
        - ``"required"`` → ``mode:"any"``
        - ``{"type":"function","function":{"name":"..."}}`` → ``mode:"tool"``
        - ``{"type":"custom","custom":{"name":"..."}}`` → ``mode:"tool"`` with
          ``tool_type:"custom"``
        - ``{"type":"allowed_tools","allowed_tools":{"mode":...,"tools":[...]}}``
          → the same mode, plus ``allowed_tools`` identities.  The older flat
          spelling (``mode`` and ``tools`` beside ``type``), which Chat
          upstreams reject, is still read from a client body.

        Args:
            provider_tool_choice: OpenAI tool_choice value.
            **kwargs: ``warnings`` (list[str] | None) — optional warning sink
                for the entries and modes the reader cannot carry.

        Returns:
            IR ToolChoice.
        """
        if isinstance(provider_tool_choice, str):
            if provider_tool_choice == "none":
                return cast(ToolChoice, {"mode": "none", "tool_name": ""})
            elif provider_tool_choice == "auto":
                return cast(ToolChoice, {"mode": "auto", "tool_name": ""})
            elif provider_tool_choice == "required":
                return cast(ToolChoice, {"mode": "any", "tool_name": ""})
            return cast(ToolChoice, {"mode": "auto", "tool_name": ""})

        if isinstance(provider_tool_choice, dict):
            if provider_tool_choice.get("type") == "allowed_tools":
                # Chat nests the restriction (``allowed_tools.mode`` and
                # ``allowed_tools.tools``); the flat spelling the library used
                # to write is still read from a client body.
                nested = provider_tool_choice.get("allowed_tools")
                wrapped = (
                    {"type": "allowed_tools", **nested}
                    if isinstance(nested, dict)
                    else provider_tool_choice
                )
                return provider_allowed_tools_to_ir(
                    wrapped,
                    warnings=kwargs.get("warnings"),
                    selector="tool_choice.allowed_tools",
                )
            if provider_tool_choice.get("type") == "custom":
                custom = provider_tool_choice.get("custom", {})
                return cast(
                    ToolChoice,
                    {
                        "mode": "tool",
                        "tool_name": custom.get("name", ""),
                        "tool_type": "custom",
                    },
                )
            if provider_tool_choice.get("type") == "function":
                func = provider_tool_choice.get("function", {})
                return cast(
                    ToolChoice, {"mode": "tool", "tool_name": func.get("name", "")}
                )

        return cast(ToolChoice, {"mode": "auto", "tool_name": ""})

    # ==================== Tool Call ====================

    @classmethod
    def ir_client_call_to_p(cls, ir_tool_call: ToolCallPart, **kwargs: Any) -> dict:
        """IR ToolCallPart → OpenAI Chat tool call.

        Converts ``tool_input`` dict to JSON string ``arguments``.

        An intrinsic (provider-executed) call reaches this path as well: Chat
        Completions has no server tools, so it overrides none of the intrinsic
        hooks and the template's default non-native outcome writes the server
        call as the ordinary client call it degrades to — the canonical kind is
        its ``name``.

        Args:
            ir_tool_call: IR tool call part.

        Returns:
            OpenAI Chat tool call dict.
        """
        tool_type = ir_tool_call.get("tool_type", "function")
        tool_input = ir_tool_call.get("tool_input", {})

        if tool_type == "custom":
            if (
                isinstance(tool_input, dict)
                and len(tool_input) == 1
                and "input" in tool_input
            ):
                input_str = str(tool_input["input"])
            else:
                input_str = (
                    json.dumps(tool_input)
                    if isinstance(tool_input, dict)
                    else str(tool_input)
                )
            result: dict[str, Any] = {
                "id": sanitize_tool_call_id(ir_tool_call["tool_call_id"]),
                "type": "custom",
                "custom": {
                    "name": ir_tool_call["tool_name"],
                    "input": input_str,
                },
            }
            if "provider_metadata" in ir_tool_call:
                result[CARRIER_KEY] = ir_tool_call["provider_metadata"]
            write_chat_signature(result, ir_tool_call)
            return result

        arguments = arguments_text(ir_tool_call)
        result = {
            "id": sanitize_tool_call_id(ir_tool_call["tool_call_id"]),
            "type": "function",
            "function": {
                "name": ir_tool_call["tool_name"],
                "arguments": arguments,
            },
        }
        if "provider_metadata" in ir_tool_call:
            result[CARRIER_KEY] = ir_tool_call["provider_metadata"]
        write_chat_signature(result, ir_tool_call)
        return result

    @staticmethod
    def p_tool_call_to_ir(provider_tool_call: Any, **kwargs: Any) -> ToolCallPart:
        """OpenAI Chat tool call → IR ToolCallPart.

        Parses JSON string ``arguments`` back to dict.

        Args:
            provider_tool_call: OpenAI Chat tool call dict.

        Returns:
            IR ToolCallPart.
        """
        if provider_tool_call.get("type") == "custom":
            custom = provider_tool_call.get("custom", {})
            input_str = custom.get("input", "")
            part = ToolCallPart(
                type="tool_call",
                tool_call_id=provider_tool_call.get("id", ""),
                tool_name=custom.get("name", ""),
                tool_input={"input": input_str},
                tool_type="custom",
            )
            pm = provider_tool_call.get(CARRIER_KEY)
            if pm:
                part["provider_metadata"] = pm
            set_google_thought_signature(part, chat_signature(provider_tool_call))
            return part

        func = provider_tool_call.get("function", {})
        arguments_str = func.get("arguments", "{}")

        tool_input, raw_arguments = parse_tool_arguments(
            arguments_str, tool_name=func.get("name", "")
        )

        part = ToolCallPart(
            type="tool_call",
            tool_call_id=provider_tool_call.get("id", ""),
            tool_name=func.get("name", ""),
            tool_input=tool_input,
            tool_type="function",
        )
        with_raw_arguments(part, raw_arguments)
        pm = provider_tool_call.get(CARRIER_KEY)
        if pm:
            part["provider_metadata"] = pm
        set_google_thought_signature(part, chat_signature(provider_tool_call))
        return part

    # ==================== Tool Result ====================

    @classmethod
    def ir_client_result_to_p(
        cls,
        ir_tool_result: ToolResultPart,
        *,
        supports_multimodal_tool_result: bool = False,
        **kwargs: Any,
    ) -> dict:
        """IR ToolResultPart → OpenAI Chat tool role message.

        The counterpart of :meth:`ir_client_call_to_p`: an intrinsic result is
        a ``role:"tool"`` message like any other, since this dialect has no
        server-tool result block to write.

        Chat *allows* list-valued tool content, but not every upstream behind
        the Chat wire format accepts it — the OpenAI-compatible gRPC lanes
        reject anything but a string.  The converter's own capability flag
        (``_SUPPORTS_MULTIMODAL_TOOL_RESULT = False``) therefore decides the
        shape: a text-only list is flattened to one string, and multimodal
        blocks that survived packing are JSON-serialized into it.  Only a
        target that declares support gets blocks.

        Chat Completions has no tool error field, so an ``is_error`` flag is
        re-encoded as a trailing marker — a text block when blocks are
        allowed, the marker line of the same string otherwise (see
        ``ir.tools.error_marker``).

        Args:
            ir_tool_result: IR tool result part.
            supports_multimodal_tool_result: Whether the target accepts
                list-valued tool content.
            **kwargs: ``warnings`` (list[str]) receives a note when the error
                flag had to be re-encoded.

        Returns:
            OpenAI tool role message dict.
        """
        result = ir_tool_result.get("result", "")

        if isinstance(result, list):
            # Deferred imports to avoid circular dependency
            # (tool_ops ↔ content_ops via base helpers)
            from ...base.tools.content import convert_ir_content_blocks_to_p

            from .content_ops import ChatCompletionsContentOps

            content: Any = convert_ir_content_blocks_to_p(
                result, ChatCompletionsContentOps
            )
            if not supports_multimodal_tool_result:
                content = _flatten_tool_result_content(content)
        elif isinstance(result, dict):
            content = json.dumps(result)
        elif result is not None:
            content = str(result)
        else:
            content = ""

        tool_call_id = sanitize_tool_call_id(ir_tool_result["tool_call_id"])

        if ir_tool_result.get("is_error"):
            if supports_multimodal_tool_result:
                content = mark_tool_error(content, text_block_type="text")
            else:
                content = mark_tool_error_text(content)
            warn_tool_error(
                kwargs.get("warnings"),
                format_name="OpenAI Chat Completions",
                tool_call_id=tool_call_id,
            )

        return {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": content,
        }

    @staticmethod
    def p_tool_result_to_ir(provider_tool_result: Any, **kwargs: Any) -> ToolResultPart:
        """OpenAI Chat tool role message → IR ToolResultPart.

        ``is_error`` is not a Chat field, but a foreign body may carry one —
        the Responses reader accepts it the same way, so neither OpenAI source
        drops a flag the other keeps.  Only a boolean is copied, since the IR
        field is typed ``bool`` and a malformed value would fail validation.

        Args:
            provider_tool_result: OpenAI tool role message dict.

        Returns:
            IR ToolResultPart.
        """
        part = ToolResultPart(
            type="tool_result",
            tool_call_id=provider_tool_result.get("tool_call_id", ""),
            result=provider_tool_result.get("content", ""),
        )
        is_error = provider_tool_result.get("is_error")
        if isinstance(is_error, bool):
            part["is_error"] = is_error
        return part

    # ==================== Tool Config ====================

    @staticmethod
    def ir_tool_config_to_p(ir_tool_config: ToolCallConfig, **kwargs: Any) -> dict:
        """IR ToolCallConfig → OpenAI Chat tool call config fields.

        Mapping:
        - ``disable_parallel`` → ``parallel_tool_calls`` (inverted)

        Args:
            ir_tool_config: IR tool call config.

        Returns:
            Dict of OpenAI request fields to merge.
        """
        result: dict[str, Any] = {}

        if "disable_parallel" in ir_tool_config:
            result["parallel_tool_calls"] = not ir_tool_config["disable_parallel"]

        # max_calls is not supported by OpenAI Chat
        return result

    @staticmethod
    def p_tool_config_to_ir(provider_tool_config: Any, **kwargs: Any) -> ToolCallConfig:
        """OpenAI Chat tool call config → IR ToolCallConfig.

        Mapping:
        - ``parallel_tool_calls`` → ``disable_parallel`` (inverted)

        Args:
            provider_tool_config: Dict with OpenAI tool config fields.

        Returns:
            IR ToolCallConfig.
        """
        result: dict[str, Any] = {}

        if isinstance(provider_tool_config, dict):
            parallel = provider_tool_config.get("parallel_tool_calls")
            if parallel is not None:
                result["disable_parallel"] = not parallel

        return cast(ToolCallConfig, result)
