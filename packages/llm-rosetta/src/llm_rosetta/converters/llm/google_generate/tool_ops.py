"""
LLM-Rosetta - Google GenAI Tool Operations

Google GenAI API tool conversion operations.
Handles bidirectional conversion of tool definitions, calls, results,
choice strategies, and call configurations.

Self-contained: does not depend on utils/ToolCallConverter or utils/ToolConverter.

Google-specific:
- Tool definitions use FunctionDeclaration wrapped in a Tool object
- Tool calls use function_call Part (name + args dict)
- Tool results use function_response Part (name + response dict)
- Tool choice uses ToolConfig → FunctionCallingConfig (mode: NONE/AUTO/ANY)
"""

import json
from collections.abc import Mapping
from typing import Any, cast

from llm_rosetta.ir.model import (
    ToolCallPart,
    ToolChoice,
    ToolDefinition,
    ToolResultPart,
)
from llm_rosetta.ir.model.tools import ToolCallConfig
from ...base import BaseToolOps, IntrinsicLeg, sink_leg
from llm_rosetta.conversion_warnings import DOWNGRADED, DROPPED, WIDENED, report_loss
from ...base.helpers.opaque import CARRIER_KEY
from llm_rosetta.ir.tools.arguments import object_arguments
from llm_rosetta.ir.tools.code_execution import (
    CodeExecutionResult,
    normalize_code_execution_input,
)
from ...base.tools import (
    allowed_tool_names,
    allowed_tool_refs,
    sanitize_tool_call_id,
    sanitize_tool_parameters,
)
from llm_rosetta.ir.tools.intrinsic import (
    get_native_definition,
    intrinsic_kind_of,
    is_intrinsic_part,
    make_intrinsic_tool_call,
    make_intrinsic_tool_definition,
    make_intrinsic_tool_result,
)
from ._constants import generate_tool_call_id


#: The one intrinsic kind Google has inline content parts for (an
#: ``executableCode`` call and its ``codeExecutionResult`` answer).
_GOOGLE_INLINE_INTRINSIC_KIND = "code_execution"

#: Google generateContent intrinsic tool kinds and their provider-format keys.
_INTRINSIC_TOOL_KEYS: dict[str, str] = {
    "google_search": "google_search",
    "googleSearch": "google_search",
    "code_execution": "code_execution",
    "codeExecution": "code_execution",
}


#: Fields of a generateContent ``Tool`` the API accepts (measured 2026-12-01,
#: ``tests/fixtures/google_generate_tool_keys_live.json``) that this reader has
#: no IR form for.  Any other key is not a ``Tool`` field and the API answers
#: ``400 Unknown name``.
_UNMODELLED_TOOL_FIELDS = frozenset(
    {
        "urlContext",
        "url_context",
        "googleMaps",
        "google_maps",
        "fileSearch",
        "file_search",
        "computerUse",
        "computer_use",
        "googleSearchRetrieval",
        "google_search_retrieval",
    }
)

_FUNCTION_KEYS = ("function_declarations", "functionDeclarations")


def _report_unread_tool_keys(provider_tool: dict[str, Any], read: set[str]) -> None:
    """Say what a ``Tool`` entry carried that the reader did not take.

    One entry may hold several keys; the reader takes one kind and used to
    drop the rest without a word, so the model silently lost a tool (a
    ``urlContext`` the API accepts) or the client's typo went unnoticed.
    """
    for key in provider_tool:
        if key in read:
            continue
        if key in _INTRINSIC_TOOL_KEYS:
            why = (
                "was dropped: this library reads one kind of tool from a Tool "
                "entry, and the entry already held another"
            )
        elif key in _UNMODELLED_TOOL_FIELDS:
            why = (
                "is a generateContent tool this library has no form for, so the "
                "model cannot use it on any target"
            )
        else:
            why = (
                "is not a field of a generateContent Tool (the API answers "
                "'Unknown name'), so it was ignored"
            )
        report_loss(
            f"The tool key {key!r} {why}",
            code=DROPPED,
            subject=str(key),
        )


def _normalize_schema_types(schema: Any, to_upper: bool = False) -> Any:
    """Recursively normalize ``type`` values in a JSON Schema dict.

    Google's API uses uppercase type names (``STRING``, ``OBJECT``, …)
    while JSON Schema / other providers use lowercase.

    Args:
        schema: A JSON Schema dict (or sub-schema value).
        to_upper: If True, convert to Google uppercase; otherwise lowercase.
    """
    if not isinstance(schema, dict):
        return schema
    result: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "type" and isinstance(value, str):
            result[key] = value.upper() if to_upper else value.lower()
        elif key == "properties" and isinstance(value, dict):
            result[key] = {
                k: _normalize_schema_types(v, to_upper) for k, v in value.items()
            }
        elif key == "items":
            result[key] = _normalize_schema_types(value, to_upper)
        elif key in ("anyOf", "oneOf", "allOf") and isinstance(value, list):
            result[key] = [_normalize_schema_types(v, to_upper) for v in value]
        else:
            result[key] = value
    return result


def _is_content_block_list(value: list) -> bool:
    """Check whether *value* looks like ``list[ContentPart]``.

    IR tool results are typed ``str | list[ContentPart]``.  Content block
    lists contain typed dicts (``{"type": "text", ...}``,
    ``{"type": "image", ...}``).  Google-format blocks may lack a
    ``"type"`` key, using ``"text"``, ``"inlineData"``, or
    ``"functionCall"`` as top-level keys instead.  Plain data lists
    (``[1, 2, 3]``) are not content blocks and should be
    JSON-serialized instead.
    """
    if not value or not isinstance(value[0], dict):
        return False
    first = value[0]
    # IR / OpenAI / Anthropic style: has "type" key
    if "type" in first:
        return True
    # Google style: has known part keys without "type"
    _GOOGLE_PART_KEYS = {
        "text",
        "inlineData",
        "inline_data",
        "functionCall",
        "functionResponse",
    }
    return bool(first.keys() & _GOOGLE_PART_KEYS)


def _get_result_content(ir_tool_result: ToolResultPart) -> Any:
    """Extract and normalize result content from an IR ToolResultPart.

    Content block lists are converted from IR format to Google GenAI
    provider format via ``convert_ir_content_blocks_to_p``.  Plain data
    lists and dicts are JSON-serialized.  Scalar values pass through.
    """
    from ...base.tools.content import convert_ir_content_blocks_to_p

    from .content_ops import GoogleGenerateContentOps

    result_content = (
        ir_tool_result.get("result")
        or ir_tool_result.get("content")
        or ir_tool_result.get("output")
        or ""
    )
    if isinstance(result_content, list):
        if _is_content_block_list(result_content):
            return convert_ir_content_blocks_to_p(
                result_content, GoogleGenerateContentOps
            )
        return json.dumps(result_content)
    if isinstance(result_content, dict):
        return json.dumps(result_content)
    return result_content


#: ``provider_metadata["google"]`` flag on a tool result whose ``result`` is the
#: JSON text of a whole ``functionResponse.response`` object (one that had
#: neither ``output`` nor ``error``), so a Google target can write that object
#: back instead of wrapping its text in ``{"output": ...}``.
_RESPONSE_OBJECT = "response_object"


def _response_object(ir_tool_result: ToolResultPart) -> dict[str, Any] | None:
    """The original ``response`` object an IR tool result stands for, or ``None``.

    Only a result the Google reader itself flagged qualifies, and only while
    its text still parses to the same kind of object: a result another dialect
    produced, or one a pass has since rewritten, is an ``output`` like any
    other.
    """
    metadata = ir_tool_result.get("provider_metadata") or {}
    google = metadata.get("google")
    if not isinstance(google, dict) or not google.get(_RESPONSE_OBJECT):
        return None
    result = ir_tool_result.get("result")
    if ir_tool_result.get("is_error") or not isinstance(result, str):
        return None
    try:
        parsed = json.loads(result)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) and parsed else None


def _response_data(ir_tool_result: ToolResultPart) -> dict[str, Any]:
    """The ``functionResponse.response`` object to write for an IR tool result."""
    kept = _response_object(ir_tool_result)
    if kept is not None:
        return kept
    result_content = _get_result_content(ir_tool_result)
    if ir_tool_result.get("is_error"):
        return {"error": result_content}
    return {"output": result_content}


def _warn_intrinsic_dropped(
    kwargs: Mapping[str, Any], message: str, *, kind: str, leg: IntrinsicLeg
) -> None:
    """Report a server part Google has no inline form for — a drop.

    The conversion paths that own a warnings list (the request converter) hand
    it down in ``warnings``; a caller with none still reaches the conversion
    in progress, or the log, through :func:`report_loss` — so the drop is
    never silent.

    Args:
        kwargs: The keyword arguments the write template was called with.
        message: The warning text.
        kind: The intrinsic kind that has no inline form — the loss's subject.
        leg: Which leg the part is written on.  Named here because a caller
            that installed its own sink keeps its own leg cursor, and a
            response loss announced as a request one is the thing ``leg``
            exists to prevent.
    """
    report_loss(
        message,
        subject=kind,
        leg=sink_leg(leg),
        warnings=kwargs.get("warnings"),
    )


class GoogleGenerateToolOps(BaseToolOps):
    """Google GenAI tool conversion operations.

    All methods are static and stateless. Handles tool definitions,
    calls, results, choice strategies, and call configurations.
    """

    # ==================== Tool Definition ====================

    @staticmethod
    def ir_tool_definition_to_p(ir_tool: ToolDefinition, **kwargs: Any) -> dict:
        """IR ToolDefinition → Google GenAI FunctionDeclaration (wrapped in Tool).

        Google wraps function declarations in a Tool object with
        ``function_declarations`` list.

        Args:
            ir_tool: IR tool definition.

        Returns:
            Google Tool dict with function_declarations.
        """
        if ir_tool.get("type") == "intrinsic":
            stored = get_native_definition(ir_tool, "google_generate")
            if stored is not None:
                return dict(stored)
            kind = intrinsic_kind_of(ir_tool)
            key = _INTRINSIC_TOOL_KEYS.get(kind)
            if key is None:
                report_loss(
                    f"Google Generate has no server tool for intrinsic kind "
                    f"{kind!r}; dropping",
                    subject=kind,
                    leg="request",
                )
                return {}
            # Server-tool config is provider-defined; the client's function
            # schema does not apply here.
            return {key: {}}

        func_decl: dict[str, Any] = {
            "name": ir_tool["name"],
            "description": ir_tool.get("description", ""),
        }
        parameters = ir_tool.get("parameters")
        if parameters:
            sanitized = (
                sanitize_tool_parameters(
                    parameters,
                    tool=ir_tool,
                    extra_strip_keys={"additionalProperties", "title"},
                    warnings=kwargs.get("warnings"),
                )
                if isinstance(parameters, dict)
                else parameters
            )
            func_decl["parameters"] = _normalize_schema_types(sanitized, to_upper=True)

        return {"function_declarations": [func_decl]}

    @staticmethod
    def p_tool_definition_to_ir(
        provider_tool: Any, **kwargs: Any
    ) -> ToolDefinition | list[ToolDefinition] | None:
        """Google GenAI FunctionDeclaration → IR ToolDefinition(s).

        A single Google Tool dict may contain multiple function declarations.
        Returns a list when multiple declarations are present, or a single
        ToolDefinition for backward compatibility when there is exactly one.

        Returns ``None`` for tool entries that contain neither
        ``function_declarations`` / ``functionDeclarations`` nor a bare
        ``name`` field — typically Google built-in tool types such as
        ``googleSearch`` or ``codeExecution`` whose capabilities cannot be
        mapped to a generic function-call IR.

        Supports both snake_case (``function_declarations``) and camelCase
        (``functionDeclarations``) keys for REST API compatibility.

        Args:
            provider_tool: Google Tool dict with function_declarations.

        Returns:
            IR ToolDefinition, list of ToolDefinitions, or None for
            entries that cannot be converted.
        """
        # Handle both snake_case and camelCase, wrapped and unwrapped formats
        func_decls = provider_tool.get("function_declarations") or provider_tool.get(
            "functionDeclarations"
        )

        if func_decls:
            _report_unread_tool_keys(provider_tool, set(_FUNCTION_KEYS))
            results: list[ToolDefinition] = []
            for func in func_decls:
                parameters = _normalize_schema_types(func.get("parameters", {}))
                td: dict[str, Any] = {
                    "type": "function",
                    "name": func.get("name", ""),
                    "description": func.get("description", ""),
                    "parameters": parameters,
                }
                if isinstance(parameters, dict) and "required" in parameters:
                    td["required_parameters"] = parameters["required"]
                else:
                    td["required_parameters"] = []
                td["metadata"] = {}
                results.append(cast(ToolDefinition, td))
            if len(results) == 1:
                return results[0]
            return results

        # Intrinsic tool declarations (e.g. {"google_search": {}}, {"code_execution": {}})
        for key, kind in _INTRINSIC_TOOL_KEYS.items():
            if key in provider_tool:
                _report_unread_tool_keys(provider_tool, {key})
                return cast(
                    ToolDefinition,
                    make_intrinsic_tool_definition(
                        kind,
                        parameters=provider_tool[key] or {},
                        native=provider_tool,
                        native_base="google_generate",
                    ),
                )

        # Bare function declaration (no wrapper)
        func = provider_tool
        if not func.get("name"):
            _report_unread_tool_keys(provider_tool, set())
            return None
        parameters = _normalize_schema_types(func.get("parameters", {}))
        result: dict[str, Any] = {
            "type": "function",
            "name": func["name"],
            "description": func.get("description", ""),
            "parameters": parameters,
        }

        # Extract required_parameters from JSON Schema if available
        if isinstance(parameters, dict) and "required" in parameters:
            result["required_parameters"] = parameters["required"]
        else:
            result["required_parameters"] = []

        result["metadata"] = {}
        return cast(ToolDefinition, result)

    # ==================== Tool Choice ====================

    @staticmethod
    def ir_tool_choice_to_p(ir_tool_choice: ToolChoice, **kwargs: Any) -> dict | None:
        """IR ToolChoice → Google GenAI ToolConfig/FunctionCallingConfig.

        Mapping:
        - ``mode:"none"`` → ``{"function_calling_config": {"mode": "NONE"}}``
        - ``mode:"auto"`` → ``{"function_calling_config": {"mode": "AUTO"}}``
        - ``mode:"any"`` → ``{"function_calling_config": {"mode": "ANY"}}``
        - ``mode:"tool"`` → ``{"function_calling_config": {"mode": "ANY", "allowed_function_names": [...]}}``

        An IR ``allowed_tools`` restriction is stated as the name list beside
        an ``ANY`` mode, which is the only mode it means anything under.  A
        choice that restricts *and* says ``auto`` or ``none`` cannot be stated
        here at all: the mode is kept and the names are dropped, reported on
        ``warnings``.

        Args:
            ir_tool_choice: IR tool choice.
            **kwargs: ``warnings`` (list[str] | None) — optional warning sink.

        Returns:
            Google ToolConfig dict, or None if mode is unrecognized.
        """
        mode = ir_tool_choice.get("mode")

        # An allow-list narrows "any" to the listed tools.  Google states the
        # list beside the mode, and ``allowed_function_names`` only means
        # anything under ``ANY``: under ``AUTO`` or ``NONE`` the upstream
        # ignores it, so writing ANY to keep the names would turn "may not
        # call a tool" (or "the model decides") into "must call one of these".
        # The client's mode is kept instead, and the names are reported lost.
        names = allowed_tool_names(ir_tool_choice)
        if names:
            if mode in ("any", "tool"):
                return {
                    "function_calling_config": {
                        "mode": "ANY",
                        "allowed_function_names": names,
                    }
                }
            report_loss(
                "Google generateContent states an allowed_tools restriction "
                "only with mode ANY, and this choice says "
                f"{mode!r}; the mode was kept and the restriction to "
                f"{len(names)} tool(s) was dropped, so the model may now "
                "call any declared tool",
                code=WIDENED,
                subject="allowed_tools",
                leg="request",
                warnings=kwargs.get("warnings"),
            )
            return {
                "function_calling_config": {
                    "mode": {"none": "NONE"}.get(str(mode), "AUTO")
                }
            }

        if mode == "none":
            return {"function_calling_config": {"mode": "NONE"}}
        elif mode == "auto":
            return {"function_calling_config": {"mode": "AUTO"}}
        elif mode == "any":
            return {"function_calling_config": {"mode": "ANY"}}
        elif mode == "tool":
            config: dict[str, Any] = {"function_calling_config": {"mode": "ANY"}}
            tool_name = ir_tool_choice.get("tool_name")
            if tool_name:
                cast(dict, config["function_calling_config"])[
                    "allowed_function_names"
                ] = [tool_name]
            return config

        return None

    @staticmethod
    def p_tool_choice_to_ir(provider_tool_choice: Any, **kwargs: Any) -> ToolChoice:
        """Google GenAI ToolConfig → IR ToolChoice.

        Args:
            provider_tool_choice: Google ToolConfig dict.

        Returns:
            IR ToolChoice.
        """
        if not isinstance(provider_tool_choice, dict):
            return cast(ToolChoice, {"mode": "auto", "tool_name": ""})

        fcc = provider_tool_choice.get(
            "function_calling_config"
        ) or provider_tool_choice.get("functionCallingConfig", {})
        mode = fcc.get("mode", "AUTO")

        mode_map = {
            "NONE": "none",
            "AUTO": "auto",
            "ANY": "any",
        }

        ir_mode = mode_map.get(mode, "auto")

        # Names beside the mode restrict the choice to those tools; without
        # them "ANY" means any declared tool.  IR states the restriction as
        # identities and keeps the mode, so a list of several names survives
        # instead of collapsing to the first.
        allowed_names = fcc.get("allowed_function_names") or fcc.get(
            "allowedFunctionNames", []
        )
        if allowed_names and ir_mode == "any":
            refs = allowed_tool_refs(allowed_names)
            if refs:
                return cast(
                    ToolChoice,
                    {"mode": "any", "tool_name": "", "allowed_tools": refs},
                )

        return cast(ToolChoice, {"mode": ir_mode, "tool_name": ""})

    # ==================== Tool Call ====================

    @classmethod
    def ir_client_call_to_p(cls, ir_tool_call: ToolCallPart, **kwargs: Any) -> dict:
        """IR ToolCallPart → Google GenAI function_call Part.

        Google uses ``function_call`` with ``name`` and ``args`` (dict, not JSON string).

        Args:
            ir_tool_call: IR tool call part.

        Returns:
            Google function_call Part dict.
        """
        tool_name = ir_tool_call.get("tool_name", ir_tool_call.get("name", ""))
        tool_input = object_arguments(ir_tool_call)

        func_call: dict[str, Any] = {
            "name": tool_name,
            "args": tool_input,
        }
        tool_call_id = ir_tool_call.get("tool_call_id")
        if tool_call_id:
            func_call["id"] = sanitize_tool_call_id(tool_call_id)

        part: dict[str, Any] = {"functionCall": func_call}

        preserve_metadata = kwargs.get("preserve_metadata", True)
        if preserve_metadata and "provider_metadata" in ir_tool_call:
            metadata = ir_tool_call["provider_metadata"]
            if "google" in metadata and "thought_signature" in metadata["google"]:
                part["thoughtSignature"] = metadata["google"]["thought_signature"]
            part[CARRIER_KEY] = metadata

        return part

    @staticmethod
    def p_tool_call_to_ir(provider_tool_call: Any, **kwargs: Any) -> ToolCallPart:
        """Google GenAI function_call Part → IR ToolCallPart.

        Supports both SDK naming (``function_call``) and REST API naming
        (``functionCall``).

        The part is read as a *client* call.  A ``functionCall`` may name a
        provider-hosted tool, which only the request can tell apart from a
        client function of the same name; the response readers reclassify it
        after parsing, once the request's own record is consulted (see
        ``GoogleGenerateConverter._classify_hosted_calls``).

        Args:
            provider_tool_call: Google Part dict with function_call.

        Returns:
            IR ToolCallPart.
        """
        func_call = provider_tool_call.get("function_call") or provider_tool_call.get(
            "functionCall"
        )
        if not func_call:
            raise ValueError("Part does not contain function_call")

        # Google function_call may not have id field, generate a unique ID
        tool_call_id = func_call.get("id")
        if not tool_call_id:
            tool_call_id = generate_tool_call_id()

        tool_call_kwargs: dict[str, Any] = {
            "type": "tool_call",
            "tool_call_id": tool_call_id,
            "tool_name": func_call["name"],
            "tool_input": func_call.get("args", {}),
            "tool_type": "function",
        }

        preserve_metadata = kwargs.get("preserve_metadata", True)
        if preserve_metadata:
            pm = provider_tool_call.get(CARRIER_KEY)
            if pm:
                tool_call_kwargs["provider_metadata"] = pm
            thought_sig = provider_tool_call.get(
                "thoughtSignature"
            ) or provider_tool_call.get("thought_signature")
            if thought_sig:
                pm = tool_call_kwargs.setdefault("provider_metadata", {})
                pm.setdefault("google", {})["thought_signature"] = thought_sig

        return cast(ToolCallPart, tool_call_kwargs)

    # ==================== Tool Result ====================

    @classmethod
    def ir_client_result_to_p(
        cls, ir_tool_result: ToolResultPart, **kwargs: Any
    ) -> dict:
        """IR ToolResultPart → Google GenAI function_response Part.

        Note: Google's function_response.name should be the function name,
        not the tool_call_id. When context (ir_input) is available, use
        ``ir_tool_result_to_p_with_context`` instead.

        Args:
            ir_tool_result: IR tool result part.

        Returns:
            Google function_response Part dict.
        """
        tool_name = ir_tool_result.get("tool_call_id", "")

        func_response: dict[str, Any] = {
            "name": tool_name,
            "response": _response_data(ir_tool_result),
        }
        tool_call_id = ir_tool_result.get("tool_call_id")
        if tool_call_id:
            func_response["id"] = sanitize_tool_call_id(tool_call_id)

        return {"functionResponse": func_response}

    @staticmethod
    def ir_tool_result_to_p_with_context(
        ir_tool_result: ToolResultPart, ir_input: Any
    ) -> dict:
        """IR ToolResultPart → Google GenAI function_response Part with context.

        Scans the message history to resolve tool_call_id → tool_name,
        then delegates to :meth:`ir_tool_result_to_p_named`.

        Prefer passing a pre-built ``tool_call_index`` dict and calling
        ``ir_tool_result_to_p_named`` directly for O(1) resolution.

        Args:
            ir_tool_result: IR tool result part.
            ir_input: Full IR input (message list) for context lookup.

        Returns:
            Google function_response Part dict.
        """
        from llm_rosetta.ir.model import is_message, is_tool_call_part

        tool_name = None
        tool_call_id = ir_tool_result.get("tool_call_id")

        for msg in ir_input:
            if not is_message(msg):
                continue
            for part in msg.get("content", []):
                if is_tool_call_part(part) and part.get("tool_call_id") == tool_call_id:
                    tool_name = part.get("tool_name")
                    break
            if tool_name:
                break

        if not tool_name:
            report_loss(
                f"Could not find corresponding tool call for tool_call_id "
                f"'{tool_call_id}'. Using tool_call_id as function name, "
                f"which may cause issues with Google GenAI.",
                code=DOWNGRADED,
                subject=tool_call_id,
                leg="request",
            )
            tool_name = tool_call_id

        return GoogleGenerateToolOps.ir_tool_result_to_p_named(
            ir_tool_result, tool_name
        )

    @classmethod
    def ir_tool_result_to_p_named(
        cls, ir_tool_result: ToolResultPart, tool_name: str, **kwargs: Any
    ) -> dict:
        """IR ToolResultPart → Google function_response Part with known name.

        O(1) alternative to ``ir_tool_result_to_p_with_context`` — the
        caller has already resolved ``tool_call_id → tool_name`` via an
        accumulator dict built during message iteration.

        A resolved name says nothing about a *server* result (the accumulator
        holds intrinsic calls too), so an intrinsic part goes back through the
        template, which writes Google's own result part or drops it; the name
        it carries is the intrinsic kind, not a function the client declared.

        Args:
            ir_tool_result: IR tool result part.
            tool_name: Resolved function name.

        Returns:
            Google function_response Part dict, or a Google intrinsic result
            part for an intrinsic result.
        """
        if is_intrinsic_part(ir_tool_result):
            return cast(
                dict[str, Any], cls.ir_tool_result_to_p(ir_tool_result, **kwargs)
            )
        func_response: dict[str, Any] = {
            "name": tool_name,
            "response": _response_data(ir_tool_result),
        }
        tool_call_id = ir_tool_result.get("tool_call_id")
        if tool_call_id:
            func_response["id"] = sanitize_tool_call_id(tool_call_id)

        return {"functionResponse": func_response}

    @staticmethod
    def p_tool_result_to_ir(provider_tool_result: Any, **kwargs: Any) -> ToolResultPart:
        """Google GenAI function_response Part → IR ToolResultPart.

        Supports both SDK naming (``function_response``) and REST API naming
        (``functionResponse``).  Structured content (lists) is preserved
        as-is for multimodal tool result round-tripping.

        Args:
            provider_tool_result: Google Part dict with function_response.

        Returns:
            IR ToolResultPart.
        """
        func_response = provider_tool_result.get(
            "function_response"
        ) or provider_tool_result.get("functionResponse")
        response_data = func_response.get("response", {})

        if (
            isinstance(response_data, dict)
            and response_data
            and "output" not in response_data
            and "error" not in response_data
        ):
            # ``response`` is a free-form object; ``output`` and ``error`` are
            # only the spelling some clients use.  Keep the whole object, as
            # JSON text every dialect can read, and flag it so a Google target
            # writes the object back.
            return ToolResultPart(
                type="tool_result",
                tool_call_id=func_response.get("id", func_response.get("name", "")),
                result=json.dumps(response_data),
                is_error=False,
                provider_metadata={"google": {_RESPONSE_OBJECT: True}},
            )

        is_error = "error" in response_data
        content = response_data.get("error" if is_error else "output", "")

        # Normalize provider content block lists to IR format
        if isinstance(content, list) and _is_content_block_list(content):
            from ...base.tools.content import convert_content_blocks_to_ir

            from .content_ops import GoogleGenerateContentOps

            result: Any = convert_content_blocks_to_ir(
                content, GoogleGenerateContentOps
            )
        elif isinstance(content, (list, dict)):
            result = json.dumps(content)
        else:
            result = str(content)

        return ToolResultPart(
            type="tool_result",
            tool_call_id=func_response.get("id", func_response.get("name", "")),
            result=result,
            is_error=is_error,
        )

    # ==================== Intrinsic Tool Parts ====================

    @staticmethod
    def native_function_call(part: Any) -> dict[str, Any] | None:
        """The ``functionCall`` body a Google-origin hosted call arrived as.

        Google delivers a hosted tool's call as a ``functionCall`` part (see
        :meth:`p_function_call_intrinsic_kind`), and a reader that promotes
        such a part records the native part it came from under
        ``provider_metadata["_native"]`` — the same carrier the stream reader
        uses for ``executableCode``.

        Only a Google origin counts.  The same canonical kind read from another
        dialect (a Responses ``web_search_call``, say) has no Google
        ``functionCall`` behind it, and writing one would ask a Google client
        to run a tool it never declared.

        Args:
            part: IR intrinsic tool call part (or any dict carrying
                ``provider_metadata``).

        Returns:
            A copy of the native ``functionCall`` body, or ``None`` when the
            part did not come from Google's own ``functionCall`` wire.
        """
        if not isinstance(part, Mapping):
            return None
        metadata = part.get("provider_metadata")
        if not isinstance(metadata, Mapping):
            return None
        native = metadata.get("_native")
        if not isinstance(native, Mapping) or native.get("base") != "google_generate":
            return None
        native_part = native.get("part")
        if not isinstance(native_part, Mapping):
            return None
        func_call = native_part.get("functionCall") or native_part.get("function_call")
        return dict(func_call) if isinstance(func_call, Mapping) else None

    @classmethod
    def intrinsic_renderable_part(cls, part: Any, *, leg: IntrinsicLeg) -> bool:
        """Whether Google can replay this intrinsic part as it stands.

        A Google-origin hosted call is written back as the ``functionCall``
        part it arrived as, on both legs.  Any other ``google_search`` part has
        no Google inline form (genuine grounding surfaces in
        ``groundingMetadata``, never as a content part), so it keeps the
        existing drop/degrade behaviour.

        Args:
            part: IR intrinsic tool call part.
            leg: Which leg the part would be written on.

        Returns:
            True when the part can be written natively.
        """
        if cls.native_function_call(part) is not None:
            return True
        return super().intrinsic_renderable_part(part, leg=leg)

    @classmethod
    def intrinsic_renderable(cls, kind: str, fields: Any, *, leg: IntrinsicLeg) -> bool:
        """Whether Google has an inline content part for *kind*.

        Google's ``code_execution`` is the only server tool with one — an
        ``executableCode`` call part and its ``codeExecutionResult`` answer.
        ``google_search`` is definition-only (Google surfaces what it found in
        ``groundingMetadata``, never as a content part), and any other kind
        belongs to a sibling dialect, so neither can be written here at all.

        Args:
            kind: Canonical intrinsic kind.
            fields: The IR ``tool_input`` (unused: the part's shape does not
                depend on the payload).
            leg: Which leg the part is written on; both are the same here.

        Returns:
            True only for ``code_execution``.
        """
        return kind == _GOOGLE_INLINE_INTRINSIC_KIND

    @classmethod
    def ir_intrinsic_call_to_p(
        cls,
        ir_tool_call: ToolCallPart,
        *,
        leg: IntrinsicLeg = "history",
        **kwargs: Any,
    ) -> dict[str, Any] | None:
        """IR intrinsic ToolCallPart → Google ``executableCode`` part.

        A hosted call Google itself delivered as a ``functionCall`` is written
        back as the same ``functionCall`` part on **both** legs: the response
        returns the turn it received, and a replayed history turn keeps the
        shape master replayed (name, args, id, and the thought signature
        carried in ``provider_metadata``).  The part stays intrinsic in the IR;
        this restores only its wire form.  A ``google_search`` part from any
        other origin has no Google form and is dropped exactly as before.

        Args:
            ir_tool_call: IR tool call part with ``tool_type == "intrinsic"``.
            leg: Which leg the part is written on.
            **kwargs: Extra arguments.

        Returns:
            Google intrinsic call part, or ``None`` for a kind Google cannot
            write inline (the template then drops it; see
            :meth:`non_native_intrinsic_call_to_p`).  An unrenderable kind
            warns: it is a server call on its way out, not a client call.
        """
        if cls.native_function_call(ir_tool_call) is not None:
            return cls.ir_client_call_to_p(ir_tool_call, **kwargs)
        kind = intrinsic_kind_of(ir_tool_call)
        if cls.intrinsic_renderable(kind, ir_tool_call.get("tool_input"), leg=leg):
            # Shared across dialects (#1862 decision 4): a payload that named
            # ``command`` instead of ``code`` (Anthropic's bash-flavoured
            # server tool) is folded here instead of being read as empty code.
            normalized = normalize_code_execution_input(
                ir_tool_call.get("tool_input", {})
            )
            return {
                "executableCode": {
                    "code": normalized["code"],
                    "language": normalized.get("language", "PYTHON"),
                }
            }
        if kind:
            _warn_intrinsic_dropped(
                kwargs,
                f"Unsupported intrinsic kind {kind!r} for Google Generate "
                f"call part — dropping",
                kind=kind,
                leg=leg,
            )
        return None

    @classmethod
    def ir_intrinsic_result_to_p(
        cls,
        ir_tool_result: ToolResultPart,
        *,
        leg: IntrinsicLeg = "history",
        **kwargs: Any,
    ) -> dict[str, Any] | None:
        """IR intrinsic ToolResultPart → Google ``codeExecutionResult`` part.

        Args:
            ir_tool_result: IR tool result part with ``tool_type == "intrinsic"``.
            leg: Which leg the part is written on.
            **kwargs: Extra arguments.

        Returns:
            Google intrinsic result part, or ``None`` for a kind with no inline
            part (see :meth:`intrinsic_renderable`).
        """
        kind = intrinsic_kind_of(ir_tool_result)
        if cls.intrinsic_renderable(kind, None, leg=leg):
            # Typed the same way the call side is now (#1862 decision 4);
            # the coercion itself is unchanged.
            result = ir_tool_result.get("result", "")
            normalized: CodeExecutionResult = {
                "output": result if isinstance(result, str) else str(result),
                "is_error": bool(ir_tool_result.get("is_error")),
            }
            outcome = "OUTCOME_FAILED" if normalized["is_error"] else "OUTCOME_OK"
            return {
                "codeExecutionResult": {
                    "output": normalized["output"],
                    "outcome": outcome,
                }
            }
        if kind:
            _warn_intrinsic_dropped(
                kwargs,
                f"Unsupported intrinsic kind {kind!r} for Google Generate "
                f"result part — dropping",
                kind=kind,
                leg=leg,
            )
        return None

    @classmethod
    def non_native_intrinsic_call_to_p(
        cls, ir_tool_call: ToolCallPart, *, leg: IntrinsicLeg, **kwargs: Any
    ) -> dict[str, Any] | None:
        """Drop an intrinsic call Google cannot write inline.

        Google has no client-call fallback for a server tool: a ``functionCall``
        named after the kind would ask the *client* to run a search it cannot
        run, so the parent path is not a degradation here but a fabrication.
        The part is dropped (the reader warned; see
        :meth:`ir_intrinsic_call_to_p`).

        Args:
            ir_tool_call: IR tool call part with ``tool_type == "intrinsic"``.
            leg: Which leg the part is written on.
            **kwargs: Extra arguments.

        Returns:
            ``None`` — no part is written.
        """
        return None

    @classmethod
    def non_native_intrinsic_result_to_p(
        cls, ir_tool_result: ToolResultPart, *, leg: IntrinsicLeg, **kwargs: Any
    ) -> dict[str, Any] | None:
        """Drop an intrinsic result Google cannot write inline.

        Mirror of :meth:`non_native_intrinsic_call_to_p`: a ``functionResponse``
        would report a result for a call Google never made.

        Args:
            ir_tool_result: IR tool result part with ``tool_type == "intrinsic"``.
            leg: Which leg the part is written on.
            **kwargs: Extra arguments.

        Returns:
            ``None`` — no part is written.
        """
        return None

    @classmethod
    def p_intrinsic_call_to_ir(
        cls, provider_part: dict[str, Any], **kwargs: Any
    ) -> ToolCallPart | None:
        """Google intrinsic part (executableCode) → IR intrinsic ToolCallPart.

        The read counterpart of :meth:`ir_intrinsic_call_to_p`: a reader asks
        this first and falls back to the client shapes (and then the content
        ops) when it answers ``None``.

        Args:
            provider_part: Google content part.
            **kwargs: Extra arguments.

        Returns:
            IR ToolCallPart, or ``None`` when the part carries no recognized
            intrinsic call key.
        """
        exec_code = provider_part.get("executableCode") or provider_part.get(
            "executable_code"
        )
        if exec_code is not None:
            return cast(
                ToolCallPart,
                make_intrinsic_tool_call(
                    tool_call_id=f"google_exec_{generate_tool_call_id()}",
                    tool_name="code_execution",
                    tool_input={
                        "code": exec_code.get("code", ""),
                        "language": exec_code.get("language", "PYTHON"),
                    },
                    intrinsic_kind="code_execution",
                ),
            )
        return None

    @classmethod
    def p_intrinsic_result_to_ir(
        cls, provider_part: dict[str, Any], **kwargs: Any
    ) -> ToolResultPart | None:
        """Google intrinsic part (codeExecutionResult) → IR intrinsic ToolResultPart.

        Args:
            provider_part: Google content part.
            **kwargs: Extra arguments.

        Returns:
            IR ToolResultPart, or ``None`` when the part carries no recognized
            intrinsic result key.
        """
        code_result = provider_part.get("codeExecutionResult") or provider_part.get(
            "code_execution_result"
        )
        if code_result is not None:
            return cast(
                ToolResultPart,
                make_intrinsic_tool_result(
                    tool_call_id="",
                    result=code_result.get("output", ""),
                    intrinsic_kind="code_execution",
                    is_error=code_result.get("outcome", "OUTCOME_OK") != "OUTCOME_OK",
                ),
            )
        return None

    # ==================== Tool Config ====================

    @staticmethod
    def wire_tool_vocabulary(
        tools: Any,
    ) -> tuple[frozenset[str], frozenset[str]]:
        """Read a request body's tool declarations for call classification.

        The history has no conversion context, but the body a client sends
        carries the same decision the request leg records for the response
        leg: a hosted tool key enables its kind, and a ``functionDeclarations``
        name belongs to the client and wins over the hosted table.

        Args:
            tools: The wire ``tools`` list (REST or SDK spelling), or ``None``.

        Returns:
            ``(intrinsic_kinds, function_names)``.
        """
        kinds: set[str] = set()
        names: set[str] = set()
        for tool in tools or ():
            if not isinstance(tool, dict):
                continue
            for key, kind in _INTRINSIC_TOOL_KEYS.items():
                if key in tool:
                    kinds.add(kind)
            declarations = tool.get("functionDeclarations") or tool.get(
                "function_declarations"
            )
            for declaration in declarations or ():
                if not isinstance(declaration, dict):
                    continue
                name = declaration.get("name")
                if isinstance(name, str) and name:
                    names.add(name)
        return frozenset(kinds), frozenset(names)

    @staticmethod
    def p_function_call_intrinsic_kind(
        tool_name: str,
        *,
        enabled_kinds: frozenset[str] | None,
        client_function_names: frozenset[str] = frozenset(),
    ) -> str:
        """The intrinsic kind a Google ``functionCall`` name denotes, or ``""``.

        Google delivers a hosted (server-side) tool's call through the same
        ``functionCall`` part a client tool uses, named after the tool
        (``googleSearch``).  The name alone cannot decide the two apart: a
        client may legitimately declare an ordinary function called
        ``googleSearch``.  The decision therefore comes from what the request
        enabled upstream, recorded by the request leg:

        * the name's kind must be one of the request's intrinsic kinds, and
        * an ordinary function the client *did* declare under the exact same
          name wins.  The client asked for that tool, and a call it can answer
          is never worse than a server call it cannot.

        When ``enabled_kinds`` is ``None`` no request leg recorded anything (a
        response converted on its own), so the name table is the only evidence
        available and is used as a fallback.  That fallback cannot tell a
        hosted ``googleSearch`` from a client function of the same name; a
        caller that needs the distinction must convert the request through the
        same context first.

        Args:
            tool_name: The ``functionCall`` name as it appears on the wire.
            enabled_kinds: Intrinsic kinds the request enabled upstream, or
                ``None`` when no request leg is known.
            client_function_names: Ordinary tool names the request declared.

        Returns:
            The canonical intrinsic kind, or ``""`` for a client call.
        """
        kind = _INTRINSIC_TOOL_KEYS.get(tool_name, "")
        if not kind or tool_name in client_function_names:
            return ""
        if enabled_kinds is None:
            return kind
        return kind if kind in enabled_kinds else ""

    @staticmethod
    def ir_tool_config_to_p(ir_tool_config: ToolCallConfig, **kwargs: Any) -> dict:
        """IR ToolCallConfig → Google GenAI tool config fields.

        Google does not have a direct parallel_tool_calls equivalent.

        Args:
            ir_tool_config: IR tool call config.

        Returns:
            Dict of Google request fields to merge (may be empty).
        """
        # Google doesn't have a direct mapping for disable_parallel
        # or max_calls. Return empty dict.
        return {}

    @staticmethod
    def p_tool_config_to_ir(provider_tool_config: Any, **kwargs: Any) -> ToolCallConfig:
        """Google GenAI tool config → IR ToolCallConfig.

        Args:
            provider_tool_config: Dict with Google tool config fields.

        Returns:
            IR ToolCallConfig.
        """
        return cast(ToolCallConfig, {})
