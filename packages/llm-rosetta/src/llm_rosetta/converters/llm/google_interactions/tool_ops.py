"""
LLM-Rosetta - Google Interactions Tool Operations

Bidirectional conversion between Interactions API Tool/FunctionCallStep
and IR ToolDefinition/ToolCallPart/ToolResultPart.
"""

import json
from typing import Any, cast

from llm_rosetta.ir.model import ToolCallPart, ToolResultPart
from llm_rosetta.ir.model.tools import ToolChoice, ToolDefinition
from ...base import BaseToolOps, IntrinsicLeg
from llm_rosetta.conversion_warnings import DOWNGRADED, WIDENED, report_loss
from llm_rosetta.formats.wire_types import (
    INTERACTIONS_FUNCTION_CALL_STEP,
    INTERACTIONS_FUNCTION_RESULT_STEP,
)
from ...base.tools.intrinsic_catalogue import CATALOGUE
from ...base.tools.ops import report_intrinsic_dropped
from ...base.tools import (
    allowed_tool_names,
    allowed_tool_refs,
)
from llm_rosetta.ir.tools.arguments import object_arguments
from llm_rosetta.ir.tools.code_execution import normalize_code_execution_input
from llm_rosetta.ir.tools.intrinsic import (
    get_native_definition,
    intrinsic_kind_of,
    make_intrinsic_tool_definition,
    make_intrinsic_tool_call,
    make_intrinsic_tool_result,
)


# The kind x format table is the one home of these facts (#1862); the maps
# below are its projections for this format.
_GI_ROWS = CATALOGUE.rows("google_interactions")

#: Wire server-call step type -> canonical intrinsic kind.
SERVER_CALL_TYPES: dict[str, str] = {
    row.call_type: kind for kind, row in _GI_ROWS.items() if row.call_type
}

#: Wire server-result step type -> canonical intrinsic kind.
SERVER_RESULT_TYPES: dict[str, str] = {
    row.result_type: kind for kind, row in _GI_ROWS.items() if row.result_type
}

INTRINSIC_KIND_TO_CALL_TYPE = {v: k for k, v in SERVER_CALL_TYPES.items()}
INTRINSIC_KIND_TO_RESULT_TYPE = {v: k for k, v in SERVER_RESULT_TYPES.items()}

#: Native Interactions server tools for client-declared intrinsic kinds.
_GI_INTRINSIC_TOOLS: dict[str, dict[str, Any]] = {
    kind: dict(row.declaration)
    for kind, row in _GI_ROWS.items()
    if row.declaration is not None
}

#: Native Interactions server-tool type -> canonical intrinsic kind.
_GI_NATIVE_TYPE_TO_KIND: dict[str, str] = {
    str(row.declaration["type"]): kind
    for kind, row in _GI_ROWS.items()
    if row.declaration is not None
}


def _native_arguments(kind: str, fields: Any) -> Any:
    """Shape a foreign server-call payload into what the step accepts.

    A ``code_execution_call`` takes ``{code, language}`` only (live: ``Unknown
    parameter 'command'``), while Anthropic's code tools carry ``command`` or
    ``code``.  The ``command``/``code`` fold is :func:`normalize_code_execution_input`
    (#1862 decision 4), shared with ``google_generate``; the lowercase
    ``python``/``bash``-only restriction below is this dialect's own wire
    constraint (verified live) and stays local to it.
    """
    if kind != "code_execution" or not isinstance(fields, dict):
        return fields
    if set(fields) <= {"code", "language"}:
        return fields
    normalized = normalize_code_execution_input(fields)
    default = "python" if fields.get("code") else "bash"
    language = str(normalized.get("language") or default).lower()
    if language not in ("python", "bash"):
        language = default
    return {"code": normalized["code"], "language": language}


class GoogleInteractionsToolOps(BaseToolOps):
    INTRINSIC_FORMAT = "google_interactions"

    """Google Interactions API tool conversion operations."""

    # ── Tool definitions ───────────────────────────────────────────

    @staticmethod
    def ir_tool_to_p(ir_tool: ToolDefinition, **kwargs: Any) -> dict:
        """IR ToolDefinition → Interactions Function tool."""
        if ir_tool.get("type") == "intrinsic":
            stored = get_native_definition(ir_tool, "google_interactions")
            if stored is not None:
                return dict(stored)
            kind = intrinsic_kind_of(ir_tool)
            native = _GI_INTRINSIC_TOOLS.get(kind)
            if native is None:
                report_loss(
                    f"Google Interactions has no server tool for intrinsic "
                    f"kind {kind!r}; dropping",
                    subject=kind,
                    leg="request",
                )
                return {}
            return dict(native)

        result: dict[str, Any] = {
            "type": "function",
            "name": ir_tool["name"],
        }
        if ir_tool.get("description"):
            result["description"] = ir_tool["description"]
        if ir_tool.get("parameters"):
            result["parameters"] = ir_tool["parameters"]
        return result

    @staticmethod
    def p_tool_to_ir(provider_tool: Any, **kwargs: Any) -> ToolDefinition:
        """Interactions Function tool → IR ToolDefinition."""
        tool_type = provider_tool.get("type", "function")
        kind = _GI_NATIVE_TYPE_TO_KIND.get(tool_type)
        if kind is not None:
            return cast(
                ToolDefinition,
                make_intrinsic_tool_definition(
                    kind,
                    description=provider_tool.get("description", ""),
                    native=provider_tool,
                    native_base="google_interactions",
                ),
            )
        ir_type = "mcp" if tool_type == "mcp_server" else "function"
        result: ToolDefinition = {
            "type": ir_type,
            "name": provider_tool.get("name", ""),
            "description": provider_tool.get("description", ""),
            "parameters": provider_tool.get("parameters", {}),
        }
        if tool_type == "mcp_server":
            result["metadata"] = {
                "url": provider_tool.get("url"),
                "provider_tool_type": "mcp_server",
            }
        return result

    # ── Tool calls (FunctionCallStep) ──────────────────────────────

    @staticmethod
    def p_function_call_to_ir(step: dict, **kwargs: Any) -> ToolCallPart:
        """Interactions FunctionCallStep → IR ToolCallPart."""
        result: dict[str, Any] = {
            "type": "tool_call",
            "tool_call_id": step["id"],
            "tool_name": step["name"],
            "tool_input": step.get("arguments", {}),
        }
        preserve_metadata = kwargs.get("preserve_metadata", True)
        signature = step.get("signature")
        if preserve_metadata and signature:
            result.setdefault("provider_metadata", {}).setdefault("google", {})[
                "thought_signature"
            ] = signature
        return cast(ToolCallPart, result)

    @classmethod
    def ir_client_call_to_p(cls, ir_tool_call: ToolCallPart, **kwargs: Any) -> dict:
        """IR ToolCallPart → Interactions FunctionCallStep."""
        preserve_metadata = kwargs.get("preserve_metadata", True)
        step: dict[str, Any] = {
            "type": INTERACTIONS_FUNCTION_CALL_STEP,
            "id": ir_tool_call["tool_call_id"],
            "name": ir_tool_call["tool_name"],
            "arguments": object_arguments(ir_tool_call),
        }
        # ``provider_metadata`` may be present-but-None (optional IR field),
        # so guard with ``or {}`` rather than a default.
        pm = ir_tool_call.get("provider_metadata") or {}
        sig = pm.get("google", {}).get("thought_signature")
        if preserve_metadata and sig:
            step["signature"] = sig
        return step

    @classmethod
    def ir_intrinsic_call_to_p(
        cls,
        ir_tool_call: ToolCallPart,
        *,
        leg: IntrinsicLeg = "history",
        **kwargs: Any,
    ) -> dict | None:
        """IR intrinsic ToolCallPart → Interactions server-call step.

        A native server-call step (``google_search_call``, …) takes no
        ``name``: the API rejects a body carrying one with ``400 Unknown
        parameter 'name' at 'input[0]'``.  It does carry a ``signature`` on the
        wire, so the one the read path kept is restored.

        Args:
            ir_tool_call: IR tool call part with ``tool_type == "intrinsic"``.
            leg: Which leg the part is written on; both are the same here.
            **kwargs: ``preserve_metadata`` (bool, default True).

        Returns:
            Native server-call step, or ``None`` for a kind this dialect does
            not define (the template then drops the call).
        """
        kind = intrinsic_kind_of(ir_tool_call)
        if not cls.intrinsic_renderable(kind, ir_tool_call.get("tool_input"), leg=leg):
            return None
        step: dict[str, Any] = {
            "type": INTRINSIC_KIND_TO_CALL_TYPE[kind],
            "id": ir_tool_call["tool_call_id"],
            "arguments": _native_arguments(kind, ir_tool_call["tool_input"]),
        }
        pm = ir_tool_call.get("provider_metadata") or {}
        sig = pm.get("google", {}).get("thought_signature")
        if kwargs.get("preserve_metadata", True) and sig:
            step["signature"] = sig
        return step

    @classmethod
    def non_native_intrinsic_call_to_p(
        cls, ir_tool_call: ToolCallPart, *, leg: IntrinsicLeg, **kwargs: Any
    ) -> dict:
        """Drop an intrinsic call this dialect has no server step for.

        A client ``function_call`` would name the kind as though the client had
        declared it, and a fabricated ``{kind}_call`` is a step type the API
        does not define, so neither is written — the call is dropped.

        Args:
            ir_tool_call: IR tool call part with ``tool_type == "intrinsic"``.
            leg: Which leg the part is written on.
            **kwargs: Extra arguments.

        Returns:
            ``{}`` — no step is written.
        """
        # A call the catalogue cannot render is a loss on either leg: the
        # provider ran it and the target has no step for it (#1862).
        report_intrinsic_dropped(
            intrinsic_kind_of(ir_tool_call),
            kwargs.get("warnings"),
            part="call",
            where="google_interactions",
            leg="request" if leg == "history" else "response",
        )
        return {}

    # ── Server step calls ─────────────────────────────────────────

    @staticmethod
    def p_server_call_to_ir(step: dict, **kwargs: Any) -> ToolCallPart:
        """Interactions server call step (google_search_call, etc.) → IR ToolCallPart.

        The native step carries no ``name``; its identity is the canonical
        intrinsic kind derived from the step type.  It does carry a
        ``signature``, which a replay needs, so it is kept on the part's
        ``provider_metadata`` and restored by ``ir_tool_call_to_p``.
        """
        step_type = step.get("type", "")
        intrinsic_kind = SERVER_CALL_TYPES.get(step_type, step_type)
        part = cast(
            ToolCallPart,
            make_intrinsic_tool_call(
                tool_call_id=step.get("id", ""),
                tool_name=intrinsic_kind,
                tool_input=step.get("arguments", {}),
                intrinsic_kind=intrinsic_kind,
            ),
        )
        preserve_metadata = kwargs.get("preserve_metadata", True)
        signature = step.get("signature")
        if preserve_metadata and signature:
            part.setdefault("provider_metadata", {}).setdefault("google", {})[
                "thought_signature"
            ] = signature
        return part

    # ── Tool results (FunctionResultStep) ──────────────────────────

    @staticmethod
    def p_function_result_to_ir(step: dict) -> ToolResultPart:
        """Interactions FunctionResultStep → IR ToolResultPart."""
        result_val = step.get("result", "")
        if isinstance(result_val, list):
            texts = [
                item.get("text", "") for item in result_val if isinstance(item, dict)
            ]
            result_val = "\n".join(texts) if texts else ""
        elif isinstance(result_val, dict):
            result_val = json.dumps(result_val)
        part: ToolResultPart = {
            "type": "tool_result",
            "tool_call_id": step.get("call_id", step.get("id", "")),
            "result": result_val,
        }
        # Keep the function name the step carries so it survives a passthrough
        # and a result-only replay (no function_call in the batch to resolve it
        # from) — see ``ir_tool_result_to_p``.
        name = step.get("name")
        if name:
            part.setdefault("provider_metadata", {}).setdefault("google", {})[
                "tool_name"
            ] = name
        if step.get("is_error"):
            part["is_error"] = True
        return part

    @classmethod
    def ir_intrinsic_result_to_p(
        cls,
        ir_tool_result: ToolResultPart,
        *,
        leg: IntrinsicLeg = "history",
        **kwargs: Any,
    ) -> dict | None:
        """IR intrinsic ToolResultPart → Interactions server-result step.

        Args:
            ir_tool_result: IR tool result part with ``tool_type == "intrinsic"``.
            leg: Which leg the part is written on; both are the same here.
            **kwargs: Extra arguments.

        Returns:
            Native server-result step, or ``None`` for a kind this dialect has
            no result step for (the template then drops the result).
        """
        kind = intrinsic_kind_of(ir_tool_result)
        if kind not in INTRINSIC_KIND_TO_RESULT_TYPE:
            return None
        result: dict[str, Any] = {
            "type": INTRINSIC_KIND_TO_RESULT_TYPE[kind],
            "call_id": ir_tool_result["tool_call_id"],
            "result": ir_tool_result["result"],
        }
        if ir_tool_result.get("is_error"):
            result["is_error"] = True
        return result

    @classmethod
    def non_native_intrinsic_result_to_p(
        cls, ir_tool_result: ToolResultPart, *, leg: IntrinsicLeg, **kwargs: Any
    ) -> dict:
        """Drop an intrinsic result this dialect has no server step for.

        Mirror of :meth:`non_native_intrinsic_call_to_p`: a fabricated
        ``{kind}_result`` is a step type the API does not define, and a
        ``function_result`` would report an answer to a call the client never
        made.

        Args:
            ir_tool_result: IR tool result part with ``tool_type == "intrinsic"``.
            leg: Which leg the part is written on.
            **kwargs: Extra arguments.

        Returns:
            ``{}`` — no step is written.
        """
        report_intrinsic_dropped(
            intrinsic_kind_of(ir_tool_result),
            kwargs.get("warnings"),
            part="result",
            where="google_interactions",
            leg="request" if leg == "history" else "response",
        )
        return {}

    @classmethod
    def ir_client_result_to_p(
        cls, ir_tool_result: ToolResultPart, **kwargs: Any
    ) -> dict:
        """IR ToolResultPart → Interactions FunctionResultStep.

        A ``function_result`` step requires the function ``name``; the IR part
        only carries ``tool_call_id``, so the caller passes a
        ``tool_call_index`` (``tool_call_id → tool_name``) resolved from the
        message history. Without it the API rejects the step with
        ``function_response.name: Name cannot be empty``.
        """
        ir_part = ir_tool_result
        call_id = ir_part["tool_call_id"]
        result = {
            "type": INTERACTIONS_FUNCTION_RESULT_STEP,
            "call_id": call_id,
            "result": ir_part["result"],
        }
        tool_call_index = kwargs.get("tool_call_index") or {}
        tool_name = tool_call_index.get(call_id)
        if not tool_name:
            # A name captured on the way in (passthrough / result-only replay).
            tool_name = (
                (ir_part.get("provider_metadata") or {})
                .get("google", {})
                .get("tool_name")
            )
        if not tool_name:
            # No function_call in the history and no stored name — fall back to
            # the call_id (mirrors google_generate's behaviour). A result with
            # an empty call_id and no name at all is unrecoverable: GI requires
            # a non-empty ``name``, so fail loudly rather than emit a body the
            # API will reject with ``function_response.name: Name cannot be
            # empty``.
            if not call_id:
                raise ValueError(
                    "function_result has no resolvable function name: the"
                    " tool_call_id is empty and no matching function_call was"
                    " found in the history"
                )
            tool_name = call_id
            report_loss(
                f"Could not resolve tool name for function_result {call_id!r}; "
                "using the call_id as the function name",
                code=DOWNGRADED,
                subject=call_id,
                leg="request",
            )
        result["name"] = tool_name
        if ir_part.get("is_error"):
            result["is_error"] = True
        return result

    # ── Server step results ───────────────────────────────────────

    @staticmethod
    def p_server_result_to_ir(step: dict) -> ToolResultPart:
        """Interactions server result step (google_search_result, etc.) → IR ToolResultPart.

        The result payload is kept exactly as the wire carries it.  A
        ``google_search_result`` is an array of result blocks and a
        ``code_execution_result`` is a string; the API rejects a replayed step
        whose ``result`` does not match that shape (``Expected an array, got
        string``), so the two must not be flattened to a common string.
        """
        step_type = step.get("type", "")
        intrinsic_kind = SERVER_RESULT_TYPES.get(step_type, step_type)
        return cast(
            ToolResultPart,
            make_intrinsic_tool_result(
                tool_call_id=step.get("call_id", step.get("id", "")),
                result=step.get("result", ""),
                intrinsic_kind=intrinsic_kind,
                is_error=bool(step.get("is_error")),
            ),
        )

    # ── Tool choice ────────────────────────────────────────────────

    @staticmethod
    def ir_tool_choice_to_p(ir_tool_choice: ToolChoice, **kwargs: Any) -> Any:
        """IR ToolChoice → Interactions tool_choice."""
        mode = ir_tool_choice["mode"]

        # An allow-list travels whole, and so does the mode beside it: this
        # dialect states ``auto``/``any``/``none`` on ``allowed_tools`` itself,
        # so "the model decides, and if it calls one it must be one of these"
        # stays a fixed point instead of hardening into a mandatory call.
        names = allowed_tool_names(ir_tool_choice)
        if names:
            return {
                "allowed_tools": {
                    "mode": mode if mode in ("auto", "any", "none") else "any",
                    "tools": names,
                }
            }

        if mode in ("auto", "any", "none"):
            return mode
        if mode == "tool":
            tool_name = ir_tool_choice.get("tool_name")
            if tool_name:
                return {
                    "allowed_tools": {
                        "mode": "any",
                        "tools": [tool_name],
                    }
                }
            return "any"
        return "auto"

    @staticmethod
    def p_tool_choice_to_ir(provider_tool_choice: Any, **kwargs: Any) -> ToolChoice:
        """Interactions tool_choice → IR ToolChoice.

        Args:
            provider_tool_choice: Interactions tool_choice value.
            **kwargs: ``warnings`` (list[str] | None) — optional warning sink.

        Returns:
            IR ToolChoice.
        """
        warnings = kwargs.get("warnings")
        if isinstance(provider_tool_choice, str):
            if provider_tool_choice in ("auto", "any", "none"):
                return {"mode": provider_tool_choice}
            return {"mode": "auto"}
        if isinstance(provider_tool_choice, dict):
            allowed = provider_tool_choice.get("allowed_tools", {})
            tools = allowed.get("tools", [])
            mode = allowed.get("mode", "auto")
            ir_mode = mode if mode in ("auto", "any", "none") else "auto"
            if mode not in ("auto", "any", "none"):
                report_loss(
                    f"tool_choice.allowed_tools carried an unrecognized mode "
                    f"{mode!r}; it was read as 'auto', which lets the model "
                    "call any declared tool",
                    code=WIDENED,
                    subject="tool_choice.allowed_tools",
                    # The reader serves whichever leg its caller is on; it
                    # names none itself, so a request read is not filed as a
                    # response one.
                    leg=kwargs.get("leg"),
                    warnings=warnings,
                )
            refs = allowed_tool_refs(
                tools, warnings=warnings, selector="tool_choice.allowed_tools"
            )
            if refs:
                # Every listed tool travels; the restriction is the point.
                return cast(
                    ToolChoice,
                    {"mode": ir_mode, "tool_name": "", "allowed_tools": refs},
                )
            return {"mode": ir_mode}
        return {"mode": "auto"}

    # ── Base class abstract method implementations ──────────────────

    @staticmethod
    def ir_tool_definition_to_p(ir_tool: ToolDefinition, **kwargs: Any) -> Any:
        return GoogleInteractionsToolOps.ir_tool_to_p(ir_tool, **kwargs)

    @staticmethod
    def p_tool_definition_to_ir(
        provider_tool: Any, **kwargs: Any
    ) -> ToolDefinition | list[ToolDefinition] | None:
        return GoogleInteractionsToolOps.p_tool_to_ir(provider_tool, **kwargs)

    @staticmethod
    def p_tool_call_to_ir(provider_tool_call: Any, **kwargs: Any) -> ToolCallPart:
        return GoogleInteractionsToolOps.p_function_call_to_ir(
            provider_tool_call, **kwargs
        )

    @staticmethod
    def p_tool_result_to_ir(provider_tool_result: Any, **kwargs: Any) -> ToolResultPart:
        return GoogleInteractionsToolOps.p_function_result_to_ir(provider_tool_result)

    @staticmethod
    def ir_tool_config_to_p(ir_tool_config: Any, **kwargs: Any) -> Any:
        return {}

    @staticmethod
    def p_tool_config_to_ir(provider_tool_config: Any, **kwargs: Any) -> Any:
        return {}
