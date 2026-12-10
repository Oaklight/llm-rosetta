"""
LLM-Rosetta - Google Interactions Converter

Top-level converter implementing bidirectional conversion between IR
and Google Interactions API format via BaseConverter hooks.
"""

import json
import logging
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any, cast

from llm_rosetta.conversion_warnings import report_loss
from ...base.tools.ops import report_intrinsic_dropped
from llm_rosetta.converters.base.helpers.service_tier import google_service_tier

from llm_rosetta.ir.context import add_usage
from llm_rosetta.ir.model import ToolResultPart
from llm_rosetta.ir.model.request import IRRequest
from llm_rosetta.ir.model.response import (
    FinishReason,
    IRResponse,
    UsageInfo,
)
from llm_rosetta.ir.model.stream import (
    CitationDeltaEvent,
    ContentBlockEndEvent,
    ContentBlockStartEvent,
    FinishEvent,
    IRStreamEvent,
    ReasoningDeltaEvent,
    RefusalDeltaEvent,
    StreamEndEvent,
    StreamStartEvent,
    TextDeltaEvent,
    ToolCallDeltaEvent,
    ToolCallStartEvent,
    ToolResultEvent,
    UsageEvent,
)
from ...base import BaseConverter
from llm_rosetta.formats.wire_types import (
    INTERACTIONS_FUNCTION_CALL_STEP,
    INTERACTIONS_MODEL_OUTPUT_STEP,
    INTERACTIONS_STEP_TYPES,
    INTERACTIONS_THOUGHT_STEP,
    INTERACTIONS_USER_INPUT_STEP,
)
from .mcp_decl import read_mcp_groups
from .mcp_write import write_mcp_groups
from ...base.errors import unrepresentable_finish_reason
from ...base.helpers.citations import (
    citation_warning_sink,
    report_dropped_citation,
)
from ...base.helpers.extensions import wire_extensions
from ...base.helpers.opaque import (
    get_opaque_origin,
    google_thought_signature,
    is_own_origin,
    set_google_thought_signature,
    set_opaque_origin,
)
from llm_rosetta.ir.primitives.system_message_hoist import hoist_system_in_converter
from ...base.tools import is_intrinsic_part
from llm_rosetta.ir.tools.intrinsic import intrinsic_kind_of
from ....ir.primitives.ir import hoist_late_system_messages
from llm_rosetta.ir.context import ConversionContext, StreamContext
from . import mcp_steps
from .config_ops import GoogleInteractionsConfigOps
from .content_ops import GoogleInteractionsContentOps
from .message_ops import GoogleInteractionsMessageOps
from .tool_ops import (
    INTRINSIC_KIND_TO_CALL_TYPE,
    SERVER_CALL_TYPES,
    SERVER_RESULT_TYPES,
    GoogleInteractionsToolOps,
)

_STATUS_TO_FINISH_REASON: dict[str, str] = {
    "completed": "stop",
    "requires_action": "tool_calls",
    "incomplete": "length",
    "budget_exceeded": "length",
    "failed": "error",
    "cancelled": "cancelled",
}

_FINISH_REASON_TO_STATUS: dict[str, str] = {
    "stop": "completed",
    "tool_calls": "requires_action",
    "length": "incomplete",
    "error": "failed",
    "cancelled": "cancelled",
}


def _interaction_status(
    reason: str,
    *,
    response_id: str = "",
    provider_metadata: Mapping[str, Any] | None = None,
) -> str:
    """Map an IR reason to the interaction status, refusing a filtered turn.

    ``completed`` says the model finished talking, which a turn cut off by a
    filter did not.  The other candidates lose the reason outright: the reader
    maps ``incomplete`` and ``budget_exceeded`` to ``length``, and ``failed``
    to ``error``, and the interaction object models no field to carry the real
    one — so every status available would rewrite *why* the turn ended.  The
    writer therefore refuses a terminal state it cannot express, as the other
    dialects do (#1233, #1234), rather than pick a near-word: a filtered turn
    is exactly the case where "finished normally" is the wrong thing to tell a
    client.

    Args:
        reason: The IR finish reason.
        response_id: The response the reason belongs to.
        provider_metadata: Upstream metadata recorded with the reason.

    Returns:
        The interaction status.

    Raises:
        UnrepresentableFinishReason: For ``content_filter``.
    """
    if reason == "content_filter":
        raise unrepresentable_finish_reason(
            "Google Interactions",
            reason,
            response_id=response_id,
            provider_metadata=provider_metadata,
        )
    return _FINISH_REASON_TO_STATUS.get(reason, "completed")


logger = logging.getLogger(__name__)

_STEP_TYPE_TO_BLOCK_TYPE: dict[str, str] = {
    INTERACTIONS_MODEL_OUTPUT_STEP: "text",
    INTERACTIONS_THOUGHT_STEP: "thinking",
    INTERACTIONS_FUNCTION_CALL_STEP: "tool_use",
}


def _parse_iso_to_epoch(iso_str: str | None) -> int:
    if not iso_str:
        return int(time.time())
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return int(dt.timestamp())
    except (ValueError, TypeError):
        return int(time.time())


_PROVIDER_EXT_KEYS = (
    "store",
    "previous_interaction_id",
    "background",
    "safety_settings",
)


def _copy_provider_extensions(
    ir_request: IRRequest, result: dict[str, Any], dialect: str
) -> None:
    """Copy the extensions this format owns into the request body.

    ``store`` and ``background`` are key names this format shares with
    Responses, so the set's owner decides: only a set read from this format is
    merged (an Interactions ``store`` is not the Responses ``store``).
    """
    exts = wire_extensions(ir_request, dialect)
    for key in _PROVIDER_EXT_KEYS:
        if key in exts:
            result[key] = exts[key]


def _extract_provider_extensions(req: dict[str, Any], ir: dict[str, Any]) -> None:
    exts: dict[str, Any] = {}
    for key in _PROVIDER_EXT_KEYS:
        if key in req:
            exts[key] = req[key]
    if exts:
        ir["provider_extensions"] = exts


def _flat_chunks(result: Any) -> list[dict[str, Any]]:
    """A writer's return (a chunk, a list, or nothing) as a list of chunks."""
    if not result:
        return []
    return result if isinstance(result, list) else [result]


class GoogleInteractionsConverter(BaseConverter):
    """Google Interactions API converter."""

    _CONVERTER_TAG = "google_interactions"
    _RESPONSE_ID_PREFIX = ""
    _PASSTHROUGH_RESTORE_KEY = "steps"
    _INTRINSIC_IR_TRANSFORMS = (hoist_late_system_messages(),)

    content_ops_class = GoogleInteractionsContentOps
    tool_ops_class = GoogleInteractionsToolOps
    message_ops_class = GoogleInteractionsMessageOps
    config_ops_class = GoogleInteractionsConfigOps

    def __init__(self):
        self.content_ops = self.content_ops_class()
        self.tool_ops = self.tool_ops_class()
        self.message_ops = self.message_ops_class(self.content_ops, self.tool_ops)
        self.config_ops = self.config_ops_class()

    def _writes_mcp_group(self, ctx: ConversionContext, group: Any) -> bool:
        """The Interactions wire carries an MCP server the plan made native.

        The shim must declare ``tools.mcp``.  A converter used without the
        pipeline has no plan (``mcp_gated`` is absent), and then an undecided
        server is written as it is.
        """
        if ctx.options.get("mcp_support") not in ("native", "approval"):
            return False
        mode = group.get("mode")
        return mode == "native" or (mode is None and "mcp_gated" not in ctx.options)

    # ── _do_request_to_provider ────────────────────────────────────

    def _do_request_to_provider(
        self,
        ir_request: IRRequest,
        *,
        context: ConversionContext,
        **kwargs: Any,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {"model": ir_request["model"]}

        self._extract_system_instruction(ir_request, result)
        self._convert_messages_to_input(
            ir_request,
            result,
            hoist_late=context.options.get("hoist_late_system_messages", True),
        )

        tools = ir_request.get("tools")
        if tools:
            converted = [self.tool_ops.ir_tool_to_p(t) for t in tools]
            result["tools"] = [t for t in converted if t]
        servers = write_mcp_groups(
            {
                name: group
                for name, group in (ir_request.get("tool_groups") or {}).items()
                if self._writes_mcp_group(context, group)
            }
        )
        if servers:
            result["tools"] = [*result.get("tools", []), *servers]

        self._build_generation_config(ir_request, result)

        ir_rf = ir_request.get("response_format")
        if ir_rf:
            fmt = self.config_ops.ir_response_format_to_p(ir_rf)
            if fmt:
                result["response_format"] = fmt

        cache = ir_request.get("cache")
        if cache:
            result.update(self.config_ops.ir_cache_config_to_p(cache))

        service_tier = ir_request.get("service_tier")
        if service_tier:
            mapped = google_service_tier(service_tier, "Google Interactions")
            if mapped:
                result["service_tier"] = mapped

        stream = ir_request.get("stream")
        if stream is not None and "enabled" in stream:
            # The API takes the flag in the body and answers both values
            # (measured 2026-11-08: false -> 200 JSON, true -> 200 SSE), so
            # an explicit "off" travels instead of being spelled as absence.
            result["stream"] = bool(stream["enabled"])
            if stream.get("include_usage"):
                report_loss(
                    "Google Interactions reports usage on every interaction; "
                    "include_usage is not a request field",
                    subject="stream.include_usage",
                )

        _copy_provider_extensions(ir_request, result, self._CONVERTER_TAG)
        return result

    def _extract_system_instruction(
        self, ir_request: IRRequest, result: dict[str, Any]
    ) -> None:
        sys_instr = ir_request.get("system_instruction")
        if sys_instr:
            texts = [p["text"] for p in sys_instr if p.get("type") == "text"]
            if texts:
                result["system_instruction"] = " ".join(texts)

    def _convert_messages_to_input(
        self,
        ir_request: IRRequest,
        result: dict[str, Any],
        *,
        hoist_late: bool = True,
    ) -> None:
        messages = list(ir_request.get("messages", []))

        # Defense-in-depth: idempotent with pipeline's intrinsic transform.
        # Leading messages are always extracted; late ones are rewritten only
        # when the caller kept the configured hoist on.
        messages, hoisted_si = hoist_system_in_converter(
            messages, ir_request, hoist_late=hoist_late
        )
        if hoisted_si and "system_instruction" not in result:
            texts = [
                p["text"]
                for p in hoisted_si
                if isinstance(p, dict) and p.get("type") == "text"
            ]
            if texts:
                result["system_instruction"] = " ".join(texts)

        non_system: list = []
        for msg in messages:
            if hasattr(msg, "get") and msg.get("role") == "system":
                if not hoist_late:
                    # The steps input has no system step.  Hoisting was
                    # disabled, so report the loss instead of silently
                    # turning the message into a system instruction.
                    report_loss(
                        "Google Interactions has no inline system role; "
                        "the system message was dropped",
                        subject="system_message",
                    )
                    continue
                content = msg.get("content", [])
                sys_texts = [
                    cast(dict[str, Any], p).get("text", "")
                    for p in content
                    if isinstance(p, dict) and p.get("type") == "text"
                ]
                if sys_texts and "system_instruction" not in result:
                    result["system_instruction"] = " ".join(sys_texts)
            else:
                non_system.append(msg)

        steps = self.message_ops.ir_messages_to_p_steps(non_system)
        if (
            len(steps) == 1
            and steps[0].get("type") == INTERACTIONS_USER_INPUT_STEP
            and len(steps[0].get("content", [])) == 1
            and steps[0]["content"][0].get("type") == "text"
        ):
            result["input"] = steps[0]["content"][0]["text"]
        else:
            result["input"] = steps

    def _build_generation_config(
        self,
        ir_request: IRRequest,
        result: dict[str, Any],
    ) -> None:
        gen_config: dict[str, Any] = {}
        ir_gen = ir_request.get("generation")
        if ir_gen:
            gen_config.update(self.config_ops.ir_generation_config_to_p(ir_gen))
        ir_reasoning = ir_request.get("reasoning")
        if ir_reasoning:
            gen_config.update(self.config_ops.ir_reasoning_to_p(ir_reasoning))
        ir_tc = ir_request.get("tool_choice")
        if ir_tc:
            gen_config["tool_choice"] = self.tool_ops.ir_tool_choice_to_p(ir_tc)
        if gen_config:
            result["generation_config"] = gen_config

    # ── _do_request_from_provider ──────────────────────────────────

    def _do_request_from_provider(
        self,
        provider_request: dict[str, Any],
        *,
        context: ConversionContext,
        **kwargs: Any,
    ) -> dict[str, Any]:
        req = provider_request
        ir: dict[str, Any] = {"model": req.get("model", ""), "messages": []}

        sys_instr = req.get("system_instruction")
        if sys_instr and isinstance(sys_instr, str):
            ir["system_instruction"] = [{"type": "text", "text": sys_instr}]

        self._parse_input_to_messages(req, ir)

        tools, mcp_groups = read_mcp_groups(list(req.get("tools") or []))
        if mcp_groups:
            ir["tool_groups"] = mcp_groups
        if tools:
            ir["tools"] = [self.tool_ops.p_tool_to_ir(t) for t in tools]

        self._parse_generation_config(req, ir, leg="request")

        rf = req.get("response_format")
        if rf:
            ir["response_format"] = self.config_ops.p_response_format_to_ir(rf)

        if "stream" in req:
            ir["stream"] = {"enabled": bool(req["stream"])}

        _extract_provider_extensions(req, ir)
        return ir

    def _parse_input_to_messages(self, req: dict[str, Any], ir: dict[str, Any]) -> None:
        inp = req.get("input")
        if isinstance(inp, str):
            ir["messages"] = [
                {"role": "user", "content": [{"type": "text", "text": inp}]}
            ]
        elif isinstance(inp, list) and inp:
            first = inp[0]
            if isinstance(first, dict) and first.get("type") in INTERACTIONS_STEP_TYPES:
                ir["messages"] = self.message_ops.p_steps_to_ir_messages(inp)
            else:
                parts = [
                    p
                    for c in inp
                    if (p := self.content_ops.p_content_to_ir(c)) is not None
                ]
                if parts:
                    ir["messages"] = [{"role": "user", "content": parts}]

    def _parse_generation_config(
        self,
        req: dict[str, Any],
        ir: dict[str, Any],
        *,
        leg: str,
    ) -> None:
        """Read ``generation_config`` into IR.

        Args:
            req: The provider request body.
            ir: The IR request under construction.
            leg: Which leg is being read.  The tool-choice reader reports a
                loss, and the leg is the payload being converted — a provider
                *request* is the request leg even though the data flows
                "from provider" — so the caller names it rather than the
                helper guessing.
        """
        gen_cfg = req.get("generation_config", {})
        if not gen_cfg:
            return
        ir_gen = self.config_ops.p_generation_config_to_ir(gen_cfg)
        if ir_gen:
            ir["generation"] = ir_gen
        ir_reason = self.config_ops.p_reasoning_to_ir(gen_cfg)
        if ir_reason:
            ir["reasoning"] = ir_reason
        tc = gen_cfg.get("tool_choice")
        if tc:
            ir["tool_choice"] = self.tool_ops.p_tool_choice_to_ir(tc, leg=leg)

    # ── _do_response_from_provider ─────────────────────────────────

    def _do_response_from_provider(
        self,
        provider_response: dict[str, Any],
        *,
        context: ConversionContext,
        **kwargs: Any,
    ) -> dict[str, Any]:
        resp = provider_response
        steps = resp.get("steps", [])
        ir_messages = self.message_ops.p_steps_to_ir_messages(steps)

        combined_parts: list = []
        for msg in ir_messages:
            role = msg.get("role")
            if role == "assistant":
                combined_parts.extend(msg.get("content", []))
            elif role == "tool":
                # ``p_steps_to_ir_messages`` emits a ``role: "tool"`` message
                # for a server result step.  A response is a single assistant
                # turn, so its server results ride inline in that turn, in the
                # order the steps arrived (#992).  A client result cannot occur
                # in a response turn, so only the intrinsic ones are kept.
                combined_parts.extend(
                    part for part in msg.get("content", []) if is_intrinsic_part(part)
                )

        assistant_msg: Any = {
            "role": "assistant",
            "content": combined_parts
            if combined_parts
            else [{"type": "text", "text": ""}],
        }

        status = resp.get("status", "completed")
        # An interaction still ``in_progress`` has no terminal condition and the
        # IR choice requires a finish reason, so it reads as no choice whatever
        # its steps hold (#1739).
        choices: list[Any] = []
        if status == "in_progress":
            if steps:
                report_loss(
                    "an in_progress interaction has no terminal condition; "
                    f"its {len(steps)} step(s) were not read",
                    subject="steps",
                )
        else:
            # ``completed`` says nothing about tool calls; the steps do.  The
            # API normally reports ``requires_action`` for them, but not always.
            choices.append(
                {
                    "index": 0,
                    "message": assistant_msg,
                    "finish_reason": {
                        "reason": _STATUS_TO_FINISH_REASON.get(status, "stop")
                    },
                }
            )

        ir_response: dict[str, Any] = {
            "id": resp.get("id", ""),
            "object": "response",
            "created": _parse_iso_to_epoch(resp.get("created")),
            "model": resp.get("model", ""),
            "choices": choices,
        }
        if status == "in_progress":
            ir_response["in_flight"] = True

        usage = resp.get("usage")
        if usage:
            ir_response["usage"] = self._build_p_usage_to_ir(usage)

        return ir_response

    # ── _do_response_to_provider ───────────────────────────────────

    def _do_response_to_provider(
        self,
        ir_response: IRResponse,
        *,
        context: ConversionContext,
        **kwargs: Any,
    ) -> dict[str, Any]:
        choices = ir_response.get("choices", [])
        finish_reason = "stop"
        assistant_msg = None
        if choices:
            choice = choices[0]
            finish_reason = choice.get("finish_reason", {}).get("reason", "stop")
            assistant_msg = choice.get("message")

        status = _interaction_status(
            finish_reason,
            response_id=ir_response.get("id", ""),
            provider_metadata=(assistant_msg or {}).get("provider_metadata"),
        )
        if not choices and ir_response.get("in_flight"):
            status = "in_progress"

        steps: list[dict] = []
        if assistant_msg:
            steps = self.message_ops.ir_messages_to_p_steps(
                [assistant_msg], warnings=citation_warning_sink(kwargs, context)
            )

        # The status follows the IR finish reason alone.  It used to be
        # forced to ``requires_action`` whenever a step was a function call,
        # compensating for the reader that mapped ``completed`` to ``stop``;
        # the IR reason decides a completed client-call turn is
        # ``tool_calls`` (``reason_for_completed_turn``, applied by the base
        # finalizers), so forcing it here
        # would override a correct reason — and would turn a provider-hosted
        # call, which is ``stop`` by design, into a request for the client to
        # act on it.

        if status == "requires_action" and mcp_steps.call_run_in_turn(steps):
            # Every MCP call written ran in this turn: the client is owed no
            # answer, so the interaction is complete.
            status = "completed"

        created_ts = ir_response.get("created", int(time.time()))
        created_iso = datetime.fromtimestamp(created_ts, tz=timezone.utc).isoformat()

        result: dict[str, Any] = {
            "id": ir_response.get("id", ""),
            "object": "interaction",
            "model": ir_response.get("model", ""),
            "status": status,
            "steps": steps,
            "created": created_iso,
            "updated": created_iso,
        }

        usage = ir_response.get("usage")
        if usage:
            result["usage"] = self._build_ir_usage_to_p(usage)

        return result

    # ── Usage conversion ───────────────────────────────────────────

    @staticmethod
    def _build_p_usage_to_ir(p_usage: dict[str, Any]) -> UsageInfo:
        result: UsageInfo = {
            "prompt_tokens": p_usage.get("total_input_tokens", 0),
            "completion_tokens": p_usage.get("total_output_tokens", 0),
            "total_tokens": p_usage.get("total_tokens", 0),
        }
        if "total_thought_tokens" in p_usage:
            result["reasoning_tokens"] = p_usage["total_thought_tokens"]
        if "total_cached_tokens" in p_usage:
            result["cache_read_tokens"] = p_usage["total_cached_tokens"]
        return result

    @staticmethod
    def _build_ir_usage_to_p(ir_usage: Mapping[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {
            "total_input_tokens": ir_usage.get("prompt_tokens", 0),
            "total_output_tokens": ir_usage.get("completion_tokens", 0),
            "total_tokens": ir_usage.get("total_tokens", 0),
        }
        if "reasoning_tokens" in ir_usage:
            result["total_thought_tokens"] = ir_usage["reasoning_tokens"]
        if "cache_read_tokens" in ir_usage:
            result["total_cached_tokens"] = ir_usage["cache_read_tokens"]
        return result

    # ── Tool config ────────────────────────────────────────────────

    def _apply_tool_config(
        self,
        ir_request: IRRequest,
        result: dict[str, Any],
        ctx: ConversionContext,
    ) -> None:
        pass  # Tools are already handled in _do_request_to_provider

    # ── Streaming ──────────────────────────────────────────────────

    def stream_response_from_provider(
        self,
        chunk: dict[str, Any] | None,
        context: StreamContext | None = None,
    ) -> list[IRStreamEvent]:
        """Convert one Interactions stream chunk to IR stream events.

        Args:
            chunk: Interactions stream chunk dict, or ``None`` to signal
                end-of-stream.
            context: Optional stream context for stateful conversions.

        Returns:
            List of IR stream events extracted from the chunk.
        """
        if chunk is None:
            # The EOF sentinel: this dialect holds nothing back across chunks
            # (the event that ends its stream carries the usage the Chat
            # reader waits for), so there is nothing to flush.  Callers pass
            # it — ``BaseConverter.iter_stream_from_provider`` and the
            # gateway's per-chunk ``StreamProcessor`` both do.
            return []

        data = chunk.get("data", chunk)
        if not isinstance(data, dict):
            return []
        handler = {
            "interaction.created": self._stream_interaction_created,
            "step.start": self._stream_step_start,
            "step.delta": self._stream_step_delta,
            "step.stop": self._stream_step_stop,
            "interaction.completed": self._stream_interaction_completed,
        }.get(data.get("event_type", ""))
        result = handler(data, context) if handler else []
        return self.finalize_stream_finish(result, context)

    def _stream_interaction_created(
        self, data: dict, context: StreamContext | None = None
    ) -> list[IRStreamEvent]:
        interaction = data.get("interaction", {})
        return [
            StreamStartEvent(
                type="stream_start",
                response_id=interaction.get("id", ""),
                model=interaction.get("model", ""),
            )
        ]

    def _stream_step_start(
        self, data: dict, context: StreamContext | None = None
    ) -> list[IRStreamEvent]:
        index = data.get("index", 0)
        step = data.get("step", {})
        step_type = step.get("type", "")
        block_type = _STEP_TYPE_TO_BLOCK_TYPE.get(step_type, step_type)
        if step_type in mcp_steps.STEP_TYPES:
            return self._stream_mcp_step_start(step, index, context)
        if step_type in SERVER_CALL_TYPES:
            # A server call is a tool block, not a bare step: name it
            # ``server_tool_use`` so the writer defers to the paired
            # ``ToolCallStartEvent`` (which carries the id, kind and
            # signature).  The kind is folded from the step type, never from
            # the step name.
            block_type = "server_tool_use"
        events: list[IRStreamEvent] = [
            ContentBlockStartEvent(
                type="content_block_start",
                block_index=index,
                block_type=block_type,
            )
        ]
        if step_type == INTERACTIONS_FUNCTION_CALL_STEP:
            tool_call_id = step.get("id", "")
            if context is not None:
                context.block_index_to_tool_call_id[index] = tool_call_id
            tc_event = ToolCallStartEvent(
                type="tool_call_start",
                tool_call_id=tool_call_id,
                tool_name=step.get("name", ""),
                tool_call_index=index,
            )
            sig = step.get("signature")
            if sig:
                tc_event["provider_metadata"] = {"google": {"thought_signature": sig}}
            events.append(tc_event)
        elif step_type in SERVER_CALL_TYPES:
            kind = SERVER_CALL_TYPES[step_type]
            tool_call_id = step.get("id", "")
            if context is not None:
                context.block_index_to_tool_call_id[index] = tool_call_id
            tc_event = ToolCallStartEvent(
                type="tool_call_start",
                tool_call_id=tool_call_id,
                tool_name=kind,
                tool_call_index=index,
            )
            tc_event["tool_type"] = "intrinsic"
            tc_event["intrinsic_kind"] = kind
            sig = step.get("signature")
            if sig:
                tc_event["provider_metadata"] = {"google": {"thought_signature": sig}}
            events.append(tc_event)
        elif step_type in SERVER_RESULT_TYPES:
            # The result step's id lives on its ``step.start``; remember it so
            # the payload delta, which may omit it, can still name the call.
            if context is not None:
                context.block_index_to_tool_call_id[index] = step.get("call_id", "")
        # A server result step carries no payload in ``step.start`` — the
        # result rides the following ``step.delta`` — so only the block is
        # opened here; ``_stream_step_delta`` emits the ToolResultEvent.
        return events

    @staticmethod
    def _stream_mcp_step_start(
        step: dict, index: int, context: StreamContext | None
    ) -> list[IRStreamEvent]:
        """An MCP step's ``step.start``: the block, and the call or result it holds."""
        block_type = (
            "tool_use" if step.get("type") == mcp_steps.CALL_STEP else step["type"]
        )
        opener: list[IRStreamEvent] = [
            ContentBlockStartEvent(
                type="content_block_start", block_index=index, block_type=block_type
            )
        ]
        return opener + cast(
            list[IRStreamEvent], mcp_steps.stream_read_start(step, index, context)
        )

    def _stream_step_delta(
        self, data: dict, context: StreamContext | None = None
    ) -> list[IRStreamEvent]:
        index = data.get("index", 0)
        delta = data.get("delta", {})
        delta_type = delta.get("type", "")
        mcp_events = mcp_steps.stream_read_delta(delta, index, context)
        if mcp_events is not None:
            return cast(list[IRStreamEvent], mcp_events)
        if delta_type == "text":
            return [
                TextDeltaEvent(
                    type="text_delta", text=delta.get("text", ""), block_index=index
                )
            ]
        if delta_type == "text_annotation_delta":
            # This dialect streams annotations in a delta of their own, one
            # delta possibly carrying several.
            annotations = delta.get("annotations")
            if not isinstance(annotations, list):
                return []
            return [
                CitationDeltaEvent(
                    type="citation_delta",
                    citation=self.content_ops.p_citation_to_ir(annotation),
                    block_index=index,
                )
                for annotation in annotations
                if isinstance(annotation, dict)
            ]
        if delta_type == "thought_summary":
            return [
                ReasoningDeltaEvent(
                    type="reasoning_delta",
                    reasoning=delta.get("text", ""),
                    block_index=index,
                )
            ]
        if delta_type == "thought_signature":
            sig = delta.get("signature", "")
            signature_event = ReasoningDeltaEvent(
                type="reasoning_delta",
                reasoning="",
                signature=sig,
                block_index=index,
            )
            if sig:
                set_opaque_origin(signature_event, signature=self._CONVERTER_TAG)
            return [signature_event]
        if delta_type == "arguments":
            return [
                ToolCallDeltaEvent(
                    type="tool_call_delta",
                    tool_call_id=delta.get("call_id", ""),
                    arguments_delta=delta.get("arguments", ""),
                    block_index=index,
                )
            ]
        if delta_type in SERVER_CALL_TYPES:
            # A server call's arguments arrive whole (as a dict) under the
            # step's own type name; serialize them so the IR delta matches the
            # JSON-string shape a client tool call uses.  The step delta
            # carries no call id, so it is read from the id registered for this
            # block at ``step.start``.
            tool_call_id = ""
            if context is not None:
                tool_call_id = context.block_index_to_tool_call_id.get(index, "")
            event = ToolCallDeltaEvent(
                type="tool_call_delta",
                tool_call_id=tool_call_id,
                arguments_delta=json.dumps(delta.get("arguments", {})),
                block_index=index,
            )
            sig = delta.get("signature")
            if sig:
                event["signature"] = sig
                set_google_thought_signature(event, sig)
                set_opaque_origin(event, signature=self._CONVERTER_TAG)
            return [event]
        if delta_type in SERVER_RESULT_TYPES:
            # A server result's payload also rides the step delta.  Emit the
            # one-shot ToolResultEvent here, mirroring the non-streaming
            # reader's payload shape.  The delta may omit the call id, which
            # was registered for this block at ``step.start``.
            tool_call_id = delta.get("call_id", "")
            if not tool_call_id and context is not None:
                tool_call_id = context.block_index_to_tool_call_id.get(index, "")
            result_evt = ToolResultEvent(
                type="tool_result",
                tool_call_id=tool_call_id,
                result=delta.get("result", ""),
                tool_type="intrinsic",
                block_index=index,
            )
            result_evt["intrinsic_kind"] = SERVER_RESULT_TYPES[delta_type]
            if delta.get("is_error"):
                result_evt["is_error"] = True
            return [result_evt]
        return []

    def _stream_step_stop(
        self, data: dict, context: StreamContext | None = None
    ) -> list[IRStreamEvent]:
        index = data.get("index", 0)
        mcp_steps.stream_read_stop(index, context)
        events: list[IRStreamEvent] = [
            ContentBlockEndEvent(type="content_block_end", block_index=index)
        ]
        step_usage = data.get("step_usage") or data.get("usage")
        if step_usage:
            events.append(
                UsageEvent(type="usage", usage=self._build_p_usage_to_ir(step_usage))
            )
        return events

    def _stream_interaction_completed(
        self, data: dict, context: StreamContext | None = None
    ) -> list[IRStreamEvent]:
        interaction = data.get("interaction", {})
        status = interaction.get("status", "completed")
        reason_str = _STATUS_TO_FINISH_REASON.get(status, "stop")
        events: list[IRStreamEvent] = [
            FinishEvent(
                type="finish", finish_reason=cast(FinishReason, {"reason": reason_str})
            )
        ]
        usage = interaction.get("usage")
        if usage:
            events.append(
                UsageEvent(type="usage", usage=self._build_p_usage_to_ir(usage))
            )
        events.append(StreamEndEvent(type="stream_end"))
        return events

    # ── IR → Provider stream dispatch override ──────────────────────

    def stream_response_to_provider(
        self,
        event: IRStreamEvent,
        context: StreamContext | None = None,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        ctx = context or StreamContext()
        result = super().stream_response_to_provider(event, ctx)

        # Synthesize step.start before first delta when upstream skipped
        # ContentBlockStartEvent (common for OpenAI Chat upstreams)
        event_type = event.get("type", "")  # type: ignore[union-attr]
        if event_type in ("text_delta", "reasoning_delta", "tool_call_delta"):
            if event_type == "tool_call_delta" and ctx.is_intrinsic_call_dropped(
                event.get("tool_call_id", "")  # type: ignore[union-attr]
            ):
                # The call's step was dropped with its start, so this fragment
                # belongs to nothing: opening a generic ``model_output`` step
                # for it would emit the half-write the drop avoided.
                return result
            if not ctx.metadata.get("_interactions_step_started"):
                ctx.metadata["_interactions_step_started"] = True
                step_start = {
                    "event_type": "step.start",
                    "index": 0,
                    "step": {"type": INTERACTIONS_MODEL_OUTPUT_STEP},
                }
                chunks = [step_start]
                if isinstance(result, list):
                    chunks.extend(result)
                elif result:
                    chunks.append(result)
                return chunks

        # An MCP step this writer numbered itself is stopped before the
        # interaction ends, if its payload never came to stop it.
        if event_type in ("finish", "stream_end"):
            stops = mcp_steps.stream_flush_stops(ctx)
            if stops:
                # The stop below must not be synthesized at index 0 as well.
                ctx.metadata["_interactions_step_stopped"] = True
                return [*stops, *_flat_chunks(result)]

        # Synthesize step.stop before interaction.completed when missing
        if event_type == "finish" and ctx.metadata.get("_interactions_step_started"):
            if not ctx.metadata.get("_interactions_step_stopped"):
                ctx.metadata["_interactions_step_stopped"] = True
                step_stop = {"event_type": "step.stop", "index": 0}
                chunks = [step_stop]
                if isinstance(result, list):
                    chunks.extend(result)
                elif result:
                    chunks.append(result)
                return chunks

        return result

    # ── IR → Provider stream handlers (for response conversion) ────

    _IR_TO_P_DISPATCH: dict[str, str] = {
        **BaseConverter._IR_TO_P_DISPATCH,
        "tool_result": "_handle_ir_tool_result_to_p",
        "refusal_delta": "_handle_ir_refusal_delta_to_p",
    }

    def _handle_ir_refusal_delta_to_p(
        self, event: RefusalDeltaEvent, context: StreamContext | None
    ) -> dict[str, Any]:
        """Handle RefusalDeltaEvent → the step delta its text would use.

        The interaction has no refusal step; a refusal is a completed turn in
        which the model declined, so the words travel as model output — the
        same fold the body leg does with a refusal part.
        """
        return self._handle_ir_text_delta_to_p(
            TextDeltaEvent(type="text_delta", text=event["refusal"]),
            context,
        )

    def _handle_ir_stream_start_to_p(
        self, event: StreamStartEvent, context: StreamContext | None
    ) -> dict[str, Any]:
        if context is not None:
            context.response_id = event["response_id"]
            context.model = event["model"]
            context.mark_started()
        return {
            "event_type": "interaction.created",
            "interaction": {
                "id": event["response_id"],
                "model": event["model"],
                "status": "in_progress",
            },
        }

    def _handle_ir_stream_end_to_p(
        self, event: StreamEndEvent, context: StreamContext | None
    ) -> dict[str, Any]:
        reason = "stop"
        interaction: dict[str, Any] = {"status": "completed"}
        if context:
            reason = context.metadata.get("_interactions_finish_reason", "stop")
            interaction["id"] = getattr(context, "response_id", "")
            interaction["model"] = getattr(context, "model", "")
            stashed = context.metadata.get("_interactions_usage")
            if stashed:
                interaction["usage"] = stashed
        interaction["status"] = _interaction_status(
            reason,
            response_id=getattr(context, "response_id", ""),
            provider_metadata=(
                context.metadata.get("_interactions_finish_metadata")
                if context is not None
                else None
            ),
        )
        if interaction["status"] == "requires_action" and mcp_steps.stream_turn_ran(
            context
        ):
            # Every MCP call written has its result: the client is owed no
            # answer, so the interaction is complete.
            interaction["status"] = "completed"
        return {
            "event_type": "interaction.completed",
            "interaction": interaction,
        }

    def _handle_ir_content_block_start_to_p(
        self, event: ContentBlockStartEvent, context: StreamContext | None
    ) -> dict[str, Any]:
        block_type = event["block_type"]
        mcp_steps.stream_advance(context, event["block_index"])
        # Mark the step as opened so the first delta does not synthesize a
        # second, wrong-index ``step.start`` (see ``stream_response_to_provider``).
        if context is not None:
            context.metadata["_interactions_step_started"] = True
        if block_type in ("tool_use", "server_tool_use", "mcp_tool_use"):
            # The enriched ``step.start`` (carrying id/name/signature) is
            # emitted by ``_handle_ir_tool_call_start_to_p``; emitting a bare
            # one here would duplicate it at the same index.  Callers must
            # therefore emit a ``ToolCallStartEvent`` for every tool block —
            # every in-tree converter pairs the two events.
            #
            # Remember the block index so that opener reuses it: the
            # ToolCallStartEvent's own ``tool_call_index`` is a 0-based
            # enumeration of tool calls, not the provider block index, and the
            # deltas carry the block index.
            if context is not None:
                context.metadata["_interactions_pending_tool_index"] = event[
                    "block_index"
                ]
            return {}
        if block_type in (
            *SERVER_RESULT_TYPES,
            mcp_steps.RESULT_STEP,
            "mcp_tool_result",
        ):
            # The paired ToolResultEvent emits the result step; a bare
            # ``step.start`` here would duplicate it at the same index.
            return {}
        step_type = {v: k for k, v in _STEP_TYPE_TO_BLOCK_TYPE.items()}.get(
            block_type, block_type
        )
        return {
            "event_type": "step.start",
            "index": event["block_index"],
            "step": {"type": step_type},
        }

    def _handle_ir_content_block_end_to_p(
        self, event: ContentBlockEndEvent, context: StreamContext | None
    ) -> dict[str, Any]:
        # Record that a step.stop was emitted so the ``finish`` fallback in
        # ``stream_response_to_provider`` does not synthesize a second one.
        if context is not None:
            context.metadata["_interactions_step_stopped"] = True
        return {
            "event_type": "step.stop",
            "index": event["block_index"],
        }

    def _handle_ir_text_delta_to_p(
        self, event: TextDeltaEvent, context: StreamContext | None
    ) -> dict[str, Any]:
        return {
            "event_type": "step.delta",
            "index": event.get("block_index", 0),
            "delta": {"type": "text", "text": event["text"]},
        }

    def _handle_ir_citation_delta_to_p(
        self, event: CitationDeltaEvent, context: StreamContext | None
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Handle CitationDeltaEvent → a step.delta carrying annotations."""
        annotation = self.content_ops.ir_citation_to_p(event["citation"])
        if not annotation:
            report_dropped_citation(
                event["citation"], warnings=getattr(context, "warnings", None)
            )
            return {}
        return {
            "event_type": "step.delta",
            "index": event.get("block_index", 0),
            "delta": {"type": "text_annotation_delta", "annotations": [annotation]},
        }

    def _handle_ir_reasoning_delta_to_p(
        self, event: ReasoningDeltaEvent, context: StreamContext | None
    ) -> list[dict[str, Any]]:
        """Handle ReasoningDeltaEvent → thought summary and/or signature deltas.

        The Interactions wire carries the thought summary and its signature as
        separate deltas, so an event holding both yields two.  A foreign
        signature is dropped without taking the summary along with it.
        """
        signature = event.get("signature")
        if signature is not None and not is_own_origin(
            get_opaque_origin(event, "signature"), self._CONVERTER_TAG
        ):
            # Foreign signature — not valid for Google.
            signature = None
        index = event.get("block_index", 0)
        payloads: list[dict[str, Any]] = []
        if event.get("reasoning"):
            payloads.append({"type": "thought_summary", "text": event["reasoning"]})
        if signature:
            payloads.append({"type": "thought_signature", "signature": signature})
        return [
            {"event_type": "step.delta", "index": index, "delta": payload}
            for payload in payloads
        ]

    def _handle_ir_tool_call_start_to_p(
        self, event: ToolCallStartEvent, context: StreamContext | None
    ) -> dict[str, Any]:
        step: dict[str, Any]
        mcp_step = mcp_steps.stream_call_step(event, context)
        if mcp_step is not None:
            step = mcp_step
        elif event.get("tool_type", "function") == "intrinsic":
            # Mirror ``ir_tool_call_to_p``: a server call re-emits the
            # provider's own step type and carries no ``name`` (the API rejects
            # one).  The kind comes from the event's first-class
            # ``intrinsic_kind`` field, never the name.
            kind = intrinsic_kind_of(event)
            if not self.tool_ops.intrinsic_renderable(kind, {}, leg="response"):
                # Unrenderable kind: drop the call rather than fabricate a
                # step type the API does not define (see
                # ``ir_intrinsic_call_to_p``).  The fragments and the result
                # that follow for this call are dropped too — a delta with no
                # step to attach to is a half-write — and the shared rule
                # reports the drop (#1862).
                if context is not None:
                    context.drop_intrinsic_call(event["tool_call_id"])
                report_intrinsic_dropped(
                    kind,
                    getattr(context, "warnings", None),
                    where="Interactions",
                    leg="response",
                )
                return {}
            step = {
                "type": INTRINSIC_KIND_TO_CALL_TYPE[kind],
                "id": event["tool_call_id"],
            }
        else:
            step = {
                "type": INTERACTIONS_FUNCTION_CALL_STEP,
                "id": event["tool_call_id"],
                "name": event["tool_name"],
            }
        pm = event.get("provider_metadata") or {}
        sig = pm.get("google", {}).get("thought_signature")
        if sig:
            step["signature"] = sig
        # Prefer the block index remembered by ``_handle_ir_content_block_start_to_p``
        # so the opener matches the index its deltas carry; fall back to the
        # tool-call enumeration when no block-start preceded it.
        index = event.get("tool_call_index", 0)
        if context is not None:
            # This is a step opener too — record it so the delta fallback in
            # ``stream_response_to_provider`` does not synthesize another one.
            context.metadata["_interactions_step_started"] = True
            pending = context.metadata.pop("_interactions_pending_tool_index", None)
            if mcp_step is not None:
                index = mcp_steps.stream_open_call(context, pending, index)
            elif pending is not None:
                index = pending
                mcp_steps.stream_advance(context, index)
            else:
                mcp_steps.stream_advance(context, index)
            if event.get("tool_type", "function") != "intrinsic":
                mcp_steps.stream_note_step(context, index, mcp=mcp_step is not None)
            if event.get("tool_type", "function") == "intrinsic":
                # The step delta of a server call needs the provider step type,
                # which the IR delta event does not carry.
                context.metadata.setdefault("_interactions_intrinsic_steps", {})[
                    index
                ] = step["type"]
        return {
            "event_type": "step.start",
            "index": index,
            "step": step,
        }

    def _handle_ir_tool_call_delta_to_p(
        self, event: ToolCallDeltaEvent, context: StreamContext | None
    ) -> dict[str, Any] | list[dict[str, Any]]:
        if context is not None and context.is_intrinsic_call_dropped(
            event["tool_call_id"]
        ):
            # The call's step was dropped (an unrenderable kind), so its
            # arguments go the same way instead of leaking as a bare
            # ``arguments`` step that names a step type the API never opened.
            return {}
        index = event.get("block_index", 0)
        if mcp_steps.is_stream_call_index(context, index):
            return mcp_steps.stream_call_delta(event, index, context)
        step_type = None
        if context is not None:
            step_type = context.metadata.get("_interactions_intrinsic_steps", {}).get(
                index
            )
        if step_type and context is not None:
            # A server call's arguments ride whole, as a dict, under the step's
            # own type name.  The IR carries them as a JSON string, but a
            # cross-format source (e.g. Anthropic ``input_json_delta``) delivers
            # them in fragments, so accumulate until the buffer parses and emit
            # a single delta with an object.  A buffer that never parses is
            # dropped rather than written as a string, so every emitted
            # ``arguments`` is an object.
            buffers = context.metadata.setdefault("_interactions_intrinsic_args", {})
            signatures = context.metadata.setdefault(
                "_interactions_intrinsic_signatures", {}
            )
            signature = event.get("signature") or google_thought_signature(event)
            if signature and not is_own_origin(
                get_opaque_origin(event, "signature"), self._CONVERTER_TAG
            ):
                signature = None
            if signature:
                signatures[index] = signature
            buffer = buffers.pop(index, "") + (event["arguments_delta"] or "")
            try:
                arguments: Any = json.loads(buffer) if buffer else {}
            except (ValueError, TypeError):
                buffers[index] = buffer
                return {}
            result: dict[str, Any] = {
                "event_type": "step.delta",
                "index": index,
                "delta": {"type": step_type, "arguments": arguments},
            }
            signature = signatures.pop(index, None)
            if signature:
                result["delta"]["signature"] = signature
            return result
        return {
            "event_type": "step.delta",
            "index": index,
            "delta": {
                "type": "arguments",
                "call_id": event["tool_call_id"],
                "arguments": event["arguments_delta"],
            },
        }

    def _handle_ir_tool_result_to_p(
        self, event: ToolResultEvent, context: StreamContext | None
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Handle ToolResultEvent → step.start for a server-tool result.

        An MCP result is a ``step.start`` and a ``step.delta`` with its payload,
        the shape the real stream has.

        A server result is emitted as the provider's own result step, with the
        whole payload on it.  On the wire the provider splits the payload
        across a ``step.start``/``step.delta`` pair, but a consumer accepts the
        completed step in one message, and the paired block-start is dropped by
        ``_handle_ir_content_block_start_to_p`` so nothing is duplicated.
        """
        if event.get("tool_type") == "mcp":
            if context is not None:
                context.metadata["_interactions_step_started"] = True
            return mcp_steps.stream_result_step(event, context)
        # The same writer the non-streaming path uses decides native vs drop
        # (see ``ir_intrinsic_result_to_p``): a server result is emitted as the
        # provider's own result step, and an unrenderable kind is dropped
        # rather than written as a step type the API does not define.
        step = self.tool_ops.ir_intrinsic_result_to_p(
            cast(ToolResultPart, event), leg="response"
        )
        if step is None:
            return {}
        if context is not None:
            context.metadata["_interactions_step_started"] = True
        return {
            "event_type": "step.start",
            "index": event.get("block_index", 0),
            "step": step,
        }

    def _handle_ir_finish_to_p(
        self, event: FinishEvent, context: StreamContext | None
    ) -> dict[str, Any]:
        # Stash finish reason; defer interaction.completed to stream_end
        # so usage (which may arrive after finish) is included
        reason = event["finish_reason"]["reason"]
        if context:
            context.metadata["_interactions_finish_reason"] = reason
            metadata = event.get("provider_metadata")
            if metadata:
                context.metadata["_interactions_finish_metadata"] = metadata
        return {}

    def _handle_ir_usage_to_p(
        self, event: UsageEvent, context: StreamContext | None
    ) -> dict[str, Any]:
        # Several usage events are increments (``UsageEvent``): add them, and
        # stash the sum for injection into interaction.completed (#1750).
        if context is not None:
            total = add_usage(
                context.metadata.get("_interactions_usage_ir"), event["usage"]
            )
            context.metadata["_interactions_usage_ir"] = total
            context.metadata["_interactions_usage"] = self._build_ir_usage_to_p(total)
        return {}
