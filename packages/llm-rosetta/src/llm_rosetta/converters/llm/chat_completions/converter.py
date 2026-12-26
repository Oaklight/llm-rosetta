"""
LLM-Rosetta - OpenAI Chat Completions Converter

Top-level converter implementing the 6 explicit interfaces + 2 stream methods.
Composes ContentOps, ToolOps, MessageOps, and ConfigOps for full bidirectional
conversion between IR and OpenAI Chat Completions API format.
"""

import logging
from collections.abc import Mapping
from typing import Any, cast

from llm_rosetta.ir.model import (
    TextPart,
    is_citation_part,
    is_reasoning_part,
    is_refusal_part,
    is_text_part,
    is_tool_call_part,
)
from llm_rosetta.ir.model.request import IRRequest
from llm_rosetta.ir.model.response import IRResponse, UsageInfo
from llm_rosetta.ir.model.stream import (
    CitationDeltaEvent,
    ContentBlockEndEvent,
    ContentBlockStartEvent,
    FinishEvent,
    IRStreamEvent,
    ReasoningDeltaEvent,
    StreamEndEvent,
    StreamStartEvent,
    RefusalDeltaEvent,
    TextDeltaEvent,
    ToolCallDeltaEvent,
    ToolCallStartEvent,
    UsageEvent,
)
from ....ir.passes.tool_names import STRICT_TOOL_NAME_PATTERN
from ...base import BaseConverter
from ...base.errors import require_representable_finish_reason
from ...base.helpers.stream import stream_opened_client_call
from llm_rosetta.conversion_warnings import report_loss
from ...base.tools.ops import report_intrinsic_dropped
from ...base.helpers.citations import (
    citation_warning_sink,
    report_dropped_citation,
)
from ...base.helpers.extensions import wire_extensions
from ...base.helpers.opaque import set_google_thought_signature
from llm_rosetta.ir.context import ConversionContext, StreamContext
from llm_rosetta.ir.tools.intrinsic import intrinsic_kind_of
from ...base.tools import (
    sanitize_tool_call_id,
)
from ._constants import OPENAI_CHAT_REASON_FROM_PROVIDER, OPENAI_CHAT_REASON_TO_PROVIDER
from .config_ops import ChatCompletionsConfigOps
from .content_ops import ChatCompletionsContentOps
from .message_ops import ChatCompletionsMessageOps, restore_reasoning_details
from .tool_ops import ChatCompletionsToolOps, chat_signature, write_chat_signature

logger = logging.getLogger(__name__)


def _chat_finish_reason(
    reason: str, response_id: str, metadata: Mapping[str, Any] | None
) -> str:
    """Reject terminal failures that Chat cannot express as a finish reason.

    Raises:
        UnrepresentableFinishReason: When the turn ended in an error or was
            cancelled.  The reason, response id and provider metadata ride on
            the exception, so a gateway can dump and map them without parsing
            the message.
    """
    require_representable_finish_reason(
        "Chat Completions",
        reason,
        response_id=response_id,
        provider_metadata=metadata,
    )
    return OPENAI_CHAT_REASON_TO_PROVIDER.get(reason, "stop")


def _synthetic_tool_call_id(choice_index: int, tool_call_index: int) -> str:
    """Build a stable ID when a Chat Completions stream omits one."""
    return f"call_{choice_index}_{tool_call_index}"


def _provider_tool_id_map(context: StreamContext) -> dict[Any, Any]:
    """Return the choice-and-provider-index to tool-call-ID association."""
    provider_map = context.metadata.setdefault(
        "_chat_completions_tool_ids_by_index", {}
    )
    if not isinstance(provider_map, dict):
        provider_map = {}
        context.metadata["_chat_completions_tool_ids_by_index"] = provider_map
    return provider_map


def _resolve_tool_call_delta(
    tc: dict[str, Any],
    effective_tc_id: str | None,
    context: StreamContext | None,
) -> tuple[str, str, str]:
    """Resolve the type, name and input payload of one tool-call delta.

    Providers serialise every member of the streaming tool-call union on
    each delta and set the inactive ones to null; continuation deltas null
    out ``type`` as well::

        {"index": 0, "id": null, "type": null, "function": null,
         "custom": {"input": "***"}}

    ``dict.get(key, default)`` does not help here — the keys exist, so the
    default never applies — hence the ``or`` coercion. The type is then
    recovered from whichever payload is populated, falling back to the type
    registered when the call started, so continuation deltas of a custom
    tool call are not misread as function calls and silently dropped.

    Args:
        tc: A single tool-call delta from a provider chunk.
        effective_tc_id: Resolved tool call ID, if one is known yet.
        context: Stream context holding previously registered call types.

    Returns:
        Tuple of ``(tool_type, tool_name, tool_input)``. ``tool_type`` is
        either ``"custom"`` or ``"function"``.
    """
    tc_custom = tc.get("custom") or {}
    tc_func = tc.get("function") or {}
    tc_type = tc.get("type")

    if not tc_type:
        if tc_custom:
            tc_type = "custom"
        elif tc_func:
            tc_type = "function"
        elif context is not None and effective_tc_id:
            tc_type = context.get_tool_type(effective_tc_id)

    if tc_type == "custom":
        return tc_type, tc_custom.get("name", ""), tc_custom.get("input", "")
    return "function", tc_func.get("name", ""), tc_func.get("arguments", "")


def _defer_tool_call_until_name(
    context: StreamContext,
    tool_call_id: str,
    tool_name: str,
    tool_input: str,
    signature: str | None,
) -> tuple[str, str | None] | None:
    """Buffer a fragment until the tool name arrives.

    The source writes different item types for ordinary functions and search.
    The first id/index fragment cannot yet distinguish them, so its arguments
    and signature stay buffered.  Returns ``(tool_input, signature)`` once the
    name is known, or ``None`` while the fragment stays buffered.
    """
    pending = context.metadata.setdefault("_pending_tool_arguments", {})
    signatures = context.metadata.setdefault("_pending_tool_signatures", {})
    tail = tool_input or ""
    if not tool_name:
        if signature:
            signatures[tool_call_id] = signature
        pending[tool_call_id] = pending.get(tool_call_id, "") + tail
        return None
    combined = pending.pop(tool_call_id, "") + tail
    return combined, signatures.pop(tool_call_id, None) or signature


class ChatCompletionsConverter(BaseConverter):
    """OpenAI Chat Completions API converter.

    Implements the 6 explicit conversion interfaces defined by BaseConverter,
    plus 2 stream methods for SSE chunk-level conversion.

    Uses composition of Ops classes for modular, testable conversion logic.
    """

    _RESPONSE_ID_PREFIX = "chatcmpl-"

    content_ops_class = ChatCompletionsContentOps
    tool_ops_class = ChatCompletionsToolOps
    message_ops_class = ChatCompletionsMessageOps
    config_ops_class = ChatCompletionsConfigOps
    _CONVERTER_TAG = "chat_completions"
    _PASSTHROUGH_RESTORE_KEY = "choices"
    _SUPPORTS_MULTIMODAL_TOOL_RESULT = False
    # Chat Completions has no native syntax for server-side tools: a client
    # asks for one by naming a function after the kind (see tool_ops.py).
    _SUPPORTS_NATIVE_SERVER_TOOLS = False
    # OpenAI publishes ``^[a-zA-Z0-9_-]{1,64}$`` for a function name and
    # rejects the request before the model runs when one does not match.
    _TOOL_NAME_PATTERN = STRICT_TOOL_NAME_PATTERN

    def __init__(self):
        self.content_ops = self.content_ops_class()
        self.tool_ops = self.tool_ops_class()
        self.message_ops = self.message_ops_class(self.content_ops, self.tool_ops)
        self.config_ops = self.config_ops_class()

    # ==================== Top-level Interfaces ====================

    def _do_request_to_provider(
        self,
        ir_request: IRRequest,
        *,
        context: ConversionContext,
        **kwargs: Any,
    ) -> dict[str, Any]:
        ctx = context
        result: dict[str, Any] = {"model": ir_request["model"]}

        # 1. System instruction → system message (structured content array)
        # Outputs content as an array of text parts to preserve block
        # boundaries (e.g. for cache_hint).  Consumers that need a plain
        # string should use the flatten_system_content() post-IR transform.
        messages: list[dict[str, Any]] = []
        system_parts = ir_request.get("system_instruction")
        if system_parts:
            content = [
                self.content_ops.ir_text_to_p(p)
                for p in system_parts
                if is_text_part(p)
            ]
            if content:
                messages.append({"role": "system", "content": content})

        # 2. Messages — the pairing repair already ran at the converter
        # boundary, so every target sees the same repaired history.
        ir_messages = ir_request.get("messages", [])
        # Batch ids and the stripped tool config were applied at the
        # converter boundary, over the same repaired list.
        converted_msgs, msg_warnings = self.message_ops.ir_messages_to_p(
            ir_messages,
            target_provider=self._CONVERTER_TAG,
            supports_multimodal_tool_result=self._supports_multimodal_tool_result(
                context
            ),
        )
        messages.extend(converted_msgs)
        ctx.warnings.extend(msg_warnings)
        result["messages"] = messages

        # 3-5. Tools + tool_choice + tool_config
        self._apply_tool_config(ir_request, result, ctx)

        # 6. Generation config
        gen_config = ir_request.get("generation")
        if gen_config:
            gen_fields = self.config_ops.ir_generation_config_to_p(gen_config)
            result.update(gen_fields)
            if "truncation" in gen_config:
                report_loss(
                    "Chat Completions has no truncation control; ignored",
                    subject="generation.truncation",
                )

        # 7. Response format
        resp_format = ir_request.get("response_format")
        if resp_format:
            rf_fields = self.config_ops.ir_response_format_to_p(resp_format)
            result.update(rf_fields)

        # 8. Stream config
        stream = ir_request.get("stream")
        if stream:
            stream_fields = self.config_ops.ir_stream_config_to_p(stream)
            result.update(stream_fields)

        # 9. Reasoning config
        reasoning = ir_request.get("reasoning")
        if reasoning:
            rc_kwargs: dict[str, Any] = {}
            cap = ctx.options.get("reasoning_cap")
            if cap is not None:
                rc_kwargs["reasoning_cap"] = cap
            # Pass max_tokens so budget_ratio can derive a
            # default budget when the caller didn't provide one.
            mt = result.get("max_tokens") or result.get("max_completion_tokens")
            if mt is not None:
                rc_kwargs["max_tokens"] = mt
            reasoning_fields = self.config_ops.ir_reasoning_config_to_p(
                reasoning, **rc_kwargs
            )
            result.update(reasoning_fields)

        # 10. Cache config
        cache = ir_request.get("cache")
        if cache:
            cache_fields = self.config_ops.ir_cache_config_to_p(cache)
            result.update(cache_fields)

        # 10. Service tier
        service_tier = ir_request.get("service_tier")
        if service_tier:
            result["service_tier"] = service_tier

        # 11. Provider extensions (pass-through)
        result.update(wire_extensions(ir_request, self._CONVERTER_TAG))

        return result

    @staticmethod
    def _build_p_usage_to_ir(p_usage: dict[str, Any]) -> UsageInfo:
        """Build IR usage dict from OpenAI Chat usage."""
        usage_info: dict[str, Any] = {
            "prompt_tokens": p_usage.get("prompt_tokens") or 0,
            "completion_tokens": p_usage.get("completion_tokens") or 0,
            "total_tokens": p_usage.get("total_tokens") or 0,
        }
        p_prompt_details = p_usage.get("prompt_tokens_details")
        if p_prompt_details:
            # Filter None values — IR requires dict[str, int]
            cleaned = {k: v for k, v in p_prompt_details.items() if v is not None}
            if cleaned:
                usage_info["prompt_tokens_details"] = cleaned
            cached = p_prompt_details.get("cached_tokens")
            if cached is not None:
                usage_info["cache_read_tokens"] = cached
        p_completion_details = p_usage.get("completion_tokens_details")
        if p_completion_details:
            cleaned = {k: v for k, v in p_completion_details.items() if v is not None}
            if cleaned:
                usage_info["completion_tokens_details"] = cleaned
            reasoning = p_completion_details.get("reasoning_tokens")
            if reasoning is not None:
                usage_info["reasoning_tokens"] = reasoning
        # Nullable on the wire (still null in practice).  Copy it when the key
        # is present, so "absent" and "present but null" stay distinguishable.
        if "compute_units" in p_usage:
            usage_info["compute_units"] = p_usage["compute_units"]
        return cast(UsageInfo, usage_info)

    def _apply_tool_config(
        self,
        ir_request: IRRequest,
        result: dict[str, Any],
        ctx: ConversionContext,
    ) -> None:
        """Apply tools, tool_choice, and tool_config to provider request."""
        tools = ir_request.get("tools")
        if tools:
            # No sink is handed over: the entry point installed this
            # conversion's sink and its leg, and a site that names its own
            # would keep the old routing rule alive beside it.
            result["tools"] = self._get_cached_ir_tools_to_p(tools)
        tool_choice = ir_request.get("tool_choice")
        if tool_choice:
            result["tool_choice"] = self.tool_ops.ir_tool_choice_to_p(tool_choice)
        tool_config = ir_request.get("tool_config")
        if tool_config:
            tc_fields = self.tool_ops.ir_tool_config_to_p(tool_config)
            result.update(tc_fields)
            if "max_calls" in tool_config:
                report_loss(
                    "OpenAI Chat does not support max_tool_calls, ignored",
                    subject="tool_config.max_calls",
                )

    def _get_response_id_prefix(
        self, context: ConversionContext | StreamContext | None = None
    ) -> str:
        """Return the response ID prefix from context or class default."""
        if context is not None:
            prefix = context.options.get("response_id_prefix")
            if prefix is not None:
                return prefix
        return self._RESPONSE_ID_PREFIX

    def _build_ir_choice_to_p(  # noqa: C901
        self,
        choice: dict[str, Any],
        *,
        warnings: list[str] | None = None,
        response_id: str = "",
    ) -> dict[str, Any] | None:
        """Build a single OpenAI Chat choice dict from an IR choice."""
        message = choice.get("message")
        if not message:
            return None

        openai_message: dict[str, Any] = {"role": message.get("role", "assistant")}

        content_parts = message.get("content", [])
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        refusal_text: str | None = None
        annotations: list[dict[str, Any]] = []

        for part in content_parts:
            if is_text_part(part):
                text_parts.append(part["text"])
            elif is_reasoning_part(part):
                reasoning_parts.append(part.get("reasoning", ""))
            elif is_tool_call_part(part):
                # Response leg: a server call the client did not run is never
                # handed over as a client call, so a drop is simply omitted.
                call = self.tool_ops.ir_tool_call_to_p(part, leg="response")
                if call:
                    tool_calls.append(call)
            elif is_refusal_part(part):
                refusal_text = part.get("refusal", "")
            elif is_citation_part(part):
                ann = self.content_ops.ir_citation_to_p(part)
                if ann:
                    annotations.append(ann)
                else:
                    # The writer's docstring promises the caller reports a loss
                    # it cannot express (a third dialect's document citation);
                    # without this the citation left no trace anywhere.
                    report_dropped_citation(part, warnings=warnings)

        if text_parts:
            openai_message["content"] = " ".join(text_parts)
        elif not tool_calls:
            openai_message["content"] = ""

        if tool_calls:
            openai_message["tool_calls"] = tool_calls
            if not text_parts:
                openai_message["content"] = None

        openai_message["refusal"] = refusal_text

        openai_message["annotations"] = annotations

        if reasoning_parts:
            openai_message["reasoning_content"] = "\n".join(reasoning_parts)
            restore_reasoning_details(openai_message, content_parts)

        reason = choice.get("finish_reason", {}).get("reason", "stop")
        openai_choice: dict[str, Any] = {
            "index": choice.get("index", 0),
            "message": openai_message,
            "finish_reason": _chat_finish_reason(
                reason, response_id, message.get("provider_metadata")
            ),
            "logprobs": choice.get("logprobs"),
        }

        return openai_choice

    def _extract_system_and_messages(
        self, messages: list[Any]
    ) -> tuple[list[dict[str, Any]], list[TextPart] | None]:
        """Split system messages from user/assistant messages.

        Returns:
            Tuple of (non-system IR messages, system parts or None).
        """
        ir_messages: list[dict[str, Any]] = []
        system_parts: list[TextPart] | None = None
        seen_non_instruction = False
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            is_instruction = role in ("system", "developer")
            if is_instruction and not seen_non_instruction:
                # Leading system/developer → extract to system_instruction
                content = msg.get("content", "")
                parts: list[TextPart] = []
                if isinstance(content, str):
                    parts = [TextPart(type="text", text=content)]
                elif isinstance(content, list):
                    parts = [
                        TextPart(type="text", text=part["text"])
                        for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    ]
                if parts:
                    if system_parts is None:
                        system_parts = parts
                    else:
                        system_parts.extend(parts)
            elif is_instruction and seen_non_instruction:
                # Late system/developer → keep as IR system message for hoist
                ir_messages.append(self.message_ops._p_system_to_ir(msg))
            else:
                seen_non_instruction = True
                converted = self.message_ops._p_message_to_ir(msg)
                if converted:
                    ir_messages.append(converted)
        return ir_messages, system_parts

    def _do_request_from_provider(
        self,
        provider_request: dict[str, Any],
        *,
        context: ConversionContext,
        **kwargs: Any,
    ) -> dict[str, Any]:
        ir_request: dict[str, Any] = {
            "model": provider_request.get("model", ""),
            "messages": [],
        }

        # 1. Messages - separate system messages as system_instruction
        messages = provider_request.get("messages", [])
        ir_messages, system_parts = self._extract_system_and_messages(messages)
        ir_request["messages"] = ir_messages
        if system_parts:
            ir_request["system_instruction"] = system_parts

        # 2. Tools (provider→IR, uncached after #1410)
        tools = provider_request.get("tools")
        if tools:
            ir_request["tools"] = self._convert_p_tools_to_ir(tools)

        # 3. Tool choice
        tool_choice = provider_request.get("tool_choice")
        if tool_choice is not None:
            ir_request["tool_choice"] = self.tool_ops.p_tool_choice_to_ir(tool_choice)

        # 4. Tool config (parallel_tool_calls)
        parallel_tool_calls = provider_request.get("parallel_tool_calls")
        if parallel_tool_calls is not None:
            ir_request["tool_config"] = self.tool_ops.p_tool_config_to_ir(
                {"parallel_tool_calls": parallel_tool_calls}
            )

        # 5. Generation config
        gen_config = self.config_ops.p_generation_config_to_ir(provider_request)
        if gen_config:
            ir_request["generation"] = gen_config

        # 6. Response format
        resp_format = provider_request.get("response_format")
        if resp_format:
            ir_request["response_format"] = self.config_ops.p_response_format_to_ir(
                resp_format
            )

        # 7. Reasoning config
        reasoning = self.config_ops.p_reasoning_config_to_ir(provider_request)
        if reasoning:
            ir_request["reasoning"] = reasoning

        # 8. Stream config
        stream = provider_request.get("stream")
        stream_options = provider_request.get("stream_options")
        if stream is not None or stream_options:
            ir_request["stream"] = self.config_ops.p_stream_config_to_ir(
                {"stream": stream, "stream_options": stream_options}
            )

        # 9. Cache config
        cache_fields = {}
        if "prompt_cache_key" in provider_request:
            cache_fields["prompt_cache_key"] = provider_request["prompt_cache_key"]
        if "prompt_cache_retention" in provider_request:
            cache_fields["prompt_cache_retention"] = provider_request[
                "prompt_cache_retention"
            ]
        if cache_fields:
            ir_request["cache"] = self.config_ops.p_cache_config_to_ir(cache_fields)

        # 10. Service tier
        service_tier = provider_request.get("service_tier")
        if service_tier:
            ir_request["service_tier"] = service_tier

        return ir_request

    def _do_response_from_provider(
        self,
        provider_response: dict[str, Any],
        *,
        context: ConversionContext,
        **kwargs: Any,
    ) -> dict[str, Any]:

        choices = []
        for p_choice in provider_response.get("choices", []):
            message = self.message_ops._p_message_to_ir(
                p_choice.get("message", p_choice.get("delta", {}))
            )

            finish_reason_val = p_choice.get("finish_reason")
            reason = OPENAI_CHAT_REASON_FROM_PROVIDER.get(finish_reason_val, "stop")
            # Chat has no word for a refusal, so the writer marks one with the
            # words alone (``message.refusal``).  The stream reader recovers
            # the reason from the ``delta.refusal`` it accumulated — the same
            # information on the other leg — and the body reader must read it
            # back the same way, or the two legs answer one turn differently
            # (#1238).
            if isinstance(message, dict) and any(
                is_refusal_part(part) for part in message.get("content") or []
            ):
                reason = "refusal"

            choice_info: dict[str, Any] = {
                "index": p_choice.get("index", 0),
                "message": message,
                "finish_reason": {"reason": reason},
            }

            if "logprobs" in p_choice:
                choice_info["logprobs"] = p_choice["logprobs"]

            choices.append(choice_info)

        prefix = self._get_response_id_prefix(context)
        ir_response: dict[str, Any] = {
            "id": self.strip_response_id_prefix(
                provider_response.get("id", ""), prefix
            ),
            "object": "response",
            "created": provider_response.get("created", 0),
            "model": provider_response.get("model", ""),
            "choices": choices,
        }

        # Usage
        p_usage = provider_response.get("usage")
        if p_usage:
            ir_response["usage"] = self._build_p_usage_to_ir(p_usage)

        if provider_response.get("service_tier") is not None:
            ir_response["service_tier"] = provider_response["service_tier"]

        if provider_response.get("system_fingerprint") is not None:
            ir_response["system_fingerprint"] = provider_response["system_fingerprint"]

        return ir_response

    def _do_response_to_provider(
        self,
        ir_response: IRResponse,
        *,
        context: ConversionContext,
        **kwargs: Any,
    ) -> dict[str, Any]:
        prefix = self._get_response_id_prefix(context)
        provider_response: dict[str, Any] = {
            "id": self.add_response_id_prefix(ir_response.get("id", ""), prefix),
            "object": "chat.completion",
            "created": ir_response.get("created", 0),
            "model": ir_response.get("model", ""),
            "choices": [],
        }

        for choice in ir_response.get("choices", []):
            openai_choice = self._build_ir_choice_to_p(  # ty: ignore[invalid-argument-type]
                choice,  # ty: ignore[invalid-argument-type]
                warnings=citation_warning_sink(kwargs, context),
                response_id=ir_response.get("id", ""),
            )
            if openai_choice is not None:
                provider_response["choices"].append(openai_choice)

        # Usage
        ir_usage = ir_response.get("usage")
        if ir_usage:
            provider_response["usage"] = self._build_ir_usage_to_p(ir_usage)

        if "service_tier" in ir_response:
            provider_response["service_tier"] = ir_response["service_tier"]

        if "system_fingerprint" in ir_response:
            provider_response["system_fingerprint"] = ir_response["system_fingerprint"]

        return provider_response

    @staticmethod
    def _build_ir_usage_to_p(ir_usage: Mapping[str, Any]) -> dict[str, Any]:
        """Build OpenAI Chat usage dict from IR usage."""
        usage: dict[str, Any] = {
            "prompt_tokens": ir_usage.get("prompt_tokens") or 0,
            "completion_tokens": ir_usage.get("completion_tokens") or 0,
            "total_tokens": ir_usage.get("total_tokens") or 0,
        }

        if "prompt_tokens_details" in ir_usage:
            usage["prompt_tokens_details"] = ir_usage["prompt_tokens_details"]
        if "completion_tokens_details" in ir_usage:
            usage["completion_tokens_details"] = ir_usage["completion_tokens_details"]

        if "cache_read_tokens" in ir_usage:
            usage.setdefault("prompt_tokens_details", {})["cached_tokens"] = ir_usage[
                "cache_read_tokens"
            ]
        if "reasoning_tokens" in ir_usage:
            usage.setdefault("completion_tokens_details", {})["reasoning_tokens"] = (
                ir_usage["reasoning_tokens"]
            )

        # Emitted on presence, not truthiness: a null that the source carried
        # is a different fact from a key the source never had.
        if "compute_units" in ir_usage:
            usage["compute_units"] = ir_usage["compute_units"]

        return usage

    # ==================== Stream Support ====================

    # --- from_provider ---

    def stream_response_from_provider(
        self,
        chunk: dict[str, Any] | None,
        context: StreamContext | None = None,
    ) -> list[IRStreamEvent]:
        """Convert an OpenAI SSE chunk to IR stream events.

        A single chunk may produce multiple events (e.g., text delta + finish).

        When a ``context`` is provided, lifecycle events (``StreamStartEvent``,
        ``StreamEndEvent``) are emitted and cross-chunk state is tracked.
        Without a context the behaviour is identical to the previous
        implementation (backward compatible).

        Pass ``None`` as the chunk to signal EOF — this flushes any
        deferred ``StreamEndEvent`` that was held back while waiting
        for a usage chunk that never arrived.

        Args:
            chunk: OpenAI SSE chunk dict (or SDK object), or ``None``
                to signal end-of-stream.
            context: Optional stream context for stateful conversions.

        Returns:
            List of IR stream events extracted from the chunk.
        """
        if chunk is None:
            if context is not None:
                self._clear_provider_tool_index_map(context)
            if (
                context is not None
                and context._stream_end_deferred
                and not context.is_ended
            ):
                context._stream_end_deferred = False
                context.mark_ended()
                self._clear_provider_tool_index_map(context)
                return [StreamEndEvent(type="stream_end")]
            return []

        chunk = self._normalize(chunk)
        events: list[IRStreamEvent] = []

        if context is not None and not context.is_started:
            self._handle_p_stream_start_to_ir(chunk, context, events)

        # A provider can fail after committing the HTTP response. An error
        # frame has no choices, just like a trailing usage-only chunk.
        error = chunk.get("error")
        if error is not None:
            events.append(
                FinishEvent(
                    type="finish",
                    finish_reason={"reason": "error"},
                    provider_metadata={"chat_completions_error": error},
                )
            )
            if context is not None and not context.is_ended:
                context._stream_end_deferred = False
                context.mark_ended()
                self._clear_provider_tool_index_map(context)
                events.append(StreamEndEvent(type="stream_end"))
            return events

        choices = chunk.get("choices", [])
        for p_choice in choices:
            if p_choice is None:
                continue
            self._handle_p_choice_to_ir(p_choice, context, events)

        usage = chunk.get("usage")
        if usage:
            self._handle_p_usage_to_ir(usage, events, context)

        self._handle_p_stream_end_to_ir(choices, events, usage, context)

        return self.finalize_stream_finish(events, context)

    def _handle_p_stream_start_to_ir(
        self,
        chunk: dict[str, Any],
        context: StreamContext,
        events: list[IRStreamEvent],
    ) -> None:
        """Emit StreamStartEvent on the first chunk."""
        response_id = chunk.get("id")
        model = chunk.get("model")
        created = chunk.get("created")
        if response_id and model:
            prefix = self._get_response_id_prefix(context)
            context.response_id = self.strip_response_id_prefix(response_id, prefix)
            context.model = model
            if created is not None:
                context.created = created
            context.mark_started()
            start_event: StreamStartEvent = {
                "type": "stream_start",
                "response_id": response_id,
                "model": model,
            }
            if created is not None:
                start_event["created"] = created
            events.append(start_event)

    def _handle_p_choice_to_ir(
        self,
        p_choice: dict[str, Any],
        context: StreamContext | None,
        events: list[IRStreamEvent],
    ) -> None:
        """Process a single choice from an OpenAI SSE chunk."""
        choice_index = p_choice.get("index", 0)
        delta = p_choice.get("delta") or {}

        # Reasoning content delta (OpenAI o1/o3 models).  Read it before
        # ``content``: some providers put the tail of the reasoning and the
        # first answer token in the same chunk, and the reasoning belongs
        # before that text.  Emitting the text first opens a text block and
        # pushes the leftover reasoning into a new block after it (#950).
        #
        # This corrects the order *within* one chunk.  A stream whose deltas
        # keep alternating between the two fields still gets one block per
        # reasoning run, because reordering across chunks is out of scope.
        #
        # The field order here is the same canonical order the read and write
        # legs declare — [reasoning, text, call] (#1491) — and it needs no
        # warning: it orders two fields of a single chunk, which is not a
        # cross-turn loss of the kind the write leg reports.
        reasoning_content = delta.get("reasoning_content")
        if reasoning_content is not None:
            events.append(
                ReasoningDeltaEvent(
                    type="reasoning_delta",
                    reasoning=reasoning_content,
                    choice_index=choice_index,
                )
            )

        # Text delta (skip empty content from role-only chunks)
        content = delta.get("content")
        if content:
            events.append(
                TextDeltaEvent(
                    type="text_delta",
                    text=content,
                    choice_index=choice_index,
                )
            )

        # Annotations (citations) — measured live: a streamed chat response
        # carries them in ``delta.annotations``, nesting the payload under
        # ``url_citation`` exactly as the whole-message form does.
        annotations = delta.get("annotations")
        if annotations:
            for annotation in annotations:
                if isinstance(annotation, dict):
                    events.append(
                        CitationDeltaEvent(
                            type="citation_delta",
                            citation=self.content_ops.p_citation_to_ir(annotation),
                            choice_index=choice_index,
                        )
                    )

        # Tool call deltas
        tool_calls = delta.get("tool_calls")
        if tool_calls:
            self._handle_p_tool_calls_to_ir(tool_calls, choice_index, context, events)

        # Refusal delta — accumulate on context for finish-time RefusalPart
        refusal = delta.get("refusal")
        if refusal and context is not None:
            prev = context.metadata.get("_refusal_text", "")
            context.metadata["_refusal_text"] = prev + refusal

        # Finish reason
        finish_reason = p_choice.get("finish_reason")
        if finish_reason:
            self._handle_p_finish_reason_to_ir(
                finish_reason, choice_index, context, events
            )

    def _resolve_delta_tool_call_index(
        self,
        tool_calls: list[dict[str, Any]],
        position: int,
        tc_index: int | None,
        context: StreamContext | None,
    ) -> int | None:
        """Recover a missing continuation index when it is unambiguous."""
        if tc_index is not None or context is None or not context.tool_call_ids:
            return tc_index
        if context.tool_call_count > 1:
            if len(tool_calls) == context.tool_call_count:
                return position
            return None
        return context.get_tool_call_index(context.tool_call_ids[-1])

    def _resolve_known_tool_call_id(
        self,
        tc_id: str | None,
        tc_index: int | None,
        choice_index: int,
        context: StreamContext | None,
        provider_index: int | None,
    ) -> str | None:
        """Resolve a fragment's identity without guessing blindly.

        The provider's (choice, index) association is authoritative for a
        fragment that repeats only its index.  A later explicit ID cannot
        retract the identity the client was already told, so the first one
        wins and the fragment is routed with it.
        """
        effective_tc_id = tc_id
        if context is not None and provider_index is not None:
            provider_map = _provider_tool_id_map(context)
            index_key = (choice_index, provider_index)
            mapped_id = provider_map.get(index_key)
            if tc_id:
                if mapped_id is None:
                    provider_map[index_key] = tc_id
                elif mapped_id != tc_id:
                    report_loss(
                        "Conflicting Chat Completions tool IDs for "
                        f"choice_index={choice_index}, "
                        f"tool_call_index={provider_index}; keeping {mapped_id!r}",
                        warnings=context.warnings,
                        subject=mapped_id,
                    )
                    effective_tc_id = mapped_id
            else:
                effective_tc_id = mapped_id

        if not effective_tc_id and context is not None and tc_index is not None:
            effective_tc_id = context.resolve_tool_call_id_by_index(tc_index) or tc_id
        return effective_tc_id

    def _synthesize_tool_call_id(
        self,
        effective_tc_id: str | None,
        tc_index: int | None,
        choice_index: int,
        context: StreamContext | None,
        provider_index: int | None,
        *,
        has_content: bool,
    ) -> str | None:
        """Give an ID-less fragment a stable ID when its index is known."""
        if (
            effective_tc_id is not None
            or context is None
            or tc_index is None
            or not has_content
        ):
            return effective_tc_id
        effective_tc_id = _synthetic_tool_call_id(choice_index, tc_index)
        if provider_index is not None:
            # A provider that adds an ID only after the first fragment must
            # not open a second block for the same index.
            _provider_tool_id_map(context).setdefault(
                (choice_index, provider_index), effective_tc_id
            )
        return effective_tc_id

    @staticmethod
    def _accept_tool_choice(context: StreamContext, choice_index: int) -> None:
        """Record that this choice emitted an identified tool call."""
        accepted_choices = context.metadata.setdefault(
            "_chat_completions_tool_choices", set()
        )
        if not isinstance(accepted_choices, set):
            accepted_choices = set()
            context.metadata["_chat_completions_tool_choices"] = accepted_choices
        accepted_choices.add(choice_index)

    def _handle_p_tool_call_to_ir(
        self,
        tc: dict[str, Any],
        tc_index: int | None,
        choice_index: int,
        context: StreamContext | None,
        events: list[IRStreamEvent],
        *,
        provider_index: int | None,
    ) -> None:
        """Convert one Chat Completions tool-call delta into IR events.

        A provider tool index is scoped to its choice and identifies one call
        for the whole stream.  A late fragment that repeats only the index is
        resolved through the association recorded when the call started --
        registration order is not used for this, because providers may number
        their calls sparsely.  A conflicting ID for an index cannot retract
        what the client was already told, so the first identity wins and the
        fragment is routed with it.
        """
        tc_id = tc.get("id")
        effective_tc_id = self._resolve_known_tool_call_id(
            tc_id, tc_index, choice_index, context, provider_index
        )

        tc_type, tc_name, tc_input = _resolve_tool_call_delta(
            tc, effective_tc_id, context
        )
        effective_tc_id = self._synthesize_tool_call_id(
            effective_tc_id,
            tc_index,
            choice_index,
            context,
            provider_index,
            has_content=bool(tc_name or tc_input),
        )

        is_new_call = bool(effective_tc_id) and (
            context is None or context.get_tool_call_index(effective_tc_id) is None
        )
        signature = chat_signature(tc)
        if (
            is_new_call
            and context is not None
            and context.options.get("wait_for_tool_name")
        ):
            buffered = _defer_tool_call_until_name(
                context, effective_tc_id, tc_name, tc_input, signature
            )
            if buffered is None:
                return
            tc_input, signature = buffered
        if is_new_call and (tc_id or tc_name or tc_input):
            start_event_tc = ToolCallStartEvent(
                type="tool_call_start",
                tool_call_id=effective_tc_id,
                tool_name=tc_name,
                choice_index=choice_index,
            )
            if tc_type == "custom":
                start_event_tc["tool_type"] = "custom"
            if tc_index is not None:
                start_event_tc["tool_call_index"] = tc_index
            set_google_thought_signature(start_event_tc, signature)
            signature = None
            events.append(start_event_tc)
            if context is not None:
                context.register_tool_call(
                    effective_tc_id,
                    tc_name,
                    "custom" if tc_type == "custom" else "function",
                )
                self._accept_tool_choice(context, choice_index)

        if (tc_input or signature) and not effective_tc_id:
            # Nothing the client was told identifies this fragment; writing it
            # would ask the target to open a tool block with no identity.
            report_loss(
                "Dropping Chat Completions tool-call delta with unresolved "
                f"identity (choice_index={choice_index}, "
                f"tool_call_index={provider_index})",
                warnings=getattr(context, "warnings", None),
            )
        elif tc_input or signature:
            delta_event = ToolCallDeltaEvent(
                type="tool_call_delta",
                tool_call_id=effective_tc_id or "",
                arguments_delta=tc_input or "",
                choice_index=choice_index,
            )
            if tc_index is not None:
                delta_event["tool_call_index"] = tc_index
            set_google_thought_signature(delta_event, signature)
            events.append(delta_event)
            if context is not None and effective_tc_id and tc_input:
                context.append_tool_call_args(effective_tc_id, tc_input)

    def _handle_p_tool_calls_to_ir(
        self,
        tool_calls: list[dict[str, Any]],
        choice_index: int,
        context: StreamContext | None,
        events: list[IRStreamEvent],
    ) -> None:
        """Process tool call deltas from a choice."""
        for position, tc in enumerate(tool_calls):
            provider_index = tc.get("index")
            tc_index = self._resolve_delta_tool_call_index(
                tool_calls, position, provider_index, context
            )
            self._handle_p_tool_call_to_ir(
                tc,
                tc_index,
                choice_index,
                context,
                events,
                provider_index=provider_index,
            )

    def _handle_p_finish_reason_to_ir(
        self,
        finish_reason: str,
        choice_index: int,
        context: StreamContext | None,
        events: list[IRStreamEvent],
    ) -> None:
        """Emit ContentBlockEndEvent (if needed) and FinishEvent."""
        if context is not None and (
            context.is_ended or not context.mark_choice_finished(choice_index)
        ):
            return

        # Close any open content block before emitting FinishEvent.
        # OpenAI doesn't have an explicit content-block-end concept,
        # but downstream formats (e.g. Anthropic) require it.
        if context is not None and context.current_block_index >= 0:
            events.append(
                ContentBlockEndEvent(
                    type="content_block_end",
                    block_index=context.current_block_index,
                )
            )

        reason = OPENAI_CHAT_REASON_FROM_PROVIDER.get(finish_reason, "stop")
        # Whether *this choice* opened a call the client owes an answer to.
        # The provider's own word is not enough in either direction: a normal
        # stop that opened one is a tool turn, and a ``tool_calls`` reason
        # with no identified call is not.
        if context is not None:
            emitted_client_call = choice_index in context.metadata.get(
                "_chat_completions_tool_choices", set()
            )
        else:
            emitted_client_call = stream_opened_client_call(None, events, 0)
        if context is not None and reason == "tool_calls" and not emitted_client_call:
            # A provider finish reason cannot ask the client to run a tool when
            # this choice emitted no identified ToolCallStartEvent.
            reason = "stop"
        # If refusal text accumulated from streaming deltas, mark as refusal
        refusal_text = (
            context.metadata.get("_refusal_text") if context is not None else None
        )
        if refusal_text:
            reason = "refusal"

        finish: dict[str, Any] = {
            "type": "finish",
            "finish_reason": {"reason": reason},
            "choice_index": choice_index,
        }
        if refusal_text:
            finish["provider_metadata"] = {"refusal_text": refusal_text}
        events.append(finish)  # ty: ignore[invalid-argument-type]

    def _handle_p_usage_to_ir(
        self,
        usage: dict[str, Any],
        events: list[IRStreamEvent],
        context: StreamContext | None = None,
    ) -> None:
        """Emit a ``UsageEvent`` for the new part of a chunk's usage data.

        OpenAI sends ``usage`` once, on the last chunk; an OpenAI-compatible
        endpoint may repeat the running total on every chunk.  A
        ``UsageEvent`` is an increment, so with a context the event carries the
        difference against the previous chunk's usage, and a repeat that adds
        nothing emits none.
        """
        usage_info: dict[str, Any] | None = dict(self._build_p_usage_to_ir(usage))
        if context is not None:
            usage_info = context.usage_increment(usage_info)
        if usage_info is None:
            return
        events.append(
            UsageEvent(
                type="usage",
                usage=cast(UsageInfo, usage_info),
            )
        )

    def _handle_p_stream_end_to_ir(
        self,
        choices: list[dict[str, Any]],
        events: list[IRStreamEvent],
        usage: dict[str, Any] | None,
        context: StreamContext | None,
    ) -> None:
        """Emit StreamEndEvent when the stream is complete."""
        if context is None:
            return

        # Flush a deferred stream_end from the previous chunk.  This fires
        # when the finish_reason chunk had no usage and a follow-up chunk
        # arrives (e.g. a usage-only chunk, or any other trailing data).
        if context._stream_end_deferred and not context.is_ended:
            context._stream_end_deferred = False
            context.mark_ended()
            self._clear_provider_tool_index_map(context)
            events.append(StreamEndEvent(type="stream_end"))
            return

        # Guard: only treat empty choices as stream-end AFTER the stream has
        # actually started.  Some upstreams (e.g. Azure / Argo) send a
        # preflight chunk with ``choices: []`` and empty ``id``/``model``
        # before the real content begins.
        if (
            context.is_started
            and isinstance(choices, list)
            and len(choices) == 0
            and not context.is_ended
        ):
            context.mark_ended()
            self._clear_provider_tool_index_map(context)
            events.append(StreamEndEvent(type="stream_end"))

        # Also emit StreamEndEvent when we got a finish_reason and all
        # choices are done.  If usage is present on the same chunk, emit
        # immediately; otherwise defer to the next chunk / EOF sentinel
        # so that a late-arriving usage chunk can still be processed.
        if not context.is_ended and any(
            choice.get("finish_reason")
            and context.is_choice_finished(choice.get("index", 0))
            for choice in choices
        ):
            if usage:
                context.mark_ended()
                self._clear_provider_tool_index_map(context)
                events.append(StreamEndEvent(type="stream_end"))
            else:
                context._stream_end_deferred = True

    @staticmethod
    def _clear_provider_tool_index_map(context: StreamContext) -> None:
        """Discard Chat provider-index associations when this stream ends."""
        context.metadata.pop("_chat_completions_tool_ids_by_index", None)
        context.metadata.pop("_chat_completions_tool_choices", None)

    # --- to_provider ---

    def _post_process_ir_to_p(
        self,
        result: dict[str, Any] | list[dict[str, Any]],
        event: IRStreamEvent,
        context: StreamContext | None,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Inject top-level envelope fields (id, object, model, created)."""
        if (
            context is not None
            and context.is_started
            and isinstance(result, dict)
            and result
        ):
            result.setdefault(
                "id",
                self.add_response_id_prefix(
                    context.response_id, self._get_response_id_prefix(context)
                ),
            )
            result.setdefault("object", "chat.completion.chunk")
            result.setdefault("model", context.model)
            result.setdefault("created", context.created)
        return result

    def _handle_ir_stream_start_to_p(
        self, event: StreamStartEvent, context: StreamContext | None
    ) -> dict[str, Any]:
        """Handle StreamStartEvent → initial chunk with role delta.

        When context is available the role chunk is buffered so that it
        can be merged into the first content event (text delta or tool
        call start), matching the original OpenAI format where the first
        chunk carries both ``role`` and the first content delta.
        """
        prefix = self._get_response_id_prefix(context)
        chunk = {
            "id": self.add_response_id_prefix(event["response_id"], prefix),
            "object": "chat.completion.chunk",
            "model": event["model"],
            "created": event.get("created", 0),
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "refusal": None},
                    "finish_reason": None,
                }
            ],
        }
        if context is not None:
            context.response_id = event["response_id"]
            context.model = event["model"]
            context.created = event.get("created", 0)
            context.mark_started()
            # Buffer the role chunk; the first content handler will
            # merge it and emit a combined chunk.
            context.pending_response = chunk
            return {}
        return chunk

    def _handle_ir_stream_end_to_p(
        self, event: StreamEndEvent, context: StreamContext | None
    ) -> dict[str, Any]:
        """Handle StreamEndEvent → usage chunk (if buffered) or empty.

        When pending_usage was buffered by a preceding UsageEvent,
        emits a single combined choices=[]+usage chunk.  Otherwise
        returns empty to avoid a redundant empty-choices chunk.
        """
        if context is not None:
            context.mark_ended()
            self._clear_provider_tool_index_map(context)
            usage = context.pop_pending_usage()
            if usage is not None:
                return {
                    "id": context.response_id,
                    "object": "chat.completion.chunk",
                    "model": context.model,
                    "created": context.created,
                    "choices": [],
                    "usage": self._build_ir_usage_to_p(usage),
                }
            return {}
        return {
            "id": "",
            "object": "chat.completion.chunk",
            "model": "",
            "created": 0,
            "choices": [],
        }

    def _handle_ir_content_block_start_to_p(
        self, event: ContentBlockStartEvent, context: StreamContext | None
    ) -> dict[str, Any]:
        """Handle ContentBlockStartEvent → no-op for OpenAI Chat."""
        return {}

    def _handle_ir_content_block_end_to_p(
        self, event: ContentBlockEndEvent, context: StreamContext | None
    ) -> dict[str, Any]:
        """Handle ContentBlockEndEvent → no-op for OpenAI Chat."""
        return {}

    def _merge_pending_role(
        self, chunk: dict[str, Any], context: StreamContext | None
    ) -> dict[str, Any]:
        """Merge a buffered role chunk into the given content chunk.

        When stream_start buffers its role chunk in context.pending_response,
        this merges the role and envelope fields (id, model, created) into
        the first real content chunk, matching the original OpenAI format.
        """
        if context is None or context.pending_response is None:
            return chunk
        role_chunk = context.pending_response
        context.pending_response = None
        # Copy envelope fields from the role chunk.
        for key in ("id", "object", "model", "created"):
            if key in role_chunk:
                chunk[key] = role_chunk[key]
        # Merge role into the delta.
        if chunk.get("choices"):
            chunk["choices"][0].setdefault("delta", {})["role"] = "assistant"
        return chunk

    def _handle_ir_refusal_delta_to_p(
        self, event: RefusalDeltaEvent, context: StreamContext | None
    ) -> dict[str, Any]:
        """Handle RefusalDeltaEvent → a refusal delta on the choice.

        The body writer puts the words in ``message.refusal`` and the reader
        accumulates them from ``delta.refusal``; without this the stream had
        no way to carry them, so the two legs disagreed about a turn that
        said why it declined.
        """
        if not event["refusal"]:
            return {}
        return {
            "choices": [
                {
                    "index": event.get("choice_index", 0),
                    "delta": {"refusal": event["refusal"]},
                }
            ]
        }

    def _handle_ir_text_delta_to_p(
        self, event: TextDeltaEvent, context: StreamContext | None
    ) -> dict[str, Any]:
        """Handle TextDeltaEvent → content delta chunk."""
        choice_index = event.get("choice_index", 0)
        chunk = {
            "choices": [
                {
                    "index": choice_index,
                    "delta": {"content": event["text"]},
                    "finish_reason": None,
                }
            ]
        }
        return self._merge_pending_role(chunk, context)

    def _handle_ir_citation_delta_to_p(
        self, event: CitationDeltaEvent, context: StreamContext | None
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Handle CitationDeltaEvent → a delta carrying annotations.

        Measured live: this surface streams citations in
        ``choices[].delta.annotations``, the same nested payload the
        whole-message form uses.
        """
        annotation = self.content_ops.ir_citation_to_p(event["citation"])
        if not annotation:
            report_dropped_citation(
                event["citation"], warnings=getattr(context, "warnings", None)
            )
            return {}
        choice_index = event.get("choice_index", 0)
        return {
            "choices": [
                {
                    "index": choice_index,
                    "delta": {"annotations": [annotation]},
                    "finish_reason": None,
                }
            ]
        }

    def _handle_ir_reasoning_delta_to_p(
        self, event: ReasoningDeltaEvent, context: StreamContext | None
    ) -> dict[str, Any]:
        """Handle ReasoningDeltaEvent → reasoning_content delta chunk.

        An empty ``reasoning`` is relayed as ``{"reasoning_content": ""}``
        rather than skipped: upstreams send those placeholder chunks inside a
        same-format stream, and relaying them keeps the round-trip lossless
        (#247).  The Anthropic writer drops the same event for its own reason —
        see ``MessagesConverter._ir_reasoning_deltas``.
        """
        choice_index = event.get("choice_index", 0)
        return {
            "choices": [
                {
                    "index": choice_index,
                    "delta": {"reasoning_content": event["reasoning"]},
                    "finish_reason": None,
                }
            ]
        }

    def _handle_ir_tool_call_start_to_p(
        self, event: ToolCallStartEvent, context: StreamContext | None
    ) -> dict[str, Any]:
        """Handle ToolCallStartEvent → tool_calls delta with id and name.

        A provider-executed (intrinsic) call has no client shape here: writing
        it as a ``function`` would ask the client to run a tool it never
        declared, so the stream leg drops it — and everything that follows for
        the same call id, which is why the drop is recorded on the context.
        """
        choice_index = event.get("choice_index", 0)
        tool_type = event.get("tool_type", "function")
        call_id = sanitize_tool_call_id(event["tool_call_id"])

        if tool_type == "intrinsic":
            if context is not None:
                context.drop_intrinsic_call(call_id)
            # Chat has no server-tool vocabulary, so the call cannot be written
            # without asking the client to run a tool it never declared.  The
            # shared rule reports the drop (#1862).
            report_intrinsic_dropped(
                intrinsic_kind_of(event),
                getattr(context, "warnings", None),
                where="Chat Completions",
                leg="response",
            )
            logger.debug(
                "Intrinsic tool call %s has no Chat Completions form; dropped "
                "from the streamed response",
                call_id,
            )
            return {}

        if context is not None:
            context.register_tool_call(call_id, event["tool_name"], tool_type)
        # Chat counts tool calls per choice from 0, whatever position the
        # source dialect gave the call, so the writer assigns the slot itself.
        tc_index = (
            context.claim_tool_call_slot(call_id, choice_index, opening=True)
            if context is not None
            else 0
        )

        if tool_type == "custom":
            tc_entry: dict[str, Any] = {
                "index": tc_index,
                "id": call_id,
                "type": "custom",
                "custom": {
                    "name": event["tool_name"],
                    "input": "",
                },
            }
        else:
            tc_entry = {
                "index": tc_index,
                "id": call_id,
                "type": "function",
                "function": {
                    "name": event["tool_name"],
                    "arguments": "",
                },
            }

        write_chat_signature(tc_entry, event)
        chunk = {
            "choices": [
                {
                    "index": choice_index,
                    "delta": {"tool_calls": [tc_entry]},
                    "finish_reason": None,
                }
            ]
        }
        return self._merge_pending_role(chunk, context)

    def _handle_ir_tool_call_delta_to_p(
        self, event: ToolCallDeltaEvent, context: StreamContext | None
    ) -> dict[str, Any]:
        """Handle ToolCallDeltaEvent → tool_calls delta with arguments."""
        choice_index = event.get("choice_index", 0)
        call_id = sanitize_tool_call_id(event["tool_call_id"])

        if context is not None and context.is_intrinsic_call_dropped(call_id):
            return {}
        # The slot the call's start claimed; a fragment of a call that never
        # opened takes the next free slot rather than joining call 0.
        tc_index = (
            context.claim_tool_call_slot(call_id, choice_index)
            if context is not None
            else 0
        )

        if context is None:
            logger.debug(
                "tool_call_delta without context — cannot resolve tool_type for %s",
                event["tool_call_id"],
            )
        is_custom = (
            context is not None
            and context.get_tool_type(event["tool_call_id"]) == "custom"
        )
        if is_custom:
            tc_delta_entry: dict[str, Any] = {
                "index": tc_index,
                "custom": {"input": event["arguments_delta"]},
            }
        else:
            tc_delta_entry = {
                "index": tc_index,
                "function": {"arguments": event["arguments_delta"]},
            }

        write_chat_signature(tc_delta_entry, event)
        return {
            "choices": [
                {
                    "index": choice_index,
                    "delta": {"tool_calls": [tc_delta_entry]},
                    "finish_reason": None,
                }
            ]
        }

    def _handle_ir_finish_to_p(
        self, event: FinishEvent, context: StreamContext | None
    ) -> dict[str, Any]:
        """Handle FinishEvent → finish_reason chunk."""
        choice_index = event.get("choice_index", 0)
        reason = event["finish_reason"]["reason"]
        delta: dict[str, Any] = {}
        refusal_text = (event.get("provider_metadata") or {}).get("refusal_text")
        if reason == "refusal" and refusal_text:
            # Chat has no ``refusal`` finish reason: the body writer marks a
            # refusal with the words alone (``message.refusal``) and the stream
            # reader recovers the reason from the ``delta.refusal`` it
            # accumulated.  A finish that carried the words only in its
            # metadata therefore lost them, and the reason with them, whenever
            # the source dialect recorded a refusal no content block held
            # (cross-format stream property, #1314).
            delta["refusal"] = refusal_text
        return {
            "choices": [
                {
                    "index": choice_index,
                    "delta": delta,
                    "finish_reason": _chat_finish_reason(
                        reason,
                        context.response_id if context is not None else "",
                        event.get("provider_metadata"),
                    ),
                }
            ]
        }

    def _handle_ir_usage_to_p(
        self, event: UsageEvent, context: StreamContext | None
    ) -> dict[str, Any]:
        """Handle UsageEvent → buffer for StreamEndEvent merge.

        When context is provided, buffers usage in pending_usage so
        StreamEndEvent can emit a single combined chunk, preventing
        the extra empty-choices chunk that caused round-trip inflation.
        """
        usage = event["usage"]
        if context is not None:
            context.buffer_usage(usage)
            return {}
        return {
            "choices": [],
            "usage": self._build_ir_usage_to_p(usage),
        }
