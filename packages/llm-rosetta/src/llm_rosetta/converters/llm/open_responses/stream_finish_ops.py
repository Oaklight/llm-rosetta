"""IR-to-provider streaming finish assembly for Open Responses."""

import json
import time
from typing import Any, cast

from llm_rosetta.ir.model.stream import (
    FinishEvent,
    UsageEvent,
)
from llm_rosetta.ir.context import StreamContext
from .stream_context import (
    ContentPartState,
    MessageItemState,
    OpenResponsesStreamContext,
    ReasoningItemState,
)
from ._mixin_host import OpenResponsesMixinHost
from . import mcp_items, tool_search_items
from ._constants import (
    RESPONSES_FAILURE_ERROR,
    RESPONSES_REASON_TO_INCOMPLETE_REASON,
    RESPONSES_REASON_TO_STATUS,
    ResponsesEventType,
)


class OpenResponsesStreamFinishMixin(OpenResponsesMixinHost):
    """Finish, tool-done and usage handlers that close a Responses stream."""

    def _handle_ir_finish_to_p(
        self,
        event: FinishEvent,
        context: OpenResponsesStreamContext | None,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        reason = event["finish_reason"]["reason"]
        status = RESPONSES_REASON_TO_STATUS.get(reason, "completed")

        # A failed turn carries the error envelope it was given, so the
        # failure leaves with a code and message rather than a placeholder.
        provider_metadata = event.get("provider_metadata") or {}
        carried_error = provider_metadata.get("responses_error")

        # A refusal whose words arrived only on the finish event has no content
        # part yet: open one and write them, so a reader sees the words as
        # content instead of a status with nothing behind it.  The spec carries
        # a refusal as an output part, and every dialect that reads it back
        # reads it there (#1314).  When the turn already wrote the part — a
        # folded response carries one — the words are already on the wire and
        # opening a second part doubled them.
        opening: list[dict[str, Any]] = []
        refusal_text = provider_metadata.get("refusal_text")
        if (
            context is not None
            and reason == "refusal"
            and refusal_text
            and not context._refusal_part_written
        ):
            opening.extend(self._finish_refusal_opening(context, refusal_text))

        response = self._build_finish_response(
            status,
            context,
            reason,
            error=carried_error if isinstance(carried_error, dict) else None,
        )

        # Emit done events before response.completed
        results: list[dict[str, Any]] = list(opening)

        if context is not None:
            self._emit_reasoning_done_events(context, results)
            self._emit_text_done_events(context, results)
            self._emit_tool_call_done_events(context, results, reason)

        # With context: defer response.completed to StreamEndEvent
        # so that any UsageEvent arriving after FinishEvent (e.g.
        # OpenAI Chat sends usage in a separate chunk) can still be
        # merged into the response.
        if context is not None:
            context.pending_response = response
            return results

        # Without context: emit immediately (backward compatible)
        results.extend(self._terminal_events(response))
        return results

    def _finish_refusal_opening(
        self, context: OpenResponsesStreamContext, refusal_text: str
    ) -> list[dict[str, Any]]:
        """Write finish-only refusal words into a part on the wire."""
        existing = self._empty_refusal_part(context)
        if existing is not None:
            return self._fill_refusal_part(context, *existing, refusal_text)
        return self._open_refusal_part(context, refusal_text)

    @staticmethod
    def _empty_refusal_part(
        context: OpenResponsesStreamContext,
    ) -> tuple[MessageItemState, ContentPartState] | None:
        for msg_item in reversed(context._message_items):
            for msg_part in reversed(msg_item.parts):
                if (
                    msg_part.part_type == "refusal"
                    and not msg_part.accumulated
                    and not msg_part.done_emitted
                ):
                    return msg_item, msg_part
        return None

    def _fill_refusal_part(
        self,
        context: OpenResponsesStreamContext,
        msg_item: MessageItemState,
        msg_part: ContentPartState,
        refusal_text: str,
    ) -> list[dict[str, Any]]:
        msg_part.accumulated = refusal_text
        context._refusal_part_written = True
        events: list[dict[str, Any]] = [
            {
                "type": ResponsesEventType.REFUSAL_DELTA,
                "item_id": msg_item.item_id,
                "output_index": msg_item.output_index,
                "content_index": msg_part.content_index,
                "delta": refusal_text,
            }
        ]
        events.extend(self._content_part_done_events(msg_item, msg_part))
        return events

    def _open_refusal_part(
        self, context: OpenResponsesStreamContext, refusal_text: str
    ) -> list[dict[str, Any]]:
        block_index = context.next_block_index()
        produced_events = [
            self._handle_ir_content_block_start_to_p(
                cast(
                    Any,
                    {
                        "type": "content_block_start",
                        "block_index": block_index,
                        "block_type": "refusal",
                    },
                ),
                context,
            ),
            self._handle_ir_refusal_delta_to_p(
                cast(Any, {"type": "refusal_delta", "refusal": refusal_text}),
                context,
            ),
            self._handle_ir_content_block_end_to_p(
                cast(
                    Any,
                    {"type": "content_block_end", "block_index": block_index},
                ),
                context,
            ),
        ]
        events: list[dict[str, Any]] = []
        for produced in produced_events:
            items = produced if isinstance(produced, list) else [produced]
            events.extend(item for item in items if item)
        return events

    def _build_finish_response(
        self,
        status: str,
        context: OpenResponsesStreamContext | None,
        finish_reason: str = "length",
        error: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build the response dict for a FinishEvent."""
        output = self._collect_finish_output(context, finish_reason)
        response: dict[str, Any] = {"status": status, "output": output}

        # Populate id, object, model, created_at from context so clients can
        # parse the completed response envelope.
        if context is not None:
            response["id"] = self.add_response_id_prefix(
                context.response_id, self._get_response_id_prefix(context)
            )
            response["object"] = "response"
            response["model"] = context.model
            response["created_at"] = context.created or int(time.time())

        # Set completed_at timestamp for completed responses.
        if status == "completed":
            response["completed_at"] = self._completion_timestamp()
        else:
            response["completed_at"] = None

        if status == "incomplete":
            incomplete_reason = RESPONSES_REASON_TO_INCOMPLETE_REASON.get(
                finish_reason, "max_output_tokens"
            )
            response["incomplete_details"] = {"reason": incomplete_reason}

        if status == "failed":
            response["error"] = error or RESPONSES_FAILURE_ERROR

        # Merge pending usage from context if available
        if context is not None and context.pending_usage is not None:
            response["usage"] = self._build_finish_usage(context.pending_usage)

        # Preserve mode: inject echo fields into the response.completed payload
        if context is not None and context.metadata_mode == "preserve":
            self._apply_finish_echo(response, context)

        return response

    def _collect_finish_output(
        self, context: OpenResponsesStreamContext | None, reason: str = ""
    ) -> list[dict[str, Any]]:
        """Collect text and tool call output items from stream context."""
        output: list[dict[str, Any]] = []
        if context is None:
            return output

        # (output_index, item) so the array can be restored to emission
        # order below — a reasoning item has to stay immediately before
        # the tool call it produced, which front-loading would break
        # once a turn holds more than one.
        entries: list[tuple[int, dict[str, Any]]] = []

        for item in context._reasoning_items:
            reasoning_item: dict[str, Any] = {
                "id": item.item_id,
                "type": "reasoning",
                "summary": [
                    {
                        "type": "summary_text",
                        "text": item.accumulated_text,
                    }
                ],
                "status": "completed",
            }
            if item.encrypted_content:
                reasoning_item["encrypted_content"] = item.encrypted_content
            entries.append((item.output_index, reasoning_item))

        for item in context._message_items:
            msg_item = self._finish_message_item(item, context)
            if msg_item is not None:
                entries.append((item.output_index, msg_item))

        for call_id in context.tool_call_ids:
            tool_name = context.get_tool_name(call_id)
            arguments = context._tool_call_args.get(call_id, "")
            tc_item_id = context.get_tool_call_item_id(call_id) or call_id
            tool_type = context.get_tool_type(call_id)
            tc_index = context._tool_call_output_indices.get(call_id, -1)

            if tool_type == "intrinsic":
                intrinsic_item = self._build_stream_intrinsic_item(
                    context,
                    call_id=call_id,
                    item_id=tc_item_id,
                    kind=self._stream_intrinsic_kind(context, call_id),
                    arguments=arguments,
                    status="completed",
                )
                if intrinsic_item is not None:
                    entries.append((tc_index, intrinsic_item))
            elif tool_type == "custom":
                entries.append(
                    (
                        tc_index,
                        self._build_stream_custom_tool_call_item(
                            context,
                            item_id=tc_item_id,
                            call_id=call_id,
                            tool_name=tool_name,
                            input_str=arguments,
                            status=self._call_status(context, call_id, reason),
                        ),
                    )
                )
            elif tool_type == "mcp":
                entries.append(
                    (
                        tc_index,
                        self._build_stream_mcp_call_item(
                            context,
                            item_id=tc_item_id,
                            call_id=call_id,
                            tool_name=tool_name,
                            arguments=arguments,
                        ),
                    )
                )
            else:
                entries.append(
                    (
                        tc_index,
                        self._build_stream_function_call_item(
                            context,
                            item_id=tc_item_id,
                            call_id=call_id,
                            tool_name=tool_name,
                            arguments=arguments,
                            status=self._call_status(context, call_id, reason),
                        ),
                    )
                )

        # Server results are whole items, announced once with no delta to
        # follow; they carry their own index.
        entries.extend(context._result_items)
        entries.extend(context._passthrough_items.items())

        # Only reorder when every item knows its index; otherwise keep the
        # historical reasoning → message → tool-calls order.  sort() is
        # stable, so ties stay as appended.
        if all(index >= 0 for index, _ in entries):
            entries.sort(key=lambda entry: entry[0])
        output.extend(item for _, item in entries)
        return output

    @staticmethod
    def _finish_message_item(
        item: MessageItemState, context: OpenResponsesStreamContext
    ) -> dict[str, Any] | None:
        """Build one message item for the completed response.

        A message item is the text it accumulated plus, when the turn carried
        one, its refusal: the item's own ``output_item.done`` announces both,
        so the completed payload must not be the one place a refusal
        disappears.

        Args:
            item: Message item state the stream accumulated.
            context: The stream context, for the preserve-mode shape.

        Returns:
            The item, or ``None`` when it holds no content at all.
        """
        if not item.parts:
            return None
        parts: list[dict[str, Any]] = []
        for part in item.parts:
            if part.part_type == "refusal":
                parts.append({"type": "refusal", "refusal": part.accumulated})
            else:
                parts.append({"type": "output_text", "text": part.accumulated})
        msg_item: dict[str, Any] = {
            "id": item.item_id,
            "type": "message",
            "role": "assistant",
            "content": parts,
        }
        if item.phase:
            msg_item["phase"] = item.phase
        if context.metadata_mode == "preserve":
            msg_item["status"] = "completed"
            for part in msg_item["content"]:
                part.setdefault("annotations", [])
                part.setdefault("logprobs", [])
        return msg_item

    @staticmethod
    def _call_status(
        context: OpenResponsesStreamContext, call_id: str, reason: str
    ) -> str:
        """The status a call's item carries, from what the turn did (#1862).

        Measured against the real API (2026-11-30): a call whose arguments
        finished is ``completed``; a turn cut off by the output budget leaves
        the call it was writing ``incomplete``, with its partial arguments.
        ``in_progress`` is the ``output_item.added`` frame's, and ``failed`` is
        an ``mcp_call``'s once its result is an error.
        """
        if (
            reason == "length"
            and context.tool_call_ids
            and context.tool_call_ids[-1] == call_id
        ):
            return "incomplete"
        return "completed"

    @staticmethod
    def _build_stream_function_call_item(
        context: OpenResponsesStreamContext | None,
        *,
        item_id: str,
        call_id: str,
        tool_name: str,
        arguments: str,
        status: str,
    ) -> dict[str, Any]:
        """Write a function call, restoring a client search to its native item.

        Shared by the three points that emit one — ``output_item.added``,
        ``output_item.done``, and the ``response.completed`` output list —
        so they cannot drift apart.  Re-attaches the tool's namespace when
        it was flattened out of a namespace container on the request leg.
        """
        if context is not None and context.get_tool_type(call_id) == "tool_search":
            return tool_search_items.client_search_call(
                item_id, call_id, arguments, status
            )
        item: dict[str, Any] = {
            "id": item_id,
            "type": "function_call",
            "call_id": call_id,
            "name": tool_name,
            "arguments": arguments,
            "status": status,
        }
        if context is not None:
            namespace = context._tool_call_groups.get(call_id)
            if namespace:
                item["namespace"] = namespace
            # ``caller`` and ``async`` ride the call when the turn carried
            # them (measured 2026-11-30: accepted on input, returned on some
            # items); a call without them writes neither.
            metadata = context.get_tool_call_provider_metadata(call_id) or {}
            caller = metadata.get("responses_caller")
            if isinstance(caller, dict):
                item["caller"] = dict(caller)
            asynchronous = metadata.get("responses_async")
            if isinstance(asynchronous, bool):
                item["async"] = asynchronous
        return item

    @staticmethod
    def _build_stream_custom_tool_call_item(
        context: OpenResponsesStreamContext | None,
        *,
        item_id: str,
        call_id: str,
        tool_name: str,
        input_str: str,
        status: str,
    ) -> dict[str, Any]:
        """Build a streamed ``custom_tool_call`` item.

        The custom-tool counterpart of
        :meth:`_build_stream_function_call_item`, shared by the same three
        emit points and carrying the namespace for the same reason.
        """
        item: dict[str, Any] = {
            "id": item_id,
            "type": "custom_tool_call",
            "call_id": call_id,
            "name": tool_name,
            "input": input_str,
            "status": status,
        }
        if context is not None:
            namespace = context._tool_call_groups.get(call_id)
            if namespace:
                item["namespace"] = namespace
        return item

    def _build_stream_mcp_call_item(
        self,
        context: OpenResponsesStreamContext | None,
        *,
        item_id: str,
        call_id: str,
        tool_name: str,
        arguments: str,
    ) -> dict[str, Any]:
        """Build a streamed ``mcp_call`` item with the result it has.

        A call the provider ran carries its own ``output`` or ``error``; the
        API announces it on the call rather than as a result item (measured
        2026-11-30).  The status and the result come from what the reader
        recorded for the call; a call with no result yet stays in progress.
        """
        item = mcp_items.mcp_call_item(
            item_id,
            context._tool_call_groups.get(call_id, "") if context is not None else "",
            tool_name,
            arguments,
        )
        result = context._mcp_call_results.get(call_id) if context is not None else None
        if isinstance(result, dict):
            mcp_items.merge_call_result(
                item,
                {
                    "type": "tool_result",
                    "tool_call_id": call_id,
                    "result": result.get("result"),
                    "is_error": bool(result.get("is_error")),
                    "tool_type": "mcp",
                },
            )
        return item

    def _build_stream_intrinsic_item(
        self,
        context: OpenResponsesStreamContext | None,
        *,
        call_id: str,
        item_id: str,
        kind: str,
        arguments: str,
        status: str,
    ) -> dict[str, Any] | None:
        """Rebuild a streamed server item from the accumulated payload.

        The counterpart of :meth:`_build_stream_function_call_item` for a
        provider-executed call: it restores the provider's own item type
        (``web_search_call`` / ``code_interpreter_call``, …) with the payload
        the reader moved through a ``ToolCallDeltaEvent``.  ``None`` when the
        kind cannot be rendered as a server item.
        """
        fields: dict[str, Any] = {}
        if arguments:
            try:
                parsed = json.loads(arguments)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                fields = parsed
        return self.tool_ops.stream_intrinsic_item(kind, item_id, fields, status=status)

    @staticmethod
    def _stream_intrinsic_kind(context: StreamContext | None, call_id: str) -> str:
        """Read the intrinsic kind the start event registered, if any.

        The kind is recorded on the context when the start event registers the
        call, so the done and completed items restore it without re-deriving
        it from the tool name.  ``""`` means the kind was never registered,
        which those writers treat as an unrenderable kind.
        """
        if context is None:
            return ""
        return context.get_tool_call_intrinsic_kind(call_id)

    @staticmethod
    def _build_finish_usage(pending_usage: dict[str, Any]) -> dict[str, Any]:
        """Build usage dict for the finish response from pending IR usage."""
        usage: dict[str, Any] = {
            "input_tokens": pending_usage.get("prompt_tokens") or 0,
            "output_tokens": pending_usage.get("completion_tokens") or 0,
            "total_tokens": pending_usage.get("total_tokens") or 0,
        }
        cache_read = pending_usage.get("cache_read_tokens")
        usage["input_tokens_details"] = {
            "cached_tokens": cache_read if cache_read is not None else 0
        }
        reasoning = pending_usage.get("reasoning_tokens")
        usage["output_tokens_details"] = {
            "reasoning_tokens": reasoning if reasoning is not None else 0
        }
        # The body and stream terminals are written here, so this is where the
        # field survives a non-stream round trip.
        if "compute_units" in pending_usage:
            usage["compute_units"] = pending_usage["compute_units"]
        return usage

    def _apply_finish_echo(
        self, response: dict[str, Any], context: OpenResponsesStreamContext
    ) -> None:
        """Inject preserve-mode echo fields into the finish response."""
        echo = context.get_echo_fields()
        core_keys = {
            "id",
            "object",
            "created_at",
            "model",
            "output",
            "status",
            "usage",
        }
        for k, v in self._get_required_defaults(context).items():
            if k not in core_keys and k not in response:
                response[k] = v
        for k, v in echo.items():
            if k not in core_keys:
                response[k] = v

    def _emit_reasoning_done_events(
        self,
        context: OpenResponsesStreamContext,
        results: list[dict[str, Any]],
        *,
        keep_open: str = "",
    ) -> None:
        """Emit done events for every reasoning item not yet closed."""
        for item in context._reasoning_items:
            if item.output_item_done_emitted or item.item_id == keep_open:
                continue
            results.extend(self._close_reasoning_item_events(item))

    @staticmethod
    def _close_reasoning_item_events(
        item: ReasoningItemState,
    ) -> list[dict[str, Any]]:
        """Emit the events that end one reasoning item, once."""
        item.output_item_done_emitted = True
        accumulated = item.accumulated_text
        reasoning_item: dict[str, Any] = {
            "id": item.item_id,
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": accumulated}],
            "status": "completed",
        }
        if item.encrypted_content:
            reasoning_item["encrypted_content"] = item.encrypted_content
        return [
            {
                "type": ResponsesEventType.REASONING_SUMMARY_TEXT_DONE,
                "item_id": item.item_id,
                "output_index": item.output_index,
                "summary_index": 0,
                "text": accumulated,
            },
            {
                "type": ResponsesEventType.REASONING_SUMMARY_PART_DONE,
                "item_id": item.item_id,
                "output_index": item.output_index,
                "summary_index": 0,
                "part": {"type": "summary_text", "text": accumulated},
            },
            {
                "type": ResponsesEventType.OUTPUT_ITEM_DONE,
                "output_index": item.output_index,
                "item": reasoning_item,
            },
        ]

    def _emit_text_done_events(
        self,
        context: OpenResponsesStreamContext,
        results: list[dict[str, Any]],
    ) -> None:
        """Emit done events for every message item not yet closed."""
        for item in context._message_items:
            if not item.output_item_done_emitted:
                results.extend(self._close_message_item_events(item))

    def _close_message_item_events(
        self, item: MessageItemState
    ) -> list[dict[str, Any]]:
        """Emit the events that end one message item.

        A turn's items close one at a time: the item that was being written
        when the next one opened is closed at that split, and whatever is
        still open is closed by the terminal flush.  Both go through here so
        an item cannot be closed twice or left open.

        Args:
            item: Message item state to close.

        Returns:
            The ``*.done`` and ``output_item.done`` events for the item.
        """
        results: list[dict[str, Any]] = []
        # Close every part not already closed by its ContentBlockEndEvent.
        for part in item.parts:
            if not part.done_emitted:
                results.extend(self._content_part_done_events(item, part))
        item.output_item_done_emitted = True
        results.append(
            {
                "type": ResponsesEventType.OUTPUT_ITEM_DONE,
                "output_index": item.output_index,
                "item": self._message_item_done_payload(item),
            }
        )
        return results

    @staticmethod
    def _message_item_done_payload(item: MessageItemState) -> dict[str, Any]:
        """Build the message item an ``output_item.done`` event carries.

        Args:
            item: Message item state being closed.

        Returns:
            The completed item, with its own id, phase and parts.
        """
        content: list[dict[str, Any]] = []
        for part in item.parts:
            if part.part_type == "refusal":
                content.append({"type": "refusal", "refusal": part.accumulated})
            else:
                content.append(
                    {
                        "type": "output_text",
                        "text": part.accumulated,
                        "annotations": [],
                        "logprobs": [],
                    }
                )
        payload: dict[str, Any] = {
            "id": item.item_id,
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": content,
        }
        if item.phase:
            payload["phase"] = item.phase
        return payload

    def _emit_tool_call_done_events(
        self,
        context: OpenResponsesStreamContext,
        results: list[dict[str, Any]],
        reason: str = "",
    ) -> None:
        """Emit done events for every tool call not already closed."""
        for tc_idx, call_id in enumerate(context.tool_call_ids):
            if call_id in context._closed_tool_calls:
                continue
            results.extend(
                self._tool_call_done_events(context, call_id, tc_idx, reason)
            )

    def _close_tool_call_events(
        self, context: OpenResponsesStreamContext, call_id: str
    ) -> list[dict[str, Any]]:
        """Close one call at its content block's end.

        Only a call whose wire item is complete when its arguments end closes
        here, including a client-executed ``tool_search_call``. A provider-run
        call (``mcp_call``, an intrinsic server item) reports its result after
        the argument block, so its done pair still comes from the finish
        flush, where the result is known.
        """
        if call_id in context._closed_tool_calls:
            return []
        if context.get_tool_type(call_id) not in ("function", "custom", "tool_search"):
            return []
        tc_idx = (
            context.tool_call_ids.index(call_id)
            if call_id in context.tool_call_ids
            else 0
        )
        return self._tool_call_done_events(context, call_id, tc_idx, "")

    def _tool_call_done_events(
        self,
        context: OpenResponsesStreamContext,
        call_id: str,
        tc_idx: int,
        reason: str,
    ) -> list[dict[str, Any]]:
        """The done frames for one call, and the call is closed by them."""
        tool_name = context.get_tool_name(call_id)
        arguments = context._tool_call_args.get(call_id, "")
        item_id = context.get_tool_call_item_id(call_id) or call_id
        output_index = context._tool_call_output_indices.get(call_id, tc_idx)
        tool_type = context.get_tool_type(call_id)
        results: list[dict[str, Any]] = []

        if tool_type == "intrinsic":
            # A server item has no ``*_arguments.done`` event; the item
            # itself carries the payload, so only the output_item.done is
            # emitted.
            intrinsic_item = self._build_stream_intrinsic_item(
                context,
                call_id=call_id,
                item_id=item_id,
                kind=self._stream_intrinsic_kind(context, call_id),
                arguments=arguments,
                status="completed",
            )
            if intrinsic_item is None:
                return []
            results.append(
                {
                    "type": ResponsesEventType.OUTPUT_ITEM_DONE,
                    "output_index": output_index,
                    "item": intrinsic_item,
                }
            )
        elif tool_type == "mcp":
            # The API sends the arguments pair, then the call's own
            # completed/failed, then the done item carrying its result
            # (measured 2026-11-30).
            item = self._build_stream_mcp_call_item(
                context,
                item_id=item_id,
                call_id=call_id,
                tool_name=tool_name,
                arguments=arguments,
            )
            results.append(
                {
                    "type": ResponsesEventType.MCP_CALL_ARGS_DONE,
                    "item_id": item_id,
                    "output_index": output_index,
                    "arguments": arguments,
                }
            )
            failed = item.get("status") == "failed"
            results.append(
                {
                    "type": (
                        ResponsesEventType.MCP_CALL_FAILED
                        if failed
                        else ResponsesEventType.MCP_CALL_COMPLETED
                    ),
                    "item_id": item_id,
                    "output_index": output_index,
                }
            )
            results.append(
                {
                    "type": ResponsesEventType.OUTPUT_ITEM_DONE,
                    "output_index": output_index,
                    "item": item,
                }
            )
        elif tool_type == "custom":
            # response.custom_tool_call_input.done
            results.append(
                {
                    "type": ResponsesEventType.CUSTOM_TOOL_CALL_INPUT_DONE,
                    "item_id": item_id,
                    "output_index": output_index,
                    "input": arguments,
                }
            )

            # response.output_item.done for the custom_tool_call
            results.append(
                {
                    "type": ResponsesEventType.OUTPUT_ITEM_DONE,
                    "output_index": output_index,
                    "item": self._build_stream_custom_tool_call_item(
                        context,
                        item_id=item_id,
                        call_id=call_id,
                        tool_name=tool_name,
                        input_str=arguments,
                        status=self._call_status(context, call_id, reason),
                    ),
                }
            )
        else:
            if tool_type != "tool_search":
                results.append(
                    {
                        "type": ResponsesEventType.FUNCTION_CALL_ARGS_DONE,
                        "item_id": item_id,
                        "output_index": output_index,
                        "arguments": arguments,
                    }
                )

            # response.output_item.done for the function_call
            results.append(
                {
                    "type": ResponsesEventType.OUTPUT_ITEM_DONE,
                    "output_index": output_index,
                    "item": self._build_stream_function_call_item(
                        context,
                        item_id=item_id,
                        call_id=call_id,
                        tool_name=tool_name,
                        arguments=arguments,
                        status=self._call_status(context, call_id, reason),
                    ),
                }
            )
        context._closed_tool_calls.add(call_id)
        return results

    def _handle_ir_usage_to_p(
        self,
        event: UsageEvent,
        context: StreamContext | None,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        usage = event["usage"]

        # With context: store usage for later merging, avoid duplicate
        # response.completed
        if context is not None:
            context.buffer_usage(usage)
            return {}

        # Without context: preserve backward-compatible behavior
        output_usage: dict[str, Any] = {
            "input_tokens": usage.get("prompt_tokens") or 0,
            "output_tokens": usage.get("completion_tokens") or 0,
            "total_tokens": usage.get("total_tokens") or 0,
        }
        if "compute_units" in usage:
            output_usage["compute_units"] = usage["compute_units"]
        resp: dict[str, Any] = {
            "status": "completed",
            "output": [],
            "usage": output_usage,
        }
        terminal = self._terminal_events(resp)
        return terminal[0] if len(terminal) == 1 else terminal
