"""
LLM-Rosetta - OpenAI Responses Message Operations

OpenAI Responses API message conversion operations.
Handles bidirectional conversion of input items (user/system/developer messages)
and output items (assistant messages, function calls, reasoning, etc.).

Note: Responses API uses a flat list of items instead of nested messages.
Input items include messages, function_call_output, etc.
Output items include messages, function_call, reasoning, etc.

This layer calls content_ops and tool_ops for part-level conversions.
"""

from collections.abc import Sequence
from typing import Any, cast

from llm_rosetta.ir.model import (
    ContentPart,
    is_approval_request_part,
    is_approval_response_part,
    is_citation_part,
    is_mcp_listing_part,
    IRInputItem,
    Message,
    TextPart,
    is_extension_item,
    is_file_part,
    is_image_part,
    is_message,
    is_reasoning_part,
    is_refusal_part,
    is_text_part,
    is_tool_call_part,
    is_tool_result_part,
)
from llm_rosetta.ir.model.messages import MessageMetadata
from llm_rosetta.ir.model.passthrough import ProviderPassthroughItem
from ...base import BaseMessageOps
from ...base.helpers.citations import report_dropped_citation
from llm_rosetta.conversion_warnings import DOWNGRADED, DROPPED, report_loss
from ...base.tools import sanitize_tool_call_id
from llm_rosetta.ir.tools.batch import assign_tool_batch_ids
from llm_rosetta.ir.tools.intrinsic import history_native_calls
from . import mcp_items
from .content_ops import OpenResponsesContentOps
from .tool_ops import OpenResponsesToolOps


def report_dropped_reasoning(warnings: list[str]) -> None:
    """Record a reasoning part the request cannot replay.

    A Responses reasoning item is replayed only through its id; a part
    converted from another dialect has none, so the writer cannot emit it.
    The drop is recorded rather than silent: the history the client sends
    back is not the history it recorded, and only the warning says so.
    """
    report_loss(
        "Reasoning part dropped: it carries no Responses reasoning id, so the "
        "item cannot be replayed",
        code=DROPPED,
        subject="reasoning",
        warnings=warnings,
    )


def _recorded_status(provider_metadata: dict | None) -> dict[str, Any]:
    """Return the ``status`` an item carries, and only when the source had one.

    The reader records an item's own ``status`` in ``provider_metadata``.  A
    default here would put a fact in the body the client never sent, and the
    next read would then see an IR that differs from the first (#1299).

    Args:
        provider_metadata: The IR item's metadata, if any.

    Returns:
        ``{"status": value}``, or an empty dict when nothing was recorded.
    """
    status = (provider_metadata or {}).get("responses_status")
    return {"status": status} if status is not None else {}


def _degraded_intrinsic_calls(ir_messages: Sequence[IRInputItem]) -> dict[str, bool]:
    """Map intrinsic call id → whether the history writer degrades it.

    Thin inversion of the shared ``history_native_calls`` decision, keyed by the
    sanitized id the writer emits.
    """
    native = history_native_calls(
        ir_messages, OpenResponsesToolOps, id_key=sanitize_tool_call_id
    )
    return {cid: not ok for cid, ok in native.items()}


class OpenResponsesMessageOps(BaseMessageOps):
    """OpenAI Responses API message conversion operations.

    Stateful: holds references to content_ops and tool_ops instances.
    Handles conversion between IR messages and Responses API flat items.
    """

    def __init__(
        self,
        content_ops: OpenResponsesContentOps,
        tool_ops: OpenResponsesToolOps,
    ):
        self.content_ops = content_ops
        self.tool_ops = tool_ops

    # ==================== IR → Provider ====================

    def ir_messages_to_p(
        self,
        ir_messages: Sequence[IRInputItem],
        **kwargs: Any,
    ) -> tuple[list[Any], list[str]]:
        """IR Messages → OpenAI Responses input items.

        Converts IR messages to a flat list of Responses API items.
        Each IR message may produce multiple items (e.g., an assistant
        message with tool calls produces a message item + function_call items).

        Args:
            ir_messages: IR message list (may contain ExtensionItems).

        Returns:
            Tuple of (converted items list, warnings list).
        """
        items: list[dict[str, Any]] = []
        warnings: list[str] = []
        # Pair each intrinsic result with the call the writer emits: the
        # decision is made once here, over the whole list, because a call and
        # its result live in different messages.
        degraded_intrinsic_calls = _degraded_intrinsic_calls(ir_messages)

        for item in ir_messages:
            passthrough_warnings = self._restore_provider_passthrough_item(
                item,
                items,
                target_provider=kwargs.get("target_provider", ""),
            )
            if passthrough_warnings is not None:
                warnings.extend(passthrough_warnings)
                continue
            if is_message(item):
                converted, msg_warnings = self._ir_message_to_p(
                    cast(Message, item),
                    degraded_intrinsic_calls=degraded_intrinsic_calls,
                )
                warnings.extend(msg_warnings)
                if isinstance(converted, list):
                    items.extend(converted)
                elif converted is not None:
                    items.append(converted)
            elif is_extension_item(item):
                ext_warnings = self._handle_extension_item(
                    cast(dict[str, Any], item), items
                )
                warnings.extend(ext_warnings)

        return items, warnings

    def _ir_message_to_p(
        self,
        message: Message,
        *,
        degraded_intrinsic_calls: dict[str, bool],
    ) -> tuple[Any, list[str]]:
        """Convert a single IR message to Responses API items.

        Args:
            message: IR message dict.
            degraded_intrinsic_calls: Intrinsic call id → whether the history
                leg writes the call as a client ``function_call``, so a result
                can pair with it.

        Returns:
            Tuple of (converted items list, warnings).
        """
        role = message.get("role")
        content = message.get("content", [])
        warnings: list[str] = []

        metadata = message.get("metadata")
        provider_metadata = message.get("provider_metadata")
        if role in ("system", "user", "developer"):
            return self._ir_input_message_to_p(
                role,
                content,
                warnings,
                provider_metadata=provider_metadata,
                degraded_intrinsic_calls=degraded_intrinsic_calls,
            )
        elif role == "assistant":
            return self._ir_assistant_to_p(
                content,
                warnings,
                metadata=metadata,
                provider_metadata=message.get("provider_metadata"),
                degraded_intrinsic_calls=degraded_intrinsic_calls,
            )
        elif role == "tool":
            return self._ir_tool_messages_to_p(
                content, warnings, degraded_intrinsic_calls=degraded_intrinsic_calls
            )

        return [], warnings

    def _ir_input_message_to_p(
        self,
        role: str,
        content: list,
        warnings: list[str],
        *,
        provider_metadata: dict | None = None,
        degraded_intrinsic_calls: dict[str, bool],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Convert IR system/user/developer message to Responses API items.

        Content parts are converted to input_text/input_image/input_file.
        Tool calls and tool results are extracted as separate items.
        """
        content_parts: list[dict[str, Any]] = []
        extra_items: list[dict[str, Any]] = []

        for part in content:
            if is_text_part(part):
                content_parts.append(
                    self.content_ops.ir_text_to_p(part, context="input")
                )
            elif is_image_part(part):
                content_parts.append(self.content_ops.ir_image_to_p(part))
            elif is_file_part(part):
                content_parts.append(self.content_ops.ir_file_to_p(part))
            elif is_tool_call_part(part):
                # Tool calls become separate function_call items
                call_item = self.tool_ops.ir_tool_call_to_p(part, for_history=True)
                if call_item:
                    extra_items.append(call_item)
            elif is_tool_result_part(part):
                # Tool results become separate function_call_output items.
                # An intrinsic result is paired with the call the writer emits:
                # a native server call yields {} — no input item pairs with it.
                item = self.tool_ops.ir_tool_result_to_p(
                    part,
                    warnings=warnings,
                    for_history=True,
                    degraded_intrinsic_calls=degraded_intrinsic_calls,
                )
                if item:
                    extra_items.append(item)
            elif is_reasoning_part(part):
                reasoning_item = self.content_ops.ir_reasoning_to_p(part)
                if reasoning_item is None:
                    report_dropped_reasoning(warnings)
                else:
                    extra_items.append(reasoning_item)
            elif is_approval_response_part(part):
                extra_items.append(mcp_items.approval_response_to_p(part))
            else:
                report_loss(
                    f"Unsupported content part type in {role} message: {part.get('type')}",
                    subject=str(part.get("type", "")),
                    warnings=warnings,
                )

        result_items: list[dict[str, Any]] = []

        # Add message item if there are content parts
        if content_parts:
            result_items.append(
                {
                    "type": "message",
                    "role": role,
                    "content": content_parts,
                    **_recorded_status(provider_metadata),
                }
            )

        # Add extra items (tool calls, tool results, reasoning)
        result_items.extend(extra_items)

        return result_items, warnings

    def _ir_assistant_to_p(
        self,
        content: list,
        warnings: list[str],
        *,
        metadata: MessageMetadata | None = None,
        provider_metadata: dict | None = None,
        degraded_intrinsic_calls: dict[str, bool],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Convert IR assistant message to Responses API items.

        Each part becomes the item it names, **in the order the parts hold**.
        A multi-step turn interleaves reasoning, text and tool calls, and that
        order is what ties a reasoning item to the call it explains; bucketing
        the parts by kind and emitting reasoning, then the message, then the
        calls rewrites the history the client recorded (a turn read as
        ``[text, call, reasoning, call]`` came back as ``[reasoning, text,
        call, call]``).

        Text is emitted as one message item per run: adjacent text parts share
        a message item (the dialect constrains that — a message carries a
        content array), and any other item — a call, a tool result, a reasoning
        part — closes the run, so text that follows opens a **new** message
        item at its own position.  Folding later text into the first message
        would move it ahead of the items that sat between: ``[text A, call c1,
        text B]`` came back as ``[message A+B, call c1]``.  Two message items
        are accepted by the API, so this is not a loss the dialect forces.

        Tool calls become separate function_call items and reasoning parts
        separate reasoning items. Slug-prefixed passthrough items are emitted
        verbatim, last: they are message-level metadata, not part positions.
        """
        # Emit slug-prefixed passthrough items verbatim
        passthrough_items: list[dict[str, Any]] = []
        if metadata:
            custom = metadata.get("custom", {})
            passthrough_items = custom.get("_passthrough_items", [])

        content_parts: list[dict[str, Any]] = []
        result_items: list[dict[str, Any]] = []
        message_item: dict[str, Any] | None = None

        def message() -> dict[str, Any]:
            """The message item the current run of text belongs to."""
            nonlocal message_item
            if message_item is None:
                message_item = {
                    "type": "message",
                    "role": "assistant",
                    "content": content_parts,
                    **_recorded_status(provider_metadata),
                }
                # Restore phase from provider_metadata
                if provider_metadata:
                    phase = provider_metadata.get("responses_phase")
                    if phase:
                        message_item["phase"] = phase
                result_items.append(message_item)
            return message_item

        def close_message() -> None:
            """End the run of text; the next text part opens a new item."""
            nonlocal message_item, content_parts
            message_item = None
            content_parts = []

        for part in content:
            if is_text_part(part):
                # Check for passthrough content part (slug-prefixed)
                pt_meta = (part.get("provider_metadata") or {}).get(
                    "_passthrough_content_part"
                )
                if pt_meta:
                    content_parts.append(pt_meta)
                else:
                    content_parts.append({"type": "output_text", "text": part["text"]})
                message()
            elif is_citation_part(part):
                self._attach_annotation(part, content_parts, warnings)
            else:
                # A call, a tool result, a reasoning part — or one this
                # writer cannot express — ends the text run either way: the
                # text after it is not adjacent to the text before it, even
                # when the part itself writes nothing.
                self._emit_assistant_part(
                    part, result_items, warnings, degraded_intrinsic_calls
                )
                close_message()

        result_items.extend(passthrough_items)

        return result_items, warnings

    @staticmethod
    def _merge_mcp_result(part: Any, result_items: list[dict[str, Any]]) -> bool:
        """Put an inline MCP result on the ``mcp_call`` item it answers.

        An ``mcp_call`` item holds its own ``output`` or ``error``; there is no
        separate result item.  Returns whether the part was taken.
        """
        if part.get("tool_type") != "mcp":
            return False
        call_id = sanitize_tool_call_id(part.get("tool_call_id", ""))
        for item in reversed(result_items):
            if item.get("type") == "mcp_call" and item.get("id") == call_id:
                mcp_items.merge_call_result(item, part)
                return True
        return False

    def _emit_assistant_part(
        self,
        part: Any,
        result_items: list[dict[str, Any]],
        warnings: list[str],
        degraded_intrinsic_calls: dict[str, bool],
    ) -> None:
        """Append the item a non-text assistant part names, if it writes one.

        A part that yields nothing — a reasoning item with no replayable id, a
        native server call's result — still separates the text around it; the
        caller closes the run either way.
        """
        if is_tool_call_part(part):
            result_items.append(self.tool_ops.ir_tool_call_to_p(part, for_history=True))
        elif is_tool_result_part(part) and self._merge_mcp_result(part, result_items):
            return
        elif is_tool_result_part(part):
            # A result carried inline in the assistant turn (a server tool's
            # result, or one a history pass degraded) pairs with the call
            # written above; a native server call yields {}.
            item = self.tool_ops.ir_tool_result_to_p(
                part,
                warnings=warnings,
                for_history=True,
                degraded_intrinsic_calls=degraded_intrinsic_calls,
            )
            if item:
                result_items.append(item)
        elif is_reasoning_part(part):
            reasoning_item = self.content_ops.ir_reasoning_to_p(part)
            if reasoning_item is None:
                report_dropped_reasoning(warnings)
            else:
                result_items.append(reasoning_item)
        elif is_mcp_listing_part(part):
            result_items.append(mcp_items.listing_to_p(part))
        elif is_approval_request_part(part):
            result_items.append(mcp_items.approval_request_to_p(part))
        else:
            report_loss(
                f"Unsupported content part type in assistant message: "
                f"{part.get('type')}",
                subject=str(part.get("type", "")),
                warnings=warnings,
            )

    def _attach_annotation(
        self, part: Any, content_parts: list[dict[str, Any]], warnings: list[str]
    ) -> None:
        """Hang a citation on the ``output_text`` part it annotates."""
        annotation = self.content_ops.ir_citation_to_p(part)
        if annotation is None:
            report_dropped_citation(part, warnings=warnings)
        elif (
            content_parts
            and content_parts[-1].get("type") == "output_text"
            and "_passthrough_content_part" not in content_parts[-1]
        ):
            content_parts[-1].setdefault("annotations", []).append(annotation)
        else:
            report_dropped_citation(
                part, warnings=warnings, why="no text part to annotate"
            )

    def _ir_tool_messages_to_p(
        self,
        content: list,
        warnings: list[str],
        *,
        degraded_intrinsic_calls: dict[str, bool],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Convert IR tool message content to Responses API function_call_output items.

        Each ToolResultPart becomes a separate function_call_output item, paired
        with the call the history-leg writer emits.
        """
        tool_result_items: list[dict[str, Any]] = []

        for part in content:
            if is_tool_result_part(part):
                item = self.tool_ops.ir_tool_result_to_p(
                    part,
                    warnings=warnings,
                    for_history=True,
                    degraded_intrinsic_calls=degraded_intrinsic_calls,
                )
                if item:
                    tool_result_items.append(item)

        return tool_result_items, warnings

    def _handle_extension_item(
        self, item: dict[str, Any], items: list[dict[str, Any]]
    ) -> list[str]:
        """Handle extension items during IR → Provider conversion.

        Returns list of warnings.
        """
        warnings: list[str] = []
        extension_type = item.get("type")

        if extension_type == "system_event":
            items.append(
                {
                    "type": "system_event",
                    "event_type": item.get("event_type"),
                    "timestamp": item.get("timestamp"),
                    "message": item.get("message", ""),
                }
            )
        elif extension_type == "tool_chain_node":
            report_loss(
                "Tool chain converted to sequential calls",
                code=DOWNGRADED,
                subject="tool_chain_node",
                warnings=warnings,
            )
            tool_call = item.get("tool_call")
            if tool_call:
                items.append(self.tool_ops.ir_tool_call_to_p(tool_call))
        elif extension_type in ("batch_marker", "session_control"):
            report_loss(
                f"Extension item ignored: {extension_type}",
                subject=str(extension_type),
                warnings=warnings,
            )

        return warnings

    # ==================== Provider → IR ====================

    @staticmethod
    def _normalize_shorthand_item(item: dict[str, Any]) -> dict[str, Any]:
        """Normalize shorthand ``{"role": ..., "content": ...}`` to typed item.

        Converts plain ``{"role": "user", "content": "hi"}`` into
        ``{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}``.
        """
        content = item.get("content", "")
        if isinstance(content, str):
            content = [{"type": "input_text", "text": content}]
        elif isinstance(content, list):
            normalized = []
            for part in content:
                if isinstance(part, str):
                    normalized.append({"type": "input_text", "text": part})
                elif isinstance(part, dict) and "type" not in part:
                    normalized.append({"type": "input_text", **part})
                else:
                    normalized.append(part)
            content = normalized
        return {"type": "message", "role": item["role"], "content": content}

    @staticmethod
    def _append_or_start(
        ir_input: list[Any],
        current_message: dict[str, Any] | None,
        part: Any,
        target_role: str,
    ) -> dict[str, Any]:
        """Append *part* to *current_message* if roles match, else flush and start a new message."""
        if current_message and current_message.get("role") == target_role:
            cast(list, current_message["content"]).append(part)
            return current_message
        if current_message:
            ir_input.append(current_message)
        return {"role": target_role, "content": [part]}

    _TOOL_CALL_TYPES = frozenset(
        {
            "function_call",
            "custom_tool_call",
            "mcp_call",
            "shell_call",
            "computer_call",
            "code_interpreter_call",
            "web_search_call",
            "file_search_call",
        }
    )

    _PASSTHROUGH_INPUT_TYPES = frozenset(
        {"tool_search_call", "tool_search_output", "additional_tools"}
    )

    # Bare (non-slug) item types with no IR equivalent.  Unlike
    # ``_PASSTHROUGH_INPUT_TYPES`` — which re-emits across providers — these
    # are tagged with the source provider via ``ProviderPassthroughItem`` so
    # they survive same-format round-trips but are dropped for other targets
    # (the payload is provider-bound, e.g. ``compaction``'s encrypted blob).
    _OPAQUE_ITEM_TYPES = frozenset({"compaction"})

    _TOOL_RESULT_TYPES = frozenset(
        {
            "function_call_output",
            "custom_tool_call_output",
            "mcp_call_output",
            "code_interpreter_call_output",
            "web_search_call_output",
            "file_search_call_output",
            "shell_call_output",
            "computer_call_output",
        }
    )

    @classmethod
    def is_portable_response_output_item(cls, item: Any) -> bool:
        """Return whether non-stream response conversion rebuilds this item.

        Add newly portable Responses output item types here; otherwise they
        are deliberately captured as ``ProviderPassthroughItem`` values.
        """
        if not isinstance(item, dict):
            return False
        item_type = item.get("type")
        # ``mcp_list_tools`` and ``mcp_approval_request`` are not here on
        # purpose: the stream leg has no event for them yet, and a portable
        # item that a stream cannot build would be dropped instead of kept.
        return (
            item_type in {"message", "reasoning"} or item_type in cls._TOOL_CALL_TYPES
        )

    def p_messages_to_ir(  # noqa: C901
        self,
        provider_messages: list[Any],
        *,
        provider: str = "",
        **kwargs: Any,
    ) -> list[IRInputItem]:
        """OpenAI Responses items → IR Messages.

        Converts a flat list of Responses API items to IR messages.
        Groups consecutive items of the same role together.

        Args:
            provider_messages: List of Responses API item dicts.

        Returns:
            List of IR messages.
        """
        ir_input: list[Any] = []
        current_message: dict[str, Any] | None = None
        warnings = kwargs.get("warnings")

        for item in provider_messages:
            if isinstance(item, dict) and "type" not in item and "role" in item:
                item = self._normalize_shorthand_item(item)

            item_type = item.get("type") if isinstance(item, dict) else None

            if item_type == "message":
                new_message = self._p_message_to_ir(item)
                if new_message:
                    current_message = self._append_message(
                        ir_input, current_message, new_message
                    )

            elif item_type in self._TOOL_CALL_TYPES:
                current_message = self._append_tool_call_item(
                    ir_input, current_message, item
                )

            elif item_type in self._TOOL_RESULT_TYPES:
                tool_result = self.tool_ops.p_tool_result_to_ir(item)
                current_message = self._append_or_start(
                    ir_input, current_message, tool_result, "tool"
                )

            elif item_type == "reasoning":
                reasoning = self.content_ops.p_reasoning_to_ir(item)
                if reasoning:
                    current_message = self._append_or_start(
                        ir_input, current_message, reasoning, "assistant"
                    )

            elif item_type in mcp_items.ITEM_TYPES:
                current_message = self._append_mcp_item(ir_input, current_message, item)

            elif item_type == "system_event":
                current_message = self._append_system_event(
                    ir_input, current_message, item
                )

            elif item_type in self._OPAQUE_ITEM_TYPES and provider:
                if current_message:
                    ir_input.append(current_message)
                    current_message = None
                ir_input.append(
                    ProviderPassthroughItem(
                        type="provider_passthrough_item",
                        provider=provider,
                        payload=dict(item),
                    )
                )

            elif self._is_passthrough_item_type(item_type):
                current_message = self._handle_p_extension_item(
                    item, current_message, ir_input
                )

            elif isinstance(item_type, str) and item_type:
                # An item type this dialect does not build (``local_shell_call``,
                # ``image_generation_call``, …) has no IR form, so it used to
                # vanish without a trace (#1862 phase 2).  It is dropped either
                # way; now the loss is named.
                report_loss(
                    f"OpenAI Responses item of type {item_type!r} has no "
                    "cross-format form; dropped from the request",
                    code=DROPPED,
                    subject=item_type,
                    warnings=warnings,
                )

        if current_message and (
            current_message.get("content") or current_message.get("metadata")
        ):
            ir_input.append(current_message)

        assign_tool_batch_ids(ir_input)
        return ir_input

    def _append_tool_call_item(
        self,
        ir_input: list[Any],
        current_message: dict[str, Any] | None,
        item: dict[str, Any],
    ) -> dict[str, Any]:
        """Read a call item, and the result an ``mcp_call`` carries inline."""
        message = self._append_or_start(
            ir_input,
            current_message,
            self.tool_ops.p_tool_call_to_ir(item),
            "assistant",
        )
        if item.get("type") == "mcp_call":
            inline = mcp_items.call_result_to_ir(item)
            if inline is not None:
                message = self._append_or_start(ir_input, message, inline, "assistant")
        return message

    def _append_system_event(
        self,
        ir_input: list[Any],
        current_message: dict[str, Any] | None,
        item: dict[str, Any],
    ) -> None:
        """Close the open message and add the system event after it."""
        if current_message:
            ir_input.append(current_message)
        ir_input.append(self._make_system_event(item))

    def _append_mcp_item(
        self,
        ir_input: list[Any],
        current_message: dict[str, Any] | None,
        item: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Read an MCP listing or approval item as a part of the right role."""
        reader = mcp_items.READERS[item["type"]]
        part, role = reader(item)
        return self._append_or_start(ir_input, current_message, part, role)

    @classmethod
    def _append_message(
        cls, ir_input: list, current: dict | None, following: dict
    ) -> dict:
        """Keep compatible assistant items in one turn without crossing roles."""
        if current is not None and cls._can_merge_assistant_messages(
            current, following
        ):
            current["content"].extend(following["content"])
            if following.get("provider_metadata"):
                current.setdefault("provider_metadata", {}).update(
                    following["provider_metadata"]
                )
            return current
        if current:
            ir_input.append(current)
        return following

    @classmethod
    def _can_merge_assistant_messages(
        cls, current: dict | None, following: dict
    ) -> bool:
        if (
            current is None
            or current.get("role") != "assistant"
            or following.get("role") != "assistant"
        ):
            return False
        before = current.get("provider_metadata") or {}
        after = following.get("provider_metadata") or {}
        # ``responses_phase`` names the channel an output item belongs to, and
        # an item that declares none is a channel of its own: a commentary item
        # and a final answer are two items, and merging them yields one message
        # whose body holds both replies (#997).  The boundary only matters once
        # the turn holds message content — a message with nothing but reasoning
        # or tool items has no channel yet, and belongs to the turn the next
        # message item opens — so compare the phases themselves, for a message
        # that carries content, rather than whatever keys the two dicts merely
        # have in common.
        if cls._holds_message_content(current) and before.get(
            "responses_phase"
        ) != after.get("responses_phase"):
            return False
        # ``responses_status`` is lifecycle metadata rather than identity, so it
        # separates two messages only when both report one.
        status_before = before.get("responses_status")
        status_after = after.get("responses_status")
        return not (
            status_before is not None
            and status_after is not None
            and status_before != status_after
        )

    @staticmethod
    def _holds_message_content(message: dict) -> bool:
        """Whether an IR message already carries parts of a message item.

        Args:
            message: IR message to inspect.

        Returns:
            ``True`` when the message holds text or refusal content.
        """
        return any(
            isinstance(part, dict) and (is_text_part(part) or is_refusal_part(part))
            for part in message.get("content") or []
        )

    @staticmethod
    def _make_system_event(item: dict[str, Any]) -> dict[str, Any]:
        """Build an IR system_event from a Responses API system_event item."""
        return {
            "type": "system_event",
            "event_type": item.get("event_type", "unknown"),
            "timestamp": item.get("timestamp", ""),
            "message": item.get("message", ""),
        }

    @classmethod
    def _is_passthrough_item_type(cls, item_type: Any) -> bool:
        """Check if an item type should be handled as passthrough."""
        if item_type in cls._PASSTHROUGH_INPUT_TYPES:
            return True
        return isinstance(item_type, str) and ":" in item_type

    @staticmethod
    def _handle_p_extension_item(
        item: dict[str, Any],
        current_message: dict[str, Any] | None,
        ir_input: list[Any],
    ) -> dict[str, Any]:
        """Handle a slug-prefixed extension item, preserving it opaquely."""
        if current_message and current_message.get("role") == "assistant":
            metadata = current_message.setdefault("metadata", {})
            custom = metadata.setdefault("custom", {})
            custom.setdefault("_passthrough_items", []).append(dict(item))
            return current_message
        if current_message:
            ir_input.append(current_message)
        return {
            "role": "assistant",
            "content": [],
            "metadata": {"custom": {"_passthrough_items": [dict(item)]}},
        }

    def _p_message_to_ir(self, provider_message: Any) -> Any:
        """Convert a single Responses API message item to IR format.

        Args:
            provider_message: Responses API message item dict.

        Returns:
            IR message dict, or None.
        """
        if not isinstance(provider_message, dict):
            return None

        role = provider_message.get("role")
        content = provider_message.get("content")

        ir_content: list[ContentPart] = []

        if isinstance(content, str):
            ir_content.append(TextPart(type="text", text=content))
        elif isinstance(content, list):
            for part in content:
                converted = self._p_content_part_to_ir(part)
                if converted:
                    ir_content.extend(converted)

        # Map Responses API "developer" role to IR "system"
        ir_role = "system" if role == "developer" else role

        # Empty messages are also created because subsequent tool calls
        # may need to be appended
        ir_msg: dict = {"role": ir_role, "content": ir_content}

        # Preserve message phase and status for Responses round-trip
        phase = provider_message.get("phase")
        if phase:
            ir_msg.setdefault("provider_metadata", {})["responses_phase"] = phase
        status = provider_message.get("status")
        if status:
            ir_msg.setdefault("provider_metadata", {})["responses_status"] = status

        return ir_msg

    def _p_content_part_to_ir(self, provider_part: Any) -> list[ContentPart]:
        """Convert a single Responses API content part to IR content part(s).

        Args:
            provider_part: Responses API content part (string or dict).

        Returns:
            List of IR content parts.
        """
        if isinstance(provider_part, str):
            return [self.content_ops.p_text_to_ir(provider_part)]

        if not isinstance(provider_part, dict):
            return []

        part_type = provider_part.get("type")

        # Support input_text, output_text, and text
        if part_type in ("input_text", "output_text", "text"):
            parts: list[ContentPart] = [self.content_ops.p_text_to_ir(provider_part)]
            # An annotation is a citation of this text, and IR keeps it as its
            # own part right after the text it annotates.
            annotations = provider_part.get("annotations")
            if isinstance(annotations, list):
                for annotation in annotations:
                    if isinstance(annotation, dict):
                        parts.append(self.content_ops.p_citation_to_ir(annotation))
            return parts
        elif part_type == "input_image":
            return [self.content_ops.p_image_to_ir(provider_part)]
        elif part_type == "input_file":
            return [self.content_ops.p_file_to_ir(provider_part)]
        elif part_type == "refusal":
            return [self.content_ops.p_refusal_to_ir(provider_part)]

        # Slug-prefixed content part (e.g. "openai:summary_text") — preserve opaquely
        if isinstance(part_type, str) and ":" in part_type:
            return [
                TextPart(
                    type="text",
                    text="",
                    provider_metadata={
                        "_passthrough_content_part": dict(provider_part)
                    },
                )
            ]

        return []
