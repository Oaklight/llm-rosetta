"""
LLM-Rosetta - Google GenAI Message Operations

Google GenAI API message conversion operations.
Handles bidirectional conversion of user, model (assistant), and system messages.

This layer calls content_ops and tool_ops for part-level conversions.

Google-specific:
- Messages are Content objects with role + parts list
- System messages are NOT in contents; they go to system_instruction
- Role mapping: user ↔ user, assistant ↔ model
- All content is represented as Part objects in a flat list
"""

from collections.abc import Sequence
from typing import Any, cast

from llm_rosetta.ir.model import (
    ContentPart,
    IRInputItem,
    Message,
    is_audio_part,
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
from ...base import BaseMessageOps
from llm_rosetta.conversion_warnings import DOWNGRADED, report_loss
from ...base.helpers.opaque import inject_google_function_call_signature
from llm_rosetta.ir.tools.batch import assign_tool_batch_ids, merge_tool_messages
from llm_rosetta.ir.tools.intrinsic import intrinsic_kind_of, is_intrinsic_part
from llm_rosetta.ir.tools.result_pairing import pair_results
from . import mcp_parts
from .content_ops import GoogleGenerateContentOps
from .tool_ops import GoogleGenerateToolOps


# Role mapping constants
_IR_TO_GOOGLE_ROLE = {
    "user": "user",
    "assistant": "model",
    "tool": "user",  # Tool results go in user-role Content with functionResponse parts
    "system": "user",  # Fallback; system should be handled separately
}

_GOOGLE_TO_IR_ROLE = {
    "user": "user",
    "model": "assistant",
}


def _match_tool_name(result_id: str, known_names: dict[str, list[str]]) -> str:
    """Find the tool_name that best matches a result ID.

    Checks for exact match first, then Gemini CLI prefix format
    (``<name>_<timestamp>_<index>``).  Falls back to *result_id* itself.
    """
    for name in known_names:
        if result_id == name or result_id.startswith(name + "_"):
            return name
    return result_id


def _call_parts(ir_messages: Sequence[IRInputItem]) -> list[tuple[str, str]]:
    """``(call_id, tool_name)`` of every call, in the order it appears."""
    calls: list[tuple[str, str]] = []
    for msg in ir_messages:
        if not is_message(msg) or msg.get("role") != "assistant":
            continue
        for part in msg.get("content", []):
            if is_tool_call_part(part):
                calls.append(
                    (
                        str(part.get("tool_call_id") or ""),
                        str(part.get("tool_name") or ""),
                    )
                )
    return calls


def _result_keys(
    ir_messages: Sequence[IRInputItem], by_name: dict[str, list[str]]
) -> list[tuple[str, str]]:
    """``(key, resolved name)`` of every result, in the order it appears."""
    results: list[tuple[str, str]] = []
    for msg in ir_messages:
        if not is_message(msg) or msg.get("role") != "tool":
            continue
        for part in msg.get("content", []):
            if is_tool_result_part(part):
                key = str(part.get("tool_call_id") or "")
                results.append((key, _match_tool_name(key, by_name)))
    return results


def _pair_intrinsic_ids(parts: list[Any]) -> None:
    """Pair intrinsic tool results with their calls in one part list (in-place).

    Google code_execution puts both ``executableCode`` and
    ``codeExecutionResult`` in the same model message, and a server result
    belongs to the turn that produced it, so the result sits inline next to
    its call.  The result gets ``tool_call_id=""`` from
    ``p_intrinsic_result_to_ir``.  Match by ``intrinsic_kind`` so the IDs
    agree.
    """
    calls = [p for p in parts if is_intrinsic_part(p) and p.get("type") == "tool_call"]
    for result_part in parts:
        if (
            not is_intrinsic_part(result_part)
            or result_part.get("type") != "tool_result"
            or result_part.get("tool_call_id")
        ):
            continue
        r_kind = intrinsic_kind_of(result_part)
        for call_part in calls:
            if intrinsic_kind_of(call_part) == r_kind:
                result_part["tool_call_id"] = call_part["tool_call_id"]
                calls.remove(call_part)
                break


class GoogleGenerateMessageOps(BaseMessageOps):
    """Google GenAI message conversion operations.

    Holds references to content_ops and tool_ops instances.
    Handles user/model/system message bidirectional conversion.

    Note: System messages are extracted to system_instruction at the
    converter level, not handled here as regular messages.
    """

    def __init__(
        self,
        content_ops: GoogleGenerateContentOps,
        tool_ops: GoogleGenerateToolOps,
    ):
        self.content_ops = content_ops
        self.tool_ops = tool_ops

    # ==================== IR → Provider ====================

    def ir_messages_to_p(
        self,
        ir_messages: Sequence[IRInputItem],
        **kwargs: Any,
    ) -> tuple[list[Any], list[str]]:
        """IR Messages → Google GenAI Content list + system_instruction.

        Processes each IR message by role and converts to Google format.
        System messages are collected separately for system_instruction.

        The returned tuple contains:
        - A dict with 'contents' and optionally 'system_instruction'
        - A list of warning strings

        However, to match the BaseMessageOps interface (which returns
        List[messages], List[warnings]), we return the contents list
        and warnings. System instruction extraction is handled at the
        converter level.

        Args:
            ir_messages: IR message list (may contain ExtensionItems).
            **kwargs: May contain 'ir_input' for tool result context lookup.

        Returns:
            Tuple of (converted Content list, warnings list).
        """
        contents: list[dict[str, Any]] = []
        warnings_list: list[str] = []
        # tool_call_id → tool_name, built incrementally as we iterate
        tool_call_index: dict[str, str] = {}

        # Merge tool messages from the same batch before conversion, and give
        # an MCP call the function pair history can carry.
        ir_input_list = mcp_parts.prepare_history(
            list(merge_tool_messages(ir_messages)), warnings=warnings_list
        )

        for item in ir_input_list:
            passthrough_warnings = self._restore_provider_passthrough_item(
                item,
                contents,
                target_provider=kwargs.get("target_provider", ""),
            )
            if passthrough_warnings is not None:
                warnings_list.extend(passthrough_warnings)
                continue
            if is_message(item):
                msg = cast(Message, item)
                role = msg.get("role")
                if role == "system":
                    # ``contents`` has no inline system role.  The converter
                    # extracts leading messages and hoists late ones; a
                    # remaining one means hoisting was disabled, so report
                    # the loss instead of silently dropping it.
                    report_loss(
                        "Google Generate has no inline system role; "
                        "the system message was dropped",
                        subject="system_message",
                        warnings=warnings_list,
                    )
                    continue
                # Accumulate tool_call_id → tool_name before converting,
                # so tool_results in this or later messages can look up
                # the name in O(1) instead of scanning the full list.
                for part in msg.get("content", []):
                    if is_tool_call_part(part):
                        tc_id = part.get("tool_call_id")
                        tc_name = part.get("tool_name")
                        if tc_id and tc_name:
                            tool_call_index[tc_id] = tc_name
                converted = self._ir_message_to_p(
                    msg,
                    tool_call_index,
                    warnings_list,
                    image_fetcher=kwargs.get("image_fetcher"),
                )
                if converted:
                    contents.append(converted)
            elif is_extension_item(item):
                report_loss(
                    f"Google GenAI does not support extension item type "
                    f"'{item.get('type')}', will be ignored",
                    subject=str(item.get("type", "")),
                    leg="request",
                    warnings=warnings_list,
                )
            else:
                # Unknown item type, skip
                report_loss(
                    "Unknown item type in ir_messages, will be ignored",
                    subject=str(item.get("type", "")),
                    leg="request",
                )

        return contents, warnings_list

    def _ir_message_to_p(
        self,
        message: Message,
        tool_call_index: dict[str, str] | None = None,
        warnings_list: list[str] | None = None,
        *,
        image_fetcher: Any = None,
    ) -> dict[str, Any]:
        """Convert a single IR message to Google Content format.

        Args:
            message: IR message dict.
            tool_call_index: Accumulated ``{tool_call_id: tool_name}``
                mapping for O(1) tool result name resolution.
            warnings_list: Sink for a server part Google has no inline form
                for; the drop is reported here rather than only logged.

        Returns:
            Google Content dict with role and parts.
        """
        google_role = _IR_TO_GOOGLE_ROLE.get(message["role"], "user")
        parts: list[dict[str, Any]] = []

        for content_part in message.get("content", []):
            part = self._ir_content_part_to_p(
                content_part,
                tool_call_index,
                warnings_list,
                image_fetcher=image_fetcher,
            )
            if part:
                parts.append(part)

        if google_role == "model":
            # Gemini 3 requires a thought signature on replayed function-call
            # history; inject the documented dummy when the real one is
            # foreign or absent (cross-model traces).
            inject_google_function_call_signature(parts)

        return {"role": google_role, "parts": parts}

    def _ir_content_part_to_p(
        self,
        content_part: ContentPart,
        tool_call_index: dict[str, str] | None = None,
        warnings_list: list[str] | None = None,
        *,
        image_fetcher: Any = None,
    ) -> Any:
        """Convert a single IR content part to Google Part format.

        Args:
            content_part: IR content part dict.
            tool_call_index: Accumulated ``{tool_call_id: tool_name}``
                for O(1) tool result name resolution.

        Returns:
            Google Part dict, or None if unsupported.
        """
        if is_text_part(content_part):
            return self.content_ops.ir_text_to_p(content_part)
        elif is_image_part(content_part):
            return self.content_ops.ir_image_to_p(
                content_part, image_fetcher=image_fetcher
            )
        elif is_file_part(content_part):
            return self.content_ops.ir_file_to_p(content_part)
        elif is_audio_part(content_part):
            return self.content_ops.ir_audio_to_p(content_part)
        elif is_reasoning_part(content_part):
            return self.content_ops.ir_reasoning_to_p(content_part)
        elif is_refusal_part(content_part):
            return self.content_ops.ir_refusal_to_p(content_part)
        elif is_tool_call_part(content_part):
            # The tool_ops template owns the intrinsic dispatch: a
            # provider-executed call renders as Google's own server part (or is
            # dropped when Google has none), never as a client function_call.
            # A history replay: the call is context the client already saw,
            # which is the leg the template must be told.  Its default is the
            # response leg, where a server call with no native form is dropped
            # rather than degraded, so leaving it out drops a replayed call and
            # labels the loss with the wrong leg.
            return self.tool_ops.ir_tool_call_to_p(
                content_part, leg="history", warnings=warnings_list
            )
        elif is_tool_result_part(content_part):
            tool_call_id = content_part.get("tool_call_id")
            tool_name = (
                tool_call_index.get(tool_call_id)
                if tool_call_index and tool_call_id
                else None
            )
            if tool_name is not None:
                return self.tool_ops.ir_tool_result_to_p_named(
                    content_part, tool_name, leg="history", warnings=warnings_list
                )
            return self.tool_ops.ir_tool_result_to_p(
                content_part, leg="history", warnings=warnings_list
            )
        else:
            report_loss(
                f"Unsupported content type: {content_part.get('type')}",
                subject=str(content_part.get("type", "")),
                leg="request",
            )
            return None

    # ==================== Provider → IR ====================

    def p_messages_to_ir(
        self,
        provider_messages: list[Any],
        **kwargs: Any,
    ) -> list[IRInputItem]:
        """Google GenAI Content list → IR Messages.

        Converts each Google Content to the appropriate IR message type.
        After conversion, reconciles tool_call_ids between tool_call parts
        and tool_result parts by matching on function name, since Google's
        ``functionCall`` has no ID field and the converter generates UUIDs
        that won't match the IDs assigned by the client SDK (e.g. Gemini
        CLI) in ``functionResponse``.

        Args:
            provider_messages: List of Google Content dicts.

        Returns:
            List of IR messages.
        """
        ir_messages: list[IRInputItem] = []

        for msg in provider_messages:
            converted = self._p_message_to_ir(msg, leg="request")
            if converted is None:
                continue
            if isinstance(converted, list):
                ir_messages.extend(converted)
            else:
                ir_messages.append(converted)

        # Reconcile tool_call_ids: map tool_result IDs to the matching
        # tool_call IDs by function name.
        self._reconcile_tool_call_ids(ir_messages)

        assign_tool_batch_ids(ir_messages)
        return ir_messages

    @staticmethod
    def _reconcile_tool_call_ids(ir_messages: Sequence[IRInputItem]) -> None:
        """Give each ``functionResponse`` the id of the ``functionCall`` it answers.

        Google names a result's function and not its call, and an id-less
        ``functionCall`` is given an id when it is read.  A result that carries
        an id — a client SDK echoing one, or the id this library generated —
        pairs with that call by id; one that carries only a name pairs with the
        first still-unanswered call of that name, in order.  When the order
        alone decided between two parallel calls of one name, the pairing is
        reported (``DOWNGRADED``): it is an inference, and an approval is keyed
        by the call it releases (#1862).

        Args:
            ir_messages: IR messages list (modified in-place).
        """
        calls = _call_parts(ir_messages)
        if not calls:
            return
        by_name: dict[str, list[str]] = {}
        for call_id, name in calls:
            by_name.setdefault(name, []).append(call_id)
        results = _result_keys(ir_messages, by_name)
        if not results:
            return

        pairing = pair_results(calls, results)
        for name in pairing.inferred:
            report_loss(
                f"Paired the results of the tool {name!r} by the order they "
                "appear: they carry no id and more than one call of that name "
                "was unanswered, so which call each answers is an inference",
                code=DOWNGRADED,
                subject=name,
                leg="request",
            )

        index = 0
        for msg in ir_messages:
            if not is_message(msg) or msg.get("role") != "tool":
                continue
            for part in msg.get("content", []):
                if not is_tool_result_part(part):
                    continue
                call_id = pairing.call_ids[index]
                index += 1
                if call_id:
                    part["tool_call_id"] = call_id

    def _p_message_to_ir(self, provider_message: Any, *, leg: str) -> Any | list[Any]:
        """Convert a single Google Content to IR format.

        A Google Content dict with ``role: "user"`` may contain a mix of
        regular content parts and ``functionResponse`` parts.  In the IR,
        tool results must live in ``role: "tool"`` messages whereas regular
        user content must remain in ``role: "user"`` messages.  When both
        kinds coexist in one Content, this method returns **a list** of IR
        messages (one ``"user"`` + one ``"tool"``).

        Args:
            provider_message: Google Content dict with role and parts.
            leg: Which leg is being read — ``"request"`` when replaying a
                provider request, ``"response"`` when reading a returned
                candidate.  Named by the caller because the losses reported
                below belong to different legs, and a caller that installed
                its own sink keeps its own cursor.

        Returns:
            A single IR message dict, a list of IR messages, or None.
        """
        if not isinstance(provider_message, dict):
            return None

        google_role = provider_message.get("role", "user")
        ir_role = _GOOGLE_TO_IR_ROLE.get(google_role, "user")

        # Convert parts
        parts = provider_message.get("parts", [])
        if not isinstance(parts, list):
            parts = [parts]

        content_parts: list[ContentPart] = []
        tool_result_parts: list[ContentPart] = []

        for part in parts:
            # An MCP call Google ran: ``toolCall`` and its ``toolResponse``,
            # the result inline in the turn that made the call.
            mcp_part = mcp_parts.read_part(part)
            if mcp_part is not None:
                content_parts.append(cast(ContentPart, mcp_part))
                continue
            # Handle reasoning (thoughts)
            if part.get("thought") is True:
                content_parts.append(self.content_ops.p_reasoning_to_ir(part))
                continue

            # Handle function_call and function_response via tool_ops
            func_call = part.get("function_call") or part.get("functionCall")
            if func_call is not None:
                content_parts.append(self.tool_ops.p_tool_call_to_ir(part))
                continue

            func_response = part.get("function_response") or part.get(
                "functionResponse"
            )
            if func_response is not None:
                # Tool results must go into role:"tool" messages so that
                # normalize_tool_pairing can detect and fix ID
                # mismatches correctly.
                tool_result_parts.append(self.tool_ops.p_tool_result_to_ir(part))
                continue

            # Handle intrinsic tool parts (executableCode, codeExecutionResult)
            intrinsic_call = self.tool_ops.p_intrinsic_call_to_ir(part)
            if intrinsic_call is not None:
                content_parts.append(cast(ContentPart, intrinsic_call))
                continue

            intrinsic_result = self.tool_ops.p_intrinsic_result_to_ir(part)
            if intrinsic_result is not None:
                # A server result (``codeExecutionResult``) belongs to the
                # turn that produced it, so it stays inline with its call and
                # any text, in order.  Only a *client* result
                # (``functionResponse``) is normalized to a ``role:"tool"``
                # message — the Google instance of #965.
                content_parts.append(cast(ContentPart, intrinsic_result))
                continue

            # Handle content parts (text, image, file, audio)
            converted_parts = self.content_ops.p_part_to_ir(part)
            if converted_parts:
                content_parts.extend(cast(list, converted_parts))
            else:
                # Check for unknown part types
                ignorable_keys = {"thoughtSignature", "thought_signature"}
                unknown_keys = set(part.keys()) - ignorable_keys
                if unknown_keys:
                    report_loss(
                        f"Unsupported Part type(s): {sorted(unknown_keys)}",
                        subject=",".join(sorted(unknown_keys)),
                        leg=leg,
                    )

        if not content_parts and not tool_result_parts:
            return None

        # Pair any intrinsic server results with the calls they answer, in
        # place, so their IDs agree.  Server results already live in
        # ``content_parts``; only client results remain in ``tool_result_parts``.
        _pair_intrinsic_ids(content_parts)

        # If there are only client tool results and no other content, return a
        # single role:"tool" message.
        if tool_result_parts and not content_parts:
            return {"role": "tool", "content": tool_result_parts}

        # If there are no client results, return a single message: the model
        # turn keeps every part it owns (call, server result, text), in order.
        if content_parts and not tool_result_parts:
            return {"role": ir_role, "content": content_parts}

        # Mixed: assistant content (including tool calls) first, then client
        # tool results (paired by ID above).
        return [
            {"role": ir_role, "content": content_parts},
            {"role": "tool", "content": tool_result_parts},
        ]

    # ==================== System Instruction Helpers ====================

    @staticmethod
    def extract_system_instruction(
        ir_messages: Sequence[IRInputItem],
    ) -> tuple[Any, list[IRInputItem]]:
        """Extract system messages from IR message list.

        Returns the system_instruction Content dict and the remaining
        non-system messages.

        Args:
            ir_messages: IR message list.

        Returns:
            Tuple of (system_instruction Content dict or None, remaining messages).
        """
        system_instruction: dict[str, Any] | None = None
        remaining: list[IRInputItem] = []

        for item in ir_messages:
            if is_message(item) and item.get("role") == "system":
                parts: list[dict[str, str]] = []
                for part in cast(list[ContentPart], item.get("content", [])):
                    if is_text_part(part):
                        parts.append({"text": part["text"]})
                if system_instruction is None:
                    system_instruction = {"role": "user", "parts": parts}
                else:
                    existing_parts = system_instruction["parts"]
                    if isinstance(existing_parts, list):
                        existing_parts.extend(parts)
            else:
                remaining.append(item)

        return system_instruction, remaining
