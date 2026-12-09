"""
LLM-Rosetta - Google Interactions Message Operations

Bidirectional conversion between Interactions API Steps
and IR Messages. Handles step merging (consecutive assistant-role steps).
"""

from collections.abc import Sequence
from typing import Any, cast

from llm_rosetta.ir.model import (
    AssistantMessage,
    Message,
    ToolMessage,
)
from llm_rosetta.ir.model.parts import AssistantContentPart, ContentPart
from llm_rosetta.ir.model.request import IRInputItem
from llm_rosetta.conversion_warnings import report_loss
from llm_rosetta.formats.wire_types import (
    INTERACTIONS_FUNCTION_CALL_STEP,
    INTERACTIONS_FUNCTION_RESULT_STEP,
    INTERACTIONS_MODEL_OUTPUT_STEP,
    INTERACTIONS_THOUGHT_STEP,
    INTERACTIONS_USER_INPUT_STEP,
)
from ...base import BaseMessageOps
from ...base.helpers.citations import report_dropped_citation
from ...base.helpers.opaque import inject_interactions_function_call_signature
from ...base.tools import is_intrinsic_part
from llm_rosetta.ir.tools.batch import assign_tool_batch_ids
from . import mcp_steps
from .content_ops import GoogleInteractionsContentOps
from .tool_ops import (
    GoogleInteractionsToolOps,
    SERVER_CALL_TYPES,
    SERVER_RESULT_TYPES,
)


#: The MCP listing and approval parts: no step type carries them yet.
_MCP_PART_TYPES = frozenset({"mcp_listing", "approval_request", "approval_response"})


def _report_unwritten_mcp_part(part: Any) -> None:
    report_loss(
        f"A {part.get('type')} part was not written: Google Interactions has no "
        "step for it",
        subject=str(part.get("type", "")),
    )


class GoogleInteractionsMessageOps(BaseMessageOps):
    """Google Interactions API message conversion operations."""

    def __init__(self, content_ops=None, tool_ops=None):
        self.content_ops = content_ops or GoogleInteractionsContentOps()
        self.tool_ops = tool_ops or GoogleInteractionsToolOps()

    # ── Steps → IR Messages ────────────────────────────────────────

    def p_steps_to_ir_messages(self, steps: list[dict]) -> list[Message]:
        """Convert Interactions steps to IR messages.

        Consecutive assistant-role steps (thought, model_output, function_call)
        are merged into a single AssistantMessage.
        """
        messages: list[Message] = []
        assistant_parts: list[AssistantContentPart] = []

        def _flush_assistant():
            nonlocal assistant_parts
            if assistant_parts:
                msg: AssistantMessage = {
                    "role": "assistant",
                    "content": list(assistant_parts),
                }
                messages.append(msg)
                assistant_parts = []

        for step in steps:
            step_type = step.get("type")

            if step_type == INTERACTIONS_USER_INPUT_STEP:
                _flush_assistant()
                parts = self._p_content_list_to_parts(step.get("content", []))
                if parts:
                    messages.append(cast(Message, {"role": "user", "content": parts}))

            elif step_type == INTERACTIONS_MODEL_OUTPUT_STEP:
                assistant_parts.extend(
                    self._p_content_list_to_assistant_parts(step.get("content", []))
                )

            elif step_type == INTERACTIONS_THOUGHT_STEP:
                reasoning = self.content_ops.p_thought_to_ir(step)
                assistant_parts.append(reasoning)

            elif step_type == INTERACTIONS_FUNCTION_CALL_STEP:
                tc = self.tool_ops.p_function_call_to_ir(step)
                assistant_parts.append(tc)

            elif step_type == INTERACTIONS_FUNCTION_RESULT_STEP:
                _flush_assistant()
                tr = self.tool_ops.p_function_result_to_ir(step)
                msg_t: ToolMessage = {"role": "tool", "content": [tr]}
                messages.append(msg_t)

            elif step_type == mcp_steps.CALL_STEP:
                assistant_parts.append(mcp_steps.call_to_ir(step))

            elif step_type == mcp_steps.RESULT_STEP:
                # Inline in the turn that ran it, as a Responses ``mcp_call``'s
                # result is: the pair is one call.
                assistant_parts.append(mcp_steps.result_to_ir(step))

            elif step_type in SERVER_CALL_TYPES:
                tc = self.tool_ops.p_server_call_to_ir(step)
                assistant_parts.append(tc)

            elif step_type in SERVER_RESULT_TYPES:
                _flush_assistant()
                tr = self.tool_ops.p_server_result_to_ir(step)
                messages.append(cast(ToolMessage, {"role": "tool", "content": [tr]}))

        _flush_assistant()
        assign_tool_batch_ids(messages)
        return messages

    def _p_content_list_to_parts(self, content_list: list) -> list[ContentPart]:
        parts: list[ContentPart] = []
        for c in content_list:
            ir_part = self.content_ops.p_content_to_ir(c)
            if isinstance(ir_part, list):
                parts.extend(ir_part)
            elif ir_part:
                parts.append(ir_part)
        return parts

    def _p_content_list_to_assistant_parts(
        self, content_list: list
    ) -> list[AssistantContentPart]:
        parts: list[AssistantContentPart] = []
        for c in content_list:
            ir_part = self.content_ops.p_content_to_ir(c)
            if isinstance(ir_part, list):
                parts.extend(cast(AssistantContentPart, p) for p in ir_part)
            elif ir_part:
                parts.append(cast(AssistantContentPart, ir_part))
        return parts

    # ── IR Messages → Steps ────────────────────────────────────────

    def ir_messages_to_p_steps(
        self, messages: list | Sequence, warnings: list[str] | None = None
    ) -> list[dict]:
        """Convert IR messages to Interactions steps.

        The function ``name`` required on a ``function_result`` step is
        resolved from the ``tool_call`` parts in *messages*, so it is only
        available on this batch path: the single-message entry points
        (``ir_messages_to_p`` / ``ir_message_to_p``) that carry only a
        ``function_result`` fall back to the ``call_id``.
        """
        # tool_call_id → tool_name, built **incrementally** while iterating so
        # that a function_result resolves to the nearest preceding call — the
        # same order google_generate uses. A pre-pass would be last-wins and
        # mislabel results when a tool_call_id is re-used in a later turn (#934).
        tool_call_index: dict[str, str] = {}
        mcp_index: dict[str, dict[str, Any]] = {}
        steps: list[dict] = []
        for msg in mcp_steps.prepare_history(list(messages), warnings=warnings):
            if not hasattr(msg, "get"):
                continue
            role = msg.get("role")
            content = msg.get("content", [])

            if role == "user":
                steps.append(self._ir_user_to_step(content))
            elif role == "assistant":
                for part in content:
                    if part.get("type") == "tool_call":
                        tc_id = part.get("tool_call_id")
                        tc_name = part.get("tool_name")
                        if tc_id and tc_name:
                            tool_call_index[tc_id] = tc_name
                mcp_index.update(mcp_steps.call_names(content))
                steps.extend(self._ir_assistant_to_steps(content, warnings=warnings))
            elif role == "tool":
                steps.extend(
                    self._ir_tool_to_steps(
                        content, tool_call_index, mcp_index, warnings=warnings
                    )
                )

        return steps

    def _ir_user_to_step(self, content: list) -> dict:
        p_content = []
        for part in content:
            ptype = part.get("type")
            if ptype == "text":
                p_content.append(self.content_ops.ir_text_to_p(part))
            elif ptype == "image":
                p_content.append(self.content_ops.ir_image_to_p(part))
            elif ptype in _MCP_PART_TYPES:
                _report_unwritten_mcp_part(part)
        return {"type": INTERACTIONS_USER_INPUT_STEP, "content": p_content}

    def _ir_assistant_to_steps(
        self, content: list, warnings: list[str] | None = None
    ) -> list[dict]:
        steps: list[dict] = []
        mcp_calls = mcp_steps.call_names(content)
        for part in content:
            ptype = part.get("type")
            if ptype == "text":
                steps.append(
                    {
                        "type": INTERACTIONS_MODEL_OUTPUT_STEP,
                        "content": [self.content_ops.ir_text_to_p(part)],
                    }
                )
            elif mcp_steps.is_mcp_part(part):
                step = mcp_steps.part_to_p(part, mcp_calls, warnings=warnings)
                if step:
                    steps.append(step)
            elif ptype == "reasoning":
                steps.append(self.content_ops.ir_reasoning_to_p(part))
            elif ptype == "tool_call":
                step = self.tool_ops.ir_tool_call_to_p(part)
                if step:
                    steps.append(step)
            elif ptype == "citation":
                # An annotation is carried by the text content item of the step
                # it annotates; there is no step type for a citation itself.
                annotation = self.content_ops.ir_citation_to_p(part)
                if not annotation:
                    report_dropped_citation(part, warnings=warnings)
                elif (
                    steps
                    and steps[-1].get("type") == INTERACTIONS_MODEL_OUTPUT_STEP
                    and steps[-1].get("content")
                    and steps[-1]["content"][-1].get("type") == "text"
                ):
                    steps[-1]["content"][-1].setdefault("annotations", []).append(
                        annotation
                    )
                else:
                    report_dropped_citation(
                        part, warnings=warnings, why="no text step to annotate"
                    )
            elif ptype == "refusal":
                # The interaction models no refusal; a refusal is a completed
                # turn in which the model declined, so its words travel as
                # ordinary model output.
                steps.append(
                    {
                        "type": INTERACTIONS_MODEL_OUTPUT_STEP,
                        "content": [self.content_ops.ir_refusal_to_p(part)],
                    }
                )
            elif ptype == "tool_result" and is_intrinsic_part(part):
                # A server result the assistant turn produced rides inline in
                # this converter's response model (#992).  A client result
                # cannot appear in a response turn, so it stays out rather than
                # being downgraded.
                step = self.tool_ops.ir_tool_result_to_p(part)
                if step:
                    steps.append(step)
            elif ptype in _MCP_PART_TYPES:
                _report_unwritten_mcp_part(part)
        # Replayed function-call history needs a signature (Google dummy when
        # the real one is foreign or absent).
        inject_interactions_function_call_signature(steps)
        return steps

    def _ir_tool_to_steps(
        self,
        content: list,
        tool_call_index: dict[str, str] | None = None,
        mcp_index: dict[str, dict[str, Any]] | None = None,
        warnings: list[str] | None = None,
    ) -> list[dict]:
        steps: list[dict] = []
        for part in content:
            if part.get("type") != "tool_result":
                continue
            if mcp_steps.is_mcp_part(part):
                mcp_step = mcp_steps.result_to_p(
                    part, mcp_index or {}, warnings=warnings
                )
                if mcp_step:
                    steps.append(mcp_step)
                continue
            step = self.tool_ops.ir_tool_result_to_p(
                part, tool_call_index=tool_call_index
            )
            if step:
                steps.append(step)
        return steps

    # ── Base class abstract method stubs ───────────────────────────

    @staticmethod
    def ir_messages_to_p(
        ir_messages: Sequence[IRInputItem], **kwargs: Any
    ) -> tuple[list[Any], list[str]]:
        ops = GoogleInteractionsMessageOps()
        steps = ops.ir_messages_to_p_steps(list(ir_messages))
        return steps, []

    @staticmethod
    def p_messages_to_ir(
        provider_messages: list[Any], **kwargs: Any
    ) -> list[IRInputItem]:
        ops = GoogleInteractionsMessageOps()
        return cast(list[IRInputItem], ops.p_steps_to_ir_messages(provider_messages))

    def ir_message_to_p(
        self, ir_message: IRInputItem, **kwargs: Any
    ) -> tuple[Any, list[str]]:
        steps = self.ir_messages_to_p_steps([ir_message])
        return steps, []

    def p_message_to_ir(
        self, provider_message: Any, **kwargs: Any
    ) -> IRInputItem | None:
        msgs = self.p_steps_to_ir_messages([provider_message])
        return msgs[0] if msgs else None
