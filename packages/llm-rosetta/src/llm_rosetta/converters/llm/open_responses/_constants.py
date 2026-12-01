"""OpenAI Responses converter constants — event types, status mappings, and ID generation."""

from __future__ import annotations

import hashlib
import uuid
from typing import Any

# --- SSE event types ---


class ResponsesEventType:
    """OpenAI Responses API server-sent event type constants."""

    RESPONSE_CREATED = "response.created"
    RESPONSE_IN_PROGRESS = "response.in_progress"
    RESPONSE_COMPLETED = "response.completed"
    RESPONSE_FAILED = "response.failed"
    RESPONSE_INCOMPLETE = "response.incomplete"
    # The spec's error event is the one event type without a ``response.``
    # prefix; it precedes ``response.failed`` on the stream.
    ERROR = "error"
    OUTPUT_ITEM_ADDED = "response.output_item.added"
    OUTPUT_ITEM_DONE = "response.output_item.done"
    # An ``mcp_list_tools`` item's own pair, between ``output_item.added`` and
    # ``output_item.done`` (measured 2026-11-30).
    MCP_LIST_TOOLS_IN_PROGRESS = "response.mcp_list_tools.in_progress"
    MCP_LIST_TOOLS_COMPLETED = "response.mcp_list_tools.completed"
    # An ``mcp_call`` item's own events, in the order the API sends them
    # (measured 2026-11-30): in_progress, the arguments pair, then
    # completed/failed, with the result on the done item.
    MCP_CALL_IN_PROGRESS = "response.mcp_call.in_progress"
    MCP_CALL_ARGS_DELTA = "response.mcp_call_arguments.delta"
    MCP_CALL_ARGS_DONE = "response.mcp_call_arguments.done"
    MCP_CALL_COMPLETED = "response.mcp_call.completed"
    MCP_CALL_FAILED = "response.mcp_call.failed"
    CONTENT_PART_ADDED = "response.content_part.added"
    CONTENT_PART_DONE = "response.content_part.done"
    OUTPUT_TEXT_DELTA = "response.output_text.delta"
    OUTPUT_TEXT_ANNOTATION_ADDED = "response.output_text.annotation.added"
    OUTPUT_TEXT_DONE = "response.output_text.done"
    REASONING_SUMMARY_TEXT_DELTA = "response.reasoning_summary_text.delta"
    REASONING_SUMMARY_TEXT_DONE = "response.reasoning_summary_text.done"
    # The spec spells the summary-part pair with an underscore before
    # ``part``; earlier releases emitted ``response.reasoning_summary.part.*``,
    # which neither the spec nor OpenAI's reference defines.
    REASONING_SUMMARY_PART_ADDED = "response.reasoning_summary_part.added"
    REASONING_SUMMARY_PART_DONE = "response.reasoning_summary_part.done"
    FUNCTION_CALL_ARGS_DELTA = "response.function_call_arguments.delta"
    FUNCTION_CALL_ARGS_DONE = "response.function_call_arguments.done"
    CUSTOM_TOOL_CALL_INPUT_DELTA = "response.custom_tool_call_input.delta"
    CUSTOM_TOOL_CALL_INPUT_DONE = "response.custom_tool_call_input.done"
    REFUSAL_DELTA = "response.refusal.delta"
    REFUSAL_DONE = "response.refusal.done"


# --- Status <-> Reason mappings ---

# from_provider: response status -> IR finish reason (simple cases)
RESPONSES_STATUS_TO_REASON: dict[str, str] = {
    "completed": "stop",
    "failed": "error",
    "cancelled": "cancelled",
}

# from_provider: incomplete_details.reason -> IR finish reason
RESPONSES_INCOMPLETE_REASON_TO_IR: dict[str, str] = {
    "max_output_tokens": "length",
    "content_filter": "content_filter",
}

# to_provider: IR finish reason -> response status
RESPONSES_REASON_TO_STATUS: dict[str, str] = {
    "stop": "completed",
    "length": "incomplete",
    "error": "failed",
    "tool_calls": "completed",
    "content_filter": "incomplete",
    "cancelled": "cancelled",
    "refusal": "completed",
}

# to_provider: IR finish reason -> incomplete_details.reason
RESPONSES_REASON_TO_INCOMPLETE_REASON: dict[str, str] = {
    "length": "max_output_tokens",
    "content_filter": "content_filter",
}

# to_provider: response status -> the terminal stream event that closes it.
# The spec allows exactly three terminal events, and the choice is not free:
# it has to agree with the ``status`` the response payload carries.  A
# ``cancelled`` response has no terminal event in the spec (there is no
# ``response.cancelled``); it falls back to ``response.completed``.
RESPONSES_TERMINAL_EVENT_BY_STATUS: dict[str, str] = {
    "failed": ResponsesEventType.RESPONSE_FAILED,
    "incomplete": ResponsesEventType.RESPONSE_INCOMPLETE,
}

#: The events that close a stream, whatever status the turn ended with.  A
#: body writer reads the response payload off whichever one arrives.
TERMINAL_EVENTS: frozenset[str] = frozenset(
    {
        ResponsesEventType.RESPONSE_COMPLETED,
        ResponsesEventType.RESPONSE_FAILED,
        ResponsesEventType.RESPONSE_INCOMPLETE,
    }
)

# Envelope for the error event that precedes ``response.failed`` when the
# source turn carried no error object of its own.
RESPONSES_FAILURE_ERROR: dict[str, str] = {
    "code": "server_error",
    "message": "The response failed before it could complete.",
}


# --- ID generation ---


def generate_message_id(response_id: str, index: int = 0) -> str:
    """Generate a deterministic message item ID.

    A response can carry more than one message item (an upstream that
    reports its commentary apart from its final answer streams two), and
    clients key output items by id, so every item needs its own.  Mixing
    the item's position into the seed gives that without giving up the
    idempotence of :func:`generate_reasoning_id` — converting the same IR
    twice yields the same ids.

    Falls back to a random UUID when no response_id is available.

    Args:
        response_id: Response the item belongs to.
        index: Position of the item among the response's message items.

    Returns:
        The item ID (e.g. ``msg_9f2c...``).
    """
    if response_id:
        seed = f"{response_id}:message:{index}"
        return f"msg_{hashlib.sha256(seed.encode()).hexdigest()[:24]}"
    return f"msg_{uuid.uuid4().hex[:24]}"


def generate_reasoning_id(response_id: str, index: int = 0) -> str:
    """Generate a deterministic reasoning item ID.

    Uses SHA-256 to derive a stable ID from the response ID and
    reasoning item position, ensuring idempotent output across
    repeated conversions of the same IR response.

    Falls back to a random UUID when no response_id is available.
    """
    if response_id:
        seed = f"{response_id}:reasoning:{index}"
        return f"rs_{hashlib.sha256(seed.encode()).hexdigest()[:24]}"
    return f"rs_{uuid.uuid4().hex[:24]}"


# --- Preserve-mode echo fields ---

# Fields from the OpenAI Responses API response that are not captured in IR.
# These are request echo-back parameters, lifecycle metadata, and config that
# the Responses API includes in every response resource.
RESPONSES_PRESERVE_FIELDS: set[str] = {
    # Request echo-back
    "background",
    "frequency_penalty",
    "instructions",
    "max_output_tokens",
    "max_tool_calls",
    "parallel_tool_calls",
    "presence_penalty",
    "previous_response_id",
    "prompt_cache_key",
    "prompt_cache_retention",
    "reasoning",
    "safety_identifier",
    "service_tier",
    "store",
    "temperature",
    "text",
    "tool_choice",
    "tools",
    "top_logprobs",
    "top_p",
    "truncation",
    "user",
    "metadata",
    # Lifecycle metadata
    "access_programs",
    "billing",
    "content_filters",
    "error",
    "incomplete_details",
    "moderation",
    "tool_usage",
}

# Fields the Open Responses spec requires in every response resource.
# When absent from echo, these are filled with null/default values.
RESPONSES_REQUIRED_DEFAULTS: dict[str, Any] = {
    "background": False,
    "completed_at": None,
    "error": None,
    "incomplete_details": None,
    "instructions": None,
    "max_output_tokens": None,
    "max_tool_calls": None,
    "metadata": {},
    "parallel_tool_calls": True,
    "previous_response_id": None,
    "prompt_cache_key": None,
    "reasoning": None,
    "safety_identifier": None,
    "service_tier": "default",
    "store": True,
    "temperature": 1,
    "text": {"format": {"type": "text"}},
    "tool_choice": "auto",
    "tools": [],
    "top_p": 1,
    "truncation": "disabled",
    "top_logprobs": 0,
    "frequency_penalty": 0,
    "presence_penalty": 0,
}


# --- Open Responses (vendor-neutral) variants ---------------------------------
#
# The Open Responses spec is the vendor-neutral superset; the OpenAI Responses
# API is a conforming profile.  The base converter uses these spec-level sets so
# it does not inject OpenAI-only lifecycle fields and does not assume
# server-side storage (``store`` is left to the client, i.e. stateless).

# OpenAI-specific lifecycle/echo fields absent from the spec.
_OPENAI_ONLY_PRESERVE_FIELDS: frozenset[str] = frozenset(
    {
        "access_programs",
        "billing",
        "content_filters",
        "moderation",
        "tool_usage",
    }
)

OPEN_RESPONSES_PRESERVE_FIELDS: set[str] = (
    RESPONSES_PRESERVE_FIELDS - _OPENAI_ONLY_PRESERVE_FIELDS
)

OPEN_RESPONSES_REQUIRED_DEFAULTS: dict[str, Any] = {
    k: v for k, v in RESPONSES_REQUIRED_DEFAULTS.items() if k != "store"
}
