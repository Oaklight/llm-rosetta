"""Wire-type vocabularies shared by body detection and the converters.

:mod:`llm_rosetta.formats` is the foundation the converters read, and a body
detector lives here: detection must never import ``converters``.  A vocabulary
that a converter branches on therefore lives here too, so adding a wire type to
a category reaches both the converter and detection in one edit.

Two deliberate exceptions keep detection honest.  A type newly gained by a
detection vocabulary that another dialect also uses is listed in
``DETECTION_SHARED_WIRE_TYPES``: conversion knows it, detection leaves it out
because the body cannot be attributed.  ``function_call`` is shared too, but it
was already in the Responses detection set before this split, so it keeps its
historical Responses attribution instead of joining that set.

Each aggregate set is composed from the smaller sets beside it.  Add a type to
its category, never to the aggregate; the modules that consume a vocabulary
import it by name and never restate its members.  Where a converter owns a
handler table (the Responses MCP items, the Interactions server types), a test
pins the category to that table, so a one-sided edit fails instead of silently
dropping a type.
"""

from __future__ import annotations

__all__ = [
    "ANTHROPIC_CONTENT_TYPES",
    "ANTHROPIC_DETECTABLE_CONTENT_TYPES",
    "ANTHROPIC_DOCUMENT_BLOCK",
    "ANTHROPIC_IMAGE_BLOCK",
    "ANTHROPIC_MCP_BLOCK_TYPES",
    "ANTHROPIC_MCP_CALL_BLOCK",
    "ANTHROPIC_MCP_LISTING_BLOCK",
    "ANTHROPIC_MCP_RESULT_BLOCK",
    "ANTHROPIC_REDACTED_THINKING_BLOCK",
    "ANTHROPIC_SERVER_TOOL_RESULT_SUFFIX",
    "ANTHROPIC_SERVER_TOOL_USE_BLOCK",
    "ANTHROPIC_TEXT_BLOCK",
    "ANTHROPIC_THINKING_BLOCK",
    "ANTHROPIC_TOOL_RESULT_BLOCK",
    "ANTHROPIC_TOOL_USE_BLOCK",
    "DECISION_QUESTION_TYPES",
    "DETECTION_SHARED_WIRE_TYPES",
    "INTERACTIONS_CONTENT_PART_TYPES",
    "INTERACTIONS_CORE_STEP_TYPES",
    "INTERACTIONS_DETECTABLE_STEP_TYPES",
    "INTERACTIONS_FUNCTION_CALL_STEP",
    "INTERACTIONS_FUNCTION_RESULT_STEP",
    "INTERACTIONS_MCP_CALL_STEP",
    "INTERACTIONS_MCP_RESULT_STEP",
    "INTERACTIONS_MCP_STEP_TYPES",
    "INTERACTIONS_MODEL_OUTPUT_STEP",
    "INTERACTIONS_SERVER_CALL_STEP_TYPES",
    "INTERACTIONS_SERVER_RESULT_STEP_TYPES",
    "INTERACTIONS_STEP_TYPES",
    "INTERACTIONS_THOUGHT_STEP",
    "INTERACTIONS_USER_INPUT_STEP",
    "OPENAI_DECISIONS_IR_TO_WIRE_TYPE",
    "OPENAI_DECISIONS_WIRE_TO_IR_TYPE",
    "RESPONSES_DETECTABLE_ITEM_TYPES",
    "RESPONSES_ITEM_TYPES",
    "RESPONSES_MCP_APPROVAL_REQUEST_ITEM",
    "RESPONSES_MCP_APPROVAL_RESPONSE_ITEM",
    "RESPONSES_MCP_ITEM_TYPES",
    "RESPONSES_MCP_LISTING_ITEM",
    "RESPONSES_MESSAGE_ITEM",
    "RESPONSES_OPAQUE_ITEM_TYPES",
    "RESPONSES_PASSTHROUGH_ITEM_TYPES",
    "RESPONSES_REASONING_ITEM",
    "RESPONSES_SYSTEM_EVENT_ITEM",
    "RESPONSES_TEXT_PART_TYPES",
    "RESPONSES_TOOL_CALL_TYPES",
    "RESPONSES_TOOL_RESULT_TYPES",
    "SYSTEMONE_IR_TO_WIRE_TYPE",
    "SYSTEMONE_WIRE_TO_IR_TYPE",
]

# ---------------------------------------------------------------------------
# OpenAI Responses item types
# ---------------------------------------------------------------------------

#: An item that carries text content.
RESPONSES_MESSAGE_ITEM = "message"

#: An item that carries a reasoning trace.
RESPONSES_REASONING_ITEM = "reasoning"

#: An item that records a provider-side event with no IR form of its own.
RESPONSES_SYSTEM_EVENT_ITEM = "system_event"

#: Item types that carry a client or provider tool call.
RESPONSES_TOOL_CALL_TYPES = frozenset(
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

#: Item types that answer a tool call.
RESPONSES_TOOL_RESULT_TYPES = frozenset(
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

#: MCP listing and approval items (they carry an IR MCP part, not a call).
RESPONSES_MCP_LISTING_ITEM = "mcp_list_tools"
RESPONSES_MCP_APPROVAL_REQUEST_ITEM = "mcp_approval_request"
RESPONSES_MCP_APPROVAL_RESPONSE_ITEM = "mcp_approval_response"
RESPONSES_MCP_ITEM_TYPES = frozenset(
    {
        RESPONSES_MCP_LISTING_ITEM,
        RESPONSES_MCP_APPROVAL_REQUEST_ITEM,
        RESPONSES_MCP_APPROVAL_RESPONSE_ITEM,
    }
)

#: Input items the converter passes through across providers.
RESPONSES_PASSTHROUGH_ITEM_TYPES = frozenset(
    {"tool_search_call", "tool_search_output", "additional_tools"}
)

#: Items with no IR equivalent, kept for a same-format round trip only.
RESPONSES_OPAQUE_ITEM_TYPES = frozenset({"compaction"})

#: Content-part types an input list may start with.
RESPONSES_TEXT_PART_TYPES = frozenset({"input_text", "output_text"})

#: Every item type the Responses converter reads.  Detection uses
#: ``RESPONSES_DETECTABLE_ITEM_TYPES`` below, which leaves out the spellings
#: shared with another dialect (``file_search_call``).
RESPONSES_ITEM_TYPES = frozenset(
    {
        RESPONSES_MESSAGE_ITEM,
        RESPONSES_REASONING_ITEM,
        RESPONSES_SYSTEM_EVENT_ITEM,
        *RESPONSES_TOOL_CALL_TYPES,
        *RESPONSES_TOOL_RESULT_TYPES,
        *RESPONSES_MCP_ITEM_TYPES,
        *RESPONSES_PASSTHROUGH_ITEM_TYPES,
        *RESPONSES_OPAQUE_ITEM_TYPES,
        *RESPONSES_TEXT_PART_TYPES,
    }
)

#: Wire spellings newly gained by a *detection* vocabulary that another
#: dialect also uses.  Detection leaves them out because the body cannot be
#: attributed, while conversion keeps them in both complete sets.  The
#: criterion is the detection vocabulary, not conversion: ``function_call`` is
#: shared in both, but it was already in the Responses detection set before
#: this split, so it keeps its historical attribution instead of joining here.
DETECTION_SHARED_WIRE_TYPES = frozenset({"file_search_call"})

#: The item types detection may use: the full converter vocabulary minus the
#: shared spellings.
RESPONSES_DETECTABLE_ITEM_TYPES = RESPONSES_ITEM_TYPES - DETECTION_SHARED_WIRE_TYPES

# ---------------------------------------------------------------------------
# Anthropic Messages content-block types
# ---------------------------------------------------------------------------

ANTHROPIC_TEXT_BLOCK = "text"
ANTHROPIC_IMAGE_BLOCK = "image"
ANTHROPIC_DOCUMENT_BLOCK = "document"
ANTHROPIC_TOOL_USE_BLOCK = "tool_use"
ANTHROPIC_SERVER_TOOL_USE_BLOCK = "server_tool_use"
ANTHROPIC_TOOL_RESULT_BLOCK = "tool_result"
ANTHROPIC_THINKING_BLOCK = "thinking"
ANTHROPIC_REDACTED_THINKING_BLOCK = "redacted_thinking"

#: Anthropic's MCP connector blocks.
ANTHROPIC_MCP_CALL_BLOCK = "mcp_tool_use"
ANTHROPIC_MCP_RESULT_BLOCK = "mcp_tool_result"
ANTHROPIC_MCP_LISTING_BLOCK = "mcp_tool_listing"
ANTHROPIC_MCP_BLOCK_TYPES = frozenset(
    {
        ANTHROPIC_MCP_CALL_BLOCK,
        ANTHROPIC_MCP_RESULT_BLOCK,
        ANTHROPIC_MCP_LISTING_BLOCK,
    }
)

#: Suffix of a provider tool's result block (``web_search_tool_result``, …).
ANTHROPIC_SERVER_TOOL_RESULT_SUFFIX = "_tool_result"

#: Every content block the Messages converter reads or writes.
ANTHROPIC_CONTENT_TYPES = frozenset(
    {
        ANTHROPIC_TEXT_BLOCK,
        ANTHROPIC_IMAGE_BLOCK,
        ANTHROPIC_DOCUMENT_BLOCK,
        ANTHROPIC_TOOL_USE_BLOCK,
        ANTHROPIC_SERVER_TOOL_USE_BLOCK,
        ANTHROPIC_TOOL_RESULT_BLOCK,
        ANTHROPIC_THINKING_BLOCK,
        ANTHROPIC_REDACTED_THINKING_BLOCK,
        *ANTHROPIC_MCP_BLOCK_TYPES,
    }
)

#: Detection excludes ``text``: OpenAI Chat also carries a ``text`` block, so a
#: body with one is not attributable to Anthropic.  Every other block type is
#: Anthropic-only and does identify the format.
ANTHROPIC_DETECTABLE_CONTENT_TYPES = ANTHROPIC_CONTENT_TYPES - {ANTHROPIC_TEXT_BLOCK}

# ---------------------------------------------------------------------------
# Google Interactions step types
# ---------------------------------------------------------------------------

#: Content-part types an ``input`` list may carry.  The converter implements
#: text and image; detection recognises the full set so a content list still
#: identifies the format, and conversion reports the unsupported kinds.
INTERACTIONS_CONTENT_PART_TYPES = frozenset(
    {"text", "image", "audio", "document", "video"}
)

INTERACTIONS_USER_INPUT_STEP = "user_input"
INTERACTIONS_MODEL_OUTPUT_STEP = "model_output"
INTERACTIONS_THOUGHT_STEP = "thought"
INTERACTIONS_FUNCTION_CALL_STEP = "function_call"
INTERACTIONS_FUNCTION_RESULT_STEP = "function_result"

INTERACTIONS_MCP_CALL_STEP = "mcp_server_tool_call"
INTERACTIONS_MCP_RESULT_STEP = "mcp_server_tool_result"

#: The step types the message converter turns into IR messages.
INTERACTIONS_CORE_STEP_TYPES = frozenset(
    {
        INTERACTIONS_USER_INPUT_STEP,
        INTERACTIONS_MODEL_OUTPUT_STEP,
        INTERACTIONS_THOUGHT_STEP,
        INTERACTIONS_FUNCTION_CALL_STEP,
        INTERACTIONS_FUNCTION_RESULT_STEP,
    }
)

#: The MCP connector steps.
INTERACTIONS_MCP_STEP_TYPES = frozenset(
    {INTERACTIONS_MCP_CALL_STEP, INTERACTIONS_MCP_RESULT_STEP}
)

#: Provider-hosted tool steps, mirrored from the interactions rows of
#: :mod:`llm_rosetta.converters.base.tools.intrinsic_catalogue`.  The converter
#: projects those rows into its ``SERVER_CALL_TYPES``/``SERVER_RESULT_TYPES``
#: tables; a test pins these two sets to those tables.
INTERACTIONS_SERVER_CALL_STEP_TYPES = frozenset(
    {
        "google_search_call",
        "code_execution_call",
        "google_maps_call",
        "file_search_call",
        "url_context_call",
    }
)
INTERACTIONS_SERVER_RESULT_STEP_TYPES = frozenset(
    {
        "google_search_result",
        "code_execution_result",
        "google_maps_result",
        "file_search_result",
        "url_context_result",
    }
)

#: Every step type the Interactions converter reads.
INTERACTIONS_STEP_TYPES = (
    INTERACTIONS_CORE_STEP_TYPES
    | INTERACTIONS_MCP_STEP_TYPES
    | INTERACTIONS_SERVER_CALL_STEP_TYPES
    | INTERACTIONS_SERVER_RESULT_STEP_TYPES
)

#: The step types detection may use: the full converter vocabulary minus the
#: shared spellings.
INTERACTIONS_DETECTABLE_STEP_TYPES = (
    INTERACTIONS_STEP_TYPES - DETECTION_SHARED_WIRE_TYPES
)

# ---------------------------------------------------------------------------
# Decision question types
# ---------------------------------------------------------------------------

#: IR question type -> the System One (Jev) wire spelling.
SYSTEMONE_IR_TO_WIRE_TYPE: dict[str, str] = {
    "assertion": "noul",
    "choice": "choice",
    "score": "score",
}

#: The System One wire spelling -> IR question type.
SYSTEMONE_WIRE_TO_IR_TYPE: dict[str, str] = {
    wire: ir for ir, wire in SYSTEMONE_IR_TO_WIRE_TYPE.items()
}

#: IR question type -> the OpenAI Decisions wire spelling.
OPENAI_DECISIONS_IR_TO_WIRE_TYPE: dict[str, str] = {
    "assertion": "predicate",
    "choice": "choice",
    "score": "score",
}

#: The OpenAI Decisions wire spelling -> IR question type.
OPENAI_DECISIONS_WIRE_TO_IR_TYPE: dict[str, str] = {
    wire: ir for ir, wire in OPENAI_DECISIONS_IR_TO_WIRE_TYPE.items()
}

#: Every wire question type the decision formats define.  Detection runs at
#: the model-type level and cannot tell the two formats apart by body shape
#: (their routes do), so it accepts either spelling.  Adding a type to either
#: map above adds it here automatically.
DECISION_QUESTION_TYPES = frozenset(SYSTEMONE_WIRE_TO_IR_TYPE) | frozenset(
    OPENAI_DECISIONS_WIRE_TO_IR_TYPE
)
