"""A streamed intrinsic call a dialect cannot render is dropped, and now named
(#1862 decision 4, phase 2).

Chat Completions and Google Interactions drop a server call they have no
native form for, along with the fragments that follow it.  Both used to do so
silently (Messages already reported it); this pins that the drop is reported.
"""

from __future__ import annotations

import pytest

from llm_rosetta.converters.llm.chat_completions.converter import (
    ChatCompletionsConverter,
)
from llm_rosetta.converters.llm.google_interactions.converter import (
    GoogleInteractionsConverter,
)
from llm_rosetta.converters.llm.messages.converter import MessagesConverter
from llm_rosetta.ir.context import StreamContext
from llm_rosetta.ir.model.stream import ToolCallStartEvent
from llm_rosetta.ir.model.passthrough import ProviderPassthroughEvent


def _intrinsic_start(kind: str) -> ToolCallStartEvent:
    return ToolCallStartEvent(
        type="tool_call_start",
        tool_call_id="c1",
        tool_name=kind,
        tool_type="intrinsic",
        intrinsic_kind=kind,
    )


#: ``shell`` is an Open Responses-only server tool: none of these three
#: dialects has a native form for it, so each must drop and report it.
@pytest.mark.parametrize(
    "converter",
    [ChatCompletionsConverter, GoogleInteractionsConverter, MessagesConverter],
)
def test_an_unrenderable_intrinsic_start_is_dropped_with_a_warning(converter):
    ctx = StreamContext()
    out = converter()._handle_ir_tool_call_start_to_p(_intrinsic_start("shell"), ctx)
    assert out == {}
    records = [(w.code, w.subject) for w in ctx.warnings]
    assert ("dropped", "shell") in records


def test_a_mismatched_passthrough_event_is_dropped_with_a_warning():
    event = ProviderPassthroughEvent(
        type="provider_passthrough", provider="open_responses", payload={"x": 1}
    )
    ctx = StreamContext()
    out = ChatCompletionsConverter()._handle_ir_passthrough_to_p(event, ctx)
    assert out == {}
    assert [("dropped", "open_responses")] == [
        (w.code, w.subject) for w in ctx.warnings
    ]


def test_a_matching_passthrough_event_replays_without_a_warning():
    event = ProviderPassthroughEvent(
        type="provider_passthrough", provider="open_responses", payload={"x": 1}
    )
    ctx = StreamContext()
    from llm_rosetta.converters.llm.open_responses.converter import (
        OpenResponsesConverter,
    )

    out = OpenResponsesConverter()._handle_ir_passthrough_to_p(event, ctx)
    assert out == {"x": 1}
    assert list(ctx.warnings) == []
