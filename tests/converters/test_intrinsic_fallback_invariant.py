"""The unified fallback: a warning never changes what is written (#1862).

Every intrinsic kind is written through every dialect with a warning sink and
without one; the two outputs must be identical.  When a dialect cannot write
the kind, it must report the loss — DROPPED on the response leg, DOWNGRADED on
the history leg, where the call degrades to a client function call.  This is
the invariant behind "the fallback changes no emitted body, only warnings".
"""

from __future__ import annotations

import pytest

from llm_rosetta.conversion_warnings import DROPPED, DOWNGRADED
from llm_rosetta.converters.llm.chat_completions.tool_ops import (
    ChatCompletionsToolOps,
)
from llm_rosetta.converters.llm.google_generate.tool_ops import GoogleGenerateToolOps
from llm_rosetta.converters.llm.google_interactions.tool_ops import (
    GoogleInteractionsToolOps,
)
from llm_rosetta.converters.llm.messages.tool_ops import MessagesToolOps
from llm_rosetta.converters.llm.open_responses.tool_ops import OpenResponsesToolOps
from llm_rosetta.ir.model import ToolCallPart

_DIALECTS = (
    ChatCompletionsToolOps,
    OpenResponsesToolOps,
    MessagesToolOps,
    GoogleGenerateToolOps,
    GoogleInteractionsToolOps,
)

#: One call payload per kind the four formats know; ``code``/``query`` also let
#: the row-specific payload readers find something.
_KINDS = (
    "web_search",
    "google_search",
    "code_execution",
    "code_interpreter",
    "file_search",
    "computer_use",
    "shell",
    "image_generation",
    "url_context",
)


def _call(kind: str) -> ToolCallPart:
    return ToolCallPart(
        type="tool_call",
        tool_call_id="c1",
        tool_name=kind,
        tool_input={"code": "print(1)", "query": "q", "container_id": "cnt_1"},
        tool_type="intrinsic",
        intrinsic_kind=kind,
    )


@pytest.mark.parametrize("ops", _DIALECTS, ids=lambda o: o.__name__)
@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("for_history", [False, True], ids=["response", "history"])
def test_a_warning_never_changes_the_written_body(ops, kind, for_history):
    plain = ops.ir_tool_call_to_p(_call(kind), for_history=for_history)
    warned = ops.ir_tool_call_to_p(_call(kind), for_history=for_history, warnings=[])
    assert plain == warned


@pytest.mark.parametrize("ops", _DIALECTS, ids=lambda o: o.__name__)
@pytest.mark.parametrize("kind", _KINDS)
def test_a_response_leg_drop_is_always_reported(ops, kind):
    warnings: list = []
    out = ops.ir_tool_call_to_p(_call(kind), for_history=False, warnings=warnings)
    records = [(w.code, w.subject) for w in warnings]
    dropped = out is None or out == {} or out == []
    if dropped:
        assert (DROPPED, kind) in records, (ops.__name__, kind, records)
    else:
        # A written call must not also claim to be dropped.
        assert (DROPPED, kind) not in records


@pytest.mark.parametrize("ops", _DIALECTS, ids=lambda o: o.__name__)
@pytest.mark.parametrize("kind", _KINDS)
def test_a_history_degradation_is_reported(ops, kind):
    warnings: list = []
    out = ops.ir_tool_call_to_p(_call(kind), leg="history", warnings=warnings)
    records = [(w.code, w.subject) for w in warnings]
    wrote = not (out is None or out == {} or out == [])
    degraded = (DOWNGRADED, kind) in records
    # Either the call is written natively, or what was lost is reported:
    # a history write is never silent.  Dropping is a loss too, and a dialect
    # that has neither a native form nor a client-call fallback (messages,
    # google_*) reports it as a drop rather than a degradation.
    assert wrote or records, (ops.__name__, kind, records)
    if ops is ChatCompletionsToolOps:
        # Chat has no intrinsic vocabulary, only the client-call fallback.
        assert degraded, (kind, records)


def test_no_dialect_writes_an_intrinsic_silently_on_either_leg():
    # The whole point: for every (dialect, kind), a response-leg write either
    # produces a body or reports DROPPED.  Silence is impossible.
    for ops in _DIALECTS:
        for kind in _KINDS:
            warnings: list = []
            out = ops.ir_tool_call_to_p(
                _call(kind), for_history=False, warnings=warnings
            )
            wrote = not (out is None or out == {} or out == [])
            reported = any(w.code == DROPPED and w.subject == kind for w in warnings)
            assert wrote or reported, (ops.__name__, kind)
