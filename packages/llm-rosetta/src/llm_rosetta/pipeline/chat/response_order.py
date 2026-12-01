"""The response leg's ordered IR stages — one table, both paths read it (#1908).

The request leg already runs its policy passes in one declared order
(``write_request``).  The response leg had the mirror obligations scattered as
three inline calls in the body path and two in the streaming path, so the two
could drift: the stream path was missing one of the three, and nothing said
which order they ran in.  This module is that order.

**The whole response leg**, in order, both paths:

1. the target shim's ``response_body_transforms`` on the raw body (per chunk
   when streaming);
2. the target shim's ``pre_ir_transforms`` on the raw body (per chunk);
3. target → IR (one body, or one chunk at a time);
4. :data:`RESPONSE_STAGES` — the IR-level stages below, in this order;
5. IR → source (one body, or one event at a time);
6. the source shim's ``post_ir_transforms`` on the written body (per chunk).

Steps 1, 2 and 6 are body-field edits and stay where they are; steps 3, 4 and
5 are the IR leg.  Only step 4 is a capability-shaped decision, and this table
is its one home.

**What is *not* here.**  A stage whose rewrite needs the complete body has no
stream form, and the table says so in :attr:`ResponseStage.body_only_reason`
instead of pretending to run it per chunk.  ``restore-mcp-calls`` is the one:
the IR stream events carry no shape a writer renders as an MCP call, so marking
one on the way out would change nothing the client sees.

This leg is the *mirror* of the request leg rather than a copy of it: the
request stages decide what to drop or downgrade for the model, and the response
stages undo the marks those decisions left, so the client gets back the shape
it declared.  That is why the table is short — the request leg already did the
deciding, and a response stage with no request-side mark would be inventing a
second policy (#1908).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from llm_rosetta.ir.passes import (
    ToolNameMap,
    restore_client_tool_names,
    restore_mcp_calls,
)
from llm_rosetta.pipeline.enforcement import CustomToolRestorer

__all__ = [
    "RESPONSE_LEG_ORDER",
    "RESPONSE_STAGES",
    "ResponseStage",
    "ResponseState",
    "apply_body_stages",
    "apply_event_stages",
]

#: The whole response leg, named in order.  Both the body path and the
#: streaming path follow it; the IR slice (``ir-stages``) is
#: :data:`RESPONSE_STAGES`.  Data, not a loop: the shape of the legs differs
#: too much for one callable list, and the value here is that both paths name
#: the same sequence in one place.
RESPONSE_LEG_ORDER: tuple[str, ...] = (
    "target-response-body-transforms",
    "target-pre-ir-transforms",
    "target-to-ir",
    "ir-stages",
    "ir-to-source",
    "source-post-ir-transforms",
)


@dataclass(slots=True)
class ResponseState:
    """What the response stages read from the request leg.

    Attributes:
        custom_tools: The restorer for tool types the request leg downgraded.
            One instance per conversion, not per chunk: the stream form
            buffers argument fragments across chunks, so a fresh restorer on
            every chunk would drop a call's arguments.
        name_map: The rename map the request leg built.
        mcp_expanded: The MCP servers the request leg expanded into function
            members.
    """

    custom_tools: CustomToolRestorer
    name_map: ToolNameMap
    mcp_expanded: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class ResponseStage:
    """One ordered IR stage of the response leg.

    Attributes:
        name: The stage's name, as :data:`RESPONSE_LEG_ORDER` refers to it.
        body: The complete-body form.  Every stage has one.
        events: The stream form, ``None`` when the stage needs the whole body.
        body_only_reason: Why there is no stream form.  Empty when there is one.
    """

    name: str
    body: Callable[[dict[str, Any], ResponseState], None]
    events: Callable[[list[dict[str, Any]], ResponseState], list[dict[str, Any]]] | None
    body_only_reason: str = ""

    @property
    def runs_on_stream(self) -> bool:
        """Whether the stage has a per-chunk form."""
        return self.events is not None


def _restore_custom_calls(ir_response: dict[str, Any], state: ResponseState) -> None:
    state.custom_tools.restore_calls(ir_response)


def _restore_custom_events(
    events: list[dict[str, Any]], state: ResponseState
) -> list[dict[str, Any]]:
    return state.custom_tools.restore_events(events)


def _restore_names(ir_response: dict[str, Any], state: ResponseState) -> None:
    restore_client_tool_names(ir_response, name_map=state.name_map)


def _restore_name_events(
    events: list[dict[str, Any]], state: ResponseState
) -> list[dict[str, Any]]:
    restore_client_tool_names(events, name_map=state.name_map)
    return events


def _restore_mcp(ir_response: dict[str, Any], state: ResponseState) -> None:
    restore_mcp_calls(ir_response, set(state.mcp_expanded))


#: The IR stages of the response leg, in the order they run on both paths.
RESPONSE_STAGES: tuple[ResponseStage, ...] = (
    ResponseStage(
        name="restore-custom-tool-calls",
        body=_restore_custom_calls,
        events=_restore_custom_events,
    ),
    ResponseStage(
        name="restore-client-tool-names",
        body=_restore_names,
        events=_restore_name_events,
    ),
    ResponseStage(
        name="restore-mcp-calls",
        body=_restore_mcp,
        events=None,
        body_only_reason=(
            "The IR stream events carry no shape a writer renders as an MCP "
            "call, so marking a call on the way out would change nothing the "
            "client sees; a client that asked for one body still gets the "
            "mark, because that path folds the events back into a body first."
        ),
    ),
)


def apply_body_stages(
    ir_response: dict[str, Any], state: ResponseState
) -> dict[str, Any]:
    """Run every response stage on a complete IR response, in order.

    Args:
        ir_response: The turn, as the target reader or the event fold built
            it.  Mutated in place by every stage.
        state: What the stages read from the request leg.

    Returns:
        The same body, after every stage.
    """
    for stage in RESPONSE_STAGES:
        stage.body(ir_response, state)
    return ir_response


def apply_event_stages(
    events: list[dict[str, Any]], state: ResponseState
) -> list[dict[str, Any]]:
    """Run the stream-capable response stages on one chunk's IR events.

    A stage without a stream form is skipped, not emulated; see its
    :attr:`ResponseStage.body_only_reason`.

    Args:
        events: The IR events one upstream chunk produced.
        state: What the stages read from the request leg.

    Returns:
        The events to hand the source writer, in order.
    """
    for stage in RESPONSE_STAGES:
        if stage.events is None:
            continue
        events = stage.events(events, state)
    return events
