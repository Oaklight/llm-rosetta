"""OpenAI Responses API stream context with provider-specific state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from llm_rosetta.ir.context import StreamContext


@dataclass
class ReasoningItemState:
    """One reasoning item being assembled on the outbound stream.

    ``encrypted_content`` is cryptographically bound to ``item_id``
    upstream, so the two must stay together: replaying a blob under
    another item's id fails verification on the next turn.
    """

    item_id: str
    output_index: int = -1
    accumulated_text: str = ""
    encrypted_content: str = ""
    output_item_done_emitted: bool = False


@dataclass
class ContentPartState:
    """One content part of an outbound message item.

    A message item can carry several parts (output text then a refusal, or
    two refusals in sequence).  Each part keeps its own ``content_index``,
    accumulator and done flag, so parts do not merge into one another on the
    wire (#2109).
    """

    content_index: int
    part_type: str = "output_text"
    #: The IR content block that opened this part, so that block's end closes
    #: this part and no other block's does.
    block_index: int = -1
    accumulated: str = ""
    done_emitted: bool = False
    #: Whether the part is currently open (announced, not yet closed).
    open: bool = True


@dataclass
class MessageItemState:
    """One message item being assembled on the outbound stream.

    A turn can hold several: an upstream that reports its commentary apart
    from its final answer streams two message items, and each carries its
    own id, phase and accumulated text.  Collapsing them into one slot
    merges the items client-side, which renders the reply twice (#997).

    Each item holds its content parts in ``content_index`` order.  The
    ``accumulated_text``, ``accumulated_refusal``, ``content_part_type``,
    ``block_index``, ``content_part_open`` and ``content_part_done_emitted``
    attributes are compatibility views over the item's current part.
    """

    item_id: str
    output_index: int = -1
    phase: str = ""
    #: Id of the upstream item this one mirrors (IR → Responses leg).  Kept
    #: so a later text block can tell a continuation of the same item from
    #: the start of a new one.
    source_item_id: str = ""
    parts: list[ContentPartState] = field(default_factory=list)
    output_item_done_emitted: bool = False

    def add_part(
        self, content_part_type: str = "output_text", block_index: int = -1
    ) -> ContentPartState:
        """Append a new content part and return it."""
        part = ContentPartState(
            content_index=len(self.parts),
            part_type=content_part_type,
            block_index=block_index,
        )
        self.parts.append(part)
        return part

    @property
    def current_part(self) -> ContentPartState | None:
        """The most recently opened content part of this item."""
        return self.parts[-1] if self.parts else None

    def _ensure_part(self, part_type: str | None = None) -> ContentPartState:
        part = self.current_part
        if part is None:
            part = self.add_part(part_type or "output_text")
        return part

    def _accumulated_of(self, part_type: str) -> str:
        return "".join(
            part.accumulated for part in self.parts if part.part_type == part_type
        )

    def _set_accumulated(self, part_type: str, value: str) -> None:
        part = self.current_part
        if part is None or part.part_type != part_type:
            part = self.add_part(part_type)
        part.accumulated = value

    @property
    def accumulated_text(self) -> str:
        return self._accumulated_of("output_text")

    @accumulated_text.setter
    def accumulated_text(self, value: str) -> None:
        self._set_accumulated("output_text", value)

    @property
    def accumulated_refusal(self) -> str:
        return self._accumulated_of("refusal")

    @accumulated_refusal.setter
    def accumulated_refusal(self, value: str) -> None:
        self._set_accumulated("refusal", value)

    @property
    def content_part_type(self) -> str:
        part = self._ensure_part()
        return part.part_type

    @content_part_type.setter
    def content_part_type(self, value: str) -> None:
        self._ensure_part().part_type = value

    @property
    def block_index(self) -> int:
        part = self._ensure_part()
        return part.block_index

    @block_index.setter
    def block_index(self, value: int) -> None:
        self._ensure_part().block_index = value

    @property
    def content_part_open(self) -> bool:
        part = self._ensure_part()
        return part.open

    @content_part_open.setter
    def content_part_open(self, value: bool) -> None:
        self._ensure_part().open = value

    @property
    def content_part_done_emitted(self) -> bool:
        part = self._ensure_part()
        return part.done_emitted

    @content_part_done_emitted.setter
    def content_part_done_emitted(self, value: bool) -> None:
        self._ensure_part().done_emitted = value


@dataclass
class InboundParts:
    """Per-stream reader state for Responses wire parts and message items."""

    blocks: dict[tuple[int, int], int] = field(default_factory=dict)
    refusal_lengths: dict[tuple[int, int], int] = field(default_factory=dict)
    #: The message item currently streaming inbound and its phase, with the
    #: phase of every announced item by id.  Kept here rather than on the
    #: context subclass so a caller supplying a base StreamContext still gets
    #: item identity, and contexts sharing metadata stay independent.
    message_item_id: str = ""
    message_phase: str = ""
    message_phases: dict[str, str] = field(default_factory=dict)

    @classmethod
    def for_context(cls, context: StreamContext) -> InboundParts:
        """Keep reader state on the caller's stream, even for the public base type."""
        # Metadata may be shared across contexts. Keep this private to the
        # instance, and leave lifecycle updates on the original context.
        state = vars(context).get("_responses_inbound_parts")
        if state is None:
            state = cls()
            vars(context)["_responses_inbound_parts"] = state
        return state


@dataclass
class OpenResponsesStreamContext(StreamContext):
    """Stream context with OpenAI Responses API specific state.

    Extends the base StreamContext with fields needed for Responses API
    stream conversion, including output item tracking, text accumulation,
    and item-to-call-id resolution.

    Attributes:
        item_id_to_call_id: Reverse mapping from Responses item_id to
            tool call_id for function call argument delta resolution.
        _message_items: Message items assembled outbound (IR → Responses),
            in arrival order.  ``current_message_item`` is the one being
            written.
    """

    # Message item tracking
    item_id_to_call_id: dict[str, str] = field(default_factory=dict)
    _message_items: list[MessageItemState] = field(default_factory=list, repr=False)
    _sequence_number: int = 0

    # Unified output item counter — allocates output_index for all item
    # types (reasoning, message, tool call).  Call next_output_index()
    # ONLY when emitting output_item.added.
    _output_item_counter: int = 0

    # Tool call output_index storage (call_id → assigned index)
    _tool_call_output_indices: dict[str, int] = field(default_factory=dict, repr=False)

    # Tool calls whose done frames were already written — at their content
    # block's end, or by the finish flush.  A call is closed once: the block
    # end closes it as soon as its arguments are complete, and the finish
    # flush skips what is already closed instead of writing a second
    # ``function_call_arguments.done``.
    _closed_tool_calls: set[str] = field(default_factory=set, repr=False)

    # Server tool result items emitted outbound, with the output index each
    # was announced at.  They are whole items with no deltas, so the completed
    # response has to be told about them here or it silently omits what the
    # stream just announced.
    _result_items: list[tuple[int, dict[str, Any]]] = field(
        default_factory=list, repr=False
    )

    # Opaque items the stream replayed as passthrough frames (an
    # ``mcp_list_tools``, an ``mcp_approval_request``, ...), by the output
    # index each was announced at.  The frames carry the whole item and no
    # delta follows, so the completed response learns about it here or not at
    # all; a later frame of the same index replaces the earlier one.
    _passthrough_items: dict[int, dict[str, Any]] = field(
        default_factory=dict, repr=False
    )

    # Group of each tool call (call_id → group), for tools that were
    # flattened out of a `namespace` container on the request leg.  Recorded
    # at tool_call_start so the later completed/done items can restore it.
    _tool_call_groups: dict[str, str] = field(default_factory=dict, repr=False)

    # What the provider returned for a call it ran itself (call_id → the
    # ``output`` or ``error`` an ``mcp_call`` item carries).  An ``mcp_call``
    # has no result item of its own: its result rides on the call, and the
    # stream announces it when the call's item is done.
    _mcp_call_results: dict[str, dict[str, Any]] = field(
        default_factory=dict, repr=False
    )

    # Reasoning items being assembled outbound (IR → Responses), in
    # arrival order.  A turn can hold several — one per stretch of
    # thinking between tool calls — and each carries its own
    # encrypted_content, so this cannot collapse to a single item.
    _reasoning_items: list[ReasoningItemState] = field(default_factory=list, repr=False)

    # Id of the reasoning item currently streaming inbound (Responses →
    # IR), used to tag deltas with their source item.  Separate from
    # _reasoning_items: inbound and outbound use different contexts.
    _inbound_reasoning_item_id: str = ""

    # The message item currently streaming inbound (Responses → IR).  The
    # text or refusal blocks that follow carry this id and phase, so the
    # write leg can tell one of the turn's message items from the next.
    # Inbound-only, like _inbound_reasoning_item_id.
    _inbound_message_item_id: str = ""
    _inbound_message_phase: str = ""
    #: Phase of every announced inbound message item, by item id.  A turn can
    #: announce several items before opening their content parts, so the
    #: latest announced id alone cannot name the item a part belongs to.
    _inbound_message_phases: dict[str, str] = field(default_factory=dict)

    # Whether this turn already wrote a refusal as a content part.  The finish
    # handler synthesises one from ``provider_metadata.refusal_text`` for a
    # source dialect that recorded a refusal no block held (#1314); when the
    # turn's own parts already carry it, opening a second one doubles the
    # words on the wire.
    _refusal_part_written: bool = False

    def start_message_item(
        self,
        item_id: str,
        output_index: int,
        *,
        phase: str = "",
        source_item_id: str = "",
        content_part_type: str = "output_text",
        block_index: int = -1,
    ) -> MessageItemState:
        """Begin a new outbound message item and return its state.

        Args:
            item_id: Id the item is emitted under.
            output_index: Its index in the response's output array.
            phase: Upstream phase, when the item reports one.
            source_item_id: Id of the upstream item it mirrors, if known.
            content_part_type: ``"output_text"`` or ``"refusal"``.
            block_index: The IR block that opened the item's content part.

        Returns:
            The new item state, also now the current one.
        """
        item = MessageItemState(
            item_id=item_id,
            output_index=output_index,
            phase=phase,
            source_item_id=source_item_id,
        )
        item.add_part(content_part_type, block_index)
        self._message_items.append(item)
        return item

    def message_part_for_block(
        self, block_index: int
    ) -> tuple[MessageItemState, ContentPartState] | None:
        """Return the message item and content part a block opened, if any."""
        for item in reversed(self._message_items):
            for part in reversed(item.parts):
                if part.block_index == block_index:
                    return item, part
        return None

    def message_item_for_source(self, source_item_id: str) -> MessageItemState | None:
        """Return the outbound message item that mirrors an upstream item."""
        for item in self._message_items:
            if item.source_item_id == source_item_id:
                return item
        return None

    @property
    def current_message_item(self) -> MessageItemState | None:
        """The most recently started outbound message item."""
        return self._message_items[-1] if self._message_items else None

    def reasoning_item(self, item_id: str) -> ReasoningItemState | None:
        """Return the outbound reasoning item with this id, if started."""
        for item in self._reasoning_items:
            if item.item_id == item_id:
                return item
        return None

    def start_reasoning_item(
        self, item_id: str, output_index: int
    ) -> ReasoningItemState:
        """Begin a new outbound reasoning item and return its state."""
        item = ReasoningItemState(item_id=item_id, output_index=output_index)
        self._reasoning_items.append(item)
        return item

    @property
    def current_reasoning_item(self) -> ReasoningItemState | None:
        """The most recently started outbound reasoning item, while open."""
        last = self._reasoning_items[-1] if self._reasoning_items else None
        return last if last and not last.output_item_done_emitted else None

    def next_output_index(self) -> int:
        """Allocate the next output_index.

        Call ONLY when emitting an output_item.added event.  Delta and
        done events must reference the index stored at added-time.
        """
        idx = self._output_item_counter
        self._output_item_counter += 1
        return idx

    @property
    def next_sequence_number(self) -> int:
        """The sequence number the next emitted event should carry.

        Responses numbers its stream events monotonically, so a
        synthesized terminal event has to continue the run the client
        has already consumed rather than restart it.
        """
        return self._sequence_number + 1

    @classmethod
    def from_base(cls, base: StreamContext) -> OpenResponsesStreamContext:
        """Create from a base StreamContext, preserving existing state.

        Args:
            base: The base StreamContext whose state should be carried over.

        Returns:
            A new OpenResponsesStreamContext with the base state copied.
        """
        ctx = cls()
        # Copy base StreamContext fields
        ctx.warnings = base.warnings
        ctx.options = base.options
        ctx.metadata = base.metadata
        ctx.response_id = base.response_id
        ctx.model = base.model
        ctx.created = base.created
        ctx.current_block_index = base.current_block_index
        ctx.tool_call_id_map = base.tool_call_id_map
        ctx.tool_call_item_id_map = base.tool_call_item_id_map
        ctx.pending_usage = base.pending_usage
        ctx.pending_finish = base.pending_finish
        ctx.pending_response = base.pending_response
        ctx._started = base._started
        ctx._ended = base._ended
        ctx._finished_choice_indexes = base._finished_choice_indexes
        ctx._tool_call_args = base._tool_call_args
        ctx._tool_call_order = base._tool_call_order
        ctx._tool_call_types = base._tool_call_types
        ctx._tool_call_intrinsic_kinds = base._tool_call_intrinsic_kinds
        ctx._dropped_intrinsic_calls = base._dropped_intrinsic_calls
        ctx._tool_call_index = base._tool_call_index
        ctx._next_tool_slot = base._next_tool_slot
        ctx._tool_slot_of = base._tool_slot_of
        # Subclass-only fields below start empty and are populated during
        # streaming, so they are not copied from `base` (which is a plain
        # StreamContext).  Listed here so a new field is not silently lost.
        # _tool_call_output_indices: allocated during streaming
        # _tool_call_groups: populated at tool_call_start events
        # _reasoning_items: appended as reasoning items start
        # _inbound_reasoning_item_id: set at reasoning output_item events
        # _message_items: appended as message items start
        # _inbound_message_item_id / _inbound_message_phase: set at message
        #   output_item events
        return ctx

    def register_tool_call_item(self, tool_call_id: str, item_id: str) -> None:
        """Register tool call item with reverse item_id mapping.

        Extends the base implementation to also populate
        ``item_id_to_call_id`` for Responses API delta resolution.

        Args:
            tool_call_id: The stable tool correlation identifier.
            item_id: The Responses output item identifier for the function call.
        """
        super().register_tool_call_item(tool_call_id, item_id)
        if tool_call_id and item_id:
            self.item_id_to_call_id[item_id] = tool_call_id
