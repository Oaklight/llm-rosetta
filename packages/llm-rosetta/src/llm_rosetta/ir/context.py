"""
LLM-Rosetta - Conversion Context

Lives in ``ir`` (not ``converters.base``) so ``ir.passes`` can use it without
depending on the converter layer; the 0.13.0 forwarder at
``converters.base.context`` was removed in 0.14.0.

Provides the context hierarchy for conversion pipelines:

- ``ConversionContext``: Base context for non-streaming conversions.
  Carries warnings, structured options, and opaque metadata through
  the conversion pipeline.
- ``StreamContext``: Extended context for streaming conversions.
  Adds session-level metadata, tool call tracking, lifecycle flags,
  and deferred event payloads on top of ConversionContext.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Literal

from llm_rosetta.conversion_warnings import WarningSink

logger = logging.getLogger(__name__)

MetadataMode = Literal["strip", "preserve"]

#: Where the request leg records the tool vocabulary it handed upstream.
#:
#: The response leg treats a provider-hosted call differently from a client
#: call of the same name, and only the request knows which one the upstream
#: was told to run.  See :meth:`ConversionContext.record_request_tool_vocabulary`.
_REQUEST_TOOL_VOCABULARY_KEY = "_request_tool_vocabulary"

#: Synchronous image downloader: ``url -> (bytes, content_type) | None``.
#:
#: The converter falls back to ``urllib`` when a context carries none, so a
#: library user needs no wiring.  A caller that already owns an HTTP stack —
#: the gateway — passes its own so conversion performs no I/O of its own.
ImageFetcher = Callable[[str], "tuple[bytes, str] | None"]


@dataclass
class ConversionContext:
    """Shared context for a conversion pipeline.

    Created once per conversion operation (request or response cycle)
    and threaded through converter methods to carry shared state.

    Attributes:
        warnings: Accumulated warnings from conversion steps.  A
            :class:`~.conversion_warnings.WarningSink`, so a plain
            ``append("...")`` still works and gains its provenance on the
            way in; see that module for why there is one sink and who
            reads it.
        options: Structured conversion options (e.g., ``output_format``,
            ``metadata_mode``).
        metadata: Opaque store for debugging and provider-specific state.
        session_key: The conversation this conversion belongs to, as the
            caller identified it, or ``None`` when it declared none.  Caches
            whose warm path spans requests (the per-session validation
            cursor) key on it; a caller that has no conversation leaves it
            ``None``, which shares one cursor between every such request.
    """

    warnings: WarningSink = field(default_factory=WarningSink)
    options: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    #: Downloader for URL images the target format needs as inline bytes.
    #: ``None`` keeps the converter's ``urllib`` default.
    image_fetcher: ImageFetcher | None = None
    #: The conversation a per-session cache may key on.  Never a guess: a
    #: caller that derived an identity from content leaves this ``None``.
    session_key: str | None = None

    @property
    def metadata_mode(self) -> MetadataMode:
        """Return the metadata preservation mode.

        Returns:
            ``"preserve"`` to capture and restore provider-specific fields,
            ``"strip"`` (default) for lossy semantic-only conversion.
        """
        return self.options.get("metadata_mode", "strip")

    def require_upstream_header(self, name: str, token: str) -> None:
        """Say that the body just written needs *token* in the header *name*.

        The writer knows what it wrote; the transport sends the header.  A
        header whose value is a comma list of tokens (``anthropic-beta``) is
        asked for one token at a time, and the transport merges the asked
        tokens with the provider's static value.  A body that needs nothing
        asks for nothing.

        Args:
            name: The header's name, lower case.
            token: One token of the header's value.
        """
        tokens = self.metadata.setdefault("_required_headers", {}).setdefault(name, [])
        if token not in tokens:
            tokens.append(token)

    def required_upstream_headers(self) -> dict[str, list[str]]:
        """The header tokens the written body asked for, by header name."""
        return {
            name: list(tokens)
            for name, tokens in self.metadata.get("_required_headers", {}).items()
        }

    def store_request_echo(self, params: dict[str, Any]) -> None:
        """Store request echo-back fields for later injection.

        Args:
            params: Provider-specific request parameters to echo back.
        """
        self.metadata["_request_echo"] = params

    def store_response_extras(self, extras: dict[str, Any]) -> None:
        """Store extra response fields not captured in IR.

        Args:
            extras: Provider-specific response fields to preserve.
        """
        self.metadata["_response_extras"] = extras

    def store_output_items_meta(self, meta: list[dict[str, Any]]) -> None:
        """Store per-output-item metadata for response reconstruction.

        Args:
            meta: List of metadata dicts, one per output item.
        """
        self.metadata["_output_items_meta"] = meta

    def get_echo_fields(self) -> dict[str, Any]:
        """Retrieve merged echo fields (response extras take priority).

        Returns:
            Merged dict of request echo + response extras.
        """
        echo = dict(self.metadata.get("_request_echo", {}))
        echo.update(self.metadata.get("_response_extras", {}))
        return echo

    def get_output_items_meta(self) -> list[dict[str, Any]]:
        """Retrieve per-output-item metadata.

        Returns:
            List of metadata dicts, or empty list if none stored.
        """
        return self.metadata.get("_output_items_meta", [])

    def record_request_tool_vocabulary(
        self,
        *,
        intrinsic_kinds: Iterable[str],
        function_names: Iterable[str],
    ) -> None:
        """Record the tool vocabulary the request handed to the upstream.

        A provider-hosted (intrinsic) call and a client function call can look
        identical on the wire, so a response reader cannot classify one from
        the call alone.  The request leg knows what it sent, so it states it
        once here and the response leg asks.

        Args:
            intrinsic_kinds: Canonical intrinsic kinds the request enabled
                upstream (possibly empty).
            function_names: Names of the ordinary tools the request declared.
                A call under one of these names is the client's, even when it
                also matches a hosted tool (see the response reader).
        """
        self.metadata[_REQUEST_TOOL_VOCABULARY_KEY] = {
            "intrinsic_kinds": frozenset(intrinsic_kinds),
            "function_names": frozenset(function_names),
        }

    def request_tool_vocabulary(
        self,
    ) -> tuple[frozenset[str] | None, frozenset[str]]:
        """Return the request's tool vocabulary as recorded by the request leg.

        Returns:
            ``(intrinsic_kinds, function_names)``.  ``intrinsic_kinds`` is
            ``None`` when no request leg ran on this context — a response
            converted on its own, where the reader has nothing but the wire to
            go on.  An empty frozenset means the request leg did run and
            enabled no hosted tool, which is a *different* answer.
        """
        vocabulary = self.metadata.get(_REQUEST_TOOL_VOCABULARY_KEY)
        if not isinstance(vocabulary, Mapping):
            return None, frozenset()
        kinds = vocabulary.get("intrinsic_kinds")
        names = vocabulary.get("function_names")
        return (
            frozenset(kinds) if kinds is not None else frozenset(),
            frozenset(names) if names is not None else frozenset(),
        )

    def bridge_request_tool_vocabulary(self, target: ConversionContext) -> None:
        """Copy the recorded request vocabulary onto another context.

        A stream processor starts each direction from a fresh
        :class:`StreamContext`; the request vocabulary belongs to the
        conversion, not to either direction, so it is handed to the context
        that reads the upstream stream.

        Args:
            target: The context the vocabulary is copied to.
        """
        vocabulary = self.metadata.get(_REQUEST_TOOL_VOCABULARY_KEY)
        if isinstance(vocabulary, Mapping):
            target.metadata[_REQUEST_TOOL_VOCABULARY_KEY] = dict(vocabulary)


@dataclass
class StreamContext(ConversionContext):
    """Maintains state across stream chunk conversions.

    Extends :class:`ConversionContext` with session-level metadata and
    per-block state to enable stateful stream transformations in
    Man-in-the-Middle scenarios.

    Attributes:
        response_id: Provider response ID (e.g., chatcmpl-xxx, msg_xxx).
        model: Model name from the provider response.
        created: Unix timestamp of the response creation.
        current_block_index: Current 0-based content block index.
        tool_call_id_map: Mapping from tool_call_id to tool_name.
        tool_call_item_id_map: Mapping from tool_call_id to item_id.
        pending_usage: Usage info stored by UsageEvent for later merging
            into a FinishEvent (prevents duplicate terminal events).
        pending_finish: Deferred finish event payload.
        pending_response: Deferred response.completed payload stored by
            FinishEvent, emitted by StreamEndEvent after usage is merged.
        pending_text: Text content deferred from a compound text+finish
            chunk (e.g. Google GenAI) so that it can be merged into the
            finish event and avoid inflating the output event count.
    """

    #: A stream context's losses belong to the stream leg, even when no
    #: pipeline lent it its sink (a converter used on its own).
    warnings: WarningSink = field(
        default_factory=lambda: WarningSink(leg="stream"),
    )

    # Session-level metadata
    response_id: str = ""
    model: str = ""
    created: int = 0
    current_block_index: int = -1
    current_block_type: str | None = None  # "text", "thinking", "tool_use", etc.

    # Tool call tracking
    tool_call_id_map: dict[str, str] = field(default_factory=dict)
    tool_call_item_id_map: dict[str, str] = field(default_factory=dict)
    block_index_to_tool_call_id: dict[int, str] = field(default_factory=dict)

    def bridge_block_tool_calls(self, target: StreamContext) -> None:
        """Hand the reader's block-to-call map to the writer's context.

        A stream reader knows which tool call opened at which content block
        (``block_index_to_tool_call_id``); the writer needs the same answer at
        ``content_block_end`` to close that call there instead of at the
        turn's finish.  The block-index event itself carries only the index,
        so the map is what joins the two legs.

        Args:
            target: The IR→source context the same stream is written on.
        """
        if self.block_index_to_tool_call_id:
            target.block_index_to_tool_call_id.update(self.block_index_to_tool_call_id)

    # Deferred event payloads
    pending_usage: dict | None = None
    # The highest cumulative usage a reader has turned into increments, per
    # field (see :meth:`usage_increment`).
    _usage_baseline: dict[str, Any] = field(default_factory=dict, repr=False)
    _usage_started: bool = field(default=False, repr=False)
    _usage_decrease_logged: bool = field(default=False, repr=False)
    preflight_usage: dict | None = None
    pending_finish: dict | None = None
    pending_response: dict | None = None
    pending_text: str | None = None

    # Lifecycle flags
    _started: bool = field(default=False, repr=False)
    _ended: bool = field(default=False, repr=False)
    _stream_end_deferred: bool = field(default=False, repr=False)
    _finished_choice_indexes: set[int] = field(default_factory=set, repr=False)

    # Tool call accumulation for streaming
    _tool_call_args: dict[str, str] = field(default_factory=dict, repr=False)
    _tool_call_order: list[str] = field(default_factory=list, repr=False)
    _tool_call_index: dict[str, int] = field(default_factory=dict, repr=False)
    _next_tool_slot: dict[int, int] = field(default_factory=dict, repr=False)
    _tool_slot_of: dict[tuple[int, str], int] = field(default_factory=dict, repr=False)
    _tool_call_types: dict[str, str] = field(default_factory=dict, repr=False)
    _tool_call_provider_metadata: dict[str, dict] = field(
        default_factory=dict, repr=False
    )
    # Canonical intrinsic kind of each tool call (call_id → kind), recorded
    # when a call registers so a later event (a finish flush, a done item) can
    # restore it without re-deriving it from the tool name.
    _tool_call_intrinsic_kinds: dict[str, str] = field(default_factory=dict, repr=False)
    # Provider-executed calls whose opening event a writer dropped because the
    # dialect has no native form for them.  The fragments and the finish flush
    # that follow must go the same way, or the stream ends up half-written: a
    # delta with no item to attach to, a completed item with no name.
    _dropped_intrinsic_calls: set[str] = field(default_factory=set, repr=False)

    def next_block_index(self) -> int:
        """Increment and return the next block index.

        Returns:
            The next 0-based block index.
        """
        self.current_block_index += 1
        return self.current_block_index

    def register_tool_call(
        self,
        tool_call_id: str,
        tool_name: str,
        tool_type: str = "function",
        provider_metadata: dict | None = None,
        intrinsic_kind: str = "",
    ) -> None:
        """Register a tool call ID to name mapping.

        Args:
            tool_call_id: The unique identifier for the tool call.
            tool_name: The name of the tool being called.
            tool_type: The type of tool call ("function" or "custom").
            provider_metadata: Provider-specific metadata to carry through the
                stream (e.g. a Google ``thought_signature``).
            intrinsic_kind: The canonical kind of an intrinsic (server) call,
                kept so a later flush or done item restores it without falling
                back to the tool name.
        """
        self.tool_call_id_map[tool_call_id] = tool_name
        self._tool_call_args[tool_call_id] = ""
        self._tool_call_types[tool_call_id] = tool_type
        if provider_metadata:
            self._tool_call_provider_metadata[tool_call_id] = provider_metadata
        if intrinsic_kind:
            self._tool_call_intrinsic_kinds[tool_call_id] = intrinsic_kind
        if tool_call_id not in self._tool_call_index:
            self._tool_call_index[tool_call_id] = len(self._tool_call_order)
            self._tool_call_order.append(tool_call_id)

    def get_tool_call_provider_metadata(self, tool_call_id: str) -> dict | None:
        """Get the provider metadata registered for a tool call, if any.

        Args:
            tool_call_id: The unique identifier for the tool call.

        Returns:
            The provider metadata dict, or ``None`` when absent.
        """
        return self._tool_call_provider_metadata.get(tool_call_id)

    def get_tool_type(self, tool_call_id: str) -> str:
        """Get tool type by tool call ID.

        Args:
            tool_call_id: The unique identifier for the tool call.

        Returns:
            The tool type ("function" or "custom"), defaults to "function".
        """
        return self._tool_call_types.get(tool_call_id, "function")

    def get_tool_call_intrinsic_kind(self, tool_call_id: str) -> str:
        """Get the canonical intrinsic kind registered for a tool call.

        Args:
            tool_call_id: The tool call identifier.

        Returns:
            The intrinsic kind, or ``""`` when the call is not an intrinsic
            one (or was registered without a kind).
        """
        return self._tool_call_intrinsic_kinds.get(tool_call_id, "")

    def drop_intrinsic_call(self, tool_call_id: str) -> None:
        """Record that a writer dropped this call's opening event.

        A dialect that cannot render a provider-executed call natively emits
        nothing for its start; everything that follows for the same call id —
        argument fragments, a finish flush — has to be dropped as well, so this
        is the mark the later writers consult.

        Args:
            tool_call_id: The tool call identifier.
        """
        self._dropped_intrinsic_calls.add(tool_call_id)

    def is_intrinsic_call_dropped(self, tool_call_id: str) -> bool:
        """Whether an opening event for this call was dropped.

        Args:
            tool_call_id: The tool call identifier.

        Returns:
            True when the call's start was dropped, so later events for it
            must not be written.
        """
        return tool_call_id in self._dropped_intrinsic_calls

    def set_tool_call_type(self, tool_call_id: str, tool_type: str) -> None:
        """Update the tool type for an already-registered call.

        Args:
            tool_call_id: The unique identifier for the tool call.
            tool_type: The new tool type ("function" or "custom").
        """
        self._tool_call_types[tool_call_id] = tool_type

    def register_tool_call_item(self, tool_call_id: str, item_id: str) -> None:
        """Register the Responses output item ID for a tool call.

        Args:
            tool_call_id: The stable tool correlation identifier.
            item_id: The Responses output item identifier for the function call.
        """
        if tool_call_id and item_id:
            self.tool_call_item_id_map[tool_call_id] = item_id

    def get_tool_call_item_id(self, tool_call_id: str) -> str:
        """Get the Responses output item ID for a tool call.

        Args:
            tool_call_id: The stable tool correlation identifier.

        Returns:
            The output item ID, or empty string if not found.
        """
        return self.tool_call_item_id_map.get(tool_call_id, "")

    def append_tool_call_args(self, tool_call_id: str, delta: str) -> None:
        """Append argument delta to accumulated tool call arguments.

        Args:
            tool_call_id: The tool call identifier.
            delta: The argument text delta to append.
        """
        if tool_call_id not in self._tool_call_args:
            self._tool_call_args[tool_call_id] = ""
            if tool_call_id not in self._tool_call_index:
                self._tool_call_index[tool_call_id] = len(self._tool_call_order)
                self._tool_call_order.append(tool_call_id)
        self._tool_call_args[tool_call_id] += delta

    def set_tool_call_args(self, tool_call_id: str, arguments: str) -> None:
        """Set the final arguments for a tool call.

        Args:
            tool_call_id: The tool call identifier.
            arguments: The complete arguments string.
        """
        self._tool_call_args[tool_call_id] = arguments

    def get_tool_name(self, tool_call_id: str) -> str:
        """Get tool name by tool call ID.

        Args:
            tool_call_id: The unique identifier for the tool call.

        Returns:
            The tool name, or empty string if not found.
        """
        return self.tool_call_id_map.get(tool_call_id, "")

    def get_tool_call_args(self, tool_call_id: str) -> str:
        """Get accumulated arguments for a tool call.

        Args:
            tool_call_id: The tool call identifier.

        Returns:
            The accumulated arguments string, or empty string if not found.
        """
        return self._tool_call_args.get(tool_call_id, "")

    def get_pending_tool_calls(self) -> list[tuple[str, str, str]]:
        """Get all registered tool calls with their accumulated arguments.

        Returns:
            List of (tool_call_id, tool_name, accumulated_args) tuples
            in the order they were registered.
        """
        result = []
        for call_id in self._tool_call_order:
            name = self.tool_call_id_map.get(call_id, "")
            args = self._tool_call_args.get(call_id, "")
            result.append((call_id, name, args))
        return result

    @property
    def tool_call_ids(self) -> list[str]:
        """Ordered list of registered tool call IDs."""
        return list(self._tool_call_order)

    @property
    def tool_call_count(self) -> int:
        """Number of registered tool calls."""
        return len(self._tool_call_order)

    def resolve_tool_call_id_by_index(self, index: int) -> str | None:
        """Look up a tool call ID by its positional index.

        Args:
            index: Zero-based position in registration order.

        Returns:
            The tool call ID, or None if the index is out of range.
        """
        if 0 <= index < len(self._tool_call_order):
            return self._tool_call_order[index]
        return None

    def claim_tool_call_slot(
        self, tool_call_id: str, choice_index: int, *, opening: bool = False
    ) -> int:
        """Give a tool call a slot in its choice.

        A writer whose wire counts tool calls per choice, from 0 and without
        gaps (Chat Completions), calls this for each call.  The slot does not
        depend on the position the source dialect gave the call.  A call that
        opens (``opening=True``) always takes the next free slot, so an IR
        stream with two starts that share one id gets two slots and later
        fragments follow the latest.  (A Chat Completions source that reuses an
        id yields only one start, so it stays one call.)  A fragment
        (``opening=False``) keeps the call's slot, or takes the next free one
        when its call never opened.

        Args:
            tool_call_id: The tool call ID.
            choice_index: The choice the call belongs to.
            opening: Whether the call opens now.

        Returns:
            The slot of the call.
        """
        key = (choice_index, tool_call_id)
        if opening or key not in self._tool_slot_of:
            slot = self._next_tool_slot.get(choice_index, 0)
            self._next_tool_slot[choice_index] = slot + 1
            self._tool_slot_of[key] = slot
        return self._tool_slot_of[key]

    def get_tool_call_index(self, tool_call_id: str) -> int | None:
        """Look up the positional index of a tool call ID.

        Args:
            tool_call_id: The tool call ID to look up.

        Returns:
            Zero-based index, or None if not registered.
        """
        return self._tool_call_index.get(tool_call_id)

    def mark_started(self) -> None:
        """Mark the stream as started."""
        self._started = True

    def mark_ended(self) -> None:
        """Mark the stream as ended."""
        self._ended = True

    def mark_choice_finished(self, choice_index: int) -> bool:
        """Record the first finish for a choice.

        Args:
            choice_index: Provider choice index.

        Returns:
            ``True`` only when this is the first finish for the choice.
        """
        if choice_index in self._finished_choice_indexes:
            return False
        self._finished_choice_indexes.add(choice_index)
        return True

    def is_choice_finished(self, choice_index: int) -> bool:
        """Return whether a choice has already emitted its first finish."""
        return choice_index in self._finished_choice_indexes

    @property
    def is_started(self) -> bool:
        """Whether the stream has been started."""
        return self._started

    @property
    def is_ended(self) -> bool:
        """Whether the stream has been ended."""
        return self._ended

    @property
    def next_sequence_number(self) -> int | None:
        """The sequence number a synthesized event should carry, if any.

        Only formats that number their stream events (OpenAI Responses)
        override this; everywhere else there is no sequence to continue.
        """
        return None

    @property
    def outbound_response_id(self) -> str:
        """The response ID as the client sees it, prefix included.

        ``response_id`` holds the bare stem: the source prefix is stripped
        on ingest and re-added by the converter on the way out. Anything
        synthesizing an event outside the converter must use this instead,
        or it will emit a second, differently-shaped ID for the same
        response.
        """
        stem = self.response_id
        if not stem:
            return ""
        prefix = self.options.get("response_id_prefix", "")
        if prefix and not stem.startswith(prefix):
            return f"{prefix}{stem}"
        return stem

    # Buffer convenience methods

    def buffer_usage(self, usage: Mapping[str, Any]) -> None:
        """Accumulate usage info for later merging into a terminal event.

        Several ``UsageEvent`` of one stream are *increments* (see
        :class:`~llm_rosetta.ir.model.stream.UsageEvent`): this adds numeric
        values (a nested detail dict field by field) and takes the latest of
        non-numeric ones, so that partial
        updates (input tokens first, output tokens later) are combined, and a
        field an event does not state contributes nothing.  The first event
        stores a copy.
        """
        self.pending_usage = add_usage(self.pending_usage, usage)

    def usage_increment(self, snapshot: Mapping[str, Any]) -> dict[str, Any] | None:
        """Turn a cumulative usage snapshot into an increment.

        A reader of a wire that repeats the running total (Google
        ``usageMetadata``, Anthropic ``message_delta``, an OpenAI-compatible
        endpoint that repeats ``usage``) calls this so that the ``UsageEvent``
        it emits are increments: the sum of the increments of a stream is its
        highest snapshot, field by field, nested detail dicts included.

        The first snapshot passes through whole, zeros included: a zero the
        wire reported is a fact (``cache_read_tokens: 0``), not an absence.
        After that each numeric field is a high-water mark: only a rise above
        the highest value seen counts, a field that is equal or lower
        contributes nothing, and a lower value (a zero placeholder, a snapshot
        that went down) resets nothing; the first such decrease of a stream is
        logged as a warning.  A field a snapshot does not state is untouched.
        A snapshot that adds nothing (or only newly reports zeros) returns ``None``,
        so no event is emitted.  A zero reported late on an otherwise identical
        snapshot is therefore dropped (no ``reasoning_tokens: 0`` event), as it
        was before; with growth in the same snapshot the zeros arrive.
        A non-numeric value is passed on when it differs from the last one.
        An increment after the first states ``prompt_tokens``,
        ``completion_tokens`` and ``total_tokens``, which
        :class:`~llm_rosetta.ir.model.response.UsageInfo` requires.

        Args:
            snapshot: The cumulative usage as the IR names it.

        Returns:
            The increment, or ``None`` when the snapshot adds nothing.
        """
        if not self._usage_started:
            self._usage_started = True
            self._usage_baseline = _deep_copy_usage(snapshot)
            return _deep_copy_usage(snapshot)
        decreases: list[str] = []
        delta = _usage_delta(self._usage_baseline, snapshot, "usage", decreases)
        if decreases and not self._usage_decrease_logged:
            self._usage_decrease_logged = True
            logger.warning(
                "Usage snapshot went down (%s); keeping the highest value seen, "
                "not a negative increment",
                ", ".join(decreases),
            )
        if not _states_a_change(delta):
            return None
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            delta.setdefault(key, 0)
        return delta

    def pop_pending_usage(self) -> dict[str, Any] | None:
        """Return and clear buffered pending usage, if any."""
        usage = self.pending_usage
        self.pending_usage = None
        return usage

    def buffer_finish(self, finish: dict[str, Any]) -> None:
        """Store finish event payload for later merging."""
        self.pending_finish = dict(finish)

    def pop_pending_finish(self) -> dict[str, Any] | None:
        """Return and clear buffered pending finish, if any."""
        finish = self.pending_finish
        self.pending_finish = None
        return finish


def add_usage(
    accumulated: Mapping[str, Any] | None, increment: Mapping[str, Any]
) -> dict[str, Any]:
    """Add one usage increment to the running usage.

    The consumer side of the contract on
    :class:`~llm_rosetta.ir.model.stream.UsageEvent`: numeric fields sum, a
    nested dict (the per-modality details) is added field by field, and any
    other value takes the latest one, except ``None``, which says "not stated"
    and keeps what is there.  A field the increment does not state, or states
    as zero, changes nothing.  Neither argument is modified.

    Args:
        accumulated: The usage so far, or ``None`` for the first increment.
        increment: One ``UsageEvent`` usage.

    Returns:
        The new running usage.
    """
    result: dict[str, Any] = {
        key: dict(value) if isinstance(value, dict) else value
        for key, value in (accumulated or {}).items()
    }
    for key, value in increment.items():
        current = result.get(key)
        if isinstance(value, Mapping):
            result[key] = add_usage(
                current if isinstance(current, dict) else None, value
            )
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            held = current if isinstance(current, (int, float)) else 0
            result[key] = held + value
        elif value is not None or key not in result:
            result[key] = value
    return result


def _deep_copy_usage(usage: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of a usage mapping with its nested detail dicts copied too."""
    return {
        key: _deep_copy_usage(value) if isinstance(value, Mapping) else value
        for key, value in usage.items()
    }


def _states_a_change(delta: Mapping[str, Any]) -> bool:
    """Whether a delta holds anything but zeros (a field newly reported as 0)."""
    for value in delta.values():
        if isinstance(value, Mapping):
            if _states_a_change(value):
                return True
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            if value != 0:
                return True
        else:
            return True
    return False


def _usage_delta(
    baseline: dict[str, Any],
    snapshot: Mapping[str, Any],
    path: str,
    decreases: list[str],
) -> dict[str, Any]:
    """The rise of *snapshot* over *baseline*, which it also raises.

    A numeric field is a high-water mark: only a rise counts; a lower value is
    recorded in *decreases* and changes nothing.
    """
    delta: dict[str, Any] = {}
    for key, value in snapshot.items():
        where = f"{path}.{key}"
        if isinstance(value, Mapping):
            inner = baseline.get(key)
            if not isinstance(inner, dict):
                inner = baseline[key] = {}
            nested = _usage_delta(inner, value, where, decreases)
            if nested:
                delta[key] = nested
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            previous = baseline.get(key)
            if not isinstance(previous, (int, float)) or isinstance(previous, bool):
                previous = None
            if previous is None:
                baseline[key] = value
                delta[key] = value
            elif value > previous:
                delta[key] = value - previous
                baseline[key] = value
            elif value < previous:
                decreases.append(f"{where}: {previous} -> {value}")
        elif key not in baseline or baseline[key] != value:
            baseline[key] = value
            delta[key] = value
    return delta


def carry_registered_call_identity(
    event: Any,
    context: StreamContext,
    tool_call_id: str,
    *,
    include_metadata: bool = True,
) -> None:
    """Copy a registered tool call's identity onto one of its later events.

    A provider delivers a call's opening block with everything on it — the
    canonical intrinsic kind, and metadata such as a Google thought signature —
    and its arguments in later fragments that name nothing but the call id.  A
    reader that hands each fragment on carries the call's identity onto it from
    here, so a fragment of a provider-executed call is not a nameless delta.

    Args:
        event: The IR event to carry the identity on (mutated in place).
        context: The stream context the call registered in.
        tool_call_id: The call the event belongs to.
        include_metadata: Whether to repeat the registered provider metadata.
            A dialect that sends the call whole (Google Generate) keeps its
            signature on the start event alone: one signature, one carrier.
    """
    intrinsic_kind = context.get_tool_call_intrinsic_kind(tool_call_id)
    if intrinsic_kind:
        event["intrinsic_kind"] = intrinsic_kind
    provider_metadata = (
        context.get_tool_call_provider_metadata(tool_call_id)
        if include_metadata
        else None
    )
    if provider_metadata:
        event["provider_metadata"] = dict(provider_metadata)
    tool_call_index = context.get_tool_call_index(tool_call_id)
    if tool_call_index is not None:
        event["tool_call_index"] = tool_call_index
