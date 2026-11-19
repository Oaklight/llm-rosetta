"""
LLM-Rosetta - Base Converter

定义转换器的基础接口（抽象基类，功能域组织）
Defines the basic interface for converters (abstract base class, functional domain organization)
"""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping, Sequence
import re
from typing import Any, cast

from llm_rosetta.ir.model.constraints import RequestConstraints
from llm_rosetta.ir.model.passthrough import ProviderPassthroughEvent
from llm_rosetta.ir.model.request import IRInputItem, IRRequest
from llm_rosetta.ir.model.response import IRResponse, UsageInfo
from llm_rosetta.ir.model.stream import (
    CitationDeltaEvent,
    IRStreamEvent,
    ApprovalRequestEvent,
    RefusalDeltaEvent,
)
from llm_rosetta.ir.model.validation import (
    validate_ir_request,
    validate_ir_response,
    validate_messages,
    validate_tools,
)
from llm_rosetta.ir.context import ConversionContext, StreamContext
from .tools import assign_tool_batch_ids, strip_orphaned_tool_config
from ...ir.primitives.finish_reason import (
    client_tool_calls_in,
    reason_for_completed_turn,
)
from ...ir.tools.orphan_fix import UnrepairableToolHistory, normalize_tool_pairing
from .errors import ConversionError
from .helpers import strip_internal_metadata
from .helpers.citations import report_dropped_citation
from .helpers.extensions import (
    extension_loss_warning,
    own_extensions,
    unowned_extensions,
)
from .passthrough import merge_provider_output_items
from ...conversion_warnings import DROPPED, records_on_leg, report_loss
from ...ir.passes.request_constraints import apply_request_constraints


class BaseConverter(ABC):
    """转换器基类，定义统一的转换接口（功能域组织）
    Base class for converters, defines a unified conversion interface (functional domain organization)

    新的设计原则：
    - 按功能域组织：content, tools, messages, configs
    - 明确的转换层次：content → messages → requests/responses
    - 组合模式：子类通过类属性指定使用的ops类
    - 保持高层接口简洁：只暴露必要的转换方法

    New design principles:
    - Organized by functional domains: content, tools, messages, configs
    - Clear conversion hierarchy: content → messages → requests/responses
    - Composition pattern: subclasses specify ops classes via class attributes
    - Keep high-level interface simple: only expose necessary conversion methods
    """

    # 子类需要指定使用的ops类（按功能域组织）
    # Subclasses should specify the ops classes to use (organized by functional domains)
    content_ops_class: type | None = None
    tool_ops_class: type | None = None
    message_ops_class: type | None = None
    config_ops_class: type | None = None

    # Instance-level ops (set by subclass __init__).
    # Declared here so the type checker sees them on BaseConverter.
    tool_ops: Any
    message_ops: Any

    # Converter identity tag for cache key namespacing.
    # Subclasses MUST set this to a unique string (e.g. "messages").
    _CONVERTER_TAG: str = ""

    # Provider response list field for passthrough item restoration.
    # Concrete subclasses MUST set this (enforced by __init_subclass__).
    _PASSTHROUGH_RESTORE_KEY: str = ""

    # Whether the provider format supports multimodal content in tool results.
    # Chat Completions overrides to False (tool messages are text-only).
    _SUPPORTS_MULTIMODAL_TOOL_RESULT: bool = True

    # Whether the format can declare provider-hosted (intrinsic) server tools
    # natively.  When False the client has no syntax for them, so a plain
    # function tool whose name matches a supported intrinsic kind is read as a
    # request for that capability and promoted by the pipeline.  Chat
    # Completions overrides to False.
    _SUPPORTS_NATIVE_SERVER_TOOLS: bool = True

    # What this dialect requires of its request fields: a value to write for a
    # field the client named none for, and the range each field accepts.  Keyed
    # by IR path (``generation.max_tokens``).  A target shim may declare or
    # override entries per path (``ProviderShim.request``); the merged object
    # is what ``ir.passes.request_constraints`` applies.  Empty means the
    # dialect constrains nothing.
    request_constraints: RequestConstraints = RequestConstraints()

    # What the format accepts as a function name, matched in full, or None
    # when it imposes no shape.  Chat Completions, Messages and Responses all
    # publish ``^[a-zA-Z0-9_-]{1,64}$``; a target declaring it has every tool
    # name rewritten to match, and the client's own spelling restored on the
    # response leg (``sanitize_tool_names``).
    _TOOL_NAME_PATTERN: re.Pattern[str] | None = None

    # Enable/disable IR validation on from_provider output
    validate_output: bool = True

    # IR transforms that are intrinsic to this converter's target format.
    # Applied by the pipeline before shim transforms, even when no shim is
    # configured.  Subclasses override when the target API cannot handle
    # certain IR patterns (e.g. inline system messages).
    _INTRINSIC_IR_TRANSFORMS: tuple = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if (
            not getattr(cls, "__abstractmethods__", set())
            and not cls._PASSTHROUGH_RESTORE_KEY
        ):
            raise TypeError(f"{cls.__name__} must set _PASSTHROUGH_RESTORE_KEY")

    # Default dispatch table for stream_response_to_provider.
    # Maps IR stream event types to handler method names.
    # Subclasses may override to extend or customise the mapping.
    _IR_TO_P_DISPATCH: dict[str, str] = {
        "stream_start": "_handle_ir_stream_start_to_p",
        "stream_end": "_handle_ir_stream_end_to_p",
        "content_block_start": "_handle_ir_content_block_start_to_p",
        "content_block_end": "_handle_ir_content_block_end_to_p",
        "text_delta": "_handle_ir_text_delta_to_p",
        "reasoning_delta": "_handle_ir_reasoning_delta_to_p",
        "citation_delta": "_handle_ir_citation_delta_to_p",
        "refusal_delta": "_handle_ir_refusal_delta_to_p",
        "tool_call_start": "_handle_ir_tool_call_start_to_p",
        "tool_call_delta": "_handle_ir_tool_call_delta_to_p",
        "finish": "_handle_ir_finish_to_p",
        "usage": "_handle_ir_usage_to_p",
        "approval_request": "_handle_ir_approval_request_to_p",
        "provider_passthrough": "_handle_ir_passthrough_to_p",
    }

    # ==================== ID prefix utilities ====================

    @staticmethod
    def strip_response_id_prefix(raw_id: str, prefix: str) -> str:
        """Strip a provider-specific prefix from a response ID.

        Returns the stem (the ID without the prefix).  If the prefix is
        empty or the ID does not start with it, the ID is returned
        unchanged.
        """
        if prefix:
            return raw_id.removeprefix(prefix)
        return raw_id

    @staticmethod
    def add_response_id_prefix(stem: str, prefix: str) -> str:
        """Add a provider-specific prefix to a response ID stem.

        If the stem already starts with the prefix, it is returned
        unchanged to avoid double-prefixing.
        """
        if prefix and not stem.startswith(prefix):
            return f"{prefix}{stem}"
        return stem

    # ==================== Template methods (public API) ====================

    @records_on_leg("request")
    def request_to_provider(
        self,
        ir_request: IRRequest,
        *,
        context: ConversionContext | None = None,
        **kwargs: Any,
    ) -> tuple[dict[str, Any], list[str]]:
        """Convert IRRequest to provider request parameters.

        Template method: creates a fallback ConversionContext, delegates to
        ``_do_request_to_provider``, strips the internal
        ``_llm_rosetta_provider_metadata`` carrier so the body is wire-ready,
        reports any provider-bound fields this format cannot express, and
        returns ``(result, ctx.warnings)``.
        """
        ctx = context if context is not None else ConversionContext()
        # Which constraints to apply: the pipeline merges the shim's
        # declaration into the dialect's and hands the result over through the
        # context; a converter reached directly has only its own.
        constraints = ctx.options.get("request_constraints")
        if constraints is None:
            constraints = self.request_constraints
        messages = ir_request.get("messages")
        if messages is not None:
            # Repair the tool pairing once, here, before any dialect writes
            # it.  A repair in one writer is not a repair: the same history
            # reaches every target, and the second, occurrence-aware copy
            # the Chat writer used to keep is gone.
            ir_request["messages"] = self._normalize_tool_pairing(messages, ctx)
            # The other two request-level repairs were called by four
            # converters and forgotten by the fifth; they are
            # target-independent, so they run here as well.
            ctx.warnings.extend(strip_orphaned_tool_config(ir_request))
            ir_request["messages"] = assign_tool_batch_ids(ir_request["messages"])
        # What this target requires of its request fields.  Applied to a copy
        # and handed to the writer: a constraint can *add* a field, and the IR
        # the caller handed in is also the reference side of a round-trip
        # comparison, where a target's injected default would read as a change
        # the source made.  Only the containers a constraint can reach are
        # copied, so the hot path does not deep-copy the messages.
        write_ir: dict[str, Any] = dict(ir_request)
        generation = write_ir.get("generation")
        if isinstance(generation, dict):
            write_ir["generation"] = dict(generation)
        # A declared range that says ``reject`` raises.  It is left to
        # propagate: the pipeline wraps everything this call can raise into
        # ``ConversionError(phase="ir_to_target")``, and a converter reached
        # directly reports the violation as the ``ValueError`` it is.
        apply_request_constraints(
            write_ir,
            constraints=constraints,
            warnings=ctx.warnings,
            metadata=ctx.metadata,
        )

        self._report_unwritten_mcp_groups(ir_request, ctx)
        result = self._do_request_to_provider(
            cast(IRRequest, write_ir), context=ctx, **kwargs
        )
        strip_internal_metadata(result)
        dropped = unowned_extensions(ir_request, self._CONVERTER_TAG)
        # One warning per path, with the path as its subject: a container-wide
        # subject would back every ``provider_extensions.*`` path of this
        # write, including one this warning's message does not name, so a
        # later loss could hide behind it.
        for key in sorted(dropped):
            ctx.warnings.warn(
                extension_loss_warning([key], self._CONVERTER_TAG),
                subject=f"provider_extensions.{key}",
            )
        return result, ctx.warnings

    def _normalize_tool_pairing(
        self,
        messages: Sequence[IRInputItem],
        context: ConversionContext | None,
    ) -> list[IRInputItem]:
        """Repair tool call/result pairing before a dialect writes it.

        The repair is target-independent, so it happens once at this
        boundary rather than in each writer (see
        :func:`~llm_rosetta.ir.tools.orphan_fix.normalize_tool_pairing`).
        Running it here also covers callers that reach a converter directly
        instead of going through ``ConversionPipeline``.

        Args:
            messages: IR messages about to be written.
            context: The conversion context whose sink records the repairs.

        Returns:
            The repaired messages.

        Raises:
            ConversionError: When the history cannot be repaired — dropping
                its orphans would leave no message to send.
        """
        try:
            return normalize_tool_pairing(
                messages, warnings=context.warnings if context is not None else None
            )
        except UnrepairableToolHistory as exc:
            raise ConversionError(str(exc), phase="ir_to_target") from exc

    @records_on_leg("request")
    def request_from_provider(
        self,
        provider_request: dict[str, Any],
        *,
        context: ConversionContext | None = None,
        **kwargs: Any,
    ) -> IRRequest:
        """Convert provider request to IRRequest.

        Template method: normalizes input, delegates to
        ``_do_request_from_provider``, stamps the extensions it recorded as
        this format's own, and validates the IR output.
        """
        provider_request = self._normalize(provider_request)
        ctx = context if context is not None else ConversionContext()
        ir_request = self._do_request_from_provider(
            provider_request, context=ctx, **kwargs
        )
        own_extensions(ir_request, self._CONVERTER_TAG)
        return self._validate_ir_request(ir_request, session=ctx.session_key)

    @records_on_leg("response")
    def response_from_provider(
        self,
        provider_response: dict[str, Any],
        *,
        context: ConversionContext | None = None,
        **kwargs: Any,
    ) -> IRResponse:
        """Convert provider response to IRResponse.

        Template method: normalizes input, delegates to
        ``_do_response_from_provider``, runs preserve-mode capture,
        and validates the IR output.
        """
        provider_response = self._normalize(provider_response)
        ctx = context if context is not None else ConversionContext()
        ir_response = self._do_response_from_provider(
            provider_response, context=ctx, **kwargs
        )
        self._finalize_completed_turn(cast(IRResponse, ir_response))
        if getattr(ctx, "metadata_mode", None) == "preserve":
            self._capture_preserve_metadata(provider_response, ir_response, ctx)
        return self._validate_ir_response(ir_response)

    @records_on_leg("response")
    def response_to_provider(
        self,
        ir_response: IRResponse,
        *,
        context: ConversionContext | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Convert IRResponse to provider response.

        Template method: creates a fallback ConversionContext, delegates to
        ``_do_response_to_provider``, runs preserve-mode apply, restores
        passthrough items, then strips the internal ``_llm_rosetta_provider_metadata``
        carrier so the response is wire-ready.
        """
        ctx = context if context is not None else ConversionContext()
        provider_response = self._do_response_to_provider(
            ir_response, context=ctx, **kwargs
        )
        if getattr(ctx, "metadata_mode", None) == "preserve":
            self._apply_preserve_metadata(
                provider_response, cast(dict[str, Any], ir_response), ctx
            )
        self._restore_response_passthrough_items(
            provider_response,
            ir_response,
            output_key=self._PASSTHROUGH_RESTORE_KEY,
            context=ctx,
        )
        strip_internal_metadata(provider_response)
        return provider_response

    def messages_to_provider(
        self,
        messages: Sequence[IRInputItem],
        *,
        context: ConversionContext | None = None,
        **kwargs: Any,
    ) -> tuple[list[Any], list[str]]:
        """Convert IR messages to provider format.

        Default implementation delegates to ``message_ops.ir_messages_to_p``,
        then strips the internal ``_llm_rosetta_provider_metadata`` carrier so the result
        is wire-ready.  Override if the converter needs custom pre/post
        processing.

        The request-level pairing repair does **not** run here: it needs the
        whole history to pair occurrences, and this method is also used to
        convert one message at a time.  A caller assembling a full request
        should go through :meth:`request_to_provider`, which repairs first.
        """
        kwargs["target_provider"] = self._CONVERTER_TAG
        kwargs.setdefault(
            "supports_multimodal_tool_result",
            self._supports_multimodal_tool_result(context),
        )
        result, warnings = self.message_ops.ir_messages_to_p(messages, **kwargs)
        strip_internal_metadata(result)
        return result, warnings

    def messages_from_provider(
        self,
        provider_messages: list[Any],
        *,
        context: ConversionContext | None = None,
        **kwargs: Any,
    ) -> list[IRInputItem]:
        """Convert provider messages to IR format.

        Default implementation delegates to ``message_ops.p_messages_to_ir``.
        Override if the converter needs custom pre/post processing.
        """
        return self.message_ops.p_messages_to_ir(provider_messages, **kwargs)

    # ==================== Abstract hooks (subclass implements) ====================

    @abstractmethod
    def _do_request_to_provider(
        self,
        ir_request: IRRequest,
        *,
        context: ConversionContext,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Format-specific IR → provider request conversion.

        Context is guaranteed non-None. Warnings should be added to
        ``context.warnings``. Return the provider request dict only.
        """
        ...

    @abstractmethod
    def _do_request_from_provider(
        self,
        provider_request: dict[str, Any],
        *,
        context: ConversionContext,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Format-specific provider → IR request conversion.

        Input is already normalized. Context is guaranteed non-None.
        Do not call ``_normalize()`` or ``_validate_ir_request()``.
        """
        ...

    @abstractmethod
    def _do_response_from_provider(
        self,
        provider_response: dict[str, Any],
        *,
        context: ConversionContext,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Format-specific provider → IR response conversion.

        Input is already normalized. Context is guaranteed non-None.
        Do not call ``_normalize()`` or ``_validate_ir_response()``.
        """
        ...

    @abstractmethod
    def _do_response_to_provider(
        self,
        ir_response: IRResponse,
        *,
        context: ConversionContext,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Format-specific IR → provider response conversion.

        Context is guaranteed non-None. Do not call
        ``_restore_response_passthrough_items()`` or preserve-mode hooks.
        """
        ...

    # ==================== Completed-turn semantics (one home) ====================

    def _finalize_completed_turn(self, ir_response: IRResponse) -> None:
        """Apply the tool-call meaning to every choice's terminal reason.

        A dialect that reports a normal stop for a turn that carries a client
        tool call says, literally, that the model finished talking.  The IR
        decides from the parts, in one place, for every body reader.
        """
        for choice in ir_response.get("choices", []):
            message = choice.get("message") or {}
            finish_reason = choice.get("finish_reason") or {}
            reason = finish_reason.get("reason")
            if reason is None:
                continue
            finish_reason["reason"] = reason_for_completed_turn(
                reason, client_tool_calls_in(message.get("content") or [])
            )

    def finalize_stream_finish(
        self,
        events: list[IRStreamEvent],
        context: StreamContext | None,
    ) -> list[IRStreamEvent]:
        """Apply the tool-call meaning to a chunk's terminal reason.

        The stream context remembers every client call the response opened, so
        a finish that arrives in a chunk of its own still knows the turn is a
        tool turn.  A call with no choice attribution matches any finish;
        Chat's per-choice calls only match their own choice.  An unattributed
        call is only unambiguous on a single-choice stream, so a multi-choice
        reader must attribute every call.  Without a context the rule sees
        only this chunk's events, so a call opened in an earlier chunk cannot
        upgrade a finish.

        Args:
            events: The events this chunk produced.
            context: The stream context, or ``None`` when the caller keeps none.

        Returns:
            The same list, with any ``stop`` finish upgraded where it applies.
        """
        opened: set[int | None] = set()
        if context is not None:
            stored = context.metadata.get("_opened_client_calls")
            if not isinstance(stored, set):
                stored = set()
                context.metadata["_opened_client_calls"] = stored
            opened = stored
        for raw_event in events:
            event = cast(dict[str, Any], raw_event)
            event_type = event.get("type")
            if event_type == "tool_call_start":
                if event.get("tool_type") != "intrinsic":
                    opened.add(event.get("choice_index"))
            elif event_type == "finish":
                reason = (event.get("finish_reason") or {}).get("reason")
                if reason is None:
                    continue
                choice = event.get("choice_index")
                matched = bool(
                    None in opened or (choice is None and opened) or choice in opened
                )
                event["finish_reason"]["reason"] = reason_for_completed_turn(
                    reason, matched
                )
        return events

    # ==================== Preserve-mode hooks (override in subclass) ====================

    def _capture_preserve_metadata(
        self,
        provider_response: dict[str, Any],
        ir_response: dict[str, Any],
        ctx: ConversionContext,
    ) -> None:
        """Capture provider-specific fields for lossless round-trip.

        Called by ``response_from_provider`` after the ``_do_*`` hook.
        Override in converters that support preserve-mode metadata
        (currently Anthropic and OpenAI Responses).
        """

    def _apply_preserve_metadata(
        self,
        provider_response: dict[str, Any],
        ir_response: dict[str, Any],
        ctx: ConversionContext,
    ) -> None:
        """Re-inject captured metadata for lossless round-trip.

        Called by ``response_to_provider`` after the ``_do_*`` hook.
        Override in converters that support preserve-mode metadata
        (currently Anthropic and OpenAI Responses).
        """

    # ==================== Capability queries ====================

    def _supports_multimodal_tool_result(
        self, context: ConversionContext | None = None
    ) -> bool:
        """Whether this converter's target format supports multimodal tool results.

        Checks shim override in context.options first, then falls back to
        the class-level ``SUPPORTS_MULTIMODAL_TOOL_RESULT`` default.
        """
        if context is not None:
            override = context.options.get("multimodal_tool_result")
            if override is not None:
                return bool(override)
        return self._SUPPORTS_MULTIMODAL_TOOL_RESULT

    # ==================== Stream转换接口 Stream conversion interface ====================

    @abstractmethod
    def stream_response_from_provider(
        self,
        chunk: dict[str, Any] | None,
        context: StreamContext | None = None,
    ) -> list[IRStreamEvent]:
        """Convert a provider-native stream chunk to a list of IR stream events.

        A single provider chunk may produce zero or more IR events depending on
        the provider's SSE protocol.  For example, a chunk that carries both a
        text delta and a finish reason would yield two events.

        Args:
            chunk: Provider-native stream chunk (dict or SDK object that will
                be normalized internally by each concrete converter).
            context: Optional stream context for stateful conversions.
                When provided, converters may emit lifecycle events
                (StreamStart/End, ContentBlockStart/End) and track
                cross-chunk state.

        Returns:
            List of IR stream events extracted from the chunk.
        """
        pass

    def iter_stream_from_provider(
        self,
        chunks: Iterable[dict[str, Any]],
        context: StreamContext | None = None,
    ) -> Iterator[IRStreamEvent]:
        """Iterate over upstream chunks and yield IR stream events.

        Equivalent to calling :meth:`stream_response_from_provider` for
        each chunk, then once more with ``None`` to flush any deferred
        terminal events.  Every converter in this package implements that
        sentinel — a dialect with nothing deferred returns nothing for it —
        so the guard below only covers converters defined outside the
        package.

        A context is created when the caller passes none.  The terminal
        reason of a turn is decided from the calls the stream opened, and
        that memory lives on the context, so an iterator that threaded
        ``None`` through would answer ``stop`` for a tool turn where the
        serving path answers ``tool_calls``.  The iterator therefore always
        reports the same reasons the pipeline does, and with them the
        lifecycle events a context enables.

        Args:
            chunks: Iterable of provider-native stream chunks.
            context: Optional stream context for stateful conversions; one is
                created for this iterator when omitted.

        Yields:
            IR stream events.
        """
        if context is None:
            context = self.create_stream_context()
        for chunk in chunks:
            yield from self.stream_response_from_provider(chunk, context=context)
        try:
            yield from self.stream_response_from_provider(None, context=context)
        except (TypeError, AttributeError):
            pass

    def replay_response_stream(
        self,
        body: dict[str, Any],
        context: ConversionContext | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """A finished response body of this format, as the chunks of a stream of it.

        The body is read into the IR, rendered as the events a stream of that
        turn would have emitted (:func:`expand_response`), and written by this
        converter's own stream writer, so a format needs no second table of
        stream events to be replayed.  The gateway uses it to answer a
        streaming client from a response it had to build whole.

        Args:
            body: A response body in this converter's format.
            context: The conversion context for reading the body; one is
                created when omitted.
            options: Conversion options for both legs (a format whose stream
                shows a thing only on request, such as Google's
                ``include_server_side_tool_invocations``, is told here).

        Returns:
            The provider stream chunks, in order.
        """
        from ...ir.primitives.expand import expand_response

        ctx = context if context is not None else ConversionContext()
        if options:
            ctx.options.update(options)
        ir_response = self.response_from_provider(body, context=ctx)
        stream_context = self.create_stream_context()
        if options:
            stream_context.options.update(options)
        chunks: list[dict[str, Any]] = []
        for event in expand_response(ir_response):
            written = self.stream_response_to_provider(event, stream_context)
            for chunk in written if isinstance(written, list) else [written]:
                if chunk:
                    chunks.append(chunk)
        return chunks

    def stream_response_to_provider(
        self,
        event: IRStreamEvent,
        context: StreamContext | None = None,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Convert an IR stream event to provider-native stream chunk(s).

        Uses ``_IR_TO_P_DISPATCH`` to route each event type to its handler,
        then applies ``_post_process_ir_to_p`` for any provider-specific
        decoration of the result.

        Subclasses that need pre-dispatch logic (e.g., context upgrades)
        may override this method, perform their pre-processing, and call
        ``super().stream_response_to_provider(event, context)``.

        Unlike the non-streaming ``*_to_provider`` writers, this does **not**
        call :func:`strip_internal_metadata`: stream handlers build structured
        provider chunks and carry IR-level ``provider_metadata`` as a normal
        field, never the internal ``_llm_rosetta_provider_metadata`` carrier.  A handler
        that starts emitting that carrier must strip it here.

        Args:
            event: IR stream event to convert.
            context: Optional stream context for stateful conversions.

        Returns:
            A single provider-native stream chunk dict, or a list of chunk
            dicts when the event maps to multiple provider-level messages.
        """
        handler_name = self._IR_TO_P_DISPATCH.get(event.get("type", ""))
        if handler_name is None:
            return {}
        result = getattr(self, handler_name)(event, context)
        return self._post_process_ir_to_p(result, event, context)

    def _handle_p_passthrough_to_ir(
        self,
        chunk: dict[str, Any],
        context: StreamContext | None,
        events: list[IRStreamEvent],
    ) -> None:
        """Wrap a provider-native chunk in a generic passthrough event."""
        events.append(
            ProviderPassthroughEvent(
                type="provider_passthrough",
                provider=self._CONVERTER_TAG,
                payload=dict(chunk),
            )
        )

    def _handle_ir_refusal_delta_to_p(
        self, event: RefusalDeltaEvent, context: StreamContext | None
    ) -> Any:
        """Drop refusal words a dialect has no place for — and report it.

        A dialect that has a place overrides this: Chat writes
        ``delta.refusal``, Messages buffers the words for the finish delta, the
        Google dialects fold them into a text part.  The default is for a wire
        with no refusal form at all, and it reports the loss rather than
        letting words the model actually said disappear from both the stream
        and the warnings.
        """
        if event.get("refusal"):
            report_loss(
                "Refusal on the stream has no form in this target; dropped.",
                code=DROPPED,
                subject="refusal",
                warnings=getattr(context, "warnings", None),
            )
        return {}

    def _handle_ir_citation_delta_to_p(
        self, event: CitationDeltaEvent, context: StreamContext | None
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Drop a streamed citation a dialect has no event for.

        This is the default, so a dialect that never streams citations reports
        the loss instead of dropping it silently; each dialect with a native
        carrier overrides it.
        """
        report_dropped_citation(
            event.get("citation") or {}, warnings=getattr(context, "warnings", None)
        )
        return {}

    def _handle_ir_approval_request_to_p(
        self, event: ApprovalRequestEvent, context: StreamContext | None
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Drop an approval request a dialect has no item for — and report it.

        A dialect with a place for the question (Responses'
        ``mcp_approval_request``) overrides this.  Elsewhere the model's wish to
        run the tool would otherwise vanish from the stream without a word.
        """
        report_loss(
            "An approval request on the stream has no form in this target; dropped.",
            code=DROPPED,
            subject="approval_request",
            warnings=getattr(context, "warnings", None),
        )
        return {}

    def _handle_ir_passthrough_to_p(
        self,
        event: ProviderPassthroughEvent,
        context: StreamContext | None,
    ) -> dict[str, Any]:
        """Restore opaque events only for the originating converter dialect.

        Cross-format drops return an empty dict by convention; StreamProcessor
        filters falsy provider chunks from its output list.
        """
        if event["provider"] != self._CONVERTER_TAG:
            # A passthrough event is provider-native and can only be replayed
            # to the dialect that produced it (#1862 phase 2): the conversion
            # has already dropped it; name the loss instead of returning an
            # empty chunk without a trace.
            report_loss(
                f"A provider-specific stream event from {event['provider']!r} "
                f"cannot be replayed to {self._CONVERTER_TAG!r}; dropped",
                code=DROPPED,
                subject=str(event["provider"]),
                warnings=getattr(context, "warnings", None),
            )
            return {}
        return dict(event["payload"])

    def _post_process_ir_to_p(
        self,
        result: dict[str, Any] | list[dict[str, Any]],
        event: IRStreamEvent,
        context: StreamContext | None,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Hook for provider-specific post-processing of stream handler results.

        Called by ``stream_response_to_provider`` after the dispatch handler
        produces its result.  The default implementation is a no-op;
        subclasses override to inject provider-specific envelope fields.

        Args:
            result: The handler's raw result (dict or list of dicts).
            event: The original IR stream event (for reference).
            context: The stream context.

        Returns:
            The (possibly modified) result.
        """
        return result

    def _restore_response_passthrough_items(
        self,
        provider_response: dict[str, Any],
        ir_response: IRResponse,
        *,
        output_key: str,
        context: ConversionContext | None,
    ) -> None:
        """Restore matching opaque output items into a provider list field."""
        passthrough_items = ir_response.get("provider_passthrough_items")
        if not passthrough_items:
            return
        portable_items = provider_response.get(output_key, [])
        if not isinstance(portable_items, list):
            portable_items = []
        merged, warnings = merge_provider_output_items(
            portable_items,
            passthrough_items,
            target_provider=self._CONVERTER_TAG,
        )
        provider_response[output_key] = merged
        if context is not None:
            context.warnings.extend(warnings)

    # ==================== Provider-specific helpers (abstract) ====================

    @staticmethod
    @abstractmethod
    def _build_p_usage_to_ir(p_usage: dict[str, Any]) -> UsageInfo:
        """Convert provider usage dict to IR usage format.

        Called by ``response_from_provider`` to normalize provider-specific
        token usage fields (e.g. ``input_tokens``, ``prompt_token_count``)
        into the IR schema (``prompt_tokens``, ``completion_tokens``, ...).
        """
        ...

    @staticmethod
    @abstractmethod
    def _build_ir_usage_to_p(ir_usage: Mapping[str, Any]) -> dict[str, Any]:
        """Convert IR usage dict to provider-specific usage format.

        Called by ``response_to_provider`` to map IR token usage fields
        back to the provider's native naming (e.g. ``promptTokenCount``
        for Google, ``input_tokens`` for Anthropic).
        """
        ...

    def _writes_mcp_group(self, ctx: ConversionContext, group: Any) -> bool:
        """Whether this converter writes this server's declaration for this target.

        ``False`` unless a converter that has a writer says so.  Servers the
        plan expanded are not written; they are tools.
        """
        return False

    def _report_unwritten_mcp_groups(
        self, ir_request: IRRequest, ctx: ConversionContext
    ) -> None:
        """Name every MCP server declaration no writer carries here.

        The readers fold a declaration into ``tool_groups``; when this
        converter does not write it for this target, saying so keeps a
        declaration from vanishing quietly.
        """
        for name, group in (ir_request.get("tool_groups") or {}).items():
            if (
                group.get("source") is not None
                and group.get("mode") not in ("expanded", "skipped")
                and not self._writes_mcp_group(ctx, group)
            ):
                report_loss(
                    f"The MCP server {name!r} was not written: this target does "
                    "not take MCP server declarations",
                    subject=name,
                )

    def _convert_p_tools_to_ir(self, tools: list[Any]) -> list[Any]:
        """Convert provider tool definitions to IR ToolDefinition list.

        Iterates *tools* and calls ``self.tool_ops.p_tool_definition_to_ir()``
        for each entry, handling Google's list/None return transparently.

        Deliberately uncached (#1410).  A per-tool cache key is a canonical
        JSON hash of the declaration — 7-11 us per tool on the production
        shape — while the reader it would skip is cheaper in every chat
        dialect: for 93 tools, lookups cost 0.64-1.10 ms against 0.04-0.45 ms
        of conversion, measured for all five dialects on both light and heavy
        tool sets.  The IR→provider direction keeps its cache
        (:meth:`_get_cached_ir_tools_to_p`), where a conversion costs about
        what its key does.
        """
        ir_tools: list[Any] = []
        for t in tools:
            try:
                result = self.tool_ops.p_tool_definition_to_ir(t)
            except Exception as e:
                tool_type = (
                    t.get("type", "unknown")
                    if isinstance(t, dict)
                    else type(t).__name__
                )
                tool_name = (
                    (t.get("function", {}).get("name") or t.get("name", "unnamed"))
                    if isinstance(t, dict)
                    else str(t)
                )
                raise ValueError(
                    f"Unsupported tool type={tool_type!r} name={tool_name!r}: {e}"
                ) from e
            if isinstance(result, list):
                ir_tools.extend(result)
            elif result is not None:
                ir_tools.append(result)
        return ir_tools

    @abstractmethod
    def _apply_tool_config(
        self,
        ir_request: IRRequest,
        result: dict[str, Any],
        ctx: "ConversionContext",
    ) -> None:
        """Apply tools, tool_choice, and tool_config from IR to provider request.

        Called by ``request_to_provider`` to populate tool-related fields in
        the provider request dict.  Implementations should handle all three
        IR fields (``tools``, ``tool_choice``, ``tool_config``) and emit
        warnings to ``ctx`` for unsupported options.
        """
        ...

    # ==================== Normalization ====================

    @staticmethod
    def _normalize(data: Any) -> dict:
        """Normalize SDK objects to plain dicts.

        Handles Pydantic models (``model_dump()``), dataclasses, and other
        objects with dict-like conversion methods.  Subclasses may override
        this to handle provider-specific quirks (e.g. tuple unwrapping).

        Args:
            data: Input data, possibly an SDK object.

        Returns:
            Plain dict representation.

        Raises:
            TypeError: If data cannot be normalized.
        """
        if isinstance(data, dict):
            return data
        if hasattr(data, "model_dump"):
            return data.model_dump()
        if hasattr(data, "to_dict"):
            return data.to_dict()
        if hasattr(data, "__dict__"):
            return dict(data.__dict__)
        raise TypeError(f"Cannot normalize {type(data).__name__} to dict")

    # ==================== Factory methods ====================

    @classmethod
    def create_conversion_context(cls, **options: Any) -> ConversionContext:
        """Create a conversion context for non-streaming conversions.

        Args:
            **options: Initial options to populate in the context
                (e.g., ``output_format="rest"``).

        Returns:
            A new ConversionContext instance.
        """
        return ConversionContext(options=dict(options) if options else {})

    @classmethod
    def create_stream_context(cls) -> StreamContext:
        """Create a stream context appropriate for this converter.

        Subclasses may override to return a provider-specific context
        subclass with additional state fields.

        Returns:
            A new StreamContext instance.
        """
        return StreamContext()

    # ==================== IR Validation helpers ====================

    # List fields in IRRequest that support incremental validation.
    # (field_name, ir_type_tag, standalone_validator, placeholder_for_skip)
    # placeholder: value to substitute when all entries are cached.
    #   [] for Required fields (messages), None to pop for NotRequired (tools).
    _IR_VALIDATED_FIELDS: tuple[tuple[str, str, Any, Any], ...] = (
        ("tools", "ir.tool", staticmethod(validate_tools), None),
        ("messages", "ir.message", staticmethod(validate_messages), []),
    )

    @staticmethod
    def _check_field_incremental(
        data: dict[str, Any],
        field: str,
        tag: str,
        validator: Any,
        placeholder: Any,
        saved: dict[str, list[Any]],
        newly_validated: list[tuple[str, Any]],
        session: str | None,
        verified: list[tuple[str, str, list[Any]]],
    ) -> None:
        """Check one list field against the IR validation cache.

        Uses a three-tier strategy:
        1. **Session cursor** (Layer 3): compare the list's per-entry key
           chain against the chain this session verified last time.  A full
           match skips all per-entry work; a matching prefix checks only the
           tail; a mismatch is a full pass.
        2. **Per-entry check** (Layer 1): for each entry, compute a
           pickle-based cache key and look up in the generational set.

        Args:
            data: The IR request being validated (fields may be swapped out).
            field: The list field to check (``"messages"``).
            tag: The IR type namespace (``"ir.message"``).
            validator: The standalone validator for the list.
            placeholder: What to substitute for a fully cached field.
            saved: Fields swapped out, restored after the main pass.
            newly_validated: ``(tag, entry)`` pairs validated here.
            session: The conversation the request belongs to, or ``None``.
            verified: Lists to record as verified once validation succeeds.
        """
        from .helpers.cache import _EPOCH_CHAIN_MAX, epoch_prefix, is_ir_validated

        original = data.get(field)
        if not original:
            return

        # Layer 3: session cursor — how much of the list this conversation
        # already had verified.
        covered = epoch_prefix(session, field, tag, original)
        if covered and covered >= len(original):
            # The whole list is inside the session's verified chain.  Nothing
            # to record: the stored chain is already this list (or a superset
            # of it), so the next turn compares against it as cheaply.
            saved[field] = original
            if placeholder is not None:
                data[field] = placeholder
            else:
                data.pop(field, None)
            return
        if covered and len(original) <= _EPOCH_CHAIN_MAX:
            # A matching prefix with a new tail: check the tail only.  A list
            # past the chain cap takes the per-entry path instead, so the
            # entries the cap kept out of the chain are not re-validated in
            # full on every request.
            new = list(original[covered:])
            validator(new)
            newly_validated.extend((tag, e) for e in new)
            saved[field] = original
            if placeholder is not None:
                data[field] = placeholder
            else:
                data.pop(field, None)
            verified.append((field, tag, original))
            return

        # Layer 1: per-entry check with pickle-based cache keys
        new = [e for e in original if not is_ir_validated(tag, e)]
        if not new:
            # All cached — swap in placeholder
            saved[field] = original
            if placeholder is not None:
                data[field] = placeholder
            else:
                data.pop(field, None)
        elif len(new) < len(original):
            # Partial hit — validate only new entries separately
            validator(new)
            newly_validated.extend((tag, e) for e in new)
            saved[field] = original
            if placeholder is not None:
                data[field] = placeholder
            else:
                data.pop(field, None)
        # else: all new — leave in place for the main pass
        verified.append((field, tag, original))

    def _validate_ir_request(
        self,
        data: dict[str, Any],
        *,
        session: str | None = None,
    ) -> IRRequest:
        """Validate and return an IRRequest if validate_output is enabled.

        Uses the unified ``ir_validation_cache`` (the hub) to skip
        re-validation of IR entries that have already been validated,
        regardless of which converter produced them.  Both tools and
        messages are checked against the same cache.

        Args:
            data: Dict built by a concrete converter's request_from_provider.
            session: The conversation the request belongs to, when the caller
                knows one.  The per-session cursor is keyed on it, so two
                interleaved conversations each keep their own verified prefix
                (#1274 S2).  ``None`` shares one cursor between every request
                that declares no session.

        Returns:
            The validated IRRequest (same object, typed).

        Raises:
            ValidationError: If validation is enabled and data is malformed.
        """
        if not self.validate_output:
            return cast(IRRequest, data)

        from .helpers.cache import mark_ir_validated, record_epoch

        saved: dict[str, list[Any]] = {}
        newly_validated: list[tuple[str, Any]] = []
        # Lists this call verified, recorded only once the whole request has
        # passed: a chain stored before validation would let the next
        # identical request skip the check that rejected this one.
        verified: list[tuple[str, str, list[Any]]] = []

        # Single try/finally guards both the per-field incremental
        # checks (which may swap fields) and the main validation pass.
        # If any validator raises, all swaps are restored.
        try:
            for field, tag, validator, placeholder in self._IR_VALIDATED_FIELDS:
                self._check_field_incremental(
                    data,
                    field,
                    tag,
                    validator,
                    placeholder,
                    saved,
                    newly_validated,
                    session,
                    verified,
                )
            result = validate_ir_request(data)
        finally:
            for field, original in saved.items():
                data[field] = original

        for field, tag, entries in verified:
            record_epoch(session, field, tag, entries)

        # Restore saved fields into result (use dict view to avoid ty
        # "invalid-key" error — TypedDict doesn't allow variable keys).
        result_dict = cast(dict[str, Any], result)
        for field, original in saved.items():
            result_dict[field] = original

        # Mark newly validated entries
        for tag, entry in newly_validated:
            mark_ir_validated(tag, entry)
        # Mark entries validated by the main pass (all-new case)
        for field, tag, _validator, _ph in self._IR_VALIDATED_FIELDS:
            if field in saved:
                continue
            entries = result_dict.get(field)
            if entries:
                for e in entries:
                    mark_ir_validated(tag, e)

        return result

    def _validate_ir_response(self, data: dict[str, Any]) -> IRResponse:
        """Validate and return an IRResponse if validate_output is enabled.

        Args:
            data: Dict built by a concrete converter's response_from_provider.

        Returns:
            The validated IRResponse (same object, typed).

        Raises:
            ValidationError: If validation is enabled and data is malformed.
        """
        if self.validate_output:
            return validate_ir_response(data)
        return cast(IRResponse, data)

    # ==================== Per-entry conversion caching ====================

    def _get_cached_ir_tools_to_p(
        self, ir_tools: list[Any], *, warnings: Any = None
    ) -> list[Any]:
        """Per-entry IR→provider tool conversion with caching.

        Looks up each IR tool individually.  On miss, converts and
        caches — unless the conversion declined the tool, in which case
        nothing is cached: a drop is the cheapest thing here to redo, and
        caching it would let the *report* of the drop happen once per
        process while the tool kept disappearing.

        .. warning::
            Returned dicts are **shared references** into the cache.
            Callers **must not** mutate them.

        Args:
            ir_tools: IR tool definition list.
            warnings: The conversion's sink, handed to the converter so a
                declined tool is reported where the caller can see it.

        Returns:
            Provider-format tool definition list.
        """
        from .helpers.cache import _SENTINEL, get_cached_tool_with_key, put_cached_tool

        tag = self._CONVERTER_TAG + ":to_p"
        results: list[Any] = []

        for index, t in enumerate(ir_tools):
            key, cached = get_cached_tool_with_key(tag, t)
            if cached is not _SENTINEL:
                converted = cached
            else:
                converted = self.tool_ops.ir_tool_definition_to_p(
                    t, warnings=warnings, tool_index=index
                )
                # A falsy result means the target cannot express this tool (e.g.
                # an intrinsic tool on a provider without server tools).  It is
                # not cached: the conversion declines the tool every time, and
                # its report has to be recorded every time too.
                if converted:
                    put_cached_tool(tag, t, converted, key=key)
            if converted:
                results.append(converted)

        return results

    # ==================== 便利方法 Convenience methods ====================

    def message_to_provider(
        self,
        message: IRInputItem,
        *,
        context: ConversionContext | None = None,
        **kwargs: Any,
    ) -> tuple[Any, list[str]]:
        """将单个消息转换为provider格式（便利方法）
        Convert single message to provider format (convenience method)

        Args:
            message: IR格式的单个消息
            context: Optional conversion context.
            **kwargs: 额外参数

        Returns:
            Tuple[转换后的消息, 警告信息列表]
        """
        result, warnings = self.messages_to_provider(
            [message], context=context, **kwargs
        )
        return result[0] if result else None, warnings

    def message_from_provider(
        self,
        provider_message: Any,
        *,
        context: ConversionContext | None = None,
        **kwargs: Any,
    ) -> IRInputItem:
        """将provider消息转换为IR格式（便利方法）
        Convert provider message to IR format (convenience method)

        Args:
            provider_message: Provider格式的消息
            context: Optional conversion context.
            **kwargs: 额外参数

        Returns:
            IR格式的消息
        """
        result = self.messages_from_provider(
            [provider_message], context=context, **kwargs
        )
        return result[0] if result else cast(IRInputItem, {})
