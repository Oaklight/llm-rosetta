"""The transport contract: how a host reaches one upstream lane.

A host such as the gateway programs against :class:`UpstreamTransport`; a
lane implementation may live in the host itself (HTTP, ACP) or in an
installed package (the official Claude Code CLI).  This module holds only
stdlib types, so an extension can import it without importing the host.

The provider surface is a Protocol, not a class: the host passes its own
runtime provider object, and the transport reads the fields it needs.  A
lane's own options (a CLI command, its environment) are opaque to the
contract: the host hands them over as ``transport_options`` and the transport
validates them.

:class:`LaneProbe`, :class:`LaneTokenCounter` and
:class:`LaneModelCatalogue` are optional capabilities a host may use when
present.  A transport that does not answer a probe, count tokens, list models
or report accounting simply omits them.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(slots=True)
class UpstreamResponse:
    """Result from a non-streaming upstream call.

    Attributes:
        status_code: HTTP status code (or equivalent for other transports).
        body: Parsed JSON response body, or ``None`` on error.
        raw_content: Raw response bytes for error passthrough.
        retry_after: Upstream Retry-After value, when present.
        meta: Facts the transport alone knows, for the request-log profile.
            A lane that reports its own accounting (native usage, cost and
            context window) puts it here; an HTTP transport leaves it empty.
    """

    status_code: int
    body: dict[str, Any] | None
    raw_content: bytes
    meta: dict[str, Any] | None = None
    retry_after: str | None = None

    @property
    def is_error(self) -> bool:
        """True if the upstream returned an error status."""
        return self.status_code >= 400

    @property
    def error_text(self) -> str:
        """Decode *raw_content* as UTF-8 for logging/passthrough."""
        return self.raw_content.decode("utf-8", errors="replace")

    @property
    def error_json(self) -> str:
        """Best-effort JSON string of the error body for SSE passthrough."""
        try:
            return json.dumps(json.loads(self.error_text))
        except (json.JSONDecodeError, ValueError):
            return self.error_text


class UpstreamStream(ABC):
    """Async context manager + iterator for a streaming upstream response.

    Usage::

        stream = await transport.send_streaming(...)
        async with stream:
            if stream.is_error:
                error_text = await stream.read_error()
                ...
                return
            async for chunk in stream:
                process(chunk)   # chunk is a parsed dict

    Subclasses must implement :meth:`read_error`, :meth:`__aiter__`,
    and :meth:`close`.  A lane that reports its own accounting also defines
    ``lane_profile() -> dict[str, Any]``.
    """

    status_code: int

    @property
    def is_error(self) -> bool:
        """True if the upstream returned an error status."""
        return self.status_code >= 400

    @abstractmethod
    async def read_error(self) -> str:
        """Read the error body as a string.

        Only valid when :attr:`is_error` is ``True``.
        """

    @abstractmethod
    def __aiter__(self) -> AsyncIterator[dict[str, Any]]:
        """Yield parsed response chunks (e.g. JSON objects from SSE data)."""

    async def __aenter__(self) -> UpstreamStream:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    @abstractmethod
    async def close(self) -> None:
        """Release underlying transport resources."""


class UpstreamConnectionError(Exception):
    """Raised when the transport cannot reach the upstream provider."""


class UpstreamTimeoutError(UpstreamConnectionError):
    """Raised when the upstream provider does not respond in time."""


class LaneAbandonedError(Exception):
    """The host reported that the client abandoned this lane call.

    This is an ordinary exception, not :class:`asyncio.CancelledError`: the
    lane observed a disconnect predicate; it did not cancel the caller's task.
    A host maps it to a response and must not re-raise it into the server.

    Abandonment alone does not prove that no upstream work started.  Hosts
    record that fact separately as ``upstream_attempt`` in the request profile.
    """


class LaneSaturatedError(Exception):
    """The local lane cannot admit this request right now.

    A process lane (a CLI, an agent) has a finite number of slots and a
    bounded queue.  When both are full the request is refused locally, before
    anything reached the vendor.  A host must report this as a temporary
    local condition (503 with ``Retry-After``), never as an upstream refusal:
    it says nothing about quota, the upstream's health or the request itself.

    It is deliberately **not** an :class:`UpstreamConnectionError`: an
    upstream-failure handler would count it against the lane, fail over and
    return a 502.  A host catches this type on its own, before its generic
    transport-error path.

    Attributes:
        reason: Stable machine-readable reason; always ``"local_capacity"``.
        provider: The configured provider entry that is full.
        scope: ``"provider"`` or ``"global"``, the limit that refused.
        retry_after: Seconds a client should wait before retrying.
        limit: The slot cap of the refusing scope.
        active: Slots in use when the request was refused.
        pending: Turns already waiting when the request was refused.
        timed_out: Whether the request waited and its queue deadline expired.
        upstream_attempt: ``not_started`` only when the lane knows no upstream
            work began; ``started`` when it may have begun; ``unknown`` when
            the lane cannot prove either.  The default is conservative:
            saturation after process spawn must not claim ``not_started``.
    """

    def __init__(
        self,
        message: str,
        *,
        provider: str = "",
        scope: str = "provider",
        retry_after: int = 1,
        limit: int = 0,
        active: int = 0,
        pending: int = 0,
        timed_out: bool = False,
        upstream_attempt: str = "unknown",
    ) -> None:
        super().__init__(message)
        if upstream_attempt not in ("not_started", "started", "unknown"):
            raise ValueError(f"invalid upstream_attempt: {upstream_attempt!r}")
        self.reason = "local_capacity"
        self.provider = provider
        self.scope = scope
        self.retry_after = max(1, int(retry_after))
        self.limit = limit
        self.active = active
        self.pending = pending
        self.timed_out = timed_out
        self.upstream_attempt = upstream_attempt

    def retry_after_header(self) -> str:
        """The ``Retry-After`` value this refusal carries."""
        return str(self.retry_after)

    def as_profile(self) -> dict[str, Any]:
        """The facts a request log may carry, without a request body."""
        return {
            "reason": self.reason,
            "scope": self.scope,
            "provider": self.provider,
            "retry_after": self.retry_after,
            "limit": self.limit,
            "active": self.active,
            "pending": self.pending,
            "timed_out": self.timed_out,
            "upstream_attempt": self.upstream_attempt,
        }


@dataclass(frozen=True, slots=True)
class LaneRequestContext:
    """Per-request facts a host lends to a lane for the duration of a call.

    A process lane may wait before it starts upstream work.  The host knows
    two things the lane cannot see: how much of the request's own time budget
    is left, and whether the client has gone away.  Both are optional: a host
    that does not set them gets the lane's own defaults.

    Attributes:
        deadline: Monotonic time by which the lane should have started, or
            ``None`` for no host deadline.
        is_disconnected: Polled while waiting; ``True`` asks the lane to raise
            :class:`LaneAbandonedError`, not to cancel the caller's task.
    """

    deadline: float | None = None
    is_disconnected: Callable[[], bool] | None = None


_LANE_REQUEST_CONTEXT: ContextVar[LaneRequestContext | None] = ContextVar(
    "llm_rosetta_lane_request_context", default=None
)


def current_lane_request_context() -> LaneRequestContext | None:
    """Return the host's context for the current lane call, if one is bound."""
    return _LANE_REQUEST_CONTEXT.get()


@contextmanager
def use_lane_request_context(
    context: LaneRequestContext | None,
) -> Iterator[None]:
    """Bind *context* for one lane call, restoring the previous one after.

    The ContextVar is process-global host state.  Only the host calls this
    context manager; lanes read it with :func:`current_lane_request_context`.
    """
    token = _LANE_REQUEST_CONTEXT.set(context)
    try:
        yield
    finally:
        _LANE_REQUEST_CONTEXT.reset(token)


class TransportProvider(Protocol):
    """The provider view a transport may read.

    The host's runtime provider satisfies this structurally; a transport
    imports the Protocol for typing only.
    """

    config_name: str
    """The configured provider entry, distinct from the base format name."""

    base_url: str
    """The upstream base URL.  A process lane carries a placeholder."""

    timeout: float | None
    """The host's upstream timeout, or ``None`` for the transport's own."""

    keyless: bool
    """Whether the lane sends no credential of its own."""

    transport: str
    """The lane id that selected this transport."""

    transport_options: Mapping[str, Any]
    """The lane's options after the provider entry is overlaid on the shim's.

    Opaque to the host; the transport reads and validates it.  Empty when the
    lane has none.
    """

    def auth_headers(self) -> dict[str, str]:
        """Build the auth headers for one upstream request."""


class UpstreamTransport(Protocol):
    """Interface for sending requests to an upstream LLM provider.

    The proxy pipeline programs against this protocol.  The host ships HTTP
    and ACP; an installed package may supply another lane.
    """

    async def send(
        self,
        provider_info: TransportProvider,
        url: str,
        body: dict[str, Any],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> UpstreamResponse:
        """Send a non-streaming request and return the full response.

        The caller is responsible for constructing the upstream URL and
        injecting any provider-specific body modifications (e.g. stream
        flags) before calling this method.
        """
        ...

    async def send_streaming(
        self,
        provider_info: TransportProvider,
        url: str,
        body: dict[str, Any],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> UpstreamStream:
        """Send a streaming request and return an async chunk iterator."""
        ...

    async def close(self) -> None:
        """Release all transport resources (connection pools, etc.)."""
        ...


class LaneTokenCounter(Protocol):
    """Optional capability: count a Messages body's input tokens.

    A lane with its own tokenizer or counting endpoint implements this.  When
    the method is absent, the host forwards to the Messages ``/count_tokens``
    sibling if the target speaks Messages, and answers a local estimate
    otherwise; a process lane never has to run a whole turn just to answer a
    count.

    The returned :class:`UpstreamResponse` carries the count in
    ``body["input_tokens"]``.  A lane that can only estimate sets
    ``meta["token_count"] = "estimate"``; the host marks the relayed answer
    with ``x-rosetta-token-count: estimate``.
    """

    async def count_tokens(
        self,
        provider_info: TransportProvider,
        url: str,
        body: dict[str, Any],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> UpstreamResponse:
        """Count the input tokens of *body* for the provider's lane.

        Args:
            provider_info: The lane's resolved provider config.
            url: The target's counting URL.  A process lane may ignore it.
            body: The Messages request body to count.
            extra_headers: Request-scoped headers the host would forward.
        """
        ...


class LaneModelCatalogue(Protocol):
    """Optional capability: read the lane's own model vocabulary.

    Every lane may answer this, whatever carries it: an HTTP lane dials its
    listing endpoint, a process lane reads its CLI's catalogue.  The host
    reads model limits and the admin panel's "fetch models" action through
    this interface, so it never assumes a lane is HTTP.  A lane with no
    catalogue omits the method, and the host reports that lane by name.
    """

    async def list_models(
        self,
        provider_info: TransportProvider,
        path: str,
        *,
        timeout: float = 10.0,
    ) -> UpstreamResponse:
        """Return the provider's models listing.

        Args:
            provider_info: The lane's resolved provider config.
            path: The configured listing path, or an absolute URL.
            timeout: Seconds before the read is abandoned.

        Returns:
            The upstream answer.  A non-2xx status or a body that is not a
            listing is the lane's answer, not an exception.
        """
        ...


class LaneProbe(Protocol):
    """Optional capability: answer a connectivity test without an HTTP dial.

    The admin panel calls this when the provider's lane is not HTTP.  A
    transport that does not implement it is reported as untestable.
    """

    async def probe_provider(self, provider_info: TransportProvider) -> dict[str, Any]:
        """Run a short turn or equivalent check and report the outcome."""
        ...


class LaneCapacityReporter(Protocol):
    """Optional capability: report a process lane's live capacity.

    A lane with a finite process/slot pool exposes an in-memory snapshot:
    limits, active and pending counts, oldest pending age, and cumulative
    admission outcomes.  The host may surface it in metrics; it is never a
    per-request write path.
    """

    def capacity_snapshot(self) -> dict[str, Any]:
        """Return the lane's current in-memory capacity snapshot."""
        ...


class LaneReadingSink(Protocol):
    """Optional capability: persist and read a lane's allowance.

    A process lane can read the upstream's rate-limit headers from its own
    turn.  The host owns the lane's profile and its in-memory reading; a
    transport that has one calls these methods on the provider object when
    the host exposes them.  A host without them simply drops the reading.
    """

    def record_lane_reading(self, update: dict[str, Any]) -> bool:
        """Store one lane reading; return whether it carried an allowance."""
        ...

    def lane_reading(self) -> Any | None:
        """Return the lane's last stored reading, if there is one."""
        ...


__all__ = [
    "LaneAbandonedError",
    "LaneCapacityReporter",
    "LaneModelCatalogue",
    "LaneProbe",
    "LaneReadingSink",
    "LaneRequestContext",
    "LaneSaturatedError",
    "LaneTokenCounter",
    "TransportProvider",
    "UpstreamConnectionError",
    "UpstreamResponse",
    "UpstreamStream",
    "UpstreamTimeoutError",
    "UpstreamTransport",
    "current_lane_request_context",
    "use_lane_request_context",
]
