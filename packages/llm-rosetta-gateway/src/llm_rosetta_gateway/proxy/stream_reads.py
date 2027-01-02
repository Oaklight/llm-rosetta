"""First-event reads shared by streaming and buffered upstream responses."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, TypeVar

from llm_rosetta.contracts.routing import ResolvedRoute
from llm_rosetta.contracts.shim import InferenceErrorDetector

from .._vendor.httpserver import Response
from ..observability.logging import get_logger
from ..routing import SelectionContext
from ..transport import ProviderInfo, UpstreamConnectionError
from .errors import (
    RefusalAction,
    RefusalDecision,
    RefusalScope,
    _first_token_timeout_response,
)
from .failover import FailoverBudget
from .lifecycle import finish_attempt

logger = get_logger()


class FirstEventExpired(Exception):
    """This attempt exceeded its own first-event budget."""

    def __init__(self, target_body: dict[str, Any] | None = None) -> None:
        self.target_body = target_body if target_body is not None else {}


@contextmanager
def _transport_read() -> Iterator[None]:
    """Map raw socket failures from a transport read to the routing contract."""
    try:
        yield
    except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError) as exc:
        raise UpstreamConnectionError(str(exc)) from exc


@contextmanager
def _first_event_deadline(
    budget_ms: int | None, target_body: dict[str, Any] | None = None
) -> Iterator[None]:
    """Cancel the current upstream read without moving auth selection to a child task."""
    if budget_ms is None:
        yield
        return
    # wait_for creates a task. Header construction selects the active credential
    # in a ContextVar that the refusal classifier must see in this same task.
    task = asyncio.current_task()
    assert task is not None
    marker = object()
    timer = asyncio.get_running_loop().call_later(budget_ms / 1000, task.cancel, marker)
    try:
        yield
    except asyncio.CancelledError as exc:
        if exc.args != (marker,):
            raise
        uncancel = getattr(task, "uncancel", None)  # Python 3.11+
        if uncancel is not None and uncancel():
            raise
        raise FirstEventExpired(target_body) from exc
    finally:
        timer.cancel()


async def open_stream(
    opening: Awaitable[Any],
    *,
    profile: dict[str, Any],
    inference_error: InferenceErrorDetector | None = None,
    budget_ms: int | None = None,
    target_body: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any] | None, AsyncIterator[dict[str, Any]] | None, str]:
    """Read the first event or the complete refusal before committing a response."""
    stream = None
    connected_at = None
    start = time.perf_counter()
    try:
        with _first_event_deadline(budget_ms, target_body), _transport_read():
            stream = await opening
            connected_at = time.perf_counter()
            if stream.is_error:
                return stream, None, None, await stream.read_error()
            # Some shims get a JSON refusal even when they requested SSE.
            # Feed the object to the same detector as the first SSE frame.
            if (
                inference_error is not None
                and getattr(stream, "content_type", None) == "application/json"
                and callable(getattr(stream, "read_json_body", None))
            ):
                chunk = await stream.read_json_body()
                if not isinstance(chunk, dict) or inference_error(chunk) is None:
                    raise UpstreamConnectionError(
                        "Expected an event stream but received JSON"
                    )
                # A recognized refusal is terminal; no SSE iterator was opened.
                return stream, chunk, None, ""
            iterator = aiter(stream)
            return stream, await anext(iterator, None), iterator, ""
    except FirstEventExpired:
        if stream is not None:
            _close_after_deadline(stream)
            await asyncio.sleep(0)
        raise
    except BaseException:
        if stream is not None:
            await close_quietly(stream)
        raise
    finally:
        profile["stream_connect_ms"] = round(
            ((connected_at or time.perf_counter()) - start) * 1000, 2
        )


_closing: set[asyncio.Task[None]] = set()


def _close_after_deadline(stream: Any) -> None:
    """Own the abandoned stream until close completes or its cleanup grace expires."""

    task = asyncio.create_task(close_quietly(stream))

    def expired() -> None:
        logger.warning("Timed out closing an upstream after its first-event deadline")
        task.cancel()

    timer = asyncio.get_running_loop().call_later(5.0, expired)
    task.add_done_callback(lambda _: timer.cancel())
    _closing.add(task)
    task.add_done_callback(_closing.discard)


async def close_quietly(stream: Any) -> None:
    """Close an abandoned upstream without letting the close replace the answer.

    A socket that went quiet is the one most likely to refuse a clean close;
    the 504 or the failover is the answer the client is owed either way.

    Args:
        stream: The upstream stream to release.
    """
    try:
        await stream.close()
    except Exception:  # noqa: BLE001 - the deadline's answer outranks the close
        logger.warning("Closing the abandoned upstream stream failed", exc_info=True)


async def stream_chunks(
    stream: Any,
    chunk_iterator: AsyncIterator[dict[str, Any]] | None,
    first_chunk: dict[str, Any] | None,
) -> AsyncIterator[dict[str, Any]]:
    """Yield upstream chunks, including any chunk read before headers were committed.

    The deadline or failover path consumes the first chunk before the response exists;
    replaying it here keeps one place that sees every upstream event, so error
    detection, capture and the TTFB reading all still start at chunk one.

    Args:
        stream: The upstream stream, used when no iterator was handed over.
        chunk_iterator: The iterator the deadline already advanced, if any.
        first_chunk: The chunk that iterator produced, if any.

    Yields:
        The upstream's JSON chunks, in order.
    """
    if first_chunk is not None:
        yield first_chunk
    source = chunk_iterator if chunk_iterator is not None else stream
    async for item in source:
        yield item


async def buffered_chunks(
    stream: Any,
    chunk_iterator: AsyncIterator[dict[str, Any]] | None,
    first_chunk: dict[str, Any] | None,
) -> AsyncIterator[dict[str, Any]]:
    """Classify transport reads while the JSON client has received no output."""
    chunks = stream_chunks(stream, chunk_iterator, first_chunk)
    while True:
        with _transport_read():
            chunk = await anext(chunks, None)
        if chunk is None:
            break
        yield chunk


@dataclass(frozen=True, slots=True)
class FirstTokenDeadline:
    """An upstream that supplied no first event before its deadline.

    Shaped like the refusal signals the failover path already takes: it only
    has to say, in words a request log can carry, why the request moved.
    """

    provider: str
    budget_ms: int

    @property
    def reason(self) -> str:
        """The words the profile records for this failure."""
        return f"no first token within {self.budget_ms} ms"


_Answer = TypeVar("_Answer")


async def missed_first_event(
    retry: Callable[..., Awaitable[tuple[_Answer, dict[str, Any]] | None]],
    expired: FirstEventExpired,
    route: ResolvedRoute,
    provider_info: ProviderInfo,
    body: dict[str, Any],
    *,
    config: Any,
    selection: SelectionContext,
    profile: dict[str, Any],
    budget: FailoverBudget,
    **options: Any,
) -> tuple[Response | _Answer, dict[str, Any]]:
    """Settle a missed deadline before retrying or returning the terminal 504."""
    budget_ms = budget.first_event_ms
    assert budget_ms is not None
    finish_attempt(504)
    profile["first_token_timeout_ms"] = budget_ms
    failed_over = await retry(
        config,
        selection,
        route,
        body,
        decision=RefusalDecision(
            RefusalAction.FAILOVER,
            signal=FirstTokenDeadline(route.provider_name, budget_ms),
            scope=RefusalScope.LANE,
        ),
        profile=profile,
        budget=budget,
        **options,
    )
    if failed_over is not None:
        return failed_over
    return await _first_token_timeout_response(
        body=body,
        target_body=expired.target_body,
        route=route,
        provider_info=provider_info,
        persistence=options["persistence"],
        entry_id=options["entry_id"],
        capture_state=options["capture_state"],
        budget_ms=budget_ms,
    ), profile
