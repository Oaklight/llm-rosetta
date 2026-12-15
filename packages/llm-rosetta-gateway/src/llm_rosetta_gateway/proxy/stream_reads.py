"""First-event reads shared by streaming and buffered upstream responses."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Iterator
from contextlib import contextmanager
from typing import Any

from ..observability.logging import get_logger
from ..transport import UpstreamConnectionError

logger = get_logger()


class FirstEventExpired(Exception):
    """This attempt exceeded its own first-event budget."""


@contextmanager
def _first_event_deadline(budget_ms: int | None) -> Iterator[None]:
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
        raise FirstEventExpired from exc
    finally:
        timer.cancel()


async def open_stream(
    opening: Awaitable[Any],
    *,
    prefetch: bool,
    profile: dict[str, Any],
    budget_ms: int | None = None,
) -> tuple[Any, dict[str, Any] | None, AsyncIterator[dict[str, Any]] | None]:
    """Open an upstream and optionally read one event under a single deadline."""
    stream = None
    connected_at = None
    start = time.perf_counter()
    try:
        with _first_event_deadline(budget_ms):
            stream = await opening
            connected_at = time.perf_counter()
            if prefetch and not stream.is_error:
                chunk, iterator = await _first_event(stream)
                return stream, chunk, iterator
            return stream, None, None
    except BaseException:
        if stream is not None:
            await close_quietly(stream)
        raise
    finally:
        profile["stream_connect_ms"] = round(
            ((connected_at or time.perf_counter()) - start) * 1000, 2
        )


async def _first_event(
    stream: Any,
) -> tuple[dict[str, Any] | None, AsyncIterator[dict[str, Any]]]:
    """Read one event and keep its iterator; normalize transport read failures."""
    iterator = aiter(stream)
    try:
        return await anext(iterator, None), iterator
    except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError) as exc:
        raise UpstreamConnectionError(str(exc)) from exc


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
