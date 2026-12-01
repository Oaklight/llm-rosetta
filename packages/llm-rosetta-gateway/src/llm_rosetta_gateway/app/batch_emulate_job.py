"""The handler that runs an emulated batch, item by item (#1509 B5).

The job row is the driver and the batch row is the client's handle; the item
rows are the resume unit.  A restart re-queues the job (the job subsystem's
own recovery), the handler returns items a dead process left ``running`` to
the queue, and every item already terminal is never run again.

One item is one ordinary request: :func:`~llm_rosetta_gateway.proxy.batch_emulate.run_item`
resolves the model and runs the same pipeline a chat request takes.  A 429 or
a 5xx is retried with backoff up to the configured budget; anything else is
that item's answer.  Cancellation is checked between items, and the batch's
window is checked before each run.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any

from ..batch.items import (
    ITEM_CANCELED,
    ITEM_EXPIRED,
    BatchEmulatedItemStore,
)
from ..batch.store import BatchClientJobStore
from ..jobs.model import JobCancelled, LeaseLost
from ..jobs.registry import Handler
from ..proxy.batch_emulate import (
    EMULATE_KIND,
    item_error,
    item_usage,
    retryable_status,
    run_item,
)

logger = logging.getLogger(__name__)

#: How long to wait before the first retry; doubled per attempt.
_BACKOFF_SECONDS = 2.0
#: The ceiling, so a long retry budget never parks an item for minutes.
_BACKOFF_CAP = 30.0


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _expired(expires_at: str | None) -> bool:
    if not expires_at:
        return False
    try:
        deadline = datetime.fromisoformat(expires_at)
    except ValueError:
        return False
    if deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=timezone.utc)
    return _now() >= deadline


def batch_handlers(app: Any) -> dict[str, Handler]:
    """Bind the emulated-batch handler to *app* and return kind -> handler.

    The handler is built from the app rather than a module-level singleton
    because the transport and config it runs with are per-app state.
    """

    async def emulate(ctx: Any) -> dict[str, Any]:
        payload = ctx.job.payload
        client_batch_id = payload.get("client_batch_id")
        if not isinstance(client_batch_id, str) or not client_batch_id:
            raise ValueError("the job payload carries no client_batch_id")
        batches = BatchClientJobStore(app.persistence)
        row = await batches.get(client_batch_id)
        if row is None:
            raise ValueError(f"batch {client_batch_id!r} is no longer recorded")
        items = BatchEmulatedItemStore(app.persistence)
        # Items a dead process left ``running`` may or may not have reached
        # the upstream; they are the one bounded at-least-once window.
        await items.requeue_running(client_batch_id)
        limits = app.gateway_config.emulated_batch
        totals = await items.counts(client_batch_id)
        done = totals["total"] - totals["pending"]
        await ctx.progress(done, total=totals["total"], unit="items")

        semaphore = _provider_semaphore(app, row.provider, limits.concurrency)
        try:
            while True:
                await ctx.checkpoint()
                if _expired(row.expires_at):
                    moved = await items.mark_remaining(client_batch_id, ITEM_EXPIRED)
                    if moved:
                        logger.info(
                            "batch %s: window closed; %d item(s) expired",
                            client_batch_id,
                            moved,
                        )
                    break
                item = await items.next_pending(client_batch_id)
                if item is None:
                    break
                status, body, text = await _run_with_retries(
                    ctx,
                    app,
                    row.client_format,
                    item.request,
                    semaphore,
                    limits.attempts,
                )
                if body is not None and status < 400:
                    await items.record_success(
                        client_batch_id,
                        item.item_index,
                        body,
                        item_usage(row.client_format, body),
                    )
                else:
                    await items.record_error(
                        client_batch_id,
                        item.item_index,
                        item_error(status, text, retryable=retryable_status(status)),
                    )
                done += 1
                await ctx.progress(done, total=totals["total"], unit="items")
        except JobCancelled:
            moved = await items.mark_remaining(client_batch_id, ITEM_CANCELED)
            await batches.finish(client_batch_id)
            if moved:
                logger.info(
                    "batch %s cancelled; %d item(s) marked canceled",
                    client_batch_id,
                    moved,
                )
            raise
        except LeaseLost:
            # Another process owns the row now; writing a finish here would
            # resurrect a job it has taken over.
            raise
        await batches.finish(client_batch_id)
        final = await items.counts(client_batch_id)
        return {
            "client_batch_id": client_batch_id,
            "succeeded": final["succeeded"],
            "errored": final["errored"],
            "canceled": final["canceled"],
            "expired": final["expired"],
            "usage": await items.total_usage(client_batch_id),
        }

    return {EMULATE_KIND: emulate}


async def _run_with_retries(
    ctx: Any,
    app: Any,
    client_format: str,
    body: dict[str, Any],
    semaphore: asyncio.Semaphore,
    attempts: int,
) -> tuple[int, dict[str, Any] | None, str]:
    """Run one item, retrying a throttle or a server fault with backoff."""
    status, parsed, text = 0, None, ""
    for attempt in range(1, max(1, attempts) + 1):
        await ctx.checkpoint()
        async with semaphore:
            status, parsed, text = await run_item(app, client_format, body)
        if not retryable_status(status) or attempt == attempts:
            return status, parsed, text
        await asyncio.sleep(min(_BACKOFF_CAP, _BACKOFF_SECONDS * 2 ** (attempt - 1)))
    return status, parsed, text


def _provider_semaphore(app: Any, provider: str, concurrency: int) -> asyncio.Semaphore:
    """The semaphore bounding one provider's in-flight emulated items."""
    registry = getattr(app, "batch_emulate_semaphores", None)
    if registry is None:
        registry = {}
        app.batch_emulate_semaphores = registry
    found = registry.get(provider)
    if found is None:
        found = asyncio.Semaphore(max(1, concurrency))
        registry[provider] = found
    return found


__all__ = ["batch_handlers"]
