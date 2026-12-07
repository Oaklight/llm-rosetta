"""Per-item state of an emulated batch (B5).

An emulated batch is a jobs-subsystem job that runs each item through the
normal chat pipeline.  This table is the resume unit: a row per item, written
before the job is enqueued, moved ``pending → running → succeeded | errored |
canceled | expired``.  A restart re-runs the job but never an item that has
reached a terminal state — the failure window between the upstream call and
the recorded answer is the only place an item can run twice.

The result body, its normalized error and the item's usage are stored on the
same row, so the client container is composed by streaming rows instead of
keeping them all in memory.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from typing import Any

from llm_rosetta.api import BatchItem

#: Not started.
ITEM_PENDING = "pending"
#: Handed to the pipeline; the only non-terminal state an item comes back from.
ITEM_RUNNING = "running"
#: The upstream answered with a client-format body.
ITEM_SUCCEEDED = "succeeded"
#: The upstream (or the conversion back) failed; ``error`` says how.
ITEM_ERRORED = "errored"
#: The client cancelled the batch before this item ran.
ITEM_CANCELED = "canceled"
#: The batch's window passed before this item ran.
ITEM_EXPIRED = "expired"

#: States an item never leaves.
TERMINAL_ITEM_STATES = frozenset(
    {ITEM_SUCCEEDED, ITEM_ERRORED, ITEM_CANCELED, ITEM_EXPIRED}
)

_COLUMNS = (
    "client_batch_id, item_index, client_ref, request, state, attempts, "
    "response, error, usage"
)


@dataclass(frozen=True, slots=True)
class EmulatedItem:
    """One item of an emulated batch, as stored."""

    client_batch_id: str
    item_index: int
    client_ref: str
    request: dict[str, Any]
    state: str
    attempts: int
    response: dict[str, Any] | None
    error: dict[str, Any] | None
    usage: dict[str, Any] | None

    @property
    def terminal(self) -> bool:
        """True once the item's outcome is recorded."""
        return self.state in TERMINAL_ITEM_STATES


class BatchEmulatedItemStore:
    """Reads and writes ``batch_emulated_items`` for one persistence manager."""

    def __init__(self, persistence: Any) -> None:
        self._p = persistence

    async def create_many(
        self, client_batch_id: str, items: list[BatchItem], bodies: list[dict[str, Any]]
    ) -> None:
        """Write every item before the job is enqueued.

        Args:
            client_batch_id: The batch row the items belong to.
            items: The IR items, for their client refs.
            bodies: The client-format wire body of each item, in the same
                order.  Stored verbatim: what executes for an item is what the
                client sent, not a re-render of the IR.

        Raises:
            ValueError: The two lists disagree in length.
        """
        if len(items) != len(bodies):
            raise ValueError("each item needs exactly one wire body")
        async with self._p.transaction() as conn:
            await conn.executemany(
                "INSERT INTO batch_emulated_items ("
                "client_batch_id, item_index, client_ref, request, state, "
                "attempts"
                ") VALUES (?, ?, ?, ?, ?, 0)",
                [
                    (
                        client_batch_id,
                        index,
                        item["client_ref"],
                        json.dumps(body, ensure_ascii=False),
                        ITEM_PENDING,
                    )
                    for index, (item, body) in enumerate(zip(items, bodies))
                ],
            )

    async def items(self, client_batch_id: str) -> list[EmulatedItem]:
        """Every item of a batch, in submission order."""
        rows = await self._p.connection.execute_fetchall(
            f"SELECT {_COLUMNS} FROM batch_emulated_items "
            "WHERE client_batch_id = ? ORDER BY item_index",
            (client_batch_id,),
        )
        return [_row_to_item(row) for row in rows]

    async def iter_results(self, client_batch_id: str) -> AsyncIterator[EmulatedItem]:
        """Each item's outcome as one streamed row.

        Materializing a finished batch needs the client ref, state, response,
        error and usage — never the stored request body.  This asks the
        database for exactly those columns and yields one row at a time, so
        the result set is bounded by the row size, not by the batch.

        Yields:
            The item records, in submission order.  ``request`` is empty:
            the request body is not read on this path.
        """
        cursor = await self._p.connection.execute(
            "SELECT client_batch_id, item_index, client_ref, state, response, "
            "error, usage FROM batch_emulated_items "
            "WHERE client_batch_id = ? ORDER BY item_index",
            (client_batch_id,),
        )
        try:
            async for row in cursor:
                yield EmulatedItem(
                    client_batch_id=row[0],
                    item_index=row[1],
                    client_ref=row[2],
                    request={},
                    state=row[3],
                    attempts=0,
                    response=json.loads(row[4]) if row[4] else None,
                    error=json.loads(row[5]) if row[5] else None,
                    usage=json.loads(row[6]) if row[6] else None,
                )
        finally:
            await cursor.close()

    async def next_pending(self, client_batch_id: str) -> EmulatedItem | None:
        """The first item still to run, claimed in the same statement.

        Claiming is the move to ``running``; a second worker (or a restarted
        one) reads ``pending`` only, so an item is owned by one runner at a
        time.  A ``running`` row is re-runnable only when a restart returned
        it — see :meth:`requeue_running`.

        Returns:
            The claimed item, or ``None`` when nothing is left to run.
        """
        async with self._p.transaction() as conn:
            row = await conn.execute_fetchone(
                f"SELECT {_COLUMNS} FROM batch_emulated_items "
                "WHERE client_batch_id = ? AND state = ? "
                "ORDER BY item_index LIMIT 1",
                (client_batch_id, ITEM_PENDING),
            )
            if row is None:
                return None
            await conn.execute(
                "UPDATE batch_emulated_items SET state = ?, attempts = attempts + 1 "
                "WHERE client_batch_id = ? AND item_index = ?",
                (ITEM_RUNNING, client_batch_id, row[1]),
            )
        item = _row_to_item(row)
        return EmulatedItem(
            item.client_batch_id,
            item.item_index,
            item.client_ref,
            item.request,
            ITEM_RUNNING,
            item.attempts + 1,
            None,
            None,
            None,
        )

    async def requeue_running(self, client_batch_id: str) -> int:
        """Return items a dead process left ``running`` to ``pending``.

        The upstream may already have answered one of them; the pipeline is
        not idempotent, so the item runs again.  That is the one bounded
        at-least-once window, and it is why an item's *terminal* state is the
        line a restart never crosses.

        Returns:
            How many items were returned to the queue.
        """
        async with self._p.transaction() as conn:
            cur = await conn.execute(
                "UPDATE batch_emulated_items SET state = ? "
                "WHERE client_batch_id = ? AND state = ?",
                (ITEM_PENDING, client_batch_id, ITEM_RUNNING),
            )
            return cur.rowcount

    async def record_success(
        self,
        client_batch_id: str,
        item_index: int,
        response: dict[str, Any],
        usage: dict[str, Any] | None,
    ) -> None:
        """Store a successful item's client-format body and usage."""
        async with self._p.transaction() as conn:
            await conn.execute(
                "UPDATE batch_emulated_items SET state = ?, response = ?, "
                "usage = ?, error = NULL "
                "WHERE client_batch_id = ? AND item_index = ?",
                (
                    ITEM_SUCCEEDED,
                    json.dumps(response, ensure_ascii=False),
                    json.dumps(usage, ensure_ascii=False) if usage else None,
                    client_batch_id,
                    item_index,
                ),
            )

    async def record_error(
        self,
        client_batch_id: str,
        item_index: int,
        error: Mapping[str, Any],
        *,
        state: str = ITEM_ERRORED,
    ) -> None:
        """Store a failed (or canceled/expired) item's normalized error."""
        if state not in TERMINAL_ITEM_STATES:
            raise ValueError(f"{state!r} is not a terminal item state")
        async with self._p.transaction() as conn:
            await conn.execute(
                "UPDATE batch_emulated_items SET state = ?, error = ? "
                "WHERE client_batch_id = ? AND item_index = ?",
                (
                    state,
                    json.dumps(error, ensure_ascii=False),
                    client_batch_id,
                    item_index,
                ),
            )

    async def mark_remaining(self, client_batch_id: str, state: str) -> int:
        """Move every unfinished item to *state* (canceled or expired).

        Returns:
            How many items were moved.
        """
        async with self._p.transaction() as conn:
            cur = await conn.execute(
                "UPDATE batch_emulated_items SET state = ? "
                "WHERE client_batch_id = ? AND state IN (?, ?)",
                (state, client_batch_id, ITEM_PENDING, ITEM_RUNNING),
            )
            return cur.rowcount

    async def counts(self, client_batch_id: str) -> dict[str, int]:
        """Item counts by state, every state present."""
        rows = await self._p.connection.execute_fetchall(
            "SELECT state, COUNT(*) FROM batch_emulated_items "
            "WHERE client_batch_id = ? GROUP BY state",
            (client_batch_id,),
        )
        out = {
            "total": 0,
            "pending": 0,
            "running": 0,
            "succeeded": 0,
            "errored": 0,
            "canceled": 0,
            "expired": 0,
        }
        for state, count in rows:
            out[str(state)] = int(count)
            out["total"] += int(count)
        return out

    async def total_usage(self, client_batch_id: str) -> dict[str, Any]:
        """The summed per-item usage of a batch (numbers add, objects recurse)."""
        rows = await self._p.connection.execute_fetchall(
            "SELECT usage FROM batch_emulated_items "
            "WHERE client_batch_id = ? AND usage IS NOT NULL",
            (client_batch_id,),
        )
        total: dict[str, Any] = {}
        for (text,) in rows:
            _add(total, json.loads(text))
        return total


def _add(total: dict[str, Any], usage: Any) -> None:
    """Add one item's usage into the running total."""
    if not isinstance(usage, dict):
        return
    for key, value in usage.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            total[key] = total.get(key, 0) + value
        elif isinstance(value, dict):
            _add(total.setdefault(key, {}), value)


def _row_to_item(row: Any) -> EmulatedItem:
    """One selected row, as the record."""
    return EmulatedItem(
        client_batch_id=row[0],
        item_index=row[1],
        client_ref=row[2],
        request=json.loads(row[3]),
        state=row[4],
        attempts=row[5],
        response=json.loads(row[6]) if row[6] else None,
        error=json.loads(row[7]) if row[7] else None,
        usage=json.loads(row[8]) if row[8] else None,
    )


__all__ = [
    "ITEM_CANCELED",
    "ITEM_ERRORED",
    "ITEM_EXPIRED",
    "ITEM_PENDING",
    "ITEM_RUNNING",
    "ITEM_SUCCEEDED",
    "TERMINAL_ITEM_STATES",
    "BatchEmulatedItemStore",
    "EmulatedItem",
]
