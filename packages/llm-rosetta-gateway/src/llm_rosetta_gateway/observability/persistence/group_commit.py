"""Durable group commit for the request-log write path.

A request writes its log row (and, for a stream, a write-back) from the
request path, and each write used to pay its own ``COMMIT``.  Under load the
commits queue behind each other, and one slow ``fsync`` stalls every request
that is waiting for the connection.

:class:`GroupCommit` lets units that arrive while the writer is busy share one
``COMMIT``.  It is *durable*: :meth:`GroupCommit.run` returns only after the
commit that covers the unit has succeeded, so a process crash never loses a
row the caller was told about.  It adds no timer: a unit that finds nobody
queued behind it commits at once, exactly as before, so an idle gateway pays
nothing.  Grouping comes only from concurrency (the units that queued while
the previous commit ran).

How the pieces fit:

* A unit runs under the store's write lock, but when it finishes it does not
  commit if another task is already queued for the lock.  The statements stay
  pending on the shared connection and the next unit adds to them.
* The unit that finds the queue empty commits for the whole batch and wakes
  every unit in it.  A backstop task covers the case where the queued tasks
  were cancelled before they ran; while it is alive it counts as queued, so a
  deferring unit may be committed by the backstop one loop turn later.
* A unit that fails or is cancelled is undone with a ``SAVEPOINT`` (or with a
  plain rollback when it began the batch), so a neighbour's statements are
  never rolled back with it.
* Any ordinary writer (``async with lock``) commits an open batch first
  (``_WriteLock.barrier``), so a unit that can roll back never starts while
  grouped statements are pending, and a dump insert always sees its row.
* A failed ``COMMIT`` is delivered to every caller in the batch.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from ..._vendor import aiosqlite
from ._common import _WriteLock, logger

_T = TypeVar("_T")

#: A unit's ``work`` returns this when it changed nothing, so it neither joins
#: nor waits for a commit.
NO_WRITE: Any = object()

#: Units one commit may cover before it is taken even with tasks queued.  It
#: bounds how long the first unit of a batch waits for its acknowledgement.
DEFAULT_MAX_UNITS = 256

_SAVEPOINT = "group_unit"


class _Batch:
    """The units that share one ``COMMIT``."""

    __slots__ = ("units", "done", "_after")

    def __init__(self) -> None:
        self.units = 0
        self.done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._after: list[Callable[[], None]] = []
        # Callers may all have gone (cancelled); a failure nobody awaits must
        # not be reported as an unretrieved exception.
        self.done.add_done_callback(lambda f: None if f.cancelled() else f.exception())

    def add(self, after: Callable[[], None] | None) -> None:
        self.units += 1
        if after is not None:
            self._after.append(after)

    def succeed(self) -> None:
        for after in self._after:
            try:
                after()
            except Exception:  # noqa: BLE001 - one bad callback must not fail the batch
                logger.exception("group commit: an after-commit callback raised")
        if not self.done.done():
            self.done.set_result(None)

    def fail(self, exc: BaseException) -> None:
        if not self.done.done():
            self.done.set_exception(exc)


async def _uninterruptible(awaitable: Awaitable[_T]) -> _T:
    """Run *awaitable* to completion even if this task is cancelled meanwhile.

    The cancellation is re-raised once the work has finished.  Used for the
    steps that decide a batch's outcome (commit, undo): they must not be
    abandoned half-way with other callers' rows pending.
    """
    task = asyncio.ensure_future(awaitable)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.cancelled():
                raise
            cancelled = True
    if cancelled:
        # The work finished; surface its error before the cancellation.
        task.result()
        raise asyncio.CancelledError
    return task.result()


class GroupCommit:
    """Share one durable ``COMMIT`` between concurrent write units."""

    def __init__(
        self,
        lock: _WriteLock,
        connection: Callable[[], aiosqlite.Connection],
        *,
        max_units: int = DEFAULT_MAX_UNITS,
    ) -> None:
        self._lock = lock
        self._connection = connection
        self._max_units = max_units
        self._batch: _Batch | None = None
        self._backstop: asyncio.Task[None] | None = None
        #: Counters for diagnosis and the benchmark: ``commits`` taken,
        #: ``units`` they covered, and the largest batch.
        self.commits = 0
        self.units = 0
        self.max_batch = 0
        lock.barrier = self.settle

    @property
    def pending(self) -> int:
        """Units whose statements are on the connection but not committed."""
        return self._batch.units if self._batch is not None else 0

    async def run(
        self,
        work: Callable[[aiosqlite.Connection], Awaitable[_T]],
        after_commit: Callable[[_T], None] | None = None,
    ) -> _T:
        """Run *work* as one unit and return once the commit covering it is durable.

        *work* issues its statements on the connection it is given and returns
        a value (or :data:`NO_WRITE` when it wrote nothing).  *after_commit*
        runs once, synchronously, when the batch's commit succeeded; use it for
        in-memory state that must only follow durable rows.  An exception from
        *work*, or a failed commit, is raised to the caller.
        """
        if self._lock.held_by_current_task():
            # Inside a caller's own unit of work: no batching, the baseline
            # behaviour (statements, then commit).
            conn = self._connection()
            result = await work(conn)
            if result is not NO_WRITE:
                await conn.commit()
                if after_commit is not None:
                    after_commit(result)
            return result

        error: BaseException | None = None
        batch: _Batch | None = None
        result: Any = NO_WRITE
        async with self._lock.group():
            conn = self._connection()
            joined = self._batch is not None
            try:
                if joined:
                    await conn.execute(f"SAVEPOINT {_SAVEPOINT}")
                result = await work(conn)
                if joined:
                    await conn.execute(f"RELEASE {_SAVEPOINT}")
            except BaseException as exc:  # noqa: BLE001 - re-raised below
                error = exc
                await _uninterruptible(self._undo(joined))
            else:
                if result is not NO_WRITE:
                    if self._batch is None:
                        self._batch = _Batch()
                    batch = self._batch
                    batch.add(
                        None
                        if after_commit is None
                        else lambda r=result: after_commit(r)  # type: ignore[misc]
                    )
                    if self._lock.queued == 0 or batch.units >= self._max_units:
                        await self._commit_current()
                    else:
                        self._ensure_backstop()
        if error is not None:
            raise error
        if batch is not None:
            await asyncio.shield(batch.done)
        return result

    async def _undo(self, joined: bool) -> None:
        """Undo the failed unit only; a neighbour's pending rows stay."""
        conn = self._connection()
        try:
            if joined:
                await conn.execute(f"ROLLBACK TO {_SAVEPOINT}")
                await conn.execute(f"RELEASE {_SAVEPOINT}")
            else:
                await conn.rollback()
        except Exception as exc:  # noqa: BLE001
            # The savepoint is unusable, so only a full rollback is left, and
            # it takes the batch's other rows with it: tell their callers.
            logger.warning("group commit: undo of a unit failed (%s)", exc)
            batch, self._batch = self._batch, None
            try:
                await conn.rollback()
            except Exception:  # noqa: BLE001
                logger.debug("group commit: rollback raised", exc_info=True)
            if batch is not None:
                batch.fail(exc)

    async def settle(self) -> None:
        """Commit an open batch (the lock barrier of every ordinary writer)."""
        if self._batch is not None:
            await self._commit_current()

    async def _commit_current(self) -> None:
        batch, self._batch = self._batch, None
        if batch is None:
            return
        await _uninterruptible(self._commit(batch))

    async def _commit(self, batch: _Batch) -> None:
        conn = self._connection()
        try:
            await conn.commit()
        except BaseException as exc:  # noqa: BLE001 - delivered to the callers
            try:
                await conn.rollback()
            except Exception:  # noqa: BLE001
                logger.debug(
                    "group commit: rollback after a failed commit", exc_info=True
                )
            batch.fail(exc)
            return
        self.commits += 1
        self.units += batch.units
        self.max_batch = max(self.max_batch, batch.units)
        batch.succeed()

    def _ensure_backstop(self) -> None:
        """Make sure a deferred batch is committed even if its queue vanishes.

        The unit that defers its commit relies on the next one in the queue.
        If those tasks are cancelled before they take the lock, nothing would
        commit.  The backstop queues behind them and commits whatever is open.
        """
        if self._backstop is not None and not self._backstop.done():
            return
        self._backstop = asyncio.ensure_future(self._run_backstop())

    async def _run_backstop(self) -> None:
        try:
            async with self._lock.group():
                await self.settle()
        except Exception:  # noqa: BLE001
            logger.exception("group commit: backstop failed")

    async def close(self) -> None:
        """Commit what is pending and stop the backstop; call before closing."""
        backstop, self._backstop = self._backstop, None
        if backstop is not None and not backstop.done():
            backstop.cancel()
            await asyncio.gather(backstop, return_exceptions=True)
        async with self._lock:
            pass  # the barrier commits an open batch
