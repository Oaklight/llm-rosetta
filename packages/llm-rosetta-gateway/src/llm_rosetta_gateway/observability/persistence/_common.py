"""Shared constants and helpers for the persistence package."""

from __future__ import annotations

import asyncio
import functools
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, TypeVar
from urllib.parse import quote

from llm_rosetta.contracts.usage import ADDITIVE_CACHE_STANDARDS

from ..retention import RetentionPolicy

logger = logging.getLogger("llm-rosetta.observability")

_DB_FILENAME = "gateway.db"


class _WriteLock:
    """Task-reentrant lock that serialises units of work on the shared connection.

    The store has one connection, so "pending statements" are one pool: any
    ``commit()`` commits every coroutine's writes and any ``rollback()`` discards
    them.  A write method therefore holds this lock from its first statement to
    its commit, and :meth:`PersistenceManager.transaction` holds it for its whole
    block, so a unit is never committed half-done by a neighbour and never rolled
    back with a neighbour's rows in it.

    It is reentrant per task because the write methods call one another
    (``insert_log_entries`` -> ``_prune``, ``cleanup_by_age`` ->
    ``_batched_delete``) and a method called inside a ``transaction()`` block
    must not deadlock against its own caller.  Waiters queue FIFO, as
    :class:`asyncio.Lock` does.
    """

    __slots__ = ("_lock", "_owner", "_depth", "_rollback", "_queued", "barrier")

    def __init__(self, rollback: Callable[[], Awaitable[Any]] | None = None) -> None:
        self._lock = asyncio.Lock()
        self._owner: asyncio.Task[Any] | None = None
        self._depth = 0
        self._rollback = rollback
        self._queued = 0
        #: Awaited by an ordinary unit right after it takes the lock, before
        #: its first statement.  The group committer sets it so a unit that
        #: may roll back never starts while grouped statements are pending.
        self.barrier: Callable[[], Awaitable[None]] | None = None

    def locked(self) -> bool:
        return self._lock.locked()

    @property
    def queued(self) -> int:
        """Tasks waiting for the lock right now (the holder is not counted)."""
        return self._queued

    def held_by_current_task(self) -> bool:
        """True inside a unit of work this task opened (it may read its own writes)."""
        task = asyncio.current_task()
        return task is not None and self._owner is task

    async def _enter(self, *, settle: bool) -> None:
        task = asyncio.current_task()
        if task is not None and self._owner is task:
            self._depth += 1
            return
        self._queued += 1
        try:
            await self._lock.acquire()
        finally:
            self._queued -= 1
        self._owner = task
        self._depth = 1
        if settle and self.barrier is not None:
            try:
                await self.barrier()
            except BaseException:
                self._owner = None
                self._depth = 0
                self._lock.release()
                raise

    async def __aenter__(self) -> None:
        await self._enter(settle=True)

    def group(self) -> _GroupEntry:
        """Enter the lock as a grouped unit: no barrier, the batch stays open."""
        return _GroupEntry(self)

    async def __aexit__(self, exc_type: object, *exc: object) -> None:
        # A unit that fails or is cancelled leaves its statements pending on the
        # shared connection; the next writer's commit would land them.  The
        # outermost holder rolls them back before anyone else can run.
        if exc_type is not None and self._depth == 1 and self._rollback is not None:
            try:
                await self._rollback()
            except Exception:  # noqa: BLE001 - the original error is the one to raise
                logger.debug("rollback after a failed unit raised", exc_info=True)
        self._depth -= 1
        if self._depth == 0:
            self._owner = None
            self._lock.release()


class _GroupEntry:
    """``async with lock.group():`` — the lock without the settle barrier.

    It never rolls back on exit: the unit does its own undo.
    """

    __slots__ = ("_lock",)

    def __init__(self, lock: _WriteLock) -> None:
        self._lock = lock

    async def __aenter__(self) -> None:
        await self._lock._enter(settle=False)

    async def __aexit__(self, exc_type: object, *exc: object) -> None:
        # A grouped unit undoes itself (``GroupCommit`` rolls back to its own
        # savepoint); a full rollback here would discard the batch's other rows.
        await self._lock.__aexit__(None)


_F = TypeVar("_F", bound=Callable[..., Awaitable[Any]])


def _serialised(fn: _F) -> _F:
    """Run a write method as one unit under the store's write lock."""

    @functools.wraps(fn)
    async def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        async with self._txn_lock:
            return await fn(self, *args, **kwargs)

    return wrapper  # type: ignore[return-value]  # ty: ignore[invalid-return-type]


# Legacy filenames for migration
_LEGACY_LOG = "request_log.jsonl"
_LEGACY_METRICS = "metrics.json"

# Backward-compatible aliases — values from RetentionPolicy defaults
_RP_DEFAULTS = RetentionPolicy()
DEFAULT_SUCCESS_MAX = _RP_DEFAULTS.success_max
DEFAULT_MAX_AGE_DAYS = _RP_DEFAULTS.max_age_days
DEFAULT_OPS_INFO_MAX = _RP_DEFAULTS.ops_info_max
DEFAULT_OPS_WARN_MAX = _RP_DEFAULTS.ops_warn_max

_PRUNE_BATCH_SIZE = 5000
#: A count-cap prune leaves ``min(_PRUNE_SLACK_MAX, cap // _PRUNE_SLACK_DIVISOR)``
#: rows of headroom, so the next prune is that many inserts away.
_PRUNE_SLACK_MAX = 100
_PRUNE_SLACK_DIVISOR = 500
_VACUUM_THRESHOLD = 1000

_BACKUP_DIR = "backups"
_BACKUP_MAX_KEEP = 3
#: Prefix of the scheduled snapshot, and of the copy taken before a migration.
#: Each kind rotates on its own, so a run of daily snapshots never deletes the
#: one copy that predates a schema change.
_BACKUP_PREFIX = "gateway-"
_PREMIGRATE_PREFIX = "premigrate-"
#: A scheduled backup runs at most this often, anchored on the newest one on
#: disk so a restart does not reset the clock.
DEFAULT_BACKUP_INTERVAL = 24 * 3600
#: How long after start the first due-check waits, so the copy never competes
#: with the first requests and the startup passes.
_BACKUP_INITIAL_DELAY = 600
#: How often the task re-checks whether a backup is due.
_BACKUP_POLL_INTERVAL = 3600

# --- Progress watermarks ---------------------------------------------------
#
# Two ``metrics`` rows record how far work that costs O(rows) has got.  They
# are deliberately *not* part of the exported counters: an operator's numbers
# keep the meaning they had, and a watermark can be repaired without touching
# them.
#
# ``_COUNTER_WATERMARK_KEY`` — how many physical ``request_log`` rows existed
# when the saved counters were computed.  It is written beside them, from the
# same flush, so the pair agrees; a crash between two flushes leaves it behind
# the log, which is exactly the drift the startup check looks for.
_COUNTER_WATERMARK_KEY = "log_counted_through"
#
# ``_BACKFILL_WATERMARK_KEY`` — a JSON object of the highest rowid each
# deferred repair has processed, keyed by table.  Rows above it were written
# by a build that fills its own columns, so a pass with nothing above it has
# nothing to repair.
_BACKFILL_WATERMARK_KEY = "backfills_through"

#: Prefix of the per-day daily-activity rows in the ``metrics`` table.  The
#: rollup is kept apart from the exported counters and from ``request_log`` so
#: rebuilding or purging the log never lowers the activity history.
_DAILY_ACTIVITY_KEY_PREFIX = "daily_activity:"

#: Tables a rowid watermark may be asked about.  A closed set, because the
#: name is interpolated into SQL.
_ROWID_TABLES = frozenset({"request_log", "error_dumps"})


# WAL checkpoint defaults
DEFAULT_WAL_MAX_BYTES = 64 * 1024 * 1024  # 64 MB
_WAL_CHECKPOINT_INTERVAL = 300  # 5 minutes

# Standards whose cache counters add to the input, derived from the declared
# semantics in observability.usage rather than restated — sorted so the SQL is
# deterministic.
_CACHE_ADDITIVE_TARGETS: tuple[str, ...] = tuple(sorted(ADDITIVE_CACHE_STANDARDS))


def _like_needle(text: str) -> str:
    """Wrap *text* as a ``LIKE`` pattern with its own wildcards escaped.

    SQLite treats ``%`` and ``_`` as wildcards inside a pattern, so a search
    for ``100%`` would otherwise match every row.  The backslash escape is
    declared by the caller's ``ESCAPE '\\'`` clause.
    """
    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


#: The order every error-dump read uses: newest first, with the id breaking a
#: tie.  A tie-break is what makes the ``(timestamp, id)`` keyset cursor a
#: page boundary that is still the same position after a row is inserted — an
#: ``OFFSET`` on this table shifts underneath a walk that is already running.
_DUMP_ORDER = "ORDER BY timestamp DESC, id DESC"

#: The columns every error-dump read returns, and the names they unpack to.
#: One spelling, so a row and a dict cannot drift apart.
_DUMP_COLUMNS = (
    "id, request_log_id, timestamp, model, source_provider, "
    "target_provider, provider_name, status_code, error_phase, "
    "body_hash, response_text, upstream_url, converted_body_hash, "
    "tool_name_collisions"
)
_DUMP_COLUMN_NAMES = tuple(name.strip() for name in _DUMP_COLUMNS.split(","))

#: Rows per export read: the largest entry page an export holds at once.
_DUMP_EXPORT_PAGE = 500


def _dump_metadata_member(entry: Mapping[str, Any]) -> tuple[str, bytes]:
    """Return one dump's metadata member name and payload.

    A single array would have to be serialized whole before tar could name
    its size, and the store can hold tens of thousands of dumps; one entry's
    size is known as soon as the entry is.  So each dump is its own member.

    A member name is a path, and the id is text from the store: the gateway
    writes ``uuid4().hex``, but :meth:`PersistenceManager.insert_error_dump`
    is public and takes any string, and an id of ``../../outside`` would be
    extracted above the archive's root.  Percent-encoding closes that and is
    injective, so two ids cannot collapse into one member name.
    """
    name = quote(str(entry["id"]), safe="")
    payload = json.dumps(entry, indent=2, ensure_ascii=False).encode()
    return f"metadata/{name}.json", payload


class _ChunkSink:
    """A writable file object that hands back the bytes written to it.

    ``tarfile`` writes synchronously, so a member cannot be yielded to the
    socket while it is being written.  The sink collects what the archive
    wrote and the caller drains it after each member, which keeps at most
    one member's compressed output resident instead of the whole archive.
    """

    __slots__ = ("_parts", "_pos")

    def __init__(self) -> None:
        self._parts: list[bytes] = []
        self._pos = 0

    def write(self, data: bytes) -> int:
        """Append *data* and return its length."""
        self._parts.append(bytes(data))
        self._pos += len(data)
        return len(data)

    def tell(self) -> int:
        """Return the bytes written so far; ``tarfile`` asks on open."""
        return self._pos

    def flush(self) -> None:
        """Nothing is buffered outside the parts list."""

    def drain(self) -> bytes:
        """Return what was written since the last drain, and forget it."""
        chunk = b"".join(self._parts)
        self._parts.clear()
        return chunk


def _and(clause: str) -> str:
    """Prefix *clause* with ``AND``, or produce nothing when it is empty."""
    return f" AND {clause}" if clause else ""


def _where(clause: str) -> str:
    """Prefix *clause* with a space and ``WHERE``, or produce nothing."""
    return f" WHERE {clause}" if clause else ""
