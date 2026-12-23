"""The two persisted progress watermarks.

Both exist to make a start with nothing to repair cost O(1).  Neither changes
what an operator sees: the watermarks live in their own ``metrics`` rows, apart
from the exported counters, so the numbers a dashboard shows keep the meaning
they had and a watermark can be repaired without touching them.

The **counter watermark** answers the startup drift check.  The check has
always asked "does the saved counter account for every physical log row?"; the
counter it compared (``lifetime_total_requests``) is monotonic and is never
repaired from the log, so once it falls behind it stays behind and the rebuild
runs on every start.  The watermark is the same question asked of a quantity a
rebuild *can* repair: how many rows the saved counters were computed against.

The **backfill watermark** bounds the deferred repairs.  Each records the
highest rowid it has processed; rows above it were written by a build that
fills its own columns, so a pass with nothing above it has nothing to do.  The
mark advances only after a pass in which every ``gateway.db`` step succeeded —
a failed step may have left rows below it unrepaired, and moving past them
would skip that repair for good.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from typing import Any

from ..monitor import MONITOR_MINUTES_RETAINED

from ._common import (
    _serialised,
    _BACKFILL_WATERMARK_KEY,
    _COUNTER_WATERMARK_KEY,
    _ROWID_TABLES,
    logger,
)
from ._state import _StoreState


class _WatermarkMixin(_StoreState):
    """Counter and backfill progress watermarks, stored beside the counters."""

    # -- Generic metrics-row access ----------------------------------------

    async def _metric_value(self, key: str) -> str | None:
        """Return the raw value of metrics *key*, or ``None``."""
        row = await self._conn.execute_fetchone(
            "SELECT value FROM metrics WHERE key = ?", (key,)
        )
        return row[0] if row is not None else None

    @_serialised
    async def _set_metric_value(self, key: str, value: str) -> None:
        """Write metrics *key*, replacing any earlier value."""
        await self._conn.execute(
            "INSERT OR REPLACE INTO metrics (key, value) VALUES (?, ?)", (key, value)
        )
        await self._conn.commit()

    # -- Counter watermark -------------------------------------------------

    async def load_counter_watermark(self) -> int | None:
        """Log rows present when the saved counters were computed, or ``None``.

        A store written by an older build has no watermark.  The caller derives
        one from the lifetime counter, which is the quantity the drift check
        used before the watermark existed, so upgrading does not change the
        answer on an existing database.
        """
        raw = await self._metric_value(_COUNTER_WATERMARK_KEY)
        if raw is None:
            return None
        try:
            return int(raw)
        except ValueError:
            logger.warning("Ignoring non-integer counter watermark %r", raw)
            return None

    async def save_counter_watermark(self, count: int) -> None:
        """Record that the saved counters were computed against *count* rows."""
        await self._set_metric_value(_COUNTER_WATERMARK_KEY, str(int(count)))

    async def save_progress(self, metrics: Any) -> int:
        """Save *metrics*' counters and the watermark they account for.

        The physical row count is taken **before** the counters are exported:
        a row that lands between the two is above the watermark and costs one
        more rebuild, which is the safe direction.  Counting after the export
        would mark a row as counted that the snapshot never included, and that
        is the drift the check exists to catch.

        Returns:
            The watermark written.
        """
        watermark = await self.count_log_entries(include_hidden=True)
        await self.save_metrics(metrics.export_counters())
        export_dirty = getattr(metrics, "export_dirty_daily_activity", None)
        if callable(export_dirty):
            changed = export_dirty()
            if changed:
                await self.save_daily_activity(changed)
                mark_saved = getattr(metrics, "mark_daily_activity_saved", None)
                if callable(mark_saved):
                    mark_saved(changed.keys())
        export_monitor = getattr(metrics, "export_dirty_monitor_minutes", None)
        if callable(export_monitor):
            changed_minutes = export_monitor()
            if changed_minutes:
                await self.save_monitor_buckets(changed_minutes)
                mark_monitor_saved = getattr(
                    metrics, "mark_monitor_minutes_saved", None
                )
                if callable(mark_monitor_saved):
                    mark_monitor_saved(changed_minutes.keys())
        await self.prune_monitor_buckets(
            int(time.time()) // 60 - MONITOR_MINUTES_RETAINED - 1
        )
        await self.save_counter_watermark(watermark)
        return watermark

    # -- Backfill watermark ------------------------------------------------

    async def load_backfill_watermarks(self) -> dict[str, int] | None:
        """Highest rowid each deferred repair has processed, per table.

        ``None`` means no completed pass has recorded one — the first run under
        this build, so every step scans its whole table once.
        """
        raw = await self._metric_value(_BACKFILL_WATERMARK_KEY)
        if raw is None:
            return None
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            logger.warning("Ignoring malformed backfill watermark %r", raw)
            return None
        if not isinstance(parsed, dict):
            return None
        marks: dict[str, int] = {}
        for table, value in parsed.items():
            if table not in _ROWID_TABLES:
                continue
            try:
                marks[table] = int(value)
            except (TypeError, ValueError):
                continue
        return marks

    async def save_backfill_watermarks(self, marks: Mapping[str, int]) -> None:
        """Persist the highest rowid a completed deferred pass processed."""
        clean = {
            table: int(value)
            for table, value in marks.items()
            if table in _ROWID_TABLES
        }
        await self._set_metric_value(
            _BACKFILL_WATERMARK_KEY, json.dumps(clean, sort_keys=True)
        )

    async def table_max_rowid(self, table: str) -> int:
        """Highest rowid in *table*, or 0 when it is empty.

        ``SELECT max(rowid)`` is answered from the rowid B-tree's last page, so
        it costs the same at any table size and needs no index of its own.
        """
        if table not in _ROWID_TABLES:
            raise ValueError(f"no rowid watermark for table {table!r}")
        row = await self._conn.execute_fetchone(
            f"SELECT max(rowid) FROM {table}"  # noqa: S608 - table is allow-listed
        )
        return int(row[0]) if row is not None and row[0] is not None else 0

    async def table_max_rowids(self) -> dict[str, int]:
        """The current watermark for every table a deferred step repairs."""
        return {table: await self.table_max_rowid(table) for table in _ROWID_TABLES}

    async def rows_beyond_rowid(self, table: str, rowid: int) -> bool:
        """Whether *table* holds a row above *rowid* (one bounded probe)."""
        if table not in _ROWID_TABLES:
            raise ValueError(f"no rowid watermark for table {table!r}")
        row = await self._conn.execute_fetchone(
            f"SELECT 1 FROM {table} WHERE rowid > ? LIMIT 1",  # noqa: S608
            (int(rowid),),
        )
        return row is not None

    async def advance_backfill_watermarks(self) -> dict[str, int] | None:
        """Move the watermark to the table heads, if a completed pass exists.

        Runtime rows are written by the process that owns the watermark, so
        they are already correct in the columns these repairs fill; moving the
        watermark on the same cadence as the counter flush keeps a graceful
        restart from rescanning them.  Without a stored watermark nothing is
        written: a pass that never completed must not be skipped.
        """
        if await self.load_backfill_watermarks() is None:
            return None
        marks = await self.table_max_rowids()
        await self.save_backfill_watermarks(marks)
        return marks
