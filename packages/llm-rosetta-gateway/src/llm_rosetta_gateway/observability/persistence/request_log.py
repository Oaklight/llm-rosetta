"""Request-log rows: insert, query, count and in-place updates."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Mapping
from typing import Any

from llm_rosetta.contracts.usage import DEFAULT_MODEL_TYPE, LEDGER_COLUMNS

from ..._vendor import aiosqlite

from ._common import (
    _serialised,
    _and,
    _where,
    logger,
)
from ._state import _StoreState
from .group_commit import NO_WRITE


_LINK_BATCH = 1000


def _json_path(key: str) -> str:
    """The SQLite JSON path for the top-level object member *key*."""
    return '$."' + str(key).replace('"', '\\"') + '"'


#: The request-log columns, in the order the ``INSERT`` and the ``SELECT`` use.
#: Both and ``_row_to_dict`` read this one list; the per-column rules below sit
#: beside it.  A new column is added here, to ``RequestLogEntry`` and in a schema
#: migration, and the tests fail until it has been given a rule.
_LOG_COLUMNS = (
    "id",
    "timestamp",
    "model",
    "source_provider",
    "target_provider",
    "is_stream",
    "status_code",
    "duration_ms",
    "error_detail",
    "api_key_label",
    "target_provider_name",
    "client_ip",
    "profile",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cache_read_tokens",
    "cache_creation_tokens",
    "reasoning_tokens",
    "api_key_bucket",
    "model_type",
    "request_id",
    "ttft_ms",
    "user_agent",
    "conversation_id",
    "upstream_model",
    "peer_ip",
    "forwarded_for",
)

#: Columns a row dict must carry; a missing one is a ``KeyError``, not a NULL.
_REQUIRED_COLUMNS = frozenset(
    {
        "id",
        "timestamp",
        "model",
        "source_provider",
        "target_provider",
        "is_stream",
        "status_code",
        "duration_ms",
    }
)

#: Columns a read leaves out of the dict when the row holds NULL.  Every other
#: column is returned as ``None`` (``target_provider_name`` and ``user_agent``
#: among them, as they always were).
_OMIT_WHEN_NULL = frozenset(
    {
        "error_detail",
        "api_key_label",
        "client_ip",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "cache_read_tokens",
        "cache_creation_tokens",
        "reasoning_tokens",
        "api_key_bucket",
        "request_id",
        "ttft_ms",
        "conversation_id",
        "upstream_model",
        "peer_ip",
        "forwarded_for",
    }
)

_INSERT_SQL = (
    f"INSERT OR IGNORE INTO request_log ({', '.join(_LOG_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in _LOG_COLUMNS)})"
)


def _column_getter(column: str) -> Callable[[dict[str, Any]], Any]:
    """How a row dict yields *column*'s value for the ``INSERT``."""
    if column == "is_stream":
        return lambda e: int(e["is_stream"])
    if column == "profile":
        return lambda e: json.dumps(e["profile"]) if e.get("profile") else None
    if column == "model_type":
        # Coerced rather than left to the column default: a NULL would fall
        # out of every model-type breakdown, and a row that no breakdown
        # counts is a row the report cannot reconcile.
        return lambda e: e.get("model_type") or DEFAULT_MODEL_TYPE
    if column in _REQUIRED_COLUMNS:
        return lambda e: e[column]
    # Absent when not measured (``ttft_ms`` on a non-stream row, every column
    # added after a row was written).
    return lambda e: e.get(column)


_INSERT_GETTERS = tuple(_column_getter(c) for c in _LOG_COLUMNS)


def _insert_row(entry: dict[str, Any]) -> tuple[Any, ...]:
    """The ``INSERT`` parameters of one row dict, in ``_LOG_COLUMNS`` order."""
    return tuple(get(entry) for get in _INSERT_GETTERS)


def _json_members(profile: dict[str, Any] | None) -> dict[str, str]:
    """Each profile key's JSON text; a value that is not JSON is left out.

    A lane's own profile is extension data.  One bad value must cost only its
    own key: the separate writes the final one replaced let the other parts
    land when the profile could not.
    """
    dumped: dict[str, str] = {}
    for key, value in (profile or {}).items():
        try:
            dumped[key] = json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError, OverflowError):
            logger.debug("finalize_entry: profile key %r is not JSON", key)
    return dumped


def _needs_python_merge(dumped: dict[str, str]) -> bool:
    """True when SQLite's JSON functions would not match ``dict.update``.

    SQLite's JSON path unescapes backslashes and ``json()`` maps NaN/Infinity
    to null.
    """
    return any("\\" in str(k) or '"' in str(k) for k in dumped) or any(
        "NaN" in v or "Infinity" in v for v in dumped.values()
    )


class _RequestLogMixin(_StoreState):
    """Request-log rows: insert, query, count and in-place updates."""

    # ------------------------------------------------------------------
    # Request log
    # ------------------------------------------------------------------

    async def insert_log_entries(self, entries: list[dict[str, Any]]) -> None:
        """Insert request log entries, pruning oldest if over capacity.

        Returns once the rows are committed.  Concurrent calls share a commit
        (:class:`~.group_commit.GroupCommit`); a call that finds the writer
        idle commits by itself.
        """
        if not entries:
            return
        rows = [_insert_row(e) for e in entries]

        async def write(conn: aiosqlite.Connection) -> int:
            cursor = await conn.executemany(_INSERT_SQL, rows)
            return cursor.rowcount

        await self._group.run(
            write, lambda inserted: self._note_success_rows(entries, inserted)
        )
        if self._tracker.note_insert("request_log", len(entries)):
            await self._prune()
        elif await self._over_success_cap():
            # The cache only decides *whether* to prune; the prune recounts, so
            # a stale cache (rows deleted by another process) cannot make it
            # delete rows that are within the cap.
            await self._prune()

    def _note_success_rows(
        self, entries: list[dict[str, Any]], inserted: int | None
    ) -> None:
        """Advance the cached success count by the rows an insert really added.

        ``INSERT OR IGNORE`` skips a duplicate id, so the batch only counts when
        every row landed; otherwise the cache is dropped and the next check
        recounts.  An unknown count (``None``) is never advanced.
        """
        if self._success_count is None:
            return
        if inserted != len(entries):
            self._success_count = None
            return
        self._success_count += sum(1 for e in entries if e["status_code"] < 400)

    async def _over_success_cap(self) -> bool:
        """True when the successful rows (hidden ones included) exceed the cap.

        The count is kept in memory between checks: a ``COUNT(*)`` per insert
        scans the whole table, and every insert on the request path paid it.
        The cache is exact for this connection's own inserts and is dropped by
        every path that deletes request-log rows (:meth:`_forget_success_count`),
        so the next check recounts.  A change this process did not see would
        only delay the next prune to the amortised one in
        :class:`~..retention.RetentionTracker`, which always recounts.
        """
        if self._success_count is None:
            commits = self._group.commits
            count = await self.count_success_entries(include_hidden=True)
            # A batch that committed during the count was skipped by the
            # after-commit callback (the cache was None); keep the cache
            # unset so the next check recounts instead of storing a low count.
            if self._group.commits == commits and self._success_count is None:
                self._success_count = count
            else:
                return count > self._retention.success_max
        return self._success_count > self._retention.success_max

    def _forget_success_count(self) -> None:
        """Drop the cached success count; call after rows were deleted."""
        self._success_count = None

    async def query_log_entries(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        model: str | None = None,
        provider: str | None = None,
        provider_type: str | None = None,
        status: str | None = None,
        api_key_label: str | None = None,
        since: str | None = None,
        until: str | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Query request log with optional filters, newest first.

        Args:
            provider: Provider display name (e.g. ``"Gemini"``).
            provider_type: Resolved API type for *provider* (e.g.
                ``"google"``).  Enables matching legacy rows that only
                have ``target_provider`` (the API type) without a
                ``target_provider_name`` backfill.
            since: ISO 8601 lower bound (inclusive), compared against the
                stored UTC timestamp.
            until: ISO 8601 upper bound (exclusive), so consecutive
                windows do not double-count an event on the boundary.

        Returns:
            A ``(entries, total)`` tuple.
        """
        where_clauses: list[str] = []
        params: list[Any] = []

        if model:
            where_clauses.append("model = ?")
            params.append(model)
        if provider:
            if provider_type and provider_type != provider:
                # Match by name, OR fall back to API type only for legacy
                # rows that have no target_provider_name (avoids cross-
                # contamination when multiple providers share a base type).
                where_clauses.append(
                    "(target_provider_name = ? OR target_provider = ? "
                    "OR (target_provider_name IS NULL AND target_provider = ?))"
                )
                params.extend([provider, provider, provider_type])
            else:
                where_clauses.append(
                    "(target_provider_name = ? OR target_provider = ?)"
                )
                params.extend([provider, provider])
        if status == "ok":
            where_clauses.append("status_code < 400")
        elif status == "error":
            where_clauses.append("status_code >= 400")
        elif status == "4xx":
            where_clauses.append("status_code >= 400 AND status_code < 500")
        elif status == "5xx":
            where_clauses.append("status_code >= 500 AND status_code < 600")
        elif status and status.isdigit():
            where_clauses.append("status_code = ?")
            params.append(int(status))
        if api_key_label:
            where_clauses.append("api_key_label = ?")
            params.append(api_key_label)
        if since:
            where_clauses.append("timestamp >= ?")
            params.append(since)
        if until:
            where_clauses.append("timestamp < ?")
            params.append(until)

        vis_sql, vis_params = self._visible("request_log", since=since, until=until)
        if vis_sql:
            where_clauses.append(vis_sql)
            params.extend(vis_params)

        where_sql = ""
        if where_clauses:
            where_sql = "WHERE " + " AND ".join(where_clauses)

        count_row = await self._rconn().execute_fetchone(
            f"SELECT COUNT(*) FROM request_log {where_sql}", params
        )
        total = count_row[0] if count_row else 0

        rows = await self._rconn().execute_fetchall(
            f"SELECT {', '.join(_LOG_COLUMNS)} FROM request_log {where_sql} "
            f"ORDER BY timestamp DESC LIMIT ? OFFSET ?",
            [*params, limit, offset],
        )

        entries = [self._row_to_dict(row) for row in rows]
        return entries, total

    async def get_log_entry(self, entry_id: str) -> dict[str, Any] | None:
        """Return a single log entry by id, or ``None``.

        Includes ``_offset`` — the entry's position in the newest-first
        list — so the admin UI can jump directly to the correct page.
        Uses an indexed timestamp comparison; acceptable for single-entry
        lookups (not called in hot paths).
        """
        vis_sql, vis_params = self._visible("request_log")
        row = await self._rconn().execute_fetchone(
            f"SELECT {', '.join(_LOG_COLUMNS)} FROM request_log "
            f"WHERE id = ?{_and(vis_sql)}",
            (entry_id, *vis_params),
        )
        if row is None:
            return None
        d = self._row_to_dict(row)
        offset_vis, offset_params = self._visible("request_log", since=d["timestamp"])
        offset_row = await self._rconn().execute_fetchone(
            f"SELECT COUNT(*) FROM request_log WHERE timestamp > ?{_and(offset_vis)}",
            (d["timestamp"], *offset_params),
        )
        d["_offset"] = offset_row[0] if offset_row else 0
        return d

    async def backfill_error_dump_log_ids(
        self,
        window_seconds: float = 0.1,
        model_aliases: dict[str, str] | None = None,
        *,
        since_rowid: int | None = None,
    ) -> int:
        """Match error dumps with NULL request_log_id to request_log entries.

        Uses timestamp proximity, source/target provider, status code, and
        model name to find the best match.  *model_aliases* maps
        ``request_model -> upstream_model`` (from gateway config) so that
        dump model names (which use upstream names) can be matched against
        request log entries (which use request names).

        Args:
            window_seconds: How close in time a candidate log row must be.
            model_aliases: Request model to upstream model, from the config.
            since_rowid: Consider only dumps above this ``error_dumps`` rowid —
                the watermark a completed pass recorded.  A dump written by the
                current build already carries its request log id, so a dump
                below the watermark has nothing left to link.

        Returns:
            The number of rows updated.
        """
        reverse_aliases: dict[str, list[str]] = {}
        for req_name, up_name in (model_aliases or {}).items():
            reverse_aliases.setdefault(up_name, []).append(req_name)

        # Both sides are reads the operator can see: linking a dump that is
        # already queued for deletion, or pointing a visible dump at a row
        # inside a cleared range, only produces a link that 404s.
        dump_sql, dump_params = self._visible("error_dumps")
        log_sql, log_params = self._visible("request_log")
        dump_bound = ""
        params: tuple[Any, ...] = tuple(dump_params)
        if since_rowid is not None:
            if not await self.rows_beyond_rowid("error_dumps", since_rowid):
                return 0
            dump_bound = " AND rowid > ?"
            params += (int(since_rowid),)
        unmatched = await self._rconn().execute_fetchall(
            "SELECT id, timestamp, model, status_code, source_provider, target_provider "
            "FROM error_dumps "
            "WHERE (request_log_id IS NULL OR request_log_id = '')"
            + _and(dump_sql)
            + dump_bound,
            params,
        )
        if not unmatched:
            return 0
        # The matching is a long read-only scan, one query per dump; the write
        # lock is taken only to apply the links it found, so it never stands
        # between the request path and the log for the length of the scan.
        links: list[tuple[str, str]] = []
        for dump_id, ts, dump_model, status, source, target in unmatched:
            if not ts:
                continue
            candidate_models = [dump_model] if dump_model else []
            for alias in reverse_aliases.get(dump_model or "", []):
                if alias not in candidate_models:
                    candidate_models.append(alias)
            row = None
            for m in candidate_models:
                row = await self._rconn().execute_fetchone(
                    "SELECT id FROM request_log "
                    "WHERE source_provider = ? AND target_provider = ? "
                    "AND status_code = ? AND model = ? "
                    "AND abs(julianday(timestamp) - julianday(?)) * 86400 < ?"
                    + _and(log_sql)
                    + " ORDER BY abs(julianday(timestamp) - julianday(?)) "
                    "LIMIT 1",
                    (source, target, status, m, ts, window_seconds, *log_params, ts),
                )
                if row:
                    break
            if not row and dump_model:
                # Fallback: match without model constraint. May mis-link if
                # two different models error with the same status in the window.
                row = await self._rconn().execute_fetchone(
                    "SELECT id FROM request_log "
                    "WHERE source_provider = ? AND target_provider = ? "
                    "AND status_code = ? "
                    "AND abs(julianday(timestamp) - julianday(?)) * 86400 < ?"
                    + _and(log_sql)
                    + " ORDER BY abs(julianday(timestamp) - julianday(?)) "
                    "LIMIT 1",
                    (source, target, status, ts, window_seconds, *log_params, ts),
                )
            if row:
                links.append((row[0], dump_id))
        for start in range(0, len(links), _LINK_BATCH):
            async with self._txn_lock:
                await self._conn.executemany(
                    "UPDATE error_dumps SET request_log_id = ? WHERE id = ?",
                    links[start : start + _LINK_BATCH],
                )
                await self._conn.commit()
        return len(links)

    async def get_api_key_labels(self) -> list[str]:
        """Return distinct API key labels seen in request logs."""
        vis_sql, vis_params = self._visible("request_log")
        rows = await self._rconn().execute_fetchall(
            "SELECT DISTINCT api_key_label FROM request_log "
            "WHERE api_key_label IS NOT NULL AND api_key_label != ''"
            f"{_and(vis_sql)} ORDER BY api_key_label",
            vis_params,
        )
        return [row[0] for row in rows]

    async def iter_log_rows_for_rebuild(
        self, batch_size: int = 5000
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield lightweight dicts for every log entry (for counter rebuild).

        Only fetches the columns needed by
        :meth:`~MetricsCollector.rebuild_counters`.  Rows are fetched
        in batches of *batch_size* to bound memory usage regardless of
        table size.
        """
        vis_sql, vis_params = self._visible("request_log")
        cursor = await self._conn.execute(
            "SELECT model, source_provider, target_provider, "
            "target_provider_name, is_stream, status_code, "
            "input_tokens, output_tokens, total_tokens, "
            "cache_read_tokens, cache_creation_tokens, reasoning_tokens, "
            "CASE WHEN status_code IN (499, 503) OR status_code >= 500 "
            "THEN profile END AS profile "
            f"FROM request_log{_where(vis_sql)}",
            vis_params,
        )
        while True:
            batch = await cursor.fetchmany(batch_size)
            if not batch:
                break
            for r in batch:
                yield {
                    "model": r[0],
                    "source_provider": r[1],
                    "target_provider": r[2],
                    "target_provider_name": r[3],
                    "is_stream": bool(r[4]),
                    "status_code": r[5],
                    "input_tokens": r[6],
                    "output_tokens": r[7],
                    "total_tokens": r[8],
                    "cache_read_tokens": r[9],
                    "cache_creation_tokens": r[10],
                    "reasoning_tokens": r[11],
                    "profile": r[12],
                }

    async def count_log_entries(self, *, include_hidden: bool = False) -> int:
        """Return the number of log entries.

        Counts what the UI shows by default: a cleared row is gone from the
        operator's point of view the moment the range is recorded.
        ``include_hidden`` is for the physical layer — retention, trimming and
        the startup drift check, which care about the disk, not the view.
        """
        vis_sql, vis_params = (
            ("", []) if include_hidden else self._visible("request_log")
        )
        row = await self._rconn().execute_fetchone(
            f"SELECT COUNT(*) FROM request_log{_where(vis_sql)}", vis_params
        )
        return row[0] if row else 0

    async def count_success_entries(self, *, include_hidden: bool = False) -> int:
        """Return the number of successful log entries (status_code < 400)."""
        vis_sql, vis_params = (
            ("", []) if include_hidden else self._visible("request_log")
        )
        row = await self._rconn().execute_fetchone(
            f"SELECT COUNT(*) FROM request_log WHERE status_code < 400{_and(vis_sql)}",
            vis_params,
        )
        return row[0] if row else 0

    async def count_error_entries(self, *, include_hidden: bool = False) -> int:
        """Return the number of error log entries (status_code >= 400)."""
        vis_sql, vis_params = (
            ("", []) if include_hidden else self._visible("request_log")
        )
        row = await self._rconn().execute_fetchone(
            f"SELECT COUNT(*) FROM request_log WHERE status_code >= 400{_and(vis_sql)}",
            vis_params,
        )
        return row[0] if row else 0

    async def log_activity_by_model(self, since: str) -> dict[str, dict[str, Any]]:
        """Count logged requests per model since *since*, and when it last ran.

        One grouped read rather than a query per model: the Routing panel's
        model list asks for every model at once, and a hundred small queries
        would make a tab switch feel like a scan.  The last request time is
        what orders the list — the model an operator just used belongs at the
        top — and the count is what the row prints.

        Args:
            since: ISO 8601 lower bound (inclusive).

        Returns:
            ``{model: {"requests": int, "last_seen": str}}`` for the models
            with at least one row in the window.  A model with none is
            absent, not zero.
        """
        vis_sql, vis_params = self._visible("request_log", since=since)
        rows = await self._rconn().execute_fetchall(
            "SELECT model, COUNT(*), MAX(timestamp) FROM request_log "
            f"WHERE timestamp >= ?{_and(vis_sql)} GROUP BY model",
            [since, *vis_params],
        )
        return {row[0]: {"requests": int(row[1]), "last_seen": row[2]} for row in rows}

    def db_file_sizes(self) -> dict[str, int]:
        """Return on-disk byte sizes of the SQLite database files.

        Returns:
            Dict with keys ``db_bytes`` (main file), ``wal_bytes`` (WAL),
            and ``shm_bytes`` (shared memory).  Missing files report 0.
        """
        db = self.db_path
        sizes = {"db_bytes": 0, "wal_bytes": 0, "shm_bytes": 0}
        for key, suffix in (
            ("db_bytes", ""),
            ("wal_bytes", "-wal"),
            ("shm_bytes", "-shm"),
        ):
            p = db.with_name(db.name + suffix)
            try:
                sizes[key] = p.stat().st_size
            except OSError:
                sizes[key] = 0
        return sizes

    @_serialised
    async def clear_log(self) -> None:
        """Delete all request log entries."""
        await self._conn.execute("DELETE FROM request_log")
        await self._conn.commit()
        self._forget_success_count()

    async def finalize_entry(
        self,
        entry_id: str,
        *,
        profile: dict[str, Any] | None = None,
        ttft_ms: float | None = None,
        usage: Mapping[str, Any] | None = None,
    ) -> None:
        """Write back what only the response body knows, in one statement.

        The row is written when the handler returns, before a stream's body
        runs; the first-chunk time, the token usage and the stream metrics
        arrive afterwards.  They used to be three ``UPDATE`` + ``commit``
        units; one statement is one commit, so a hard kill leaves the row with
        all three or none of them.  A profile key that is not JSON is dropped
        on its own; it does not cost the other parts.

        Each part is optional and leaves its columns alone when absent:

        * *profile* is merged key by key into the stored profile JSON (a
          missing or non-object profile starts from ``{}``).
        * *ttft_ms* sets the ``ttft_ms`` column.
        * *usage* sets all six usage columns, so a column it does not name
          becomes ``NULL`` (the value a first write would have given it).

        Args:
            entry_id: The log entry ID to update.
            profile: Profile keys to merge.
            ttft_ms: Milliseconds from the upstream request to its first
                stream chunk.
            usage: Ledger columns from ``usage_columns``.
        """
        sets: list[str] = []
        params: list[Any] = []
        if ttft_ms is not None:
            sets.append("ttft_ms = ?")
            params.append(float(ttft_ms))
        if usage is not None:
            for column in LEDGER_COLUMNS:
                sets.append(f"{column} = ?")
                params.append(usage.get(column))
        dumped = _json_members(profile)
        profile = {key: profile[key] for key in dumped} if profile else None
        if not profile and not sets:
            return

        async def write(conn: aiosqlite.Connection) -> bool:
            in_sql = bool(profile) and not _needs_python_merge(dumped)
            while True:
                row_sets, row_params = list(sets), list(params)
                if profile:
                    part = await self._profile_assignment(
                        entry_id, profile, dumped, in_sql=in_sql
                    )
                    if part is None:
                        logger.debug("finalize_entry: entry %s not found", entry_id)
                        return NO_WRITE
                    row_sets.append(part[0])
                    row_params.extend(part[1])
                try:
                    cur = await conn.execute(
                        f"UPDATE request_log SET {', '.join(row_sets)} WHERE id = ?",  # noqa: S608
                        (*row_params, entry_id),
                    )
                except aiosqlite.OperationalError as exc:
                    if in_sql and "json" in str(exc).lower():
                        # An SQLite build without the JSON functions.
                        in_sql = False
                        continue
                    raise
                break
            if cur.rowcount == 0:
                logger.debug("finalize_entry: entry %s not found", entry_id)
                return NO_WRITE
            return True

        await self._group.run(write)

    async def _profile_assignment(
        self,
        entry_id: str,
        profile: dict[str, Any],
        dumped: dict[str, str],
        *,
        in_sql: bool,
    ) -> tuple[str, list[Any]] | None:
        """The ``SET`` fragment that merges *profile* into the stored profile.

        Merged inside SQLite when it can be, which is the key-by-key replace
        ``dict.update`` does without reading the row back; a missing or
        unusable (non-object) stored profile starts from ``{}``.  ``None``
        when the Python merge finds no such row.
        """
        if in_sql:
            pairs = ", ".join("?, json(?)" for _ in dumped)
            params: list[Any] = []
            for key, text in dumped.items():
                params.append(_json_path(key))
                params.append(text)
            return (
                "profile = json_set("
                "CASE WHEN json_valid(profile) AND json_type(profile) = 'object' "
                f"THEN profile ELSE '{{}}' END, {pairs})",
                params,
            )
        merged = await self._merged_profile(entry_id, profile)
        if merged is None:
            return None
        return "profile = ?", [merged]

    async def update_entry_profile(
        self, entry_id: str, profile_update: dict[str, Any]
    ) -> None:
        """Merge additional profile data into an existing log entry."""
        await self.finalize_entry(entry_id, profile=profile_update)

    async def _merged_profile(
        self, entry_id: str, profile_update: dict[str, Any]
    ) -> str | None:
        """The stored profile with *profile_update* on top, as JSON text.

        ``None`` when the row does not exist.
        """
        row = await self._conn.execute_fetchone(
            "SELECT profile FROM request_log WHERE id = ?", (entry_id,)
        )
        if row is None:
            return None
        existing: dict[str, Any] = {}
        if row[0]:
            try:
                loaded = json.loads(row[0])
                if isinstance(loaded, dict):
                    existing = loaded
            except (json.JSONDecodeError, TypeError):
                pass
        existing.update(profile_update)
        return json.dumps(existing, ensure_ascii=False)

    @classmethod
    def _row_to_dict(cls, row: tuple[Any, ...]) -> dict[str, Any]:
        d: dict[str, Any] = {}
        for col, val in zip(_LOG_COLUMNS, row):
            if col == "is_stream":
                d[col] = bool(val)
            elif col == "profile":
                if val is not None:
                    try:
                        d[col] = json.loads(val)
                    except (json.JSONDecodeError, TypeError):
                        d[col] = None
                # omit if None (match old behavior for optional fields)
            elif col in _OMIT_WHEN_NULL and val is None:
                continue
            else:
                d[col] = val
        return d
