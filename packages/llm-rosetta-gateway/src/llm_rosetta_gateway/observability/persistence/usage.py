"""Usage aggregates, backfills and usage-column updates."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

from llm_rosetta.contracts.usage import (
    DEFAULT_MODEL_TYPE,
    LEDGER_COLUMNS,
    USAGE_WINDOWS,
)

from ..monitor import (
    MONITOR_MAX_BUCKETS,
    MONITOR_MAX_MINUTES,
    MONITOR_SAMPLE_LIMIT,
    fold_minute_rows,
)
from ._common import (
    _serialised,
    _CACHE_ADDITIVE_TARGETS,
    _and,
    _where,
    logger,
)
from ._state import _StoreState


class _UsageMixin(_StoreState):
    """Usage aggregates, backfills and usage-column updates."""

    @_serialised
    async def backfill_provider_names(
        self,
        model_to_provider: Mapping[str, str],
        *,
        since_rowid: int | None = None,
    ) -> int:
        """Backfill target_provider_name for old entries using the model->provider mapping.

        Only updates rows where target_provider_name is NULL and the
        model exists in the current config.

        Args:
            model_to_provider: Mapping from model name to provider name
                (e.g. ``{"argo:claude-opus-4.6": "Argo Claude"}``).
            since_rowid: Skip rows at or below this ``request_log`` rowid — the
                watermark a completed deferred pass recorded.  ``None`` scans
                the whole table, which is what a first run and an operator's
                re-run both want.

        Returns:
            Number of rows updated.
        """
        if not model_to_provider:
            return 0
        if since_rowid is not None and not await self.rows_beyond_rowid(
            "request_log", since_rowid
        ):
            return 0
        bound = " AND rowid > ?" if since_rowid is not None else ""
        total = 0
        for model_name, provider_name in model_to_provider.items():
            params: tuple[Any, ...] = (provider_name, model_name)
            if since_rowid is not None:
                params += (int(since_rowid),)
            cursor = await self._conn.execute(
                "UPDATE request_log SET target_provider_name = ? "
                "WHERE model = ? AND target_provider_name IS NULL" + bound,
                params,
            )
            total += cursor.rowcount
        if total:
            await self._conn.commit()
        return total

    @_serialised
    async def backfill_total_tokens(self, *, since_rowid: int | None = None) -> int:
        """Fill totals the writer could not, and repair derived Anthropic ones.

        The writer stores :func:`~llm_rosetta.contracts.usage.token_total`
        — the provider's own total when it sends one, otherwise the additive
        sum.  Two kinds of historical row are missing that value, and only
        those two are touched here:

        - a row with no total at all, which no view can count; it is filled
          additively, the same fallback the writer applies.
        - a row from a Messages-API upstream that reports cache tokens, where
          the old writer stored input + output and left the cache out.

        A total a provider *did* report is never rewritten.  For the
        OpenAI-shaped standards that number is legitimately below the additive
        sum — their cached counters sit inside the prompt count — so adding the
        cache columns to it would inflate it.  Rewriting by that rule is what
        made the column mean one thing for the rows a restart had touched and
        another for the rest; the rule now matches the writer's, so a row's
        total survives any number of restarts unchanged.

        Args:
            since_rowid: Skip rows at or below this ``request_log`` rowid — the
                watermark a completed deferred pass recorded.  ``None`` scans
                the whole table.

        Returns:
            Number of rows updated.
        """
        additive = (
            "COALESCE(input_tokens, 0) + COALESCE(output_tokens, 0) "
            "+ COALESCE(cache_read_tokens, 0) + COALESCE(cache_creation_tokens, 0)"
        )
        if since_rowid is not None and not await self.rows_beyond_rowid(
            "request_log", since_rowid
        ):
            return 0
        bound = " AND rowid > ?" if since_rowid is not None else ""
        bound_params: tuple[Any, ...] = (
            (int(since_rowid),) if since_rowid is not None else ()
        )
        updated = 0

        # 1. Nothing was recorded at all.  Runs first so that step 2 sees the
        #    rows it filled rather than a NULL it would have to special-case.
        cursor = await self._conn.execute(
            f"UPDATE request_log SET total_tokens = {additive} "
            "WHERE total_tokens IS NULL "
            f"  AND ({additive}) > 0{bound}",
            bound_params,
        )
        updated += cursor.rowcount or 0

        # 2. A derived total that left the cache out.  Restricted to the
        #    standards whose cache counters are additive; for the others a
        #    total below this sum is the provider's own answer, not a mistake.
        placeholders = ", ".join("?" * len(_CACHE_ADDITIVE_TARGETS))
        cursor = await self._conn.execute(
            f"UPDATE request_log SET total_tokens = {additive} "
            f"WHERE total_tokens < {additive} "
            "  AND (cache_read_tokens > 0 OR cache_creation_tokens > 0) "
            f"  AND target_provider IN ({placeholders}){bound}",
            (*_CACHE_ADDITIVE_TARGETS, *bound_params),
        )
        updated += cursor.rowcount or 0

        await self._warn_about_retired_tags(since_rowid=since_rowid)
        if updated:
            await self._conn.commit()
            logger.info("Backfilled total_tokens for %d rows", updated)
        return updated

    async def _warn_about_retired_tags(self, *, since_rowid: int | None = None) -> int:
        """Warn when rows still carry a retired provider tag the repair cannot read.

        The repair above recognises a Messages upstream by its current tag
        (``messages``).  A row written under a retired spelling (``anthropic``)
        is unknown to the usage table, so its total is left as the old writer
        stored it, and reports group it apart from the current tag.  The
        gateway still serves; the warning names the command that rewrites the
        rows.

        Args:
            since_rowid: Count only rows above this watermark.  A row written
                by the current build never carries a retired tag, so a bounded
                pass has nothing to add to a warning an earlier pass issued.

        Returns:
            The number of rows carrying a retired tag.
        """
        from llm_rosetta.api import retired_names

        # The tags the gateway wrote: retired formats, and the retired
        # model-type spelling a typed request was logged under (``embedding``).
        retired = tuple(
            row.name
            for row in retired_names.RETIRED_NAMES
            if row.kind in (retired_names.PROVIDER_TYPE, retired_names.MODEL_TYPE)
        )
        marks = ", ".join("?" * len(retired))
        bound = " AND rowid > ?" if since_rowid is not None else ""
        params: tuple[Any, ...] = retired + retired
        if since_rowid is not None:
            params += (int(since_rowid),)
        cursor = await self._conn.execute(
            "SELECT COUNT(*) FROM request_log "
            f"WHERE (target_provider IN ({marks}) OR source_provider IN ({marks}))"
            + bound,
            params,
        )
        row = await cursor.fetchone()
        count = int(row[0]) if row else 0
        if count:
            logger.warning(
                "%d request_log rows carry a retired provider tag (%s); their "
                "usage totals are not repaired and reports list them under the "
                "old name; run 'llm-rosetta gateway migrate --db <data dir>' (add "
                "--write to apply), see the migration guide",
                count,
                ", ".join(retired),
            )
        return count

    async def aggregate_daily_activity_from_log(self) -> dict[str, dict[str, Any]]:
        """Fold the retained request log into daily rollup buckets.

        Used once on upgrade when no persisted daily rollup exists yet, so a
        store that already has log history starts with its activity history
        intact.  After that the rollup is maintained live and survives log
        purges without reading this table again.

        Returns:
            Mapping of UTC day to the same bucket shape
            :meth:`MetricsCollector.export_daily_activity` produces, carrying
            the day's counters and per-model and per-provider splits.
        """
        sums = ", ".join(f"COALESCE(SUM({col}), 0)" for col in LEDGER_COLUMNS)
        sql = (
            "SELECT date(timestamp) AS day, model, "
            "COALESCE(NULLIF(target_provider_name, ''), "
            "NULLIF(target_provider, ''), 'unknown') AS provider, "
            "COUNT(*) AS request_count, "
            "COALESCE(SUM(CASE WHEN status_code >= 400 THEN 1 ELSE 0 END), 0) "
            "AS error_count, "
            f"{sums} "
            "FROM request_log"
        )
        vis_sql, vis_params = self._visible("request_log")
        sql += _where(vis_sql)
        sql += " GROUP BY day, model, provider ORDER BY day"

        rows = await self._rconn().execute_fetchall(sql, vis_params)
        token_cols = tuple(LEDGER_COLUMNS)
        days: dict[str, dict[str, Any]] = {}

        def _empty() -> dict[str, Any]:
            return {
                "request_count": 0,
                "error_count": 0,
                **dict.fromkeys(token_cols, 0),
            }

        for row in rows:
            day, model, provider = row[0], row[1] or "unknown", row[2] or "unknown"
            if not day:
                continue
            split = _empty()
            split["request_count"] = int(row[3] or 0)
            split["error_count"] = int(row[4] or 0)
            for index, col in enumerate(token_cols, start=5):
                split[col] = int(row[index] or 0)

            bucket = days.get(day)
            if bucket is None:
                bucket = _empty()
                bucket["by_model"] = {}
                bucket["by_provider"] = {}
                days[day] = bucket
            for target in (
                bucket,
                bucket["by_model"].setdefault(model, _empty()),
                bucket["by_provider"].setdefault(provider, _empty()),
            ):
                for key, value in split.items():
                    target[key] = target.get(key, 0) + value
        return days

    async def query_token_usage_by_day(
        self,
        *,
        days: int = 7,
        api_key_label: str | None = None,
        model_type: str | None = None,
    ) -> dict[str, Any]:
        """Aggregate token usage grouped by day, split by model type.

        A day carries the counters over every type it saw plus the same
        counters for each type, so the panel shows the breakdown without a
        second query.  Rows are grouped by ``(date, model_type)`` and folded
        once each: a day's scalars are summed from the raw rows rather than
        from its own split, so the two readings are independently right.

        Args:
            days: Number of days to look back.
            api_key_label: Optional filter by API key label.
            model_type: Optional filter by model type.

        Returns:
            ``{"days": [...], "totals": {...}}``.  A day holds ``day``,
            ``request_count``, the token columns and ``by_model_type`` — the
            split holding only the types that day saw.  ``totals`` holds the
            counters summed over every day and that same split summed over
            every day.  Without a filter the counters cover every type, and
            with one they cover the filtered type.
        """
        from datetime import datetime, timedelta, timezone

        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        sums = ", ".join(f"COALESCE(SUM({col}), 0)" for col in LEDGER_COLUMNS)
        sql = (
            "SELECT date(timestamp) as day, "
            "model_type, "
            "COUNT(*) as request_count, "
            f"{sums} "
            "FROM request_log WHERE timestamp >= ? AND status_code < 400"
        )
        params: list[Any] = [cutoff]
        if api_key_label:
            sql += " AND api_key_label = ?"
            params.append(api_key_label)
        if model_type:
            sql += " AND model_type = ?"
            params.append(model_type)
        vis_sql, vis_params = self._visible("request_log", since=cutoff)
        if vis_sql:
            sql += _and(vis_sql)
            params.extend(vis_params)
        sql += " GROUP BY date(timestamp), model_type ORDER BY day DESC"

        rows = await self._rconn().execute_fetchall(sql, params)
        # ``request_count`` first, then the token columns in the order the
        # select list was built from, which is the order they are read in.
        counters = ("request_count", *LEDGER_COLUMNS)
        # The per-type splits keep their own typed dicts: a day's entry mixes
        # them with its scalar counters, and a reader that has to guess which
        # is which is a reader that can be wrong.
        type_totals: dict[str, dict[str, int]] = {}
        totals: dict[str, Any] = {
            "by_model_type": type_totals,
            **dict.fromkeys(counters, 0),
        }
        # Insertion order is the row order, and the rows arrive newest first,
        # so the days stay newest first.
        days_by_date: dict[str, dict[str, Any]] = {}
        for r in rows:
            day, row_type = r[0], r[1] or DEFAULT_MODEL_TYPE
            split = dict(zip(counters, r[2:]))
            entry: dict[str, Any] | None = days_by_date.get(day)
            if entry is None:
                entry = {
                    "day": day,
                    "by_model_type": {},
                    **dict.fromkeys(counters, 0),
                }
                days_by_date[day] = entry
            day_split: dict[str, dict[str, int]] = entry["by_model_type"]
            for col in counters:
                entry[col] += split[col]
                totals[col] += split[col]
            for bucket in (day_split, type_totals):
                counters_of_type = bucket.get(row_type)
                if counters_of_type is None:
                    counters_of_type = dict.fromkeys(counters, 0)
                    bucket[row_type] = counters_of_type
                for col in counters:
                    counters_of_type[col] += split[col]
        return {"days": list(days_by_date.values()), "totals": totals}

    async def query_rolling_24h_tokens(self) -> dict[str, int]:
        """Sum token usage over the last 24 hours.

        ``total_tokens_24h`` is the canonical figure every view displays; the
        subset columns ride along as the breakdown behind it.  They do not add
        up to it — reasoning is part of the output, and cache tokens are a
        subset of the input for some providers and additive for others.
        """
        from datetime import datetime, timedelta, timezone

        cutoff = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
        vis_sql, vis_params = self._visible("request_log", since=cutoff)
        row = await self._rconn().execute_fetchone(
            "SELECT COALESCE(SUM(input_tokens), 0), "
            "COALESCE(SUM(output_tokens), 0), "
            "COALESCE(SUM(cache_read_tokens), 0), "
            "COALESCE(SUM(cache_creation_tokens), 0), "
            "COALESCE(SUM(reasoning_tokens), 0), "
            "COALESCE(SUM(total_tokens), 0) "
            f"FROM request_log WHERE timestamp >= ? AND status_code < 400{_and(vis_sql)}",
            (cutoff, *vis_params),
        )
        return {
            "input_tokens_24h": row[0],
            "output_tokens_24h": row[1],
            "cache_read_tokens_24h": row[2],
            "cache_creation_tokens_24h": row[3],
            "reasoning_tokens_24h": row[4],
            "total_tokens_24h": row[5],
        }

    async def query_request_histogram(
        self, minutes: int = 300, buckets: int = 60
    ) -> dict[str, Any]:
        """Count requests per time bucket over the retained request log.

        The in-memory series holds five minutes at one-second resolution, so
        anything longer has to come from the log.  The window is clipped to
        the retention caps: a bucket older than the oldest kept row reads zero
        because the row is gone, not because no request arrived.

        Args:
            minutes: Window length, at most seven days.
            buckets: Number of equal buckets in the window, at most 240.

        Returns:
            A mapping with the window description and one entry per bucket:
            ``count``, ``errors``, ``output_tokens``, ``total_tokens`` and
            ``duration_ms``.
        """
        from datetime import datetime, timedelta, timezone

        minutes = max(1, min(int(minutes), 7 * 24 * 60))
        buckets = max(1, min(int(buckets), 240))
        now = datetime.now(timezone.utc)
        start = now - timedelta(minutes=minutes)
        start_epoch = int(start.timestamp())
        width = max(1, int(minutes * 60 / buckets))

        vis_sql, vis_params = self._visible("request_log", since=start.isoformat())
        rows = await self._rconn().execute_fetchall(
            "SELECT CAST((CAST(strftime('%s', timestamp) AS INTEGER) - ?) / ? "
            "AS INTEGER) AS b, "
            "COUNT(*), "
            "COALESCE(SUM(CASE WHEN status_code >= 400 THEN 1 ELSE 0 END), 0), "
            "COALESCE(SUM(output_tokens), 0), "
            "COALESCE(SUM(total_tokens), 0), "
            "COALESCE(SUM(duration_ms), 0) "
            f"FROM request_log WHERE timestamp >= ?{_and(vis_sql)} "
            "GROUP BY b ORDER BY b",
            (start_epoch, width, start.isoformat(), *vis_params),
        )
        # A row in the sliver after the last whole bucket (a window that does
        # not divide evenly) still belongs to the chart: fold it into the last
        # bucket rather than drop it.
        by_index: dict[int, Any] = {}
        for row in rows:
            if row[0] is None:
                continue
            idx = min(max(int(row[0]), 0), buckets - 1)
            prev = by_index.get(idx)
            if prev is None:
                by_index[idx] = row
            else:
                by_index[idx] = (
                    idx,
                    prev[1] + row[1],
                    prev[2] + row[2],
                    prev[3] + row[3],
                    prev[4] + row[4],
                    prev[5] + row[5],
                )

        series = []
        total = 0
        for i in range(buckets):
            row = by_index.get(i)
            count = int(row[1]) if row else 0
            total += count
            series.append(
                {
                    "t": (start + timedelta(seconds=i * width)).isoformat(),
                    "count": count,
                    "errors": int(row[2]) if row else 0,
                    "output_tokens": int(row[3]) if row else 0,
                    "total_tokens": int(row[4]) if row else 0,
                    "duration_ms": float(row[5]) if row else 0.0,
                }
            )

        return {
            "minutes": minutes,
            "bucket_seconds": width,
            "start": start.isoformat(),
            "end": now.isoformat(),
            "total": total,
            "buckets": series,
        }

    async def query_monitor_series(
        self, minutes: int = 60, buckets: int = 60
    ) -> dict[str, Any]:
        """Fold persisted per-minute monitor rollups into chart buckets.

        The live path reads the in-memory rollup; this method reads the same
        rows from the store, so a caller with only a persistence manager gets
        the identical shape without scanning ``request_log``.

        Args:
            minutes: Window length, at most seven days.
            buckets: Number of equal buckets in the window, at most 240.

        Returns:
            A mapping with the window description and one entry per bucket:
            ``count``, ``errors``, ``avg_ms``, ``p50_ms``, ``p95_ms``,
            ``max_ms`` and ``duration_ms``.
        """
        minutes = max(1, min(int(minutes), MONITOR_MAX_MINUTES))
        buckets = max(1, min(int(buckets), MONITOR_MAX_BUCKETS))
        now = datetime.now(timezone.utc)
        start = now - timedelta(minutes=minutes)
        since_minute = int(start.timestamp()) // 60 - 1
        rows = await self.load_monitor_buckets(since_minute)
        return fold_minute_rows(rows, minutes, buckets, now=now)

    @_serialised
    async def save_monitor_buckets(
        self, buckets: Mapping[int, Mapping[str, Any]]
    ) -> None:
        """Persist changed per-minute monitor rollup rows."""
        if not buckets:
            return
        rows: list[tuple[Any, ...]] = []
        for raw_minute, row in buckets.items():
            try:
                minute = int(raw_minute)
            except (TypeError, ValueError):
                continue
            samples: list[float] = []
            for value in row.get("samples") or ():
                try:
                    samples.append(float(value))
                except (TypeError, ValueError):
                    continue
            rows.append(
                (
                    minute,
                    int(row.get("count", 0) or 0),
                    int(row.get("errors", 0) or 0),
                    float(row.get("sum_ms", 0.0) or 0.0),
                    float(row.get("max_ms", 0.0) or 0.0),
                    json.dumps(samples, separators=(",", ":")),
                )
            )
        if not rows:
            return
        await self._conn.executemany(
            "INSERT OR REPLACE INTO monitor_rollup "
            "(minute, count, errors, sum_ms, max_ms, samples) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )
        await self._conn.commit()

    async def load_monitor_buckets(
        self, since_minute: int
    ) -> dict[int, dict[str, Any]]:
        """Load monitor rollup rows at or after *since_minute*."""
        rows = await self._rconn().execute_fetchall(
            "SELECT minute, count, errors, sum_ms, max_ms, samples "
            "FROM monitor_rollup WHERE minute >= ? ORDER BY minute",
            (int(since_minute),),
        )
        loaded: dict[int, dict[str, Any]] = {}
        for minute, count, errors, sum_ms, max_ms, raw_samples in rows:
            try:
                samples = json.loads(raw_samples) if raw_samples else []
            except (json.JSONDecodeError, TypeError):
                samples = []
            if not isinstance(samples, list):
                samples = []
            try:
                key = int(minute)
            except (TypeError, ValueError):
                continue
            loaded[key] = {
                "minute": key,
                "count": int(count or 0),
                "errors": int(errors or 0),
                "sum_ms": float(sum_ms or 0.0),
                "max_ms": float(max_ms or 0.0),
                "samples": samples[:MONITOR_SAMPLE_LIMIT],
            }
        return loaded

    @_serialised
    async def prune_monitor_buckets(self, before_minute: int) -> int:
        """Delete monitor rollup rows older than *before_minute*."""
        cursor = await self._conn.execute(
            "DELETE FROM monitor_rollup WHERE minute < ?", (int(before_minute),)
        )
        deleted = int(cursor.rowcount or 0)
        await cursor.close()
        if deleted:
            await self._conn.commit()
        return deleted

    async def aggregate_monitor_minutes_from_log(
        self, since_minute: int
    ) -> dict[int, dict[str, Any]]:
        """Build per-minute monitor rollups from ``request_log`` once on upgrade.

        Used only when the rollup table has no rows yet, so a store that
        already has log history opens with its 24h monitor history intact.
        """
        since_dt = datetime.fromtimestamp(int(since_minute) * 60, tz=timezone.utc)
        since = since_dt.isoformat()
        vis_sql, vis_params = self._visible("request_log", since=since)
        agg_rows = await self._rconn().execute_fetchall(
            "SELECT CAST(CAST(strftime('%s', timestamp) AS INTEGER) / 60 AS INTEGER) "
            "AS minute, "
            "COUNT(*), "
            "COALESCE(SUM(CASE WHEN status_code >= 400 THEN 1 ELSE 0 END), 0), "
            "COALESCE(SUM(duration_ms), 0), "
            "COALESCE(MAX(duration_ms), 0) "
            f"FROM request_log WHERE timestamp >= ?{_and(vis_sql)} "
            "GROUP BY minute ORDER BY minute",
            (since, *vis_params),
        )
        minutes: dict[int, dict[str, Any]] = {}
        for row in agg_rows:
            if row[0] is None:
                continue
            minute = int(row[0])
            minutes[minute] = {
                "minute": minute,
                "count": int(row[1] or 0),
                "errors": int(row[2] or 0),
                "sum_ms": float(row[3] or 0.0),
                "max_ms": float(row[4] or 0.0),
                "samples": [],
            }
        if not minutes:
            return minutes
        sample_rows = await self._rconn().execute_fetchall(
            "WITH b AS ("
            "SELECT CAST(CAST(strftime('%s', timestamp) AS INTEGER) / 60 AS INTEGER) "
            "AS minute, duration_ms "
            f"FROM request_log WHERE timestamp >= ?{_and(vis_sql)}"
            "), ranked AS ("
            "SELECT minute, duration_ms, "
            "ROW_NUMBER() OVER (PARTITION BY minute ORDER BY duration_ms) AS rn "
            "FROM b"
            ") SELECT minute, duration_ms FROM ranked WHERE rn <= ? "
            "ORDER BY minute, duration_ms",
            (since, *vis_params, MONITOR_SAMPLE_LIMIT),
        )
        for row in sample_rows:
            if row[0] is None:
                continue
            entry = minutes.get(int(row[0]))
            if entry is None:
                continue
            try:
                entry["samples"].append(float(row[1]))
            except (TypeError, ValueError):
                entry["samples"].append(0.0)
        return minutes

    async def query_usage_groups(self) -> dict[str, Any]:
        """Aggregate token usage per credential bucket, label and model type.

        Every window is relative to now (``now - hours``).  A single indexed
        range scan over the widest window feeds the conditional-aggregation
        sums, so the whole report costs one pass over the log.

        Rows are grouped by ``(bucket, label, model_type)`` rather than by
        bucket alone.  The caller knows which buckets belong to a live
        credential and needs the label split to account for the rest, so the
        split is done here once and the classification is left to it; the model
        type is split for the same reason — a caller that wants "how much was
        embedding" should not have to re-query.  Rows carrying no bucket —
        anonymous requests, and everything logged before the column existed —
        are reported under the ``None`` bucket instead of being dropped, so
        the report covers every request the dashboard counts.

        Returns:
            ``{"windows": [label, ...], "groups": [...]}``, each group being
            ``{"bucket": str | None, "label": str | None, "model_type": str,
            "windows": {...}}`` with each per-window dict holding
            ``request_count`` plus the token totals.  Buckets with no traffic
            in the widest window are absent.
        """
        select, params, since = self._usage_window_select(
            ("api_key_bucket", "api_key_label", "model_type")
        )
        vis_sql, vis_params = self._visible("request_log", since=since)
        rows = await self._rconn().execute_fetchall(
            f"SELECT {select} FROM request_log "
            f"WHERE timestamp >= ? AND status_code < 400{_and(vis_sql)} "
            "GROUP BY api_key_bucket, api_key_label, model_type",
            [*params, since, *vis_params],
        )

        # One COUNT plus the token columns per window; the three leading columns
        # are the bucket, the label and the model type.
        groups = self._fold_window_rows(rows, ("bucket", "label", "model_type"))
        for group in groups:
            group["model_type"] = group["model_type"] or DEFAULT_MODEL_TYPE
        return {
            "windows": [name for name, _hours in USAGE_WINDOWS],
            "groups": groups,
        }

    @staticmethod
    def _usage_window_select(
        leading: Sequence[str],
    ) -> tuple[str, list[Any], str]:
        """The conditional-aggregation select for one usage read.

        Several reads ask the same question of the same table — "how much, in
        each rolling window" — and differ only in what they group by, so the
        select is built here rather than spelled out once per read with a
        chance to drift apart each time.  The caller appends its own ``GROUP
        BY`` and ``ORDER BY``.

        Args:
            leading: The columns to group by, in order.

        Returns:
            The select list, its parameters (one cutoff per counter, in the
            order they appear), and the widest window's cutoff — the bound the
            caller puts on ``timestamp`` so a read that only reports the narrow
            windows still skips the rows no window can see.
        """
        now = datetime.now(timezone.utc)
        parts = list(leading)
        params: list[Any] = []
        for _name, hours in USAGE_WINDOWS:
            cutoff = (now - timedelta(hours=hours)).isoformat()
            parts.append("COUNT(CASE WHEN timestamp >= ? THEN 1 END)")
            params.append(cutoff)
            for col in LEDGER_COLUMNS:
                parts.append(
                    f"COALESCE(SUM(CASE WHEN timestamp >= ? THEN {col} ELSE 0 END), 0)"
                )
                params.append(cutoff)
        return (
            ", ".join(parts),
            params,
            (now - timedelta(hours=USAGE_WINDOWS[-1][1])).isoformat(),
        )

    @staticmethod
    def _fold_window_rows(
        rows: Sequence[Sequence[Any]], leading: Sequence[str]
    ) -> list[dict[str, Any]]:
        """Fold a usage read's rows into one dict per group.

        The columns come back in the order :meth:`_usage_window_select` built
        them: the leading columns, then for each window a count and the ledger
        columns in order.
        """
        stride = 1 + len(LEDGER_COLUMNS)
        folded: list[dict[str, Any]] = []
        for row in rows:
            windows: dict[str, dict[str, int]] = {}
            idx = len(leading)
            for name, _hours in USAGE_WINDOWS:
                window: dict[str, int] = {"request_count": row[idx]}
                for offset, col in enumerate(LEDGER_COLUMNS, start=1):
                    window[col] = row[idx + offset]
                windows[name] = window
                idx += stride
            folded.append({**dict(zip(leading, row)), "windows": windows})
        return folded

    async def query_usage_by_model(self) -> dict[str, Any]:
        """Aggregate token usage per model and model type.

        The cut a caller wants when the question is "which models moved the
        tokens" rather than "who spent them": the model name is a column of the
        row, not an attribution, so it is its own read rather than a dim of
        :meth:`query_usage_groups`.  Rows are grouped by ``(model, model_type)``
        so one model's chat and embedding traffic stay distinguishable.

        Returns:
            ``{"windows": [...], "groups": [...]}``, each group being
            ``{"model": str, "model_type": str, "windows": {...}}``, widest
            window's total first.
        """
        select, params, since = self._usage_window_select(("model", "model_type"))
        # The rows are already bounded to the widest window, so the ordering
        # sum is that window's total for the model.
        vis_sql, vis_params = self._visible("request_log", since=since)
        rows = await self._rconn().execute_fetchall(
            f"SELECT {select} FROM request_log "
            f"WHERE timestamp >= ? AND status_code < 400{_and(vis_sql)} "
            "GROUP BY model, model_type ORDER BY SUM(total_tokens) DESC, model",
            [*params, since, *vis_params],
        )
        groups = self._fold_window_rows(rows, ("model", "model_type"))
        for group in groups:
            group["model_type"] = group["model_type"] or DEFAULT_MODEL_TYPE
        return {"windows": [name for name, _hours in USAGE_WINDOWS], "groups": groups}

    @_serialised
    async def backfill_usage_buckets(
        self,
        label_to_bucket: Mapping[str, str],
        *,
        since_rowid: int | None = None,
    ) -> int:
        """Attribute logged requests that carry no credential bucket.

        Runs at startup.  A request logged before the bucket column existed —
        or by a credential that never had one — is matched to its bucket
        through the label on the row.  Callers pass only unambiguous labels:
        a label shared by several live keys, or claimed by none, is left NULL
        and stays in the panel's unattributed remainder.

        Args:
            label_to_bucket: Label to bucket, already disambiguated.
            since_rowid: Skip rows at or below this ``request_log`` rowid — the
                watermark a completed deferred pass recorded.  ``None`` scans
                the whole table.

        Returns:
            Number of rows updated.
        """
        if not label_to_bucket:
            return 0
        if since_rowid is not None and not await self.rows_beyond_rowid(
            "request_log", since_rowid
        ):
            return 0
        bound = " AND rowid > ?" if since_rowid is not None else ""
        updated = 0
        for label, bucket in label_to_bucket.items():
            params: tuple[Any, ...] = (bucket, label)
            if since_rowid is not None:
                params += (int(since_rowid),)
            cursor = await self._conn.execute(
                "UPDATE request_log SET api_key_bucket = ? "
                "WHERE api_key_bucket IS NULL AND api_key_label = ?" + bound,
                params,
            )
            updated += cursor.rowcount or 0
        if updated:
            await self._conn.commit()
            logger.info("Backfilled the usage bucket of %d log rows", updated)
        return updated

    @_serialised
    async def update_entry_usage(
        self,
        entry_id: str,
        input_tokens: int | None,
        output_tokens: int | None,
        total_tokens: int | None,
        *,
        cache_read_tokens: int | None = None,
        cache_creation_tokens: int | None = None,
        reasoning_tokens: int | None = None,
    ) -> None:
        """Write back token usage for an existing log entry.

        Used by the streaming path to record usage extracted from the
        final stream event.
        """
        await self._conn.execute(
            "UPDATE request_log SET input_tokens = ?, output_tokens = ?, "
            "total_tokens = ?, cache_read_tokens = ?, "
            "cache_creation_tokens = ?, reasoning_tokens = ? WHERE id = ?",
            (
                input_tokens,
                output_tokens,
                total_tokens,
                cache_read_tokens,
                cache_creation_tokens,
                reasoning_tokens,
                entry_id,
            ),
        )
        await self._conn.commit()
