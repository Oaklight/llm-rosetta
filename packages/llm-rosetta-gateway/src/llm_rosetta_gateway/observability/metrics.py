"""In-process metrics collector.

All data structures are plain Python objects — no framework
dependencies.  Since typical consumers run on a single asyncio event
loop thread, no locks are required.

This module is framework-agnostic and can be used by any consumer
(the llm-rosetta gateway, argo-proxy, or standalone scripts).
"""

from __future__ import annotations

import json
import time
from random import randrange
from collections.abc import AsyncIterator, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from .monitor import (
    MONITOR_MINUTES_RETAINED,
    MONITOR_SAMPLE_LIMIT,
    fold_minute_rows,
    fold_second_rows,
)


# ---------------------------------------------------------------------------
# Rolling time-series window
# ---------------------------------------------------------------------------


#: Raw latency samples kept per second for the live scatter chart.  The count
#: and average stay exact; the samples are reservoir-sampled so memory and the
#: metrics response stay bounded under high concurrency.
_LATENCY_SAMPLE_LIMIT = 64

#: Bounds on the persisted daily rollup: a client can send arbitrary model
#: strings, so keep each key short and cap the distinct dimensions per day,
#: folding overflow into one bucket instead of growing disk/memory forever.
_DAILY_DIMENSION_KEY_LIMIT = 128
_DAILY_DIMENSION_MAX_KEYS = 200
_DAILY_DIMENSION_OVERFLOW = "other"


@dataclass
class _Bucket:
    """Aggregation for a single second or minute."""

    count: int = 0
    total_duration_ms: float = 0.0
    error_count: int = 0
    max_duration_ms: float = 0.0
    latencies: list[float] = field(default_factory=list)


def _add_to_bucket(bucket: _Bucket, duration_ms: float, *, is_error: bool) -> None:
    """Add one request to *bucket*, keeping exact count/sum/max and a sample."""
    bucket.count += 1
    bucket.total_duration_ms += duration_ms
    if duration_ms > bucket.max_duration_ms:
        bucket.max_duration_ms = duration_ms
    rounded = round(duration_ms, 2)
    if len(bucket.latencies) < MONITOR_SAMPLE_LIMIT:
        bucket.latencies.append(rounded)
    else:
        idx = randrange(bucket.count)
        if idx < MONITOR_SAMPLE_LIMIT:
            bucket.latencies[idx] = rounded
    if is_error:
        bucket.error_count += 1


class _RollingWindow:
    """Per-second resolution time-series with auto-expiring buckets.

    Buckets are keyed by ``int(time.monotonic())``.  Expired buckets are
    cleaned up lazily during read operations — never on the hot write
    path.
    """

    def __init__(self, window_seconds: int = 300) -> None:
        self._buckets: dict[int, _Bucket] = {}
        self._window = window_seconds

    def record(self, duration_ms: float, *, is_error: bool = False) -> None:
        """Record a single request in the current second's bucket."""
        key = int(time.monotonic())
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _Bucket()
            self._buckets[key] = bucket
            # The dashboard reads prune lazily; without a write-side sweep a
            # gateway nobody watches would keep one bucket per active second
            # forever.
            if len(self._buckets) > self._window + 2:
                cutoff = key - self._window
                for old_key in [k for k in self._buckets if k < cutoff]:
                    del self._buckets[old_key]
        _add_to_bucket(bucket, duration_ms, is_error=is_error)

    def get_series(self, seconds: int = 60) -> list[dict]:
        """Return per-second datapoints for the last *seconds*.

        Each element is ``{"t": <offset_seconds_ago>, "count": …,
        "avg_ms": …, "errors": …}``.

        Also performs lazy cleanup of expired buckets.
        """
        now = int(time.monotonic())
        cutoff = now - self._window

        # Lazy cleanup
        expired = [k for k in self._buckets if k < cutoff]
        for k in expired:
            del self._buckets[k]

        start = now - seconds
        series: list[dict] = []
        for offset in range(seconds):
            key = start + offset + 1
            bucket = self._buckets.get(key)
            if bucket is not None:
                avg_ms = bucket.total_duration_ms / bucket.count if bucket.count else 0
                series.append(
                    {
                        "t": key - now,
                        "count": bucket.count,
                        "avg_ms": round(avg_ms, 2),
                        "sum_ms": bucket.total_duration_ms,
                        "max_ms": bucket.max_duration_ms,
                        "errors": bucket.error_count,
                        "latencies": bucket.latencies[:],
                    }
                )
            else:
                series.append(
                    {
                        "t": key - now,
                        "count": 0,
                        "avg_ms": 0,
                        "sum_ms": 0.0,
                        "max_ms": 0.0,
                        "errors": 0,
                        "latencies": [],
                    }
                )
        return series


def request_accounting(
    profile: Mapping[str, Any] | None, status_code: int
) -> tuple[bool, bool, bool]:
    """Classify one request into request and upstream accounting ledgers.

    Returns ``(count_request, count_error, attribute_upstream)``.  The first
    two drive the request-level totals.  The last says whether the attempt has
    enough evidence for provider health/breaker attribution; it is not a
    failure verdict by itself.

    Missing outcome means ``normal``.  Missing attempt means ``started`` for
    backwards-compatible request rows; an explicit ``unknown`` conservatively
    counts the request and possible quota spend, but never proves provider
    failure or success.
    """
    profile = profile or {}
    outcome = profile.get("request_outcome", "normal")
    attempt = profile.get("upstream_attempt", "started")
    if outcome not in ("normal", "local_capacity", "abandoned", "cancelled", "failed"):
        outcome = "normal"
    if attempt not in ("not_started", "started", "unknown"):
        attempt = "unknown"

    if outcome == "failed":
        # Gateway/local failure is a request-level error even when no upstream
        # was entered.  Upstream attribution still depends on the attempt fact.
        return True, True, attempt == "started"
    if attempt == "not_started":
        return False, False, False
    if outcome in ("local_capacity", "abandoned", "cancelled"):
        # The client outcome is not an upstream error.  A possible earlier
        # attempt still counts for request/quota conservation.
        return True, False, False
    return True, status_code >= 400, attempt == "started"


# ---------------------------------------------------------------------------
# Per-provider stats
# ---------------------------------------------------------------------------


@dataclass
class _ProviderStats:
    """Recent rolling stats for a single target provider.

    Tracks the last *window_size* requests so that ``success_rate`` and
    ``avg_latency_ms`` are computed over a bounded, recent sample rather
    than the entire uptime of the process.
    """

    window_size: int = 100

    # Circular buffer tracking (duration_ms, is_error) for recent requests.
    _durations: list[float] = field(default_factory=list)
    _errors: list[bool] = field(default_factory=list)
    _pos: int = 0  # next write position (only relevant when buffer is full)
    _full: bool = False  # True once the buffer has been filled once

    # Most recent error message (if any)
    last_error: str | None = None

    def record(
        self, duration_ms: float, *, is_error: bool, error_detail: str | None = None
    ) -> None:
        if len(self._durations) < self.window_size:
            self._durations.append(duration_ms)
            self._errors.append(is_error)
            if len(self._durations) == self.window_size:
                self._full = True
                self._pos = 0
        else:
            self._durations[self._pos] = duration_ms
            self._errors[self._pos] = is_error
            self._pos = (self._pos + 1) % self.window_size
        if is_error and error_detail:
            self.last_error = error_detail

    @property
    def success_rate(self) -> float:
        if not self._errors:
            return 1.0
        errors = sum(1 for e in self._errors if e)
        return round(1.0 - errors / len(self._errors), 4)

    @property
    def avg_latency_ms(self) -> float:
        if not self._durations:
            return 0.0
        return round(sum(self._durations) / len(self._durations), 1)

    @property
    def sample_size(self) -> int:
        return len(self._durations)

    def is_critical(self, threshold: float = 0.5) -> bool:
        """True when success_rate has dropped below *threshold* on a meaningful sample."""
        return self.sample_size >= 10 and self.success_rate < threshold


# ---------------------------------------------------------------------------
# Main collector
# ---------------------------------------------------------------------------


@dataclass
class MetricsCollector:
    """Lightweight in-process metrics for the gateway."""

    # Counters (reset on rebuild to match current log contents)
    total_requests: int = 0
    total_errors: int = 0
    total_streams: int = 0

    # Lifetime counters (monotonically increasing, never reset by rebuild/prune)
    lifetime_total_requests: int = 0
    lifetime_total_errors: int = 0

    # Daily rollup (never reset by rebuild/prune; persisted apart from the log)
    daily_activity: dict[str, dict[str, Any]] = field(default_factory=dict)
    _dirty_daily_days: set[str] = field(default_factory=set, repr=False)

    # Breakdowns
    by_model: dict[str, int] = field(default_factory=dict)
    by_source_provider: dict[str, int] = field(default_factory=dict)
    by_target_provider: dict[str, int] = field(default_factory=dict)
    by_status_code: dict[int, int] = field(default_factory=dict)

    # Token usage
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cache_read_tokens: int = 0
    total_cache_creation_tokens: int = 0
    total_reasoning_tokens: int = 0
    # The canonical total (`total_tokens` on the log row), summed.  The
    # subset columns above never add up to it: reasoning is part of the
    # output, and the cache columns are additive for some providers and a
    # subset of the input for others.
    total_tokens: int = 0
    by_model_tokens: dict[str, dict[str, int]] = field(default_factory=dict)
    by_provider_tokens: dict[str, dict[str, int]] = field(default_factory=dict)

    # Client disconnects (mid-response)
    total_client_disconnects: int = 0
    # Requests refused because a local process lane was full.  Separate from
    # upstream errors: nothing reached the vendor for these.
    total_local_capacity_refusals: int = 0
    by_local_capacity_provider: dict[str, int] = field(default_factory=dict)

    # Gauge
    active_streams: int = 0

    # Time-series
    _window: _RollingWindow = field(default_factory=_RollingWindow)
    # Per-minute rollup for the 1h/24h monitor windows, kept for 24 hours and
    # persisted with the other counters so restarts keep the history.
    _monitor_minutes: dict[int, _Bucket] = field(default_factory=dict, repr=False)
    _dirty_monitor_minutes: set[int] = field(default_factory=set, repr=False)

    # Per-provider rolling stats (keyed by provider_name)
    _provider_stats: dict[str, _ProviderStats] = field(default_factory=dict)

    # Timing
    _start_time: float = field(default_factory=time.monotonic)

    def _get_provider_stats(self, provider_name: str) -> _ProviderStats:
        stats = self._provider_stats.get(provider_name)
        if stats is None:
            stats = _ProviderStats()
            self._provider_stats[provider_name] = stats
        return stats

    # Token field keys tracked in by_model_tokens / by_provider_tokens dicts
    _TOKEN_KEYS: tuple[str, ...] = (
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cache_creation_tokens",
        "reasoning_tokens",
        "total_tokens",
    )

    _DAILY_COUNTER_KEYS: tuple[str, ...] = (
        "request_count",
        "error_count",
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cache_creation_tokens",
        "reasoning_tokens",
        "total_tokens",
    )

    @staticmethod
    def _today_utc() -> str:
        """The current UTC day key, ``YYYY-MM-DD``."""
        return datetime.now(timezone.utc).date().isoformat()

    @classmethod
    def _empty_daily_counters(cls) -> dict[str, int]:
        """A fresh zeroed counter set for one day or dimension entry."""
        return dict.fromkeys(cls._DAILY_COUNTER_KEYS, 0)

    def _daily_bucket(self, day: str | None = None) -> dict[str, Any]:
        """Return the rollup bucket for *day* (today by default), creating it."""
        key = day or self._today_utc()
        bucket = self.daily_activity.get(key)
        if bucket is None:
            bucket = {
                **self._empty_daily_counters(),
                "by_model": {},
                "by_provider": {},
            }
            self.daily_activity[key] = bucket
        return bucket

    def _daily_dimension(
        self, bucket: dict[str, Any], field_name: str, key: str
    ) -> dict[str, int]:
        """Return the per-dimension counter entry inside *bucket*, creating it."""
        entries = bucket.setdefault(field_name, {})
        name = str(key or "unknown")[:_DAILY_DIMENSION_KEY_LIMIT]
        if name not in entries and len(entries) >= _DAILY_DIMENSION_MAX_KEYS:
            name = _DAILY_DIMENSION_OVERFLOW
        entry = entries.get(name)
        if entry is None:
            entry = self._empty_daily_counters()
            entries[name] = entry
        return entry

    def _bump_daily_requests(
        self,
        day_bucket: dict[str, Any],
        model: str,
        provider_key: str,
        *,
        is_error: bool,
    ) -> None:
        """Add one request to the day, model and provider counters."""
        targets = (
            day_bucket,
            self._daily_dimension(day_bucket, "by_model", model),
            self._daily_dimension(day_bucket, "by_provider", provider_key),
        )
        for target in targets:
            target["request_count"] = target.get("request_count", 0) + 1
            if is_error:
                target["error_count"] = target.get("error_count", 0) + 1

    def _add_daily_tokens(
        self,
        day_bucket: dict[str, Any],
        model: str,
        provider_key: str,
        vals: Mapping[str, int | None],
    ) -> None:
        """Add token counts to the day, model and provider counters."""
        if not any(value is not None for value in vals.values()):
            return
        targets = [
            day_bucket,
            self._daily_dimension(day_bucket, "by_model", model),
        ]
        if provider_key:
            targets.append(
                self._daily_dimension(day_bucket, "by_provider", provider_key)
            )
        for key, value in vals.items():
            if value is None:
                continue
            for target in targets:
                target[key] = target.get(key, 0) + value

    def _accumulate_tokens(
        self,
        model: str,
        provider_name: str | None,
        *,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cache_read_tokens: int | None = None,
        cache_creation_tokens: int | None = None,
        reasoning_tokens: int | None = None,
        total_tokens: int | None = None,
    ) -> None:
        """Add token counts to totals and per-model/per-provider breakdowns."""
        vals = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_tokens": cache_read_tokens,
            "cache_creation_tokens": cache_creation_tokens,
            "reasoning_tokens": reasoning_tokens,
            "total_tokens": total_tokens,
        }
        any_set = False
        for key, val in vals.items():
            if val is not None:
                # The canonical total already reads as a total, so it is the
                # one column that does not take the ``total_`` prefix.
                attr = "total_tokens" if key == "total_tokens" else f"total_{key}"
                setattr(self, attr, getattr(self, attr) + val)
                any_set = True

        if not any_set:
            return

        mt = self.by_model_tokens.get(model)
        if mt is None:
            mt = {k: 0 for k in self._TOKEN_KEYS}
            self.by_model_tokens[model] = mt
        for key, val in vals.items():
            mt[key] = mt.get(key, 0) + (val or 0)

        if provider_name:
            pt = self.by_provider_tokens.get(provider_name)
            if pt is None:
                pt = {k: 0 for k in self._TOKEN_KEYS}
                self.by_provider_tokens[provider_name] = pt
            for key, val in vals.items():
                pt[key] = pt.get(key, 0) + (val or 0)

    def record_request(
        self,
        *,
        model: str,
        source: str,
        target: str,
        status_code: int,
        duration_ms: float,
        is_stream: bool,
        provider_name: str | None = None,
        error_detail: str | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cache_read_tokens: int | None = None,
        cache_creation_tokens: int | None = None,
        reasoning_tokens: int | None = None,
        total_tokens: int | None = None,
        count_request: bool = True,
        count_error: bool | None = None,
        attribute_upstream: bool = True,
    ) -> None:
        """Record a completed proxy request.

        ``count_request`` and ``count_error`` control the request ledger.
        ``attribute_upstream`` controls provider health attribution; it does
        not itself assert failure.  Defaults preserve the historical behavior
        for callers that do not classify an outcome.
        """
        if count_error is None:
            count_error = status_code >= 400
        is_error = count_error
        if not count_request and not attribute_upstream:
            return
        if count_request:
            self.total_requests += 1
            self.lifetime_total_requests += 1
            if is_error:
                self.total_errors += 1
                self.lifetime_total_errors += 1
            if is_stream:
                self.total_streams += 1

            self.by_model[model] = self.by_model.get(model, 0) + 1
            self.by_source_provider[source] = self.by_source_provider.get(source, 0) + 1
            # Use provider_name (e.g. "Argo Claude") when available,
            # fall back to API type (e.g. "messages") for backward compat.
            # A request that ended before a target was chosen (an early refusal or
            # conversion error) has neither; keep it under one readable bucket
            # instead of an empty key that would print as a nameless row.
            target_key = provider_name or target or "unknown"
            self.by_target_provider[target_key] = (
                self.by_target_provider.get(target_key, 0) + 1
            )
            self.by_status_code[status_code] = (
                self.by_status_code.get(status_code, 0) + 1
            )

            day_key = self._today_utc()
            self._dirty_daily_days.add(day_key)
            day_bucket = self._daily_bucket(day_key)
            daily_model = model or "unknown"
            self._bump_daily_requests(
                day_bucket, daily_model, target_key, is_error=is_error
            )
            self._add_daily_tokens(
                day_bucket,
                daily_model,
                target_key,
                {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "cache_read_tokens": cache_read_tokens,
                    "cache_creation_tokens": cache_creation_tokens,
                    "reasoning_tokens": reasoning_tokens,
                    "total_tokens": total_tokens,
                },
            )

            self._accumulate_tokens(
                model,
                provider_name,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_read_tokens=cache_read_tokens,
                cache_creation_tokens=cache_creation_tokens,
                reasoning_tokens=reasoning_tokens,
                total_tokens=total_tokens,
            )

            self._window.record(duration_ms, is_error=is_error)
            self._record_monitor_minute(duration_ms, is_error=is_error)

        # Provider health is upstream attribution, not request-level failure.
        # Unknown or unstarted attempts never create a health sample.
        if attribute_upstream:
            pname = provider_name or target
            self._get_provider_stats(pname).record(
                duration_ms, is_error=is_error, error_detail=error_detail
            )

    def _record_monitor_minute(self, duration_ms: float, *, is_error: bool) -> None:
        """Add one request to the current UTC minute's monitor bucket."""
        minute = int(time.time()) // 60
        bucket = self._monitor_minutes.get(minute)
        if bucket is None:
            cutoff = minute - MONITOR_MINUTES_RETAINED - 1
            for old_minute in [m for m in self._monitor_minutes if m < cutoff]:
                del self._monitor_minutes[old_minute]
                self._dirty_monitor_minutes.discard(old_minute)
            bucket = _Bucket()
            self._monitor_minutes[minute] = bucket
        _add_to_bucket(bucket, duration_ms, is_error=is_error)
        self._dirty_monitor_minutes.add(minute)

    def monitor_series(
        self,
        minutes: int = 60,
        buckets: int = 60,
        *,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Return throughput and latency buckets for the dashboard monitor.

        Windows up to five minutes fold the live per-second window; longer
        windows fold the per-minute rollup kept in memory, so the request path
        is O(1) and a dashboard read never scans the request log.
        """
        minutes = max(1, min(int(minutes), 7 * 24 * 60))
        buckets = max(1, min(int(buckets), 240))
        if minutes <= 5:
            rows = self._window.get_series(minutes * 60)
            return fold_second_rows(rows, minutes, buckets, now=now)
        return fold_minute_rows(self._monitor_minutes, minutes, buckets, now=now)

    def export_dirty_monitor_minutes(self) -> dict[int, dict[str, Any]]:
        """Return monitor rollup rows changed since the last persisted save."""
        rows: dict[int, dict[str, Any]] = {}
        for minute in sorted(self._dirty_monitor_minutes):
            bucket = self._monitor_minutes.get(minute)
            if bucket is None:
                continue
            rows[minute] = {
                "minute": minute,
                "count": bucket.count,
                "errors": bucket.error_count,
                "sum_ms": bucket.total_duration_ms,
                "max_ms": bucket.max_duration_ms,
                "samples": list(bucket.latencies),
            }
        return rows

    def mark_monitor_minutes_saved(self, minutes: Iterable[int]) -> None:
        """Forget the dirty marks for *minutes* after a successful save."""
        self._dirty_monitor_minutes.difference_update(minutes)

    def load_monitor_minutes(self, rows: Mapping[int, Mapping[str, Any]]) -> None:
        """Restore the monitor minute rollup from persisted rows."""
        loaded: dict[int, _Bucket] = {}
        for raw_minute, row in rows.items():
            if not isinstance(row, Mapping):
                continue
            try:
                minute = int(raw_minute)
            except (TypeError, ValueError):
                continue
            bucket = _Bucket()
            bucket.count = int(row.get("count", 0) or 0)
            bucket.error_count = int(row.get("errors", 0) or 0)
            bucket.total_duration_ms = float(row.get("sum_ms", 0.0) or 0.0)
            bucket.max_duration_ms = float(row.get("max_ms", 0.0) or 0.0)
            raw_samples = row.get("samples") or ()
            samples: list[float] = []
            for value in raw_samples:
                try:
                    samples.append(float(value))
                except (TypeError, ValueError):
                    continue
                if len(samples) >= MONITOR_SAMPLE_LIMIT:
                    break
            bucket.latencies = samples
            loaded[minute] = bucket
        self._monitor_minutes = loaded
        self._dirty_monitor_minutes.clear()

    def record_disconnect(self) -> None:
        """Record a client disconnect during response delivery."""
        self.total_client_disconnects += 1

    def record_local_capacity(self, provider: str) -> None:
        """Record one request refused by a local process lane's capacity.

        This is not an upstream error: the request never left the gateway, so
        it must not move the upstream error counters or health ladders.  It is
        a separate count, kept per provider.
        """
        self.total_local_capacity_refusals += 1
        key = str(provider or "local")[:64]
        self.by_local_capacity_provider[key] = (
            self.by_local_capacity_provider.get(key, 0) + 1
        )

    def record_usage(
        self,
        *,
        model: str,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cache_read_tokens: int | None = None,
        cache_creation_tokens: int | None = None,
        reasoning_tokens: int | None = None,
        provider_name: str | None = None,
        total_tokens: int | None = None,
    ) -> None:
        """Record token usage separately (for streaming write-back)."""
        vals = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_tokens": cache_read_tokens,
            "cache_creation_tokens": cache_creation_tokens,
            "reasoning_tokens": reasoning_tokens,
            "total_tokens": total_tokens,
        }
        if any(value is not None for value in vals.values()):
            day_key = self._today_utc()
            self._dirty_daily_days.add(day_key)
            self._add_daily_tokens(
                self._daily_bucket(day_key),
                model or "unknown",
                provider_name or "unknown",
                vals,
            )
        self._accumulate_tokens(
            model,
            provider_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_creation_tokens=cache_creation_tokens,
            reasoning_tokens=reasoning_tokens,
            total_tokens=total_tokens,
        )

    def provider_health_snapshot(self) -> dict[str, dict]:
        """Return a JSON-serializable per-provider health snapshot."""
        out: dict[str, dict] = {}
        for name, stats in self._provider_stats.items():
            out[name] = {
                "status": "critical" if stats.is_critical() else "ok",
                "success_rate": stats.success_rate,
                "avg_latency_ms": stats.avg_latency_ms,
                "sample_size": stats.sample_size,
                "last_error": stats.last_error,
            }
        return out

    def any_critical_provider(self) -> bool:
        """Return True if any tracked provider is critically unhealthy."""
        return any(s.is_critical() for s in self._provider_stats.values())

    def export_counters(self) -> dict:
        """Return counters suitable for persistence (no time-series)."""
        return {
            "total_requests": self.total_requests,
            "total_errors": self.total_errors,
            "total_streams": self.total_streams,
            "total_client_disconnects": self.total_client_disconnects,
            "total_local_capacity_refusals": self.total_local_capacity_refusals,
            "by_local_capacity_provider": dict(self.by_local_capacity_provider),
            "lifetime_total_requests": self.lifetime_total_requests,
            "lifetime_total_errors": self.lifetime_total_errors,
            "by_model": dict(self.by_model),
            "by_source_provider": dict(self.by_source_provider),
            "by_target_provider": dict(self.by_target_provider),
            "by_status_code": {str(k): v for k, v in self.by_status_code.items()},
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_cache_read_tokens": self.total_cache_read_tokens,
            "total_cache_creation_tokens": self.total_cache_creation_tokens,
            "total_reasoning_tokens": self.total_reasoning_tokens,
            "total_tokens": self.total_tokens,
            "by_model_tokens": {k: dict(v) for k, v in self.by_model_tokens.items()},
            "by_provider_tokens": {
                k: dict(v) for k, v in self.by_provider_tokens.items()
            },
        }

    def load_counters(self, data: dict) -> None:
        """Restore counters from a previously exported dict."""
        self.total_requests = data.get("total_requests", 0)
        self.total_errors = data.get("total_errors", 0)
        self.total_streams = data.get("total_streams", 0)
        self.total_client_disconnects = data.get("total_client_disconnects", 0)
        self.total_local_capacity_refusals = data.get(
            "total_local_capacity_refusals", 0
        )
        self.by_local_capacity_provider = dict(
            data.get("by_local_capacity_provider", {})
        )
        self.lifetime_total_requests = data.get(
            "lifetime_total_requests", self.total_requests
        )
        self.lifetime_total_errors = data.get(
            "lifetime_total_errors", self.total_errors
        )
        self.by_model = dict(data.get("by_model", {}))
        self.by_source_provider = dict(data.get("by_source_provider", {}))
        self.by_target_provider = dict(data.get("by_target_provider", {}))
        self.by_status_code = {
            int(k): v for k, v in data.get("by_status_code", {}).items()
        }
        self.total_input_tokens = data.get("total_input_tokens", 0)
        self.total_output_tokens = data.get("total_output_tokens", 0)
        self.total_cache_read_tokens = data.get("total_cache_read_tokens", 0)
        self.total_cache_creation_tokens = data.get("total_cache_creation_tokens", 0)
        self.total_reasoning_tokens = data.get("total_reasoning_tokens", 0)
        self.total_tokens = data.get("total_tokens", 0)
        self.by_model_tokens = {
            k: dict(v) for k, v in data.get("by_model_tokens", {}).items()
        }
        self.by_provider_tokens = {
            k: dict(v) for k, v in data.get("by_provider_tokens", {}).items()
        }

    @classmethod
    def _copy_daily_counters(cls, raw: Mapping[str, Any] | None) -> dict[str, int]:
        """Return a clean counter dict from persisted or in-memory values."""
        source = raw or {}
        counters: dict[str, int] = {}
        for key in cls._DAILY_COUNTER_KEYS:
            try:
                counters[key] = int(source.get(key, 0) or 0)
            except (TypeError, ValueError):
                counters[key] = 0
        return counters

    @classmethod
    def _copy_daily_day(cls, raw: Mapping[str, Any]) -> dict[str, Any]:
        """Return a JSON-serializable copy of one daily bucket."""
        entry: dict[str, Any] = dict(cls._copy_daily_counters(raw))
        for field_name in ("by_model", "by_provider"):
            raw_map = raw.get(field_name)
            if not isinstance(raw_map, Mapping):
                raw_map = {}
            entry[field_name] = {
                str(name)[:_DAILY_DIMENSION_KEY_LIMIT]: cls._copy_daily_counters(values)
                for name, values in raw_map.items()
                if name is not None and isinstance(values, Mapping)
            }
        return entry

    def export_daily_activity(self) -> dict[str, dict[str, Any]]:
        """Return the full daily rollup, keyed by UTC day."""
        return {
            day: self._copy_daily_day(bucket)
            for day, bucket in sorted(self.daily_activity.items())
        }

    def export_dirty_daily_activity(self) -> dict[str, dict[str, Any]]:
        """Return the daily buckets changed since the last persisted save."""
        return {
            day: self._copy_daily_day(self.daily_activity[day])
            for day in sorted(self._dirty_daily_days)
            if day in self.daily_activity
        }

    def mark_daily_activity_saved(self, days: Iterable[str]) -> None:
        """Forget the dirty marks for *days* after a successful save."""
        self._dirty_daily_days.difference_update(days)

    def load_daily_activity(self, days: Mapping[str, Mapping[str, Any]]) -> None:
        """Restore the daily rollup from a previously exported mapping."""
        loaded: dict[str, dict[str, Any]] = {}
        for day, bucket in days.items():
            if not isinstance(day, str) or not isinstance(bucket, Mapping):
                continue
            loaded[day] = self._copy_daily_day(bucket)
        self.daily_activity = loaded
        self._dirty_daily_days.clear()

    def daily_activity_report(
        self,
        *,
        days: int = 84,
        model: str | None = None,
        provider: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Aggregate the daily rollup into a heatmap-friendly report.

        The report covers the last *days* UTC days, ending on today.  When
        *model* or *provider* is given the daily series and ``totals`` cover
        only that slice; ``by_model`` and ``by_provider`` always hold the
        window's full breakdown so a client can render both tabs without a
        second query.

        Args:
            days: Number of days to include (at least 1).
            model: Optional model filter.
            provider: Optional provider filter.
            now: Reference time; defaults to the current UTC time.

        Returns:
            ``{"days": [...], "totals": {...}, "by_model": {...}, "by_provider": {...}}``.
            Each daily row carries ``day`` plus the counters.  Rows are
            ascending by day.
        """
        days = max(1, int(days))
        reference = now or datetime.now(timezone.utc)
        if reference.tzinfo is None:
            reference = reference.replace(tzinfo=timezone.utc)
        today = reference.astimezone(timezone.utc).date()
        start_day = (today - timedelta(days=days - 1)).isoformat()
        end_day = today.isoformat()

        series: list[dict[str, Any]] = []
        totals = self._empty_daily_counters()
        by_model: dict[str, dict[str, int]] = {}
        by_provider: dict[str, dict[str, int]] = {}

        def _add_counters(target: dict[str, int], source: Mapping[str, Any]) -> None:
            for key in self._DAILY_COUNTER_KEYS:
                target[key] = target.get(key, 0) + int(source.get(key, 0) or 0)

        for day in sorted(self.daily_activity):
            if day < start_day or day > end_day:
                continue
            bucket = self.daily_activity[day]
            for field_name, target_map in (
                ("by_model", by_model),
                ("by_provider", by_provider),
            ):
                raw_map = bucket.get(field_name) or {}
                for name, values in raw_map.items():
                    entry = target_map.get(name)
                    if entry is None:
                        entry = self._empty_daily_counters()
                        target_map[name] = entry
                    _add_counters(entry, values)

            if model:
                source = (bucket.get("by_model") or {}).get(model)
            elif provider:
                source = (bucket.get("by_provider") or {}).get(provider)
            else:
                source = bucket
            if source is None:
                continue
            row: dict[str, Any] = {"day": day}
            for key in self._DAILY_COUNTER_KEYS:
                value = int(source.get(key, 0) or 0)
                row[key] = value
                totals[key] += value
            series.append(row)

        return {
            "days": series,
            "totals": totals,
            "by_model": by_model,
            "by_provider": by_provider,
        }

    def rebuild_counters(self, rows: Iterable[dict]) -> int:
        """Rebuild all counters from request log rows.

        Replaces current counter values with aggregates computed from
        *rows*.  Each row must have ``model``, ``source_provider``,
        ``target_provider``, ``target_provider_name``, ``is_stream``,
        and ``status_code`` keys.

        Accepts any iterable (including generators) so the caller can
        stream rows in batches without loading the entire table into
        memory at once.

        Time-series and per-provider rolling stats are NOT rebuilt
        (they only make sense for recent data).

        Args:
            rows: Iterable of request log entry dicts.

        Returns:
            Number of rows processed.
        """
        # Build in temporaries, then swap atomically: a reader between
        # awaits never sees half a rebuild.
        acc = _RebuildAccumulator()
        for row in rows:
            acc.add(row)
        acc.apply(self)
        return acc.total_requests

    async def rebuild_from_stream(self, rows: AsyncIterator[dict]) -> int:
        """Rebuild counters from an async row stream.

        The caller hands over the store's async generator, so the table is
        never held in memory and the aggregation yields to the event loop
        between batches.  Everything else is :meth:`rebuild_counters`.
        """
        acc = _RebuildAccumulator()
        async for row in rows:
            acc.add(row)
        acc.apply(self)
        return acc.total_requests

    def merge_rebuild(self, baseline: dict, pre_snapshot: dict) -> None:
        """Atomically merge a background-rebuilt baseline with live traffic.

        *baseline* is the result of :meth:`export_counters` from a
        temporary :class:`MetricsCollector` that processed the full
        request log in a background thread.

        *pre_snapshot* is the result of :meth:`export_counters` captured
        on the event-loop thread **before** the background rebuild
        started.  The delta ``current - pre_snapshot`` represents
        requests that arrived during the rebuild window.

        The final value for each counter is ``baseline + delta``, applied
        via a single-assignment swap so concurrent readers never see
        partial state.

        Must be called from the event-loop thread (not from an executor).
        """

        def _merge_int(base_key: str) -> int:
            delta = getattr(self, base_key) - pre_snapshot.get(base_key, 0)
            return baseline.get(base_key, 0) + max(0, delta)

        def _merge_dict(base_key: str) -> dict:
            b = dict(baseline.get(base_key, {}))
            pre = pre_snapshot.get(base_key, {})
            cur = getattr(self, base_key)
            for k, v in cur.items():
                delta = v - pre.get(k, 0)
                if delta > 0:
                    b[k] = b.get(k, 0) + delta
            return b

        def _merge_token_dict(base_key: str) -> dict[str, dict[str, int]]:
            b: dict[str, dict[str, int]] = {
                k: dict(v) for k, v in baseline.get(base_key, {}).items()
            }
            pre = pre_snapshot.get(base_key, {})
            cur = getattr(self, base_key)
            for k, cur_toks in cur.items():
                pre_toks = pre.get(k, {})
                if k not in b:
                    b[k] = {tk: 0 for tk in self._TOKEN_KEYS}
                for tok_key in self._TOKEN_KEYS:
                    delta = cur_toks.get(tok_key, 0) - pre_toks.get(tok_key, 0)
                    if delta > 0:
                        b[k][tok_key] = b[k].get(tok_key, 0) + delta
            return b

        # Build all values before swapping
        total_requests = _merge_int("total_requests")
        total_errors = _merge_int("total_errors")
        total_streams = _merge_int("total_streams")
        by_model = _merge_dict("by_model")
        by_source = _merge_dict("by_source_provider")
        by_target = _merge_dict("by_target_provider")
        total_input = _merge_int("total_input_tokens")
        total_output = _merge_int("total_output_tokens")
        total_cache_read = _merge_int("total_cache_read_tokens")
        total_cache_creation = _merge_int("total_cache_creation_tokens")
        total_reasoning = _merge_int("total_reasoning_tokens")
        total_tokens = _merge_int("total_tokens")
        by_model_tokens = _merge_token_dict("by_model_tokens")
        by_provider_tokens = _merge_token_dict("by_provider_tokens")
        local_capacity = _merge_int("total_local_capacity_refusals")
        by_local_capacity_provider = _merge_dict("by_local_capacity_provider")

        # by_status_code uses int keys, same merge pattern
        b_status: dict[int, int] = {
            int(k): v for k, v in baseline.get("by_status_code", {}).items()
        }
        pre_status = {
            int(k): v for k, v in pre_snapshot.get("by_status_code", {}).items()
        }
        for k, v in self.by_status_code.items():
            delta = v - pre_status.get(k, 0)
            if delta > 0:
                b_status[k] = b_status.get(k, 0) + delta

        # Atomic swap
        self.total_requests = total_requests
        self.total_errors = total_errors
        self.total_streams = total_streams
        self.by_model = by_model
        self.by_source_provider = by_source
        self.by_target_provider = by_target
        self.by_status_code = b_status
        self.total_input_tokens = total_input
        self.total_output_tokens = total_output
        self.total_cache_read_tokens = total_cache_read
        self.total_cache_creation_tokens = total_cache_creation
        self.total_reasoning_tokens = total_reasoning
        self.total_tokens = total_tokens
        self.by_model_tokens = by_model_tokens
        self.by_provider_tokens = by_provider_tokens
        self.total_local_capacity_refusals = local_capacity
        self.by_local_capacity_provider = by_local_capacity_provider

        # Lifetime counters: take the max — they must never decrease
        self.lifetime_total_requests = max(
            self.lifetime_total_requests,
            baseline.get("lifetime_total_requests", 0),
        )
        self.lifetime_total_errors = max(
            self.lifetime_total_errors,
            baseline.get("lifetime_total_errors", 0),
        )

    def snapshot(self, series_seconds: int = 60) -> dict:
        """Return a JSON-serializable metrics snapshot."""
        uptime = time.monotonic() - self._start_time
        error_rate = (
            round(self.total_errors / self.total_requests, 4)
            if self.total_requests
            else 0
        )

        return {
            "uptime_seconds": round(uptime, 1),
            "total_requests": self.total_requests,
            "total_errors": self.total_errors,
            "total_streams": self.total_streams,
            "total_client_disconnects": self.total_client_disconnects,
            "total_local_capacity_refusals": self.total_local_capacity_refusals,
            "by_local_capacity_provider": dict(self.by_local_capacity_provider),
            "lifetime_total_requests": self.lifetime_total_requests,
            "lifetime_total_errors": self.lifetime_total_errors,
            "error_rate": error_rate,
            "active_streams": self.active_streams,
            "by_model": dict(self.by_model),
            "by_source_provider": dict(self.by_source_provider),
            "by_target_provider": dict(self.by_target_provider),
            "by_status_code": {str(k): v for k, v in self.by_status_code.items()},
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_cache_read_tokens": self.total_cache_read_tokens,
            "total_cache_creation_tokens": self.total_cache_creation_tokens,
            "total_reasoning_tokens": self.total_reasoning_tokens,
            "total_tokens": self.total_tokens,
            "by_model_tokens": {k: dict(v) for k, v in self.by_model_tokens.items()},
            "by_provider_tokens": {
                k: dict(v) for k, v in self.by_provider_tokens.items()
            },
            "series": self._window.get_series(series_seconds),
            "providers": self.provider_health_snapshot(),
        }


class _RebuildAccumulator:
    """Folds request-log rows into the counters one rebuild will install.

    Split out so the synchronous and asynchronous entry points aggregate the
    same way: two copies of this arithmetic would eventually disagree, and the
    counter a dashboard shows is the one thing users notice drifting.
    """

    __slots__ = (
        "total_requests",
        "total_errors",
        "total_streams",
        "by_model",
        "by_source",
        "by_target",
        "by_status",
        "local_capacity",
        "by_local_capacity_provider",
        "_tmp",
    )

    def __init__(self) -> None:
        self.total_requests = 0
        self.total_errors = 0
        self.total_streams = 0
        self.by_model: dict[str, int] = {}
        self.by_source: dict[str, int] = {}
        self.by_target: dict[str, int] = {}
        self.by_status: dict[int, int] = {}
        self.local_capacity = 0
        self.by_local_capacity_provider: dict[str, int] = {}
        self._tmp = MetricsCollector()

    @staticmethod
    def _profile(row: dict) -> Mapping[str, Any]:
        raw = row.get("profile")
        if isinstance(raw, Mapping):
            return raw
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
            except (TypeError, ValueError):
                return {}
            return parsed if isinstance(parsed, Mapping) else {}
        return {}

    def add(self, row: dict) -> None:
        """Fold one log row into the request and upstream ledgers."""
        profile = self._profile(row)
        status = row.get("status_code", 200)
        outcome = profile.get("request_outcome", "normal")
        if outcome == "local_capacity":
            facts = profile.get("local_capacity")
            provider = "local"
            if isinstance(facts, Mapping):
                provider = str(facts.get("provider") or "local")
            self.local_capacity += 1
            self.by_local_capacity_provider[provider] = (
                self.by_local_capacity_provider.get(provider, 0) + 1
            )

        count_request, count_error, _attribute_upstream = request_accounting(
            profile, status
        )
        if not count_request:
            return
        self.total_requests += 1
        if count_error:
            self.total_errors += 1
        if row.get("is_stream"):
            self.total_streams += 1

        model = row.get("model", "unknown")
        self.by_model[model] = self.by_model.get(model, 0) + 1

        source = row.get("source_provider", "unknown")
        self.by_source[source] = self.by_source.get(source, 0) + 1

        provider = row.get("target_provider_name") or row.get(
            "target_provider", "unknown"
        )
        self.by_target[provider] = self.by_target.get(provider, 0) + 1
        self.by_status[status] = self.by_status.get(status, 0) + 1

        self._tmp._accumulate_tokens(
            model,
            provider,
            **{key: row.get(key) for key in MetricsCollector._TOKEN_KEYS},
        )

    def apply(self, target: MetricsCollector) -> None:
        """Install the accumulated counters on *target* in one assignment each.

        ``active_streams`` is live state and is not rebuilt.
        ``total_client_disconnects`` is a transport event no log row records,
        so a rebuild resets it.
        """
        target.total_requests = self.total_requests
        target.total_errors = self.total_errors
        target.total_streams = self.total_streams
        target.total_client_disconnects = 0
        target.total_local_capacity_refusals = self.local_capacity
        target.by_local_capacity_provider = dict(self.by_local_capacity_provider)
        target.by_model = self.by_model
        target.by_source_provider = self.by_source
        target.by_target_provider = self.by_target
        target.by_status_code = self.by_status
        target.total_input_tokens = self._tmp.total_input_tokens
        target.total_output_tokens = self._tmp.total_output_tokens
        target.total_cache_read_tokens = self._tmp.total_cache_read_tokens
        target.total_cache_creation_tokens = self._tmp.total_cache_creation_tokens
        target.total_reasoning_tokens = self._tmp.total_reasoning_tokens
        target.total_tokens = self._tmp.total_tokens
        target.by_model_tokens = self._tmp.by_model_tokens
        target.by_provider_tokens = self._tmp.by_provider_tokens
