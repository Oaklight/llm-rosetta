"""Fold live and persisted monitor buckets into chart-ready series.

The dashboard monitor reads throughput and latency over four windows.  The
short windows (60s and 5m) come from the in-memory rolling window; the longer
ones (1h and 24h) come from per-minute rollup buckets kept in memory and
persisted for restart recovery.  Both paths share the fold helpers here so
their output shape and percentile maths stay identical.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

#: Minutes kept in the monitor rollup (24 hours plus one boundary minute).
MONITOR_MINUTES_RETAINED = 24 * 60
#: Latency samples kept per minute; counts, sum, average and max stay exact.
MONITOR_SAMPLE_LIMIT = 64
#: Samples combined into one output chart bucket.
MONITOR_FOLD_SAMPLE_LIMIT = 1000
#: Query limits shared with the HTTP route.
MONITOR_MAX_MINUTES = 7 * 24 * 60
MONITOR_MAX_BUCKETS = 240


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile over an already sorted sequence."""
    if not values:
        return 0.0
    pos = (len(values) - 1) * q
    low = int(pos)
    high = min(len(values) - 1, low + 1)
    frac = pos - low
    return float(values[low] + (values[high] - values[low]) * frac)


def _sample_cap(
    values: list[float], cap: int = MONITOR_FOLD_SAMPLE_LIMIT
) -> list[float]:
    """Keep a bounded, spread-out sample instead of a huge bucket payload."""
    if len(values) <= cap:
        return values
    step = (len(values) + cap - 1) // cap
    return values[::step][:cap]


def _row_value(row: Any, names: tuple[str, ...], default: Any = 0) -> Any:
    """Read *row* as either a mapping (persisted row) or an object (live bucket)."""
    if isinstance(row, Mapping):
        for name in names:
            value = row.get(name)
            if value is not None:
                return value
        return default
    for name in names:
        value = getattr(row, name, None)
        if value is not None:
            return value
    return default


def _empty_fold_bucket() -> dict[str, Any]:
    return {
        "count": 0,
        "errors": 0,
        "sum_ms": 0.0,
        "max_ms": 0.0,
        "samples": [],
    }


def _add_row_to_buckets(buckets: list[dict[str, Any]], index: int, row: Any) -> None:
    target = buckets[index]
    target["count"] += int(_row_value(row, ("count",), 0) or 0)
    target["errors"] += int(_row_value(row, ("errors", "error_count"), 0) or 0)
    target["sum_ms"] += float(
        _row_value(row, ("sum_ms", "total_duration_ms"), 0.0) or 0.0
    )
    target["max_ms"] = max(
        target["max_ms"],
        float(_row_value(row, ("max_ms", "max_duration_ms"), 0.0) or 0.0),
    )
    samples = _row_value(row, ("samples", "latencies"), ()) or ()
    target["samples"].extend(float(value) for value in samples if value is not None)


def _series_from_buckets(
    buckets: list[dict[str, Any]],
    *,
    minutes: int,
    bucket_count: int,
    width: int,
    start: datetime,
    now: datetime,
) -> dict[str, Any]:
    series = []
    for index, bucket in enumerate(buckets):
        count = bucket["count"]
        sum_ms = bucket["sum_ms"]
        durations = sorted(_sample_cap(bucket["samples"]))
        series.append(
            {
                "t": (start + timedelta(seconds=index * width)).isoformat(),
                "count": count,
                "errors": bucket["errors"],
                "avg_ms": sum_ms / count if count else 0.0,
                "p50_ms": percentile(durations, 0.5),
                "p95_ms": percentile(durations, 0.95),
                "max_ms": bucket["max_ms"],
                "duration_ms": sum_ms,
            }
        )
    return {
        "minutes": minutes,
        "bucket_seconds": width,
        "start": start.isoformat(),
        "end": now.isoformat(),
        "buckets": series,
    }


def _bounds(
    minutes: int, buckets: int, now: datetime | None
) -> tuple[int, int, datetime, datetime, int]:
    minutes = max(1, min(int(minutes), MONITOR_MAX_MINUTES))
    buckets = max(1, min(int(buckets), MONITOR_MAX_BUCKETS))
    reference = now or datetime.now(timezone.utc)
    if reference.tzinfo is None:
        reference = reference.replace(tzinfo=timezone.utc)
    start = reference - timedelta(minutes=minutes)
    width = max(1, int(minutes * 60 / buckets))
    return minutes, buckets, reference, start, width


def fold_minute_rows(
    rows: Mapping[int, Any],
    minutes: int,
    buckets: int,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Fold epoch-minute buckets into *buckets* equal display buckets."""
    minutes, buckets, reference, start, width = _bounds(minutes, buckets, now)
    start_epoch = int(start.timestamp())
    folded = [_empty_fold_bucket() for _ in range(buckets)]
    for minute, row in rows.items():
        try:
            minute_epoch = int(minute) * 60
        except (TypeError, ValueError):
            continue
        # A minute that straddles the window start still contributes to the
        # first bucket instead of being dropped whole.
        if minute_epoch + 60 <= start_epoch:
            continue
        index = min(max((minute_epoch - start_epoch) // width, 0), buckets - 1)
        _add_row_to_buckets(folded, index, row)
    return _series_from_buckets(
        folded,
        minutes=minutes,
        bucket_count=buckets,
        width=width,
        start=start,
        now=reference,
    )


def fold_second_rows(
    rows: Sequence[Any],
    minutes: int,
    buckets: int,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Fold the live per-second series into *buckets* display buckets."""
    minutes, buckets, reference, start, width = _bounds(minutes, buckets, now)
    folded = [_empty_fold_bucket() for _ in range(buckets)]
    total_seconds = minutes * 60
    for offset, row in enumerate(rows):
        if offset >= total_seconds:
            break
        index = offset * buckets // total_seconds
        if 0 <= index < buckets:
            _add_row_to_buckets(folded, index, row)
    return _series_from_buckets(
        folded,
        minutes=minutes,
        bucket_count=buckets,
        width=width,
        start=start,
        now=reference,
    )
