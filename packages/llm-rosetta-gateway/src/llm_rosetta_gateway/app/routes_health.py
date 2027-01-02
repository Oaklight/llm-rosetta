"""Health and readiness endpoints."""

from __future__ import annotations

import os
import time
from functools import lru_cache
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    pass

from llm_rosetta_gateway._vendor.httpserver import (
    JSONResponse,
    Response,
)

from ..observability.logging import get_logger
from .. import updates


logger = get_logger()


def version_info() -> dict[str, str]:
    """The gateway and core versions this process runs.

    They were released together at first (epic #1127) and now carry
    independent versions; exposing both lets an operator confirm the pair.
    """
    from llm_rosetta.api import __version__ as core_version

    from .. import __version__ as gateway_version

    return {"gateway": gateway_version, "core": core_version}


@lru_cache(maxsize=1)
def _known_zones() -> frozenset[str]:
    """The zone names this machine's zone database knows, computed once."""
    try:
        from zoneinfo import available_timezones
    except ImportError:  # pragma: no cover - zoneinfo is 3.9+
        return frozenset()
    try:
        return frozenset(available_timezones())
    except Exception:  # pragma: no cover - a broken tzpath is not fatal here
        return frozenset()


def _tz_name() -> str:
    """The gateway's zone as an IANA name, or its abbreviation.

    The panel shows the name instead of a bare GMT offset when asked to, so
    the operator can tell ``Asia/Shanghai`` from ``Asia/Tokyo``.  The name is
    read from ``TZ`` or the ``/etc/localtime`` link; a process without either
    reports the platform abbreviation (``CST``).

    ``TZ`` is free text, not a zone key: a POSIX rule (``CST-8``) or a path
    (``TZ=:/etc/localtime``) is not a name, and ``/health`` is public, so only
    a value the zone database knows — or the ``/etc/localtime`` target, which
    is one by construction — is reported as the name.
    """
    zones = _known_zones()
    tz = os.environ.get("TZ", "").strip().lstrip(":")
    if "zoneinfo/" in tz:
        tz = tz.rsplit("zoneinfo/", 1)[1]
    if tz and (tz in zones or (not zones and "/" in tz and not tz.startswith("/"))):
        return tz
    try:
        path = os.path.realpath("/etc/localtime")
    except OSError:
        path = ""
    marker = "/zoneinfo/"
    if marker in path:
        return path.split(marker, 1)[1]
    return time.tzname[0]


def _clock_info() -> dict[str, Any]:
    """The gateway's own clock, for the admin panel's footer.

    ``server_time`` is epoch milliseconds, ``server_tz_offset_minutes`` the
    process's UTC offset and ``server_tz_name`` its zone, so the panel can
    render the gateway's wall time without guessing the browser's zone.  All
    three are public facts about the process, not about any provider.
    """
    now = time.time()
    return {
        "server_time": int(now * 1000),
        "server_tz_offset_minutes": int(time.localtime(now).tm_gmtoff // 60),
        "server_tz_name": _tz_name(),
    }


def _acp_capacity(app: Any) -> dict[str, Any] | None:
    """Aggregate ACP lane capacity for public health, when a lane reports it.

    Only counts and configured caps leave this function: no provider config
    name, command, path, session id or credential.  ``None`` when the app has
    no ACP transport, or it exposes no ``capacity_snapshot``.
    """
    transports = getattr(app, "transports", None) or {}
    transport = transports.get("acp") if hasattr(transports, "get") else None
    reader = getattr(transport, "capacity_snapshot", None)
    if not callable(reader):
        return None
    try:
        snapshot = reader()
    except Exception:  # noqa: BLE001 - health must not fail on a metrics read
        return None
    if not isinstance(snapshot, dict):
        return None
    totals = snapshot.get("global")
    if not isinstance(totals, dict):
        return None
    return {
        "providers": int(totals.get("providers", 0) or 0),
        "processes": {
            "limit": int(totals.get("processes_limit", 0) or 0),
            "active": int(totals.get("processes_active", 0) or 0),
        },
        "sessions": {
            "limit": int(totals.get("sessions_limit", 0) or 0),
            "active": int(totals.get("sessions_active", 0) or 0),
            "live": int(totals.get("sessions_live", 0) or 0),
        },
    }


async def handle_health(request: Any) -> Response:
    """Return aggregate health status without exposing provider details.

    Always returns HTTP 200. Use ``status: "degraded"`` in the payload
    to signal provider issues without breaking existing monitors.
    For a 503-on-unhealthy probe use ``/health/ready``.

    Per-provider health details are available via the authenticated
    admin metrics endpoint (``/admin/api/metrics``).

    When an ACP lane transport is present in ``app.transports``, the payload
    also carries ``acp_capacity``: ``providers`` (how many providers are
    known), ``processes`` (``limit`` and ``active`` pooled processes) and
    ``sessions`` (``limit``, ``active`` ledger entries and ``live`` entries).
    It is an aggregate only — provider names, commands, paths, session ids
    and credentials never appear on this public endpoint.
    """
    metrics = getattr(request.app, "metrics", None)
    acp_capacity = _acp_capacity(request.app)
    if metrics is None:
        payload: dict[str, Any] = {
            "status": "ok",
            "versions": version_info(),
            **_clock_info(),
        }
        if acp_capacity is not None:
            payload["acp_capacity"] = acp_capacity
        return JSONResponse(payload)

    snap = metrics.snapshot(series_seconds=3600)
    errors_last_hour = sum(
        pt["errors"] for pt in snap.get("series", []) if pt.get("errors", 0)
    )

    critical = metrics.any_critical_provider()
    overall_status = "degraded" if critical else "ok"

    deferred = getattr(request.app, "deferred_startup", None)
    payload = {
        "status": overall_status,
        "ready": deferred.is_fully_ready() if deferred else True,
        "uptime_seconds": snap["uptime_seconds"],
        "requests_total": snap["total_requests"],
        "errors_last_hour": errors_last_hour,
        "detail_url": "/admin/api/metrics",
        "versions": version_info(),
        **_clock_info(),
    }
    if acp_capacity is not None:
        payload["acp_capacity"] = acp_capacity
    return JSONResponse(payload, status_code=200)


async def handle_health_live(request: Any) -> Response:
    """Kubernetes liveness probe — always 200 while the process is up."""
    return JSONResponse({"status": "ok"})


async def handle_legacy_health(request: Any) -> Response:
    """Offer process liveness explicitly; dashboard reads still get full health."""
    if request.query_params.get("view") == ["legacy"]:
        return JSONResponse({"status": "healthy"})
    return await handle_health(request)


async def handle_v1_index(request: Any) -> Response:
    """The API prefix is not a resource: keep the legacy HTML 404."""
    return Response(
        "<html><head><title>404 Not Found</title></head><body><h1>404 Not Found</h1><hr>llm-rosetta-gateway</body></html>",
        status_code=404,
        content_type="text/html; charset=utf-8",
    )


async def handle_version(request: Any) -> Response:
    """Report this gateway's release using the configured, cached update check."""
    config = request.app.gateway_config
    payload = {
        "version": version_info()["gateway"],
        "pypi": f"https://pypi.org/project/{updates.GATEWAY_DIST}/",
        "latest": None,
        "up_to_date": None,
        "message": "Latest version unknown",
    }
    if config.update_check:
        report = await updates.check(config.proxy)
        latest = report["latest"]["gateway"]
        if latest:
            newer = report["updates"]["gateway"] is not None
            payload.update(
                latest=latest,
                up_to_date=not newer,
                message=f"New version {latest} available"
                if newer
                else "You're using the latest version",
            )
            if newer and report["install"]["command"]:
                payload["install_command"] = report["install"]["command"]
    return JSONResponse(payload)


async def handle_health_ready(request: Any) -> Response:
    """Kubernetes readiness probe — 200 if fully operational, 503 if not.

    Returns 503 when deferred startup tasks are still running (token
    seeding, counter rebuild, backfills) or when provider health has
    degraded critically.

    A deferred step that *failed* does not make this a 503: those steps are
    best-effort repairs, each one safe to retry, and refusing traffic over one
    is the outage the policy exists to avoid.  The ready answer therefore
    carries ``maintenance`` — ``done``, or ``partial`` with the steps that
    failed — so that a probe, or whoever reads the probe, can tell the two
    apart.
    """
    deferred = getattr(request.app, "deferred_startup", None)
    if deferred is not None and not deferred.is_fully_ready():
        return JSONResponse(
            {"status": "not_ready", **deferred.status()},
            status_code=503,
        )

    payload: dict[str, Any] = {}
    if deferred is not None:
        payload["maintenance"] = deferred.maintenance_summary()

    metrics = getattr(request.app, "metrics", None)
    if metrics is None:
        return JSONResponse({"status": "ok", **payload})

    health = metrics.provider_health_snapshot()
    critical_count = sum(1 for v in health.values() if v.get("status") == "critical")
    if critical_count:
        return JSONResponse(
            {"status": "not_ready", "critical_providers": critical_count},
            status_code=503,
        )
    return JSONResponse({"status": "ready", **payload})
