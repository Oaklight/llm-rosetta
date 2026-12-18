"""The Routing panel's data: what the selector decided, and why.

One endpoint, one model, and every number the panel shows comes from here.
The rule that shapes it is the one the quota card follows: the panel must not
re-derive a routing decision in the browser, because a second derivation is a
second answer.  So this returns the facts selection itself read — the
eligibility answer per candidate, the weight it serves at, the block's end —
plus the model's routing block and the last few decisions from the request
log.

The block itself is written through the ordinary model save
(``PUT /admin/api/config/models/<model>``), which rebuilds the config and
therefore runs the same parser: a value this endpoint reports is a value the
save will accept, and a bad one is refused with the parser's own message.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from ..._vendor.httpserver import JSONResponse, Response
from ...admin_api import admin_context, catalogue
from ._shared import _qp, config_mutate, parse_json_body
from .config.payload import _get_gateway_config

#: How many recent decisions the panel shows beside the board.
RECENT_DECISIONS = 20
#: How many recent rows the session table folds, so a long-running model does
#: not turn a tab switch into a scan.
SESSION_SAMPLE = 200

#: The windows the panel's model list counts traffic over.  ``None`` is "all
#: that the log still holds", not "no bound on the query".
ROUTING_WINDOWS: dict[str, int | None] = {"5h": 5, "24h": 24, "7d": 24 * 7, "all": None}


def _model_lanes(
    config: Any, route: Any, model: str
) -> tuple[list[tuple[Any, Any, float, bool]], list[tuple[Any, bool]]]:
    """Every candidate of one model, with the answer the selector got.

    Args:
        config: The gateway config.
        route: The model's route.
        model: The model the client asks for.  A candidate that names no
            upstream model is keyed by it, so two models routed through one
            provider are two lanes rather than one shared record.

    Returns:
        ``(lanes, lane_ready)``.  *lanes* is ``(entry, answer, weight_factor,
        eligible)`` per candidate, in route order, for the shares and the
        board.  *lane_ready* is ``(answer, provider_ready)`` for the lane-block
        aggregate: a lane held out while its provider is ready is the capacity
        ladder's work, and a provider-wide disable is the provider's ``block``,
        which the board already reports.
    """
    lanes: list[tuple[Any, Any, float, bool]] = []
    lane_ready: list[tuple[Any, bool]] = []
    for entry in route.providers:
        pinfo = config.providers.get(entry.name)
        answer = (
            catalogue().lane_eligibility(
                pinfo, entry.name, lane=entry.upstream_model or model
            )
            if pinfo is not None
            else None
        )
        factor = answer.weight_factor if answer is not None else 1.0
        lanes.append(
            (entry, answer, factor, bool(answer is not None and answer.eligible))
        )
        lane_ready.append(
            (answer, catalogue().provider_eligibility(pinfo, entry.name).eligible)
            if pinfo is not None
            else (None, False)
        )
    return lanes, lane_ready


def _lane_blocks(lanes: list[tuple[Any, bool]]) -> dict[str, Any]:
    """How many candidates a capacity ladder holds out, and until when.

    A lane-level fact, kept out of the provider's ``block`` (which stays the
    credential's, ``429``-only): the ladder belongs to one lane and its
    siblings may still serve, so counting it into a provider block would say
    the provider is out when it is not.

    Only a lane that is out while its **provider is ready** counts.  A
    credential-wide ``429`` answers ``rate_limited`` too, but that is the
    provider's block — already reported as ``block`` — and counting it here
    would describe one disable as two.

    Derived from the answers the board already has, one per candidate, rather
    than from any provider-level state: that keeps the number right whatever a
    lane is keyed by, and it is the answer the selector acted on, so the panel
    cannot disagree with the router.

    Args:
        lanes: ``(answer, provider_ready)`` for every candidate, in route order.

    Returns:
        ``{"count": int, "until": iso | None}``.  ``until`` is the latest end
        among the limited lanes — the moment the model has nothing left out on
        a ladder — and ``None`` when at least one of them names no end.
    """
    limited = [
        answer
        for answer, ready in lanes
        if ready
        and answer is not None
        and answer.reason == catalogue().rate_limited_reason()
    ]
    ends = [answer.until for answer in limited if answer.until is not None]
    if limited and len(ends) != len(limited):
        # One undated disable makes the end unknown; do not borrow another's.
        return {"count": len(limited), "until": None}
    return {
        "count": len(limited),
        "until": _iso(max(ends)) if ends else None,
    }


def _state(answer: Any) -> str:
    """The word the panel prints for one provider."""
    if answer is None:
        return "unknown"
    if answer.eligible:
        return "sunk" if answer.sunk else "serving"
    return answer.reason or "ineligible"


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    return value.isoformat().replace("+00:00", "Z")


def _expected_shares(
    route: Any, lanes: list[tuple[Any, Any, float, bool]]
) -> list[float]:
    """What each lane is expected to serve, in the strategy's own arithmetic.

    The Share column is not "the weight the selector was handed": for
    ``ordered`` the first eligible lane serves every request and the rest are
    fallbacks, and for ``rotate`` and ``least_used`` the configured weight is
    ignored.  Reporting the raw weight for those would tell an operator their
    primary lane serves a fifth of the traffic when it serves all of it.

    Args:
        route: The model's route; its block names the strategy.
        lanes: ``(entry, answer, headroom factor, eligible)`` per candidate,
            in the model's order.

    Returns:
        One relative share per lane; the panel normalises over the sum.
    """
    strategy = route.routing.strategy
    shares = [0.0] * len(lanes)
    eligible = [index for index, lane in enumerate(lanes) if lane[3]]
    if not eligible:
        return shares
    # A sunk lane is a fallback, not a share: selection only offers one when
    # nothing un-sunk is left, so counting it here would advertise traffic it
    # cannot get.  That demotion is the block's own switch — a model with
    # ``sink: false`` keeps its sunk lanes in the rotation.
    demote = getattr(route.routing, "sink", True)
    standing = [
        index for index in eligible if not (demote and _sunk(lanes[index]))
    ] or eligible
    if strategy == "ordered":
        shares[standing[0]] = 1.0
        return shares
    if strategy in ("rotate", "least_used"):
        for index in standing:
            shares[index] = 1.0
        return shares
    for index in standing:
        entry, _answer, factor, _ok = lanes[index]
        shares[index] = factor if strategy == "pace" else entry.weight * factor
    return shares


def _sunk(lane: tuple[Any, Any, float, bool]) -> bool:
    """Whether a lane is eligible only as a fallback."""
    answer = lane[1]
    return bool(answer is not None and getattr(answer, "sunk", False))


def _sessions(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Fold recent log rows into one line per conversation.

    A row that carries a conversation id folds by that id, so concurrent
    sessions behind one key and one User-Agent stay apart.  A row without one
    — a row written before the log kept the id, or a request whose client or
    first message could not be read — folds by the client identity, which is
    how this table folded every row before the id existed.  The two kinds
    never merge: a fallback line is not one conversation, it is at least one.

    Two conversations that share a client and a first message derive the same
    id and fold into one line.  That is inherent to an identity derived from
    content, so the count is reported as what it is rather than as an exact
    session count.

    The rows arrive newest first, so the first row seen for a group names the
    lane it last reached.

    Args:
        entries: Log rows, newest first.

    Returns:
        ``{"sessions": rows, "count": n, "sample": len(entries)}``.  Each row
        is one conversation (``"derived": True``) or one fallback client
        identity, in the order the groups were last seen; ``count`` is the
        number of rows and ``sample`` the number of log rows they fold.
    """
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for entry in entries:
        client = entry.get("api_key_label") or entry.get("client_ip") or ""
        agent = entry.get("user_agent") or ""
        conversation = entry.get("conversation_id")
        # The kind is part of the key so a conversation and a fallback group
        # that happen to spell the same client never collapse into each other.
        key = ("c", conversation, "") if conversation else ("g", client, agent)
        row = grouped.get(key)
        if row is None:
            grouped[key] = {
                "client": client or None,
                "user_agent": agent or None,
                "provider": entry.get("target_provider_name")
                or entry.get("target_provider"),
                "requests": 1,
                "last": entry.get("timestamp"),
                "derived": bool(conversation),
            }
        else:
            row["requests"] += 1
    rows = list(grouped.values())
    return {"sessions": rows, "count": len(rows), "sample": len(entries)}


def _decision(entry: dict[str, Any]) -> dict[str, Any]:
    """One request-log row, reduced to what the decision stream shows.

    The failover lives in the row's profile, not at its top level: the proxy
    records it there (``proxy/failover.py``) so a reader can see that the
    answer came from a second provider.

    ``upstream_model`` is what tells two lanes of one provider apart (#1430):
    without it a row names the provider and the client's model, and the cheap
    lane is indistinguishable from the fast one.
    """
    profile = entry.get("profile") or {}
    failover = profile.get("failover") if isinstance(profile, dict) else None
    return {
        "time": entry.get("timestamp"),
        "model": entry.get("model"),
        "request_id": entry.get("request_id"),
        "client": entry.get("api_key_label") or entry.get("client_ip"),
        "user_agent": entry.get("user_agent"),
        "provider": entry.get("target_provider_name") or entry.get("target_provider"),
        "upstream_model": entry.get("upstream_model"),
        "status": entry.get("status_code"),
        "duration_ms": entry.get("duration_ms"),
        "failover": failover,
    }


def _window_since(window: str) -> str:
    """The ISO lower bound a window stands for.

    Args:
        window: One of :data:`ROUTING_WINDOWS`.

    Returns:
        An ISO timestamp; the epoch for ``all``.
    """
    hours = ROUTING_WINDOWS[window]
    if hours is None:
        return "0000-01-01T00:00:00+00:00"
    return (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()


async def list_routable_models(request: Any, **kwargs: Any) -> Response:
    """Return the models this gateway can route, with a one-line summary each.

    The panel's list shows these, not the config document's ``models`` keys:
    a model whose provider was skipped at load has nothing to route to, and
    offering it would turn a click into a 404.

    The ``window`` query parameter (``5h`` by default) bounds the request
    count each row carries; ``all`` counts everything the log still holds.
    Each summary also carries the lanes' states and their relative shares, so
    the list can draw the same picture the board does without a request per
    model.
    """
    config = _get_gateway_config(request)
    if config is None:
        return JSONResponse({"error": "Gateway config not loaded"}, status_code=500)
    window = _qp(request, "window", "5h") or "5h"
    if window not in ROUTING_WINDOWS:
        return JSONResponse({"error": f"Unknown window: {window!r}"}, status_code=400)

    # The counts are the log's, not the panel's: a reader that fails leaves
    # them unknown rather than zero, so the roster does not report an idle
    # gateway when what broke was the reading.
    activity: dict[str, dict[str, Any]] | None = {}
    log = admin_context(request).request_log()
    if log is not None:
        try:
            activity = await log.activity_by_model(_window_since(window))
        except Exception:  # noqa: BLE001 - the roster must render without a log
            activity = None

    routes = getattr(config, "models", {})
    summary: dict[str, dict[str, Any]] = {}
    for name, route in routes.items():
        lanes, lane_ready = _model_lanes(config, route, name)
        shares = _expected_shares(route, lanes)
        row = (activity or {}).get(name, {})
        summary[name] = {
            "providers": len(lanes),
            "serving": sum(1 for lane in lanes if lane[3]),
            "blocked": sum(1 for lane in lanes if not lane[3]),
            # How much of that count is a capacity ladder, and when it ends:
            # "1 blocked" alone does not say whether the lane is cooling down
            # or out of credit.
            "lane_blocks": _lane_blocks(lane_ready),
            "shares": [round(value, 4) for value in shares],
            # The lane behind each share, so the list's bar can name what it
            # draws: a full bar beside "1 blocked" does not say which lane
            # the 100 % belongs to.
            "lanes": [
                {
                    "name": entry.name,
                    "share": round(shares[index], 4),
                    "eligible": lanes[index][3],
                    # The lane's own state, so the list can colour a slice the
                    # way the board colours its dot: amber for a lane that is
                    # only sunk, red for one that cannot serve at all.
                    "state": _state(lanes[index][1]),
                    # When that state ends, for a lane a ladder holds out:
                    # the list's tooltip can then say "rate limited · 12:34".
                    "until": _iso(lanes[index][1].until)
                    if lanes[index][1] is not None
                    else None,
                }
                for index, (entry, _answer, _factor, _ok) in enumerate(lanes)
            ],
            "requests": int(row.get("requests", 0)),
            "last_seen": row.get("last_seen"),
        }

    # Most recently requested first: the list answers "what was just routed",
    # and the panel selects the top row when the tab opens.  A model with no
    # traffic in the window follows, by name.
    seen = [name for name in routes if summary[name]["last_seen"]]
    seen.sort(key=lambda name: summary[name]["last_seen"], reverse=True)
    unseen = sorted(name for name in routes if not summary[name]["last_seen"])
    return JSONResponse(
        {
            "models": seen + unseen,
            "summary": summary,
            "window": window,
            # ``False`` says the counts could not be read: every row is zero
            # because nothing answered, not because nothing ran.
            "activity_known": activity is not None,
        }
    )


def _lane_upstream(config: Any, model: str, entry: Any) -> str | None:
    """The lane identity the model entry stores for one candidate.

    A single-provider entry keeps its upstream at the entry level, which the
    route candidate does not carry; the document's declared lanes do.  The
    board needs it to address the lane on writes, so a lane without its own
    upstream falls back to the matching declared lane when the provider is
    named only once.
    """
    upstream = entry.upstream_model
    if upstream:
        return upstream
    lanes = (getattr(config, "declared_model_lanes", {}) or {}).get(model) or []
    named = [lane for lane in lanes if lane.get("name") == entry.name]
    if len(named) == 1:
        return named[0].get("upstream_model")
    return upstream


def _lane_row(
    config: Any,
    entry: Any,
    answer: Any,
    share: float,
    upstream_model: str | None = None,
) -> dict[str, Any]:
    """One candidate as the board draws it: what the selector will do with it."""
    pinfo = config.providers.get(entry.name)
    allowance = catalogue().provider_allowance(pinfo) if pinfo is not None else None
    return {
        "name": entry.name,
        "weight": entry.weight,
        "share": share,
        "headroom": answer.headroom if answer is not None else None,
        "eligible": bool(answer is not None and answer.eligible),
        "state": _state(answer),
        "reason": answer.reason if answer is not None else None,
        "until": _iso(answer.until) if answer is not None else None,
        "sunk": bool(answer is not None and answer.sunk),
        "block": catalogue().provider_cooldown(entry.name, pinfo)
        if pinfo is not None
        else None,
        # Whether the lane may still spend, and every window the vendor
        # reports, tightest first: 0.00 alone does not say which window is
        # spent.
        "has_allowance": allowance.has_allowance if allowance else True,
        "windows": list(allowance.windows) if allowance else [],
        # The lane's wire format and the shim that supplies it, so the panel
        # can say where a provider actually goes.
        "format": getattr(config, "provider_types", {}).get(entry.name),
        "shim": getattr(config, "provider_shim_names", {}).get(entry.name),
        "upstream_model": (
            upstream_model if upstream_model is not None else entry.upstream_model
        ),
        # Whether this lane can report an allowance at all: a probe that has
        # not answered yet and a lane with no probe are both ``headroom:
        # None``, and the panel words them differently.
        "probe": bool(pinfo is not None and getattr(pinfo, "quota_probe", None)),
        # A lane the document declares but the runtime does not route.  The
        # board shows it read-only, after the serving ones.
        "excluded": False,
    }


def _excluded_lane_row(config: Any, lane: dict[str, Any]) -> dict[str, Any]:
    """One declared lane the selector cannot offer, and why.

    A lane leaves the route in four ways, and the row has to say which one:
    this lane's own switch is off; the model entry itself is switched off;
    the provider is switched off everywhere; the gateway disabled it itself on
    a load-time fault (the marker says what it saw); or the provider is not
    declared.  The lane's switch is only its own flag; a model-level or
    provider-level off is reported beside it, the way the Models page does.

    Args:
        config: The gateway config, for the provider's own entry.
        lane: ``{"name", "upstream_model", "weight", "enabled"}`` from
            ``declared_model_lanes``.

    Returns:
        A row shaped like :func:`_lane_row`, with no traffic figures.
    """
    name = lane["name"]
    cfg = (getattr(config, "raw_providers", {}) or {}).get(name) or {}
    marker = cfg.get("_auto_disabled")
    if lane.get("enabled") is False:
        kind, reason = "entry", "switched off on this model"
    elif lane.get("model_enabled") is False:
        kind, reason = "model", "switched off in the model list"
    elif isinstance(marker, dict) and marker.get("reason"):
        kind, reason = "auto", str(marker["reason"])
    elif cfg.get("enabled", True) is False:
        kind, reason = "provider", "switched off in the providers section"
    else:
        kind, reason = "missing", "provider is not declared in the providers section"
    return {
        "name": name,
        "weight": lane.get("weight", 1),
        "share": 0,
        "headroom": None,
        "eligible": False,
        "state": "off",
        "reason": reason,
        "reason_kind": kind,
        "until": None,
        "sunk": False,
        "block": None,
        "has_allowance": False,
        "windows": [],
        "format": cfg.get("type"),
        "shim": cfg.get("shim"),
        "upstream_model": lane.get("upstream_model"),
        "probe": False,
        "excluded": True,
    }


async def get_model_routing(request: Any, **kwargs: Any) -> Response:
    """Return one model's routing facts, block and recent decisions."""
    model = request.path_params["model"]
    config = _get_gateway_config(request)
    if config is None:
        return JSONResponse({"error": "Gateway config not loaded"}, status_code=500)
    route = getattr(config, "models", {}).get(model)
    if route is None:
        # A model whose every lane is off has no route at all, but it is still
        # in the document.  Answering 404 would take away the one page where
        # the lane could be switched back on.
        declared = getattr(config, "declared_model_lanes", {}).get(model)
        if declared:
            return JSONResponse(
                {
                    "model": model,
                    "strategy": None,
                    "routing": None,
                    "providers": [
                        _excluded_lane_row(config, lane) for lane in declared
                    ],
                    "decisions": [],
                    "sessions": [],
                    "session_count": 0,
                    "session_sample": 0,
                }
            )
        configured = ", ".join(sorted(getattr(config, "models", {})))
        return JSONResponse(
            {
                "error": f"Unknown model: '{model}'. Configured models: {configured}",
            },
            status_code=404,
        )

    lanes, lane_ready = _model_lanes(config, route, model)
    shares = _expected_shares(route, lanes)

    providers = [
        _lane_row(
            config,
            entry,
            answer,
            shares[index],
            upstream_model=_lane_upstream(config, model, entry),
        )
        for index, (entry, answer, _factor, _eligible) in enumerate(lanes)
    ]
    # A lane the document declares but the route does not carry is still the
    # operator's lane: append it after the serving ones, marked ``off``.
    routed = {row["name"] for row in providers}
    for lane in getattr(config, "declared_model_lanes", {}).get(model, []):
        if lane["name"] not in routed:
            providers.append(_excluded_lane_row(config, lane))

    decisions: list[dict[str, Any]] = []
    sessions: dict[str, Any] = {"sessions": [], "count": 0, "sample": 0}
    log = admin_context(request).request_log()
    if log is not None:
        try:
            entries, _total = await log.get_entries(
                limit=SESSION_SAMPLE, offset=0, model=model
            )
            decisions = [_decision(entry) for entry in entries[:RECENT_DECISIONS]]
            sessions = _sessions(entries)
        except Exception:  # noqa: BLE001 - the board must render without a log
            decisions = []
            sessions = {"sessions": [], "count": 0, "sample": 0}

    return JSONResponse(
        {
            "model": model,
            "strategy": type(route.strategy).__name__,
            "routing": route.routing.describe(),
            "providers": providers,
            # The board's per-lane rows already say `rate_limited`; this is the
            # model-level statement the card needs, so the route being held out
            # by a ladder is legible without counting dots.
            "lane_blocks": _lane_blocks(lane_ready),
            "decisions": decisions,
            "sessions": sessions["sessions"],
            # One row per conversation, plus one per fallback client identity
            # for the rows that carry no id; the panel states both numbers
            # rather than implying the count is exact.
            "session_count": sessions["count"],
            "session_sample": sessions["sample"],
        }
    )


async def put_model_routing(request: Any, **kwargs: Any) -> Response:
    """Write one model's routing block.

    The write is the raw document edit plus the ordinary rebuild, so the block
    is validated by the same parser the load uses: a value the panel shows is a
    value this accepts, and a bad one comes back as the parser's own message.

    A single-provider model stored as a bare string is promoted to the object
    form the block needs; the provider it named is kept.
    """
    model = request.path_params["model"]
    body, err = parse_json_body(request)
    if err is not None:
        return err
    if "routing" not in body:
        return JSONResponse({"error": "'routing' is required"}, status_code=400)
    routing = body["routing"]
    if routing not in (None, {}):
        # The block is written to the document as-is, so it must be a block
        # the loader reads back: an unknown key here would not mislabel the
        # panel, it would stop the next start.
        try:
            catalogue().parse_model_routing(routing, label=f"models.{model}.routing")
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        document = ctx.document
        assert document is not None
        if not document.has_model(model):
            return JSONResponse({"error": f"Unknown model: '{model}'"}, status_code=404)
        try:
            document.set_model_routing(model, routing)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        ctx.commit()

    if ctx.error:
        return ctx.error
    return JSONResponse({"ok": True, "model": model})
