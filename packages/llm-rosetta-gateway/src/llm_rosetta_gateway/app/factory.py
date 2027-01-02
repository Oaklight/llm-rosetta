"""App factory, extension points, auth/CORS/lifecycle installation, and the runner."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any


from ..admin_api import bind_catalogue
from .admin_catalogue import GatewayCatalogue
from .admin_context import GatewayAdminContext

if TYPE_CHECKING:
    from ..shims import ShimLoadReport

from llm_rosetta_gateway._vendor.httpserver import (
    App,
    JSONResponse,
    Response,
)
from .http_app import GatewayApp

from ..middleware.auth import (
    AuthState,
    create_auth_hook,
)
from ..config import GatewayConfig
from ..error_codes.envelopes import apply_cors_headers
from ..keystore import KeyStore
from ..quota.lane_allowance import LaneAllowanceStore, bind_lane_allowance
from ..middleware.request_context import (
    ProxyPolicy,
    is_admin_path as _is_admin_path,
    request_context_var,
    setup_request_context,
)
from ..ops import OpsContext, OpsGatewayStartup, OpsStartupValidation
from ..ops.rejected import record_read_rejection, record_unrecorded_rejection
from ..observability.logging import get_logger

from ..proxy import (
    ProviderMetadataStore,
    close_resources,
)
from .routes_compact import (
    route_responses_compact,
)
from .routes_count_tokens import (
    COUNT_TOKENS_PATH,
    route_messages_count_tokens,
)
from .routes_llm import (
    _register_llm_routes,
)
from .google_versions import LISTING_PATH
from .routes_batch import (
    register_batch_routes,
)
from .routes_typed import (
    _register_non_llm_routes,
)
from .routes_models import (
    handle_list_models_google,
    handle_list_models_v1,
)
from .routes_health import (
    handle_health,
    handle_health_live,
    handle_health_ready,
)
from .tasks import (
    _CLEANUP_INITIAL_DELAY,
    _CLEANUP_INTERVAL,
    _flush_now,
    _periodic_batch_cleanup,
    _periodic_cleanup,
    _periodic_flush,
    _periodic_sweep,
    _periodic_token_rotation,
)

logger = get_logger()

#: A service worker that removes itself and the caches it owns.  An origin
#: that once served a PWA keeps polling ``/sw.js`` for updates; a 404 is a
#: failed update, not an unregister, so the old worker stays and the poll
#: repeats forever.  Serving this tombstone gives the browser a new script
#: that retires the registration on its next check.
_SERVICE_WORKER_TOMBSTONE = b"""\
self.addEventListener('install', function () { self.skipWaiting(); });
self.addEventListener('activate', function (event) {
  event.waitUntil((async function () {
    await self.registration.unregister();
    var keys = await caches.keys();
    await Promise.all(keys.map(function (key) { return caches.delete(key); }));
  })());
});
"""


def _install_service_worker_tombstone(app: App) -> None:
    """Answer ``/sw.js`` with a worker that retires a stale registration."""

    @app.route("/sw.js", methods=["GET"])
    async def service_worker_tombstone(request: Any) -> Response:
        return Response(
            body=_SERVICE_WORKER_TOMBSTONE,
            status_code=200,
            headers={
                "Content-Type": "application/javascript; charset=utf-8",
                "Cache-Control": "no-store, must-revalidate",
            },
        )


def _resolve_data_dir_for_app(
    config: GatewayConfig, config_path: str | None
) -> str | None:
    """Resolve data directory from config, anchoring relative paths to config dir.

    The rule lives in :func:`llm_rosetta_gateway.config.settings.resolve_data_dir`
    — the config build needs the same answer for its providers' credential
    records — and is idempotent on an already-resolved value.
    """
    from ..config.settings import resolve_data_dir

    return resolve_data_dir(config.data_dir, config_path or config.config_path)


async def _setup_auth(
    config: GatewayConfig,
    config_path: str | None,
    data_dir: str | None = None,
) -> tuple[str, KeyStore, AuthState]:
    """Create KeyStore and build AuthState."""
    import os
    import secrets

    internal_token = f"rsk-internal-{secrets.token_hex(16)}"

    from ..config.settings import resolve_api_keys_db

    api_keys_db = resolve_api_keys_db(config.api_keys_db, config_path)
    if api_keys_db:
        keys_db_path = api_keys_db
    elif data_dir:
        new_path = os.path.join(data_dir, "keys.db")
        old_path = (
            os.path.join(os.path.dirname(os.path.abspath(config_path)), "keys.db")
            if config_path
            else None
        )
        if os.path.exists(new_path):
            keys_db_path = new_path
        elif old_path and os.path.exists(old_path):
            keys_db_path = old_path
            logger.warning(
                "Using keys.db from legacy location %s — "
                "move it to %s to silence this warning.",
                old_path,
                new_path,
            )
        else:
            keys_db_path = new_path
    elif config_path:
        keys_db_path = os.path.join(
            os.path.dirname(os.path.abspath(config_path)), "keys.db"
        )
    else:
        keys_db_path = "keys.db"

    keystore = await KeyStore.create(keys_db_path)

    auth_state = AuthState(
        keystore=keystore,
        internal_token=internal_token,
        admin_password=config.admin_password,
        open_on_no_keys=config.open_on_no_keys,
        session_idle_minutes=config.admin_session_idle_minutes,
        session_remember_days=config.admin_session_remember_days,
        ab_variant=config.admin_ab_variant,
    )
    if not auth_state._has_keys():
        _no_key_msg = (
            "No API keys configured — all /v1/* endpoints are OPEN "
            "(server.open_on_no_keys=true). Generate keys in the admin "
            "panel to restrict access."
            if config.open_on_no_keys
            else "No API keys configured — all /v1/* endpoints are BLOCKED. "
            "Generate keys in the admin panel, or set "
            "server.open_on_no_keys=true to allow anonymous access."
        )
        logger.warning(_no_key_msg)

    return internal_token, keystore, auth_state


def _install_root_redirect(app: App, target: str | None) -> None:
    """Register a GET / → *target* redirect when *target* is set."""
    if not target:
        return

    @app.route("/", methods=["GET"])
    async def root_redirect(request: Any) -> Response:
        return Response(body=b"", status_code=307, headers={"Location": target})


@dataclass
class GatewayExtensions:
    """Extension points for downstream projects that wrap the gateway.

    Pass an instance to :func:`create_app` to customise transport, auth,
    middleware, routes, and admin panel without duplicating the factory.
    All fields are optional — defaults preserve the standard gateway behaviour.
    """

    transport: Any | None = None
    """Pre-built transport instance.  When *None*, an :class:`HttpTransport`
    is created from *config.upstream_timeout*."""

    before_hooks: list[Callable] = field(default_factory=list)
    """Extra ``before_request`` hooks registered **after** built-in auth."""

    after_hooks: list[Callable] = field(default_factory=list)
    """Extra ``after_request`` hooks registered **after** built-in CORS."""

    extra_routes: list[tuple[str, list[str], Callable]] = field(default_factory=list)
    """Additional routes as ``(path, methods, handler)`` tuples."""

    branding: dict | None = None
    """Admin panel branding dict forwarded to :func:`setup_admin`."""

    custom_head: str | None = None
    """Extra ``<head>`` HTML injected into the admin page."""

    disabled_tabs: list[str] | None = None
    """Admin tabs to hide (e.g. ``["keys"]``)."""

    config_io: Any | None = None
    """Custom :class:`ConfigIO` for admin config persistence."""

    max_body_size: int | None = None
    """Override the default 50 MB max request body size."""

    enable_rate_limiting: bool = True
    """Set to *False* to skip built-in rate-limiting middleware."""

    skip_default_routes: bool = False
    """When *True*, the standard proxy routes are **not** registered.
    Use this when the downstream project provides its own handlers."""

    skip_builtin_auth: bool = False
    """When *True*, the API-key auth hook is **not** registered.
    ``_setup_auth`` still runs (admin needs *internal_token*)."""

    skip_admin_setup: bool = False
    """When *True*, :func:`setup_admin` is **not** called.
    The downstream project is responsible for calling it later
    (e.g. after async initialisation)."""


def _install_cors(app: App, admin_cors_origins: list[str]) -> None:
    """Register CORS after-request hook and OPTIONS preflight handler.

    The preflight is a ``before_request`` hook rather than a catch-all route:
    a catch-all ``/<path>`` that only accepts OPTIONS makes every unknown path
    *exist* for routing, so an ordinary GET for a path no route serves answers
    405 instead of 404.  A hook runs before route matching and leaves the
    method/path verdict to the router.
    """

    def _apply_cors(response: Any, origin: str | None) -> None:
        if admin_cors_origins and origin and origin in admin_cors_origins:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Vary"] = "Origin"
            response.headers["Access-Control-Allow-Methods"] = "*"
            response.headers["Access-Control-Allow-Headers"] = "*"

    @app.after_request
    async def add_cors_headers(request: Any, response: Any) -> Any:
        if _is_admin_path(request.path):
            _apply_cors(response, request.headers.get("origin"))
            if request.path.startswith("/admin/api/"):
                response.headers.setdefault(
                    "Cache-Control", "no-cache, no-store, must-revalidate"
                )
        else:
            response.headers["Access-Control-Allow-Origin"] = "*"
            response.headers["Access-Control-Allow-Methods"] = "*"
            response.headers["Access-Control-Allow-Headers"] = "*"
        return response

    @app.before_request
    async def cors_preflight(request: Any) -> Response | None:
        if request.method != "OPTIONS":
            return None
        resp = Response(body=b"", status_code=204)
        if not _is_admin_path(request.path):
            resp.headers["Access-Control-Allow-Origin"] = "*"
            resp.headers["Access-Control-Allow-Methods"] = "*"
            resp.headers["Access-Control-Allow-Headers"] = "*"
        else:
            _apply_cors(resp, request.headers.get("origin"))
        return resp


async def _apply_model_default(request: Any) -> None:
    """Fill the cached JSON body before routing, only for opted-in endpoints."""
    if request.method != "POST":
        return
    config = request.app.gateway_config
    if request.path in ("/v1/chat/completions", "/chat/completions"):
        default = config.default_chat_model
    elif request.path in ("/v1/embeddings", "/embeddings"):
        default = config.default_embeddings_model
    else:
        return
    if default is None:
        return
    try:
        body = request.json()
    except ValueError:
        return  # The route reports invalid JSON in the client's dialect.
    if isinstance(body, dict) and (
        "model" not in body
        or (request.path.endswith("/embeddings") and body["model"] in (None, ""))
    ):
        body["model"] = default


def _install_request_limits(
    app: App, config: GatewayConfig, ext: GatewayExtensions
) -> None:
    """Set optional model defaults before per-model limiting reads the body."""
    if not ext.skip_default_routes:
        app.before_request(_apply_model_default)
    if ext.enable_rate_limiting:
        _install_rate_limiting(app, config)


def _install_rate_limiting(app: App, config: GatewayConfig) -> None:
    """Set up rate-limiting before/after hooks and attach state to *app*."""
    from ..middleware.ratelimit import (
        RateLimitState,
        create_rate_limit_after_hook,
        create_rate_limit_hook,
    )
    from ..proxy import extract_model

    rate_limit_state = RateLimitState()
    rate_limit_state.rebuild(config)
    app.before_request(create_rate_limit_hook(rate_limit_state, extract_model))
    app.rate_limit_state = rate_limit_state  # type: ignore
    app.after_request(create_rate_limit_after_hook())


def _install_rejection_recording(app: App, config: GatewayConfig) -> None:
    """Log the requests refused before any route handler saw them (#1217).

    Two signals cover the two places that happens: the response signal sees
    every error answered after dispatch began (auth, rate limit, no route), and
    the rejection signal sees the reads the server refused before a request
    existed.
    """

    @app.on_response_started
    async def _record_rejection(request: Any, response: Any) -> None:
        await record_unrecorded_rejection(request, response)

    @app.on_request_rejected
    async def _record_read_rejection(rejection: Any) -> None:
        await record_read_rejection(app, rejection)


def _install_lifecycle_hooks(app: App) -> None:
    """Register httpserver response lifecycle hooks for TTFB and disconnect tracking."""

    @app.on_response_started
    async def _on_response_started(request: Any, response: Any) -> None:
        ctx = request_context_var.get()
        if ctx is None or ctx.request_start is None:
            return
        ttfb_ms = round((time.monotonic() - ctx.request_start) * 1000, 2)
        request.state.ttfb_ms = ttfb_ms
        ctx.timing.ttfb_ms = ttfb_ms

    @app.on_response_completed
    async def _on_response_completed(request: Any, response: Any) -> None:
        ttfb_ms = getattr(request.state, "ttfb_ms", None)
        entry_id = getattr(request.state, "log_entry_id", None)
        ctx = request_context_var.get()
        if ctx is not None and ctx.timing.persisted:
            # The stream's final write already carried it.
            return
        if ttfb_ms is not None and entry_id is not None:
            request_log = getattr(request.app, "request_log", None)
            if request_log is not None:
                await request_log.update_profile(entry_id, {"ttfb_ms": ttfb_ms})

    @app.on_client_disconnect
    async def _on_client_disconnect(request: Any) -> None:
        metrics = getattr(request.app, "metrics", None)
        if metrics is not None:
            metrics.record_disconnect()

        entry_id = getattr(request.state, "log_entry_id", None)
        if entry_id is not None:
            request_log = getattr(request.app, "request_log", None)
            if request_log is not None:
                await request_log.update_profile(
                    entry_id, {"client_disconnected": True}
                )

        ctx = request_context_var.get()
        logger.debug(
            "Client disconnected mid-response: client=%s path=%s request_id=%s",
            ctx.client_ip if ctx else "unknown",
            request.path,
            ctx.request_id if ctx else "unknown",
        )


def _lane_transports(
    ext: GatewayExtensions,
    transport: Any,
    timeout: float | None,
    config: GatewayConfig,
    reuse: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the non-HTTP transports a provider may name.

    ``http`` is deliberately absent: that slot is ``app.transport``, which a
    caller (or a test) may replace after the app is built, and a registry copy
    of it would keep routing to the object it replaced.

    A lane this distribution does not ship comes from an installed extension;
    :func:`transport.registry.build_lane_transports` imports its transport
    module here, once per (extension, transport), for the extensions a shim or
    a configured provider references, so a broken module fails startup rather
    than a request.

    An embedder that supplies its own transport supplies it for every lane
    too: the gateway does not silently start local processes behind its back,
    and no extension code is imported in that case.

    Args:
        ext: The caller's extensions, whose ``transport`` wins when set.
        transport: The transport to use for every lane, when the caller has
            one.
        timeout: The server's own timeout, which an agent turn adopts; ``None``
            leaves a transport on its own default, because a turn has no
            server-side deadline to inherit.
        config: The gateway config, whose providers say which extension
            transports are in use.
        reuse: Existing lane instances to keep instead of starting again.
            A reload passes its current table so an unchanged lane keeps the
            agent processes behind it.
    """
    from ..transport.registry import build_lane_transports

    wanted = {
        (owner, info.transport)
        for info in config.providers.values()
        if (owner := getattr(info, "transport_owner", None))
    }
    transports = build_lane_transports(
        timeout=timeout,
        override=transport if ext.transport is not None else None,
        wanted=wanted,
        reuse=reuse,
    )
    _register_lane_providers(transports, config)
    return transports


def _register_lane_providers(transports: dict[str, Any], config: GatewayConfig) -> None:
    """Tell each lane transport which configured providers it serves.

    A process lane reports its capacity in memory, so it needs each provider's
    caps before that provider's first request.  Registration is additive and
    optional: a transport with no ``register_provider`` ignores it.
    """
    for info in config.providers.values():
        lane = transports.get(info.transport_key)
        register = getattr(lane, "register_provider", None)
        if callable(register):
            register(info)


async def _close_lane_transport(key: str, transport: Any) -> None:
    """Close one lane transport a reload dropped or the server is leaving.

    A transport's ``close`` may be absent, synchronous or asynchronous (an
    extension author decides), so the reload accepts every shape.  The key is
    gone from ``app.transports`` either way: keeping a broken instance in the
    table would serve it with the config that no longer asks for it.
    """
    close = getattr(transport, "close", None)
    if not callable(close):
        return
    try:
        result = close()
        if inspect.isawaitable(result):
            await result
    except Exception:  # noqa: BLE001 - a failed close must not fail the reload
        logger.warning(
            "Lane transport %r did not close cleanly",
            key,
            exc_info=True,
        )


#: A lane a reload drops stays open at least this long before it is closed.
#: A request that resolved the instance just before the swap may still be
#: inside it, and an agent transport's ``close`` ends subprocesses and
#: sessions that a mid-request close would break.
RETIRED_LANE_GRACE_FLOOR_SECONDS = 60.0


def _retired_lanes(app: App) -> dict[int, tuple[str, Any, float]]:
    """The lanes a reload dropped but has not closed yet, by instance id."""
    retired = getattr(app, "_retired_transports", None)
    if retired is None:
        retired = {}
        setattr(app, "_retired_transports", retired)
    return retired


async def _close_due_lanes(app: App) -> None:
    """Close retired lanes once their grace has passed, then stop.

    A second reload may retire more lanes while this task sleeps, so it
    re-reads the table and takes the earliest deadline each turn.
    """
    while True:
        retired = _retired_lanes(app)
        now = time.monotonic()
        for instance_id, (key, transport, deadline) in list(retired.items()):
            if deadline <= now:
                retired.pop(instance_id, None)
                await _close_lane_transport(key, transport)
        if not retired:
            setattr(app, "_retired_close_task", None)
            return
        await asyncio.sleep(
            max(
                0.0,
                min(deadline for _, _, deadline in retired.values()) - time.monotonic(),
            )
        )


def _schedule_retired_close(app: App) -> None:
    """Start the one task that closes retired lanes when their grace ends."""
    task = getattr(app, "_retired_close_task", None)
    if task is not None and not task.done():
        return
    setattr(app, "_retired_close_task", asyncio.create_task(_close_due_lanes(app)))


async def refresh_lane_transports(
    app: App, config: GatewayConfig, *, grace: float | None = None
) -> None:
    """Bring ``app.transports`` in line with a config a hot reload just built.

    The table is built at app creation from the shims and providers then
    configured.  A reload may add a provider whose shim names an extension
    transport, so the table has to follow it; otherwise the request path has
    no lane and used to fall back to HTTP, dialing a placeholder host.

    A lane whose key survives keeps its instance, because an agent transport
    owns subprocesses and sessions that a config edit unrelated to it must not
    interrupt.  A lane the new table no longer contains leaves the table at
    once but is closed only after a grace window (:attr:`grace`, defaulting to
    the upstream timeout, floored at :data:`RETIRED_LANE_GRACE_FLOOR_SECONDS`):
    a request that resolved it just before the swap may still be using it.
    ``app.transport`` itself is never closed here: the HTTP slot is the
    caller's, and an embedder may share it with every lane.

    Args:
        app: The served application.
        config: The config just built from disk, not yet published.
        grace: Override for the retirement window; tests use it to run the
            close without waiting.  ``None`` computes it from the config.
    """
    ext = getattr(app, "gateway_extensions", None)
    if ext is None:
        ext = GatewayExtensions()
    previous = dict(getattr(app, "transports", {}) or {})
    active = getattr(app, "transport", None)
    transports = _lane_transports(
        ext,
        active,
        config.upstream_timeout,
        config,
        reuse=previous,
    )
    setattr(app, "transports", transports)

    if grace is None:
        grace = max(
            RETIRED_LANE_GRACE_FLOOR_SECONDS,
            float(getattr(config, "upstream_timeout", 0) or 0),
        )
    retired = _retired_lanes(app)
    deadline = time.monotonic() + grace
    newly_retired = False
    closed: set[int] = set()
    for key, transport in previous.items():
        if transports.get(key) is transport:
            continue
        if transport is active or id(transport) in closed:
            continue
        closed.add(id(transport))
        if id(transport) not in retired:
            retired[id(transport)] = (key, transport, deadline)
            newly_retired = True
    if newly_retired:
        _schedule_retired_close(app)


async def close_lane_transports(app: App) -> None:
    """Close every lane transport the app holds, once each.

    A lane may share one instance with another key (or with the embedder's
    HTTP slot); that instance is closed once, and the HTTP slot is left to its
    owner.  A lane a reload retired is closed here too, without waiting out
    its grace: the server is leaving, so no new request can resolve it.

    Args:
        app: The served application.
    """
    task = getattr(app, "_retired_close_task", None)
    if task is not None:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception:  # noqa: BLE001 - shutdown must not fail on a close
            logger.warning("retired-lane close task failed", exc_info=True)
        setattr(app, "_retired_close_task", None)

    active = getattr(app, "transport", None)
    closed: set[int] = set()
    retired = _retired_lanes(app)
    lanes = dict(getattr(app, "transports", {}) or {})
    lanes.update({key: lane for key, lane, _deadline in retired.values()})
    for key, lane in lanes.items():
        if lane is active or id(lane) in closed:
            continue
        closed.add(id(lane))
        await _close_lane_transport(key, lane)
    retired.clear()


async def create_app(
    config: GatewayConfig,
    config_path: str | None = None,
    extensions: GatewayExtensions | None = None,
    *,
    shim_source_report: ShimLoadReport | None = None,
    load_shim_sources: bool = True,
) -> App:
    """Create the httpserver application.

    Args:
        config: The parsed gateway config.
        config_path: Path to the config file being served.
        extensions: Optional host hooks.
        shim_source_report: Result of an earlier shim-source application.  The
            CLI passes its report so the sources are not fetched twice; when
            ``None`` and ``config.shims`` is set, the section is applied here so
            programmatic callers that built ``GatewayConfig`` directly still get
            their declared shims.
        load_shim_sources: Set ``False`` to skip the automatic application
            (tests, or callers that already applied the sources themselves).
    """
    from ..surface import check_core_levels

    check_core_levels()
    ext = extensions or GatewayExtensions()

    # A config may switch an extension off.  Core loaded it at import (it
    # cannot know the config yet), so drop its shims and hide its transports
    # before the reload path or the transport table reads them.
    from .extension_state import apply_extension_disable

    apply_extension_disable(config.disabled_extensions)

    if shim_source_report is None and load_shim_sources and config.shims:
        from ..config.settings import configure_extensions
        from ..shims.shim_sources import apply_shim_section

        configure_extensions()

        shim_source_report = apply_shim_section(
            config.shims, config_path, proxy=config.proxy
        )
        # The rebuild re-ran the loader, so the disabled set is applied again.
        apply_extension_disable(config.disabled_extensions)

    # Expose global proxy as env vars so downstream code (e.g. image
    # downloads in converters) can use it without threading config through.
    import os

    if config.proxy:
        os.environ.setdefault("HTTP_PROXY", config.proxy)
        os.environ.setdefault("HTTPS_PROXY", config.proxy)

    from ..transport import HttpTransport

    metadata_store = ProviderMetadataStore()
    transport = (
        ext.transport
        if ext.transport is not None
        else HttpTransport(timeout=config.upstream_timeout)
    )
    transports = _lane_transports(ext, transport, config.upstream_timeout, config)

    app = GatewayApp(
        max_body_size=ext.max_body_size
        if ext.max_body_size is not None
        else config.max_body_size,
        read_timeout=config.read_timeout,
        dispatch_disconnect_on_eof=config.disconnect_on_eof,
    )

    # Expose the shim-source outcome to the admin API, and record the applied
    # signature so the reload path can skip a rebuild when the section is
    # unchanged.  The signature is computed by the loader from the raw
    # section; the reload path hashes the same raw section, so the two are
    # comparable.  ``App`` does not declare these, so set them dynamically.
    # The config the app serves has this one home; a reload replaces it through
    # ``AdminContext.publish_config``.
    setattr(app, "gateway_config", config)
    from ..connectivity import ConnectivityManager

    setattr(app, "connectivity_manager", ConnectivityManager(on_status=logger.info))
    # What the lanes report about their allowance is this app's, and every
    # provider of every config it serves reports to it.
    lane_allowance = LaneAllowanceStore()
    setattr(app, "lane_allowance", lane_allowance)
    bind_lane_allowance(config, lane_allowance)
    setattr(app, "shim_source_report", shim_source_report)
    setattr(app, "shim_source_signature", config.shims_signature)

    # --- Routes ---
    if not ext.skip_default_routes:
        # LLM routes: registered from the model type registry
        _register_llm_routes(app)

        # Non-LLM routes: registered from the model type registry
        _register_non_llm_routes(app, config)

        # Same-dialect batch relay (#1509 B3): Files/Batches, Message
        # Batches, and Gemini batch job management (the create call shares
        # the chat google_generate route and is dispatched from there).
        register_batch_routes(app)

        # Context compaction: an open_responses-family operation with no
        # neutral form, so it is relayed rather than converted (see the module).
        app.route("/v1/responses/compact", methods=["POST"])(route_responses_compact)

        # Anthropic-format token counting: delegated to the target's own
        # counting endpoint, relayed rather than converted (see the module).
        app.route(COUNT_TOKENS_PATH, methods=["POST"])(route_messages_count_tokens)

        # Utility / listing / health routes.  ``/v1/models`` serves both
        # shapes: a Google client (``x-goog-api-key``) gets the Google listing,
        # every other client the OpenAI/Anthropic one (see ``google_versions``).
        app.route("/v1/models", methods=["GET"])(handle_list_models_v1)
        app.route(LISTING_PATH, methods=["GET"])(handle_list_models_google)
        app.route("/health", methods=["GET"])(handle_health)
        app.route("/health/live", methods=["GET"])(handle_health_live)
        app.route("/health/ready", methods=["GET"])(handle_health_ready)

    _install_root_redirect(app, config.root_redirect)

    # --- Resolve data directory (shared by keystore + persistence) ---
    resolved_data_dir = _resolve_data_dir_for_app(config, config_path)

    # --- Request context (earliest hook — before auth and rate limiting) ---
    proxy_policy = ProxyPolicy(config.trusted_proxies)
    app.proxy_policy = proxy_policy  # type: ignore
    app.before_request(setup_request_context(proxy_policy))

    # --- Hop-count loop detection (before auth — no point authenticating a loop) ---
    from ..middleware.hop_limit import create_hop_limit_hook

    app.before_request(create_hop_limit_hook())

    # --- Auth (SQLite keystore + config fallback) ---
    internal_token, keystore, auth_state = await _setup_auth(
        config, config_path, data_dir=resolved_data_dir
    )
    if not ext.skip_builtin_auth:
        app.before_request(create_auth_hook(auth_state))

    # --- Rate Limiting (after auth so api_key_context_var is set) ---
    _install_request_limits(app, config, ext)

    # --- Extension hooks (after built-in auth/rate-limit) ---
    for hook in ext.before_hooks:
        app.before_request(hook)

    _install_cors(app, config.admin_cors_origins)

    for hook in ext.after_hooks:
        app.after_request(hook)

    # --- Extension routes ---
    for path, methods, handler in ext.extra_routes:
        app.route(path, methods=methods)(handler)

    # --- .well-known (always registered, not a proxy route) ---
    @app.route("/.well-known/change-password", methods=["GET"])
    async def well_known_change_password(request: Any) -> Response:
        return Response(
            body=b"", status_code=302, headers={"Location": "/admin#change-password"}
        )

    # --- Stale service worker (not a proxy route) ---
    _install_service_worker_tombstone(app)

    @app.errorhandler(404)
    async def handle_404(request: Any, exc: Any) -> Response:
        resp = JSONResponse({"error": "Not Found"}, status_code=404)
        if not _is_admin_path(request.path):
            apply_cors_headers(resp)
        return resp

    @app.errorhandler(405)
    async def handle_405(request: Any, exc: Any) -> Response:
        resp = JSONResponse({"error": "Method Not Allowed"}, status_code=405)
        if not _is_admin_path(request.path):
            apply_cors_headers(resp)
        return resp

    # --- Admin routes ---
    from ..admin import setup_admin
    from ..admin.routes import register_admin_routes

    register_admin_routes(app)

    # --- App-level state ---
    app.transport = transport  # type: ignore
    # The non-HTTP transports, by the name a provider declares.  ``http``
    # resolves to ``app.transport`` itself, so replacing that attribute (an
    # embedder, a test) moves every HTTP lane with it.  An embedder that
    # supplies its own transport supplies it for every lane too: the gateway
    # does not silently start local processes behind their back.
    app.transports = transports  # type: ignore
    # The caller's extension points; a config reload rebuilds the lane table
    # with the same transport override and config reader the app was built with.
    app.gateway_extensions = ext  # type: ignore
    app.metadata_store = metadata_store  # type: ignore
    app.internal_token = internal_token  # type: ignore
    app.auth_state = auth_state  # type: ignore
    app.keystore = keystore  # type: ignore
    app.admin = GatewayAdminContext(app)  # type: ignore
    bind_catalogue(GatewayCatalogue())

    if not ext.skip_admin_setup:
        await setup_admin(
            app,
            config,
            config_path,
            config_io=ext.config_io,
            disabled_tabs=ext.disabled_tabs,
            custom_head=ext.custom_head,
            branding=ext.branding,
            data_dir=resolved_data_dir,
        )

    # --- Response lifecycle hooks (httpserver 0.5.0+) ---
    _install_lifecycle_hooks(app)
    _install_rejection_recording(app, config)

    # A batch whose submission was cut off by the last shutdown is finished,
    # never resubmitted: the first submit may have reached the upstream.
    from .batch_cross_routes import reconcile_batch_jobs

    await reconcile_batch_jobs(app)

    return app


async def _record_startup_entries(app: Any, host: str, port: int) -> None:
    """Write the load-time validation row, then the startup row.

    The validation ran before this log existed (issue #1386), so its result
    rides on the config and is written here, first: an audit reader sees the
    reason before the boot line.  A quiet load writes only the startup row.

    ``app`` is typed loosely because that is all this reads: ``ops_log`` and
    ``gateway_config``, through ``getattr``, so a test can hand it a stand-in
    instead of a served application.
    """
    ops_log = getattr(app, "ops_log", None)
    if ops_log is None:
        return

    config = getattr(app, "gateway_config", None)
    ctx = OpsContext(ops_log=ops_log)
    await OpsStartupValidation(
        ctx, config.provider_validation_result if config is not None else None
    ).execute()
    await OpsGatewayStartup(ctx, host, port, config).execute()


def _connectivity_refusal(
    config: Any, app: Any, socket: str | None, port: int
) -> str | None:
    """Return why exposure is refused, or ``None`` when it is allowed.

    Args:
        config: The served gateway config.
        app: The built app, whose auth state answers whether the API needs keys.
        socket: Unix socket path, when one is configured.
        port: TCP port the server will bind.

    Returns:
        One sentence for the operator, or ``None`` when exposure is allowed.
    """
    from ..connectivity import exposure_refusal

    auth_state = getattr(app, "auth_state", None)
    has_keys = bool(auth_state is not None and auth_state._has_keys())
    return exposure_refusal(
        admin_password=getattr(config, "admin_password", None),
        open_on_no_keys=bool(getattr(config, "open_on_no_keys", False)),
        has_api_keys=has_keys,
        socket=socket,
        port=port,
    )


def _start_capability_prefetch(app: Any, config: Any) -> asyncio.Task[None] | None:
    """Warm each vendor's measured capabilities from its models listing.

    Routing and enforcement read the process-wide capability cache, so the
    reading starts at boot instead of waiting for a client to call /models.
    """
    if config is None:
        return None
    from ..transport import resolver_for_app
    from .models_capabilities import prefetch_capabilities

    return asyncio.create_task(prefetch_capabilities(config, resolver_for_app(app)))


async def _stop_capability_prefetch(task: asyncio.Task[None] | None) -> None:
    """Cancel an in-flight capability prefetch and wait for it to end."""
    if task is None:
        return
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


async def run_gateway(
    app: App,
    host: str,
    port: int,
    *,
    socket: str | None = None,
    ssl_context: Any | None = None,
) -> None:
    """Start the gateway with lifecycle management."""
    # Expose bind address so admin test tasks can self-call.
    setattr(app, "_bind_host", host)
    setattr(app, "_bind_port", port)
    await _record_startup_entries(app, host, port)

    flush_task = asyncio.create_task(_periodic_flush(app))
    cleanup_task = asyncio.create_task(_periodic_cleanup(app))
    batch_cleanup_task = asyncio.create_task(_periodic_batch_cleanup(app))
    rotation_task = asyncio.create_task(_periodic_token_rotation(app))
    sweep_task = asyncio.create_task(_periodic_sweep(app))

    persistence = getattr(app, "persistence", None)
    if persistence is not None:
        persistence.start_wal_task()
        persistence.start_backup_task()

    logger.info(
        "Periodic cleanup armed (interval=%ds, initial_delay=%ds)",
        _CLEANUP_INTERVAL,
        _CLEANUP_INITIAL_DELAY,
    )

    # Deferred startup: token seeding, counter rebuild, backfills
    from ..maintenance.startup import DeferredStartup

    config = getattr(app, "gateway_config", None)
    deferred = DeferredStartup(config, app) if config else None
    if deferred is not None:
        setattr(app, "deferred_startup", deferred)
        # Expose on config so resolve() can check provider states
        setattr(config, "_deferred_startup", deferred)
        await deferred.start()

    # Start background refresh loops for providers that do NOT mint their own
    # credential (those are handled by DeferredStartup.seed_tokens).
    from ..transport.token_refresh import start_token_refreshers

    capability_task = _start_capability_prefetch(app, config)

    static_providers = {
        name: pinfo
        for name, pinfo in (config.providers.items() if config else {})
        if not pinfo.mints_credential
    }
    refresh_tasks = await start_token_refreshers(static_providers)

    # Background jobs start last, once migrations have run and the services a
    # handler uses exist.  A job interrupted by the previous shutdown is back
    # in the queue by the time the first request arrives.
    jobs = getattr(app, "jobs", None)
    if jobs is not None:
        await jobs.start()

    manager = getattr(app, "connectivity_manager", None)
    if manager is None:
        from ..connectivity import ConnectivityManager

        manager = ConnectivityManager(on_status=logger.info)
        setattr(app, "connectivity_manager", manager)
    scheme = "https" if ssl_context is not None else "http"
    manager.configure(host=host, port=port, scheme=scheme, socket=socket)
    connectivity_config = getattr(config, "connectivity", None)
    if connectivity_config is not None and connectivity_config.enabled:
        refusal = _connectivity_refusal(config, app, socket, port)
        if refusal is not None:
            raise ValueError(refusal)
    try:
        if connectivity_config is not None and connectivity_config.enabled:
            manager.start(connectivity_config)
        await app._serve(host, port, socket=socket, ssl_context=ssl_context)
    finally:
        manager.stop()
        # Stop the worker before anything closes the store: a job in flight
        # releases itself back to the queue, which needs a live connection.
        if jobs is not None:
            await jobs.stop()
        if deferred is not None:
            await deferred.shutdown()
        # Every lane transport owns something outliving a request: an agent
        # subprocess, an adapter, a pool.  Close them all, not only the
        # built-in ``acp``.
        await close_lane_transports(app)
        # Cancel token refresh tasks (both static and deferred-startup ones)
        all_refresh = refresh_tasks + getattr(app, "_token_refresh_tasks", [])
        for task in all_refresh:
            task.cancel()
        await _stop_capability_prefetch(capability_task)
        flush_task.cancel()
        cleanup_task.cancel()
        batch_cleanup_task.cancel()
        rotation_task.cancel()
        sweep_task.cancel()
        for task in all_refresh:
            try:
                await task
            except asyncio.CancelledError:
                pass
        for bg in (
            flush_task,
            cleanup_task,
            batch_cleanup_task,
            rotation_task,
            sweep_task,
        ):
            try:
                await bg
            except asyncio.CancelledError:
                pass
        await _flush_now(app)
        await close_resources(
            transport=app.transport,  # type: ignore
            metadata_store=app.metadata_store,  # type: ignore
        )
