"""Config sections: server, auth, limits, debug, and validation.

Each function reads one section of the document into the config object, or
rejects it — they are grouped here because they all follow that shape.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

from llm_rosetta.api import paths
from llm_rosetta_gateway.transport.defaults import DEFAULT_UPSTREAM_TIMEOUT

from .io import _ENV_VAR_RE
from .prefix_cache import build_prefix_cache, parse_prefix_cache_settings
from .parse import declared_model_type
from .resolve import routing_loop_warnings

if TYPE_CHECKING:
    from .core import GatewayConfig


logger = logging.getLogger("llm-rosetta-gateway")

#: Rate-limit algorithms the config accepts.
_VALID_RL_ALGORITHMS = frozenset({"token_bucket", "sliding_window", "fixed_window"})

#: Cap for ``server.admin_custom_css``.  The text is served inside every admin
#: page, so an unbounded value would bloat each response.
MAX_ADMIN_CUSTOM_CSS = 64 * 1024


def _parse_admin_custom_css(value: Any) -> str:
    """Validate ``server.admin_custom_css``.

    Args:
        value: The configured value, or ``None`` when the key is absent.

    Returns:
        The CSS text with the surrounding whitespace removed; an empty string
        when unset.

    Raises:
        ValueError: If the value is not a string, or exceeds
            :data:`MAX_ADMIN_CUSTOM_CSS`.
    """
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("config: 'server.admin_custom_css' must be a string")
    if len(value) > MAX_ADMIN_CUSTOM_CSS:
        raise ValueError(
            "config: 'server.admin_custom_css' is limited to "
            f"{MAX_ADMIN_CUSTOM_CSS} characters"
        )
    return value.strip()


def resolve_data_dir(configured: str | None, config_path: str | None) -> str:
    """Resolve the gateway's data directory, anchoring relative paths.

    ``server.data_dir`` is written by hand, so it may be relative — and a
    relative path means "beside the config file", not "beside the working
    directory the gateway happened to start in".  With nothing configured the
    default is ``<ROOT>/data`` (:func:`llm_rosetta.paths.data`), whichever
    config file is being served; the ROOT does not follow ``--config``.

    Args:
        configured: The value in ``server.data_dir``, or ``None``.
        config_path: Path of the config document, when the caller has one.
            Without it a relative value is returned as written — the caller
            has no anchor to resolve against.

    Returns:
        An absolute path.
    """
    if configured:
        if config_path and not os.path.isabs(configured):
            return os.path.join(os.path.dirname(config_path), configured)
        return configured
    return str(paths.data())


def resolve_api_keys_db(configured: str | None, config_path: str | None) -> str | None:
    """Resolve ``server.api_keys_db``, anchoring a relative path at the config.

    A relative ``api_keys_db`` means "beside the config file", the same rule
    ``server.data_dir`` follows, so the CLI and the running server open the
    same database regardless of the working directory.

    Args:
        configured: The value in ``server.api_keys_db``, or ``None``.
        config_path: Path of the config document, when the caller has one.

    Returns:
        The path to open, or ``None`` when the field is unset.
    """
    if not configured:
        return None
    if config_path and not os.path.isabs(configured):
        return os.path.join(os.path.dirname(config_path), configured)
    return configured


def configure_extensions() -> str | None:
    """Point core's extensions directory at ``<ROOT>/extensions``.

    This is the one place the gateway chooses where extensions live.  Call it
    once at startup, before the first shim load, so a wheel installed by a
    manifest source and an extension found at start-up are the same directory.
    With ``LLM_ROSETTA_EXTENSIONS_DIR`` set, the operator's directory wins and
    nothing is changed.  ``server.data_dir`` no longer moves extensions: the
    data directory holds databases and lane profiles, extensions are a ROOT
    sibling.

    Returns:
        The extensions directory that was set, or ``None`` when the operator
        named one.
    """
    from llm_rosetta.api import EXTENSIONS_DIR_ENV, configure_extensions_dir

    _prepend_tools_bin()
    if os.environ.get(EXTENSIONS_DIR_ENV):
        # The operator named a directory.  The ``llm-rosetta ext`` commands read
        # the same variable, so installing with them and serving from here meet
        # in one place; the ROOT must not move it.
        return None
    target = str(paths.extensions())
    configure_extensions_dir(target)
    return target


def _prepend_tools_bin() -> None:
    """Put ``<tools>/bin`` first on PATH, once.

    ``ext install-cli`` collects the entry links of every external program
    (``node``, ``claude``, ...) there, and a vendor shim names its command
    without a directory.  The container entrypoints already do this; doing it
    in-process gives a native or binary install the same resolution.
    """
    bin_dir = str(paths.tools() / "bin")
    parts = os.environ.get("PATH", "").split(os.pathsep)
    if bin_dir in parts:
        return
    os.environ["PATH"] = os.pathsep.join([bin_dir, *[p for p in parts if p]])


DEFAULT_MAX_BODY_SIZE = 50_000_000
MIN_MAX_BODY_SIZE = 1_000_000


def _body_size(value: Any, label: str) -> int:
    """Parse the inbound request-body cap, in bytes.

    A value that is not a number is rejected rather than ignored: falling back
    to the default would leave a deployment believing it had raised the cap.
    A number below the floor is clamped — a body smaller than a megabyte does
    not exist in practice, so the value can only be a typo.
    """
    if value is None or value == "":
        return DEFAULT_MAX_BODY_SIZE
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(
            f"config: {label} must be an integer number of bytes, got {value!r}"
        )
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        # ``OverflowError`` is what ``int(float("inf"))`` raises: JSON's
        # ``1e999`` parses to infinity, and it is a non-number here just as a
        # word is — named, not silently defaulted.
        raise ValueError(
            f"config: {label} must be an integer number of bytes, got {value!r}"
        ) from exc
    return max(MIN_MAX_BODY_SIZE, parsed)


def _non_negative_int(value: Any, default: int, label: str) -> int:
    """Parse a session lifetime, rejecting anything below zero."""
    if value is None or value == "":
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"config: {label} must be an integer, got {value!r}") from exc
    if parsed < 0:
        raise ValueError(f"config: {label} must be 0 or greater, got {parsed}")
    return parsed


def _parse_ab_variant(value: Any) -> dict[str, float]:
    """Parse ``admin_session.ab_variant``: ``{name: fraction of new sessions}``.

    Absent or empty means no split — every session gets the default
    variant, the same as today.  A fraction must be in ``(0, 1]`` and the
    fractions must not sum past 1; the remainder, left unstated, is the
    default variant's own share.  ``DEFAULT_VARIANT`` ("stable") is refused
    as a key: it already names what every session outside every configured
    bucket gets, so declaring it as one more bucket could only mean the
    same thing twice.
    """
    from ..middleware.auth import DEFAULT_VARIANT

    if value is None or value == "":
        return {}
    if not isinstance(value, dict):
        raise ValueError(
            "config: admin_session.ab_variant must be a mapping of name to "
            f"fraction, got {value!r}"
        )
    parsed: dict[str, float] = {}
    total = 0.0
    for name, fraction in value.items():
        if not isinstance(name, str) or not name:
            raise ValueError(
                "config: admin_session.ab_variant names must be non-empty "
                f"strings, got {name!r}"
            )
        if name == DEFAULT_VARIANT:
            raise ValueError(
                f"config: admin_session.ab_variant must not declare {DEFAULT_VARIANT!r} "
                "— it already names the default"
            )
        try:
            frac = float(fraction)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"config: admin_session.ab_variant[{name!r}] must be a "
                f"number, got {fraction!r}"
            ) from exc
        if not (0 < frac <= 1):
            raise ValueError(
                f"config: admin_session.ab_variant[{name!r}] must be in "
                f"(0, 1], got {frac}"
            )
        parsed[name] = frac
        total += frac
    if total > 1.0 + 1e-9:
        raise ValueError(
            "config: admin_session.ab_variant fractions must sum to at "
            f"most 1, got {total}"
        )
    return parsed


def _parse_extension_install(value: Any) -> bool:
    """Parse ``server.extension_install``; only a boolean is accepted.

    A string such as ``"false"`` is truthy, so it would leave installs on while
    the operator meant them off.
    """
    if not isinstance(value, bool):
        raise ValueError(
            f"config: server.extension_install must be true or false, got {value!r}"
        )
    return value


def _optional_model(server: dict[str, Any], field: str) -> str | None:
    value = server.get(field)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"server.{field} must be a non-empty model name")
    return value


def apply_server_settings(config: GatewayConfig, _server: dict[str, Any]) -> None:
    """Parse server section: host, port, proxy, timeouts, CORS, etc."""
    config.host = _server.get("host", "0.0.0.0")
    config.port = _server.get("port", 8765)
    config.proxy = _server.get("proxy")
    config.socket = _server.get("socket")
    config.credential_visible = _server.get("credential_visible", False)
    config.admin_custom_css = _parse_admin_custom_css(_server.get("admin_custom_css"))
    # Force off when admin panel has no password protection
    if not _server.get("admin_password"):
        config.credential_visible = False

    # When no API keys are configured, ``open_on_no_keys`` decides whether
    # the standalone gateway serves /v1/* anonymously (True) or rejects
    # every request with 403 (False).  Defaults to False (secure by
    # default).  Set to True for trusted, localhost-only deployments.
    config.open_on_no_keys = bool(_server.get("open_on_no_keys", False))
    config.default_chat_model = _optional_model(_server, "default_chat_model")
    config.default_embeddings_model = _optional_model(
        _server, "default_embeddings_model"
    )

    # When a model has providers in multiple API formats, prefer the
    # one matching the client's format to avoid unnecessary cross-format
    # conversion.  The preference is tiered and relative to an anchor
    # provider, and lives in the selection chain as a stage.  Off by
    # default: enabling changes which upstream a multi-format model
    # reaches.
    config.prefer_same_format = bool(_server.get("prefer_same_format", False))

    # Whether the admin API may install or update an extension.  On by
    # default: that is what every earlier release did.  ``false`` refuses the
    # install-cli and update endpoints; listing, removal and the update check
    # keep working.
    config.extension_install = _parse_extension_install(
        _server.get("extension_install", True)
    )

    # The conversion prefix cache (#1274 S3): off unless enabled.  It reuses
    # the part of a long Messages history a session already converted; the
    # object holds ``enabled``, ``max_bytes`` and ``idle_ttl`` (seconds).
    config.prefix_cache_settings = parse_prefix_cache_settings(
        _server.get("prefix_cache")
    )
    config.prefix_cache = build_prefix_cache(config.prefix_cache_settings)

    # The proxies whose forwarding headers are believed; empty trusts none and
    # the client is the TCP peer.
    from ..middleware.request_context import TrustedProxies

    config.trusted_proxies = TrustedProxies.parse(_server.get("trusted_proxies"))

    config.admin_password = _server.get("admin_password")
    if config.admin_password and _ENV_VAR_RE.search(config.admin_password):
        raise ValueError(
            "config: admin_password contains an unresolved ${...} placeholder. "
            "Set the environment variable or use a literal password."
        )

    # Admin session lifetimes.  ``idle_minutes: 0`` never signs a session out
    # for inactivity; ``remember_days: 0`` removes "stay signed in" from the
    # login page and makes every session a browser-session cookie.
    from ..middleware.auth import (
        DEFAULT_SESSION_IDLE_MINUTES,
        DEFAULT_SESSION_REMEMBER_DAYS,
    )

    session = _server.get("admin_session") or {}
    config.admin_session_idle_minutes = _non_negative_int(
        session.get("idle_minutes"),
        DEFAULT_SESSION_IDLE_MINUTES,
        "session idle_minutes",
    )
    config.admin_session_remember_days = _non_negative_int(
        session.get("remember_days"),
        DEFAULT_SESSION_REMEMBER_DAYS,
        "session remember_days",
    )
    # A/B split for the same-origin frontend variants: assigned once, at
    # login, server-side — see middleware.auth.AuthState.create_session.
    config.admin_ab_variant = _parse_ab_variant(session.get("ab_variant"))

    # CORS allow-list for /admin/* endpoints.
    # Default [] means same-origin only (no Access-Control-Allow-Origin).
    config.admin_cors_origins = _server.get("admin_cors_origins", []) or []

    # Optional root redirect: GET / returns 307 to the given path.
    config.root_redirect = _server.get("root_redirect")
    # The console's update probe asks PyPI for the newest release so the
    # panel can offer it.  Off means no outbound request and no bubble.
    # Only a literal ``true`` enables either switch: a quoted string in a
    # hand-written file must not turn an outbound check -- or a pip run that
    # replaces the running code -- on by accident.
    config.update_check = _server.get("update_check", True) is True
    config.self_update = _server.get("self_update", True) is True
    # Read-side EOF also occurs when a client legally half-closes its request
    # side but still reads the response.  It is not proof of abandonment, so
    # this is opt-in for hosts whose clients never half-close.
    config.disconnect_on_eof = _server.get("disconnect_on_eof", False) is True

    # upstream_timeout: entire upstream HTTP lifecycle (connect + headers
    # + per-chunk streaming reads).  read_timeout: how long the inbound
    # httpserver waits for the client to send a complete request.
    config.upstream_timeout = max(
        1.0, float(_server.get("upstream_timeout", DEFAULT_UPSTREAM_TIMEOUT))
    )
    config.read_timeout = max(1.0, float(_server.get("read_timeout", 300.0)))

    # The largest request body the inbound server accepts, in bytes.  50 MB is
    # the cap the gateway has always enforced, so leaving the key out changes
    # nothing; the floor keeps a typo from turning every real request into a
    # ``413``.
    config.max_body_size = _body_size(
        _server.get("max_body_size"), "server max_body_size"
    )

    # Request-log retention knobs (consumed by setup_admin).
    config.request_log = _server.get("request_log", {}) or {}
    config.ops_log = _server.get("ops_log", {}) or {}
    # Resolved here rather than at the point of use: a provider that mints its
    # own credential needs its record directory while the config is being
    # built, and the persistence layer needs the same answer later.
    config.data_dir = resolve_data_dir(_server.get("data_dir"), config.config_path)

    # TLS termination: paths to PEM cert/key files.
    config.tls_cert = _server.get("tls_cert")
    config.tls_key = _server.get("tls_key")
    if bool(config.tls_cert) != bool(config.tls_key):
        raise ValueError(
            "config: tls_cert and tls_key must both be set or both be omitted"
        )


def apply_auth_settings(config: GatewayConfig, _server: dict[str, Any]) -> None:
    """Parse API key storage settings from the server section."""
    # Custom SQLite DB path for API key storage (default: alongside config)
    config.api_keys_db = _server.get("api_keys_db")


def apply_circuit_breaker_settings(
    config: GatewayConfig, _server: dict[str, Any]
) -> None:
    """Parse circuit breaker settings from the server section.

    Supports global defaults under ``server.circuit_breaker`` and
    per-provider overrides under each provider's ``circuit_breaker``
    sub-object.  The circuit breaker is disabled by default.
    """
    from ..middleware.circuit_breaker import (
        CircuitBreakerConfig,
        CircuitBreakerRegistry,
    )

    cb = _server.get("circuit_breaker", {}) or {}
    default_cfg = CircuitBreakerConfig(
        enabled=bool(cb.get("enabled", False)),
        error_threshold=int(cb.get("error_threshold", 5)),
        cooldown_seconds=float(cb.get("cooldown_seconds", 30.0)),
        half_open_max_probes=int(cb.get("half_open_max_probes", 1)),
    )
    config.circuit_breaker_registry = CircuitBreakerRegistry(default_cfg)

    # Per-provider overrides
    for pname, pcfg in config._raw_providers.items():
        if not isinstance(pcfg, dict):
            continue
        pcb = pcfg.get("circuit_breaker")
        if not isinstance(pcb, dict):
            continue
        override = CircuitBreakerConfig(
            enabled=bool(pcb.get("enabled", default_cfg.enabled)),
            error_threshold=int(
                pcb.get("error_threshold", default_cfg.error_threshold)
            ),
            cooldown_seconds=float(
                pcb.get("cooldown_seconds", default_cfg.cooldown_seconds)
            ),
            half_open_max_probes=int(
                pcb.get("half_open_max_probes", default_cfg.half_open_max_probes)
            ),
        )
        config.circuit_breaker_registry.set_override(pname, override)


def apply_rate_limit_settings(config: GatewayConfig, _server: dict[str, Any]) -> None:
    """Parse rate limiting settings from the server section."""
    rl = _server.get("rate_limit", {}) or {}
    config.rate_limit_enabled = bool(rl.get("enabled", False))
    algorithm = rl.get("algorithm", "sliding_window")
    if algorithm not in config._VALID_RL_ALGORITHMS:
        logger.warning(
            "config: invalid rate_limit algorithm %r, falling back to 'sliding_window'",
            algorithm,
        )
        algorithm = "sliding_window"
    config.rate_limit_algorithm = algorithm
    config.rate_limit_global = rl.get("global")
    config.rate_limit_per_ip = rl.get("per_ip")
    config.rate_limit_per_key = rl.get("per_key")
    config.rate_limit_per_model = rl.get("per_model")
    config.rate_limit_exclude = rl.get("exclude_paths", ["/health", "/admin"])
    if "trust_proxy" in rl:
        raise ValueError(
            "config: rate_limit.trust_proxy was removed; list the proxies in "
            "front of the gateway as CIDRs in server.trusted_proxies instead"
        )


def apply_mcp_settings(config: GatewayConfig, _mcp: Any) -> None:
    """Parse the top-level ``mcp`` section into ``config.mcp_fetch_policy``.

    ``mcp.exec`` bounds the tool calls the gateway runs for a request (steps,
    time, result sizes, calls, concurrency); see ``ExecPolicy``.

    ``mcp.fetch.allow_hosts`` is operator-only: it lists the hosts and
    networks exempt from the public-address rule when the gateway fetches
    ``tools/list`` from an MCP URL a client supplied.  It is read here and
    nowhere else, never from a request, a provider entry or a tool
    declaration.  A client-supplied URL is fetched without a proxy, so a
    deployment whose only route out is a mandatory egress proxy cannot fetch
    one; the fetch then fails closed and the error says so.

    Args:
        config: The config being built.
        _mcp: The ``mcp`` object, or ``None`` when the key is absent.

    Raises:
        ValueError: If the section is malformed.
    """
    from ..transport.mcp_exec import ExecPolicy
    from ..transport.mcp_fetch import FetchPolicy

    config.mcp_fetch_policy = FetchPolicy.from_config(_mcp)
    config.mcp_exec_policy = ExecPolicy.from_config(
        _mcp.get("exec") if isinstance(_mcp, dict) else None
    )


#: Defaults for the tool-search bridge.  Off by default: a request whose
#: client dialect declares tool search is served only where the upstream
#: renders the construct natively, and everything else keeps the drop/report
#: path.  On is an explicit operator choice.
TOOL_SEARCH_BRIDGE_DEFAULT = False
TOOL_SEARCH_TOP_K_DEFAULT = 10
TOOL_SEARCH_MIN_RELATIVE_SCORE_DEFAULT = 0.3


def apply_tool_search_settings(config: GatewayConfig, section: Any) -> None:
    """Parse the top-level ``tool_search`` section.

    ``bridge`` switches on the synthetic search the gateway runs itself when a
    client declared tool search and the upstream cannot render it.  ``top_k``
    and ``min_relative_score`` bound that search; the score is relative to the
    best hit, as the vendored component returns raw BM25 scores.

    Args:
        config: The config being built.
        section: The ``tool_search`` object, or ``None`` when the key is absent.

    Raises:
        ValueError: If the section is malformed.
    """
    bridge = TOOL_SEARCH_BRIDGE_DEFAULT
    top_k = TOOL_SEARCH_TOP_K_DEFAULT
    floor = TOOL_SEARCH_MIN_RELATIVE_SCORE_DEFAULT
    if section is not None:
        if not isinstance(section, dict):
            raise ValueError("config: tool_search must be an object")
        value = section.get("bridge", bridge)
        if not isinstance(value, bool):
            raise ValueError("config: tool_search.bridge must be true or false")
        bridge = value
        value = section.get("top_k", top_k)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("config: tool_search.top_k must be a positive integer")
        top_k = value
        value = section.get("min_relative_score", floor)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 <= value <= 1
        ):
            raise ValueError(
                "config: tool_search.min_relative_score must be between 0 and 1"
            )
        floor = float(value)
    config.tool_search_bridge = bridge
    config.tool_search_top_k = top_k
    config.tool_search_min_relative_score = floor


def parse_disabled_extensions(section: Any) -> tuple[str, ...]:
    """Read the extension ids the top-level ``extensions.disabled`` switches off.

    The record is a config declaration, like ``shims.disabled``: it survives a
    restart with the document, and the admin writes it through the same lock
    and reload as every other section.  ``extensions.sources`` and
    ``extensions.install`` share the section but are parsed by the shim-source
    loader; they are accepted and shape-checked here so a write that keeps the
    disabled record cannot refuse its siblings.

    Args:
        section: The ``extensions`` object, or ``None`` when the key is absent.

    Returns:
        The ids in declaration order, duplicates dropped.

    Raises:
        ValueError: If the section is not an object, a sibling field is not an
            array, or a disabled id is not a non-empty string.
    """
    if section is None:
        return ()
    if not isinstance(section, dict):
        raise ValueError(f"config: extensions must be an object, got {section!r}")
    unknown = set(section) - {"disabled", "sources", "install"}
    if unknown:
        raise ValueError(
            f"config: extensions has unknown key(s): {', '.join(sorted(unknown))}"
        )
    for key in ("sources", "install"):
        value = section.get(key)
        if value is not None and not isinstance(value, list):
            raise ValueError(f"config: extensions.{key} must be an array")
    ids = section.get("disabled", [])
    if not isinstance(ids, list) or not all(
        isinstance(item, str) and item.strip() for item in ids
    ):
        raise ValueError("config: extensions.disabled must be a list of extension ids")
    return tuple(dict.fromkeys(item.strip() for item in ids))


def apply_extensions_settings(config: GatewayConfig, section: Any) -> None:
    """Parse the top-level ``extensions`` section.

    Args:
        config: The config being built.
        section: The ``extensions`` object, or ``None`` when it is absent.

    Raises:
        ValueError: If the section is malformed.
    """
    config.disabled_extensions = parse_disabled_extensions(section)


def apply_routing_settings(config: GatewayConfig, _routing: Any) -> None:
    """Parse the top-level ``routing`` section.

    This is the default every model routes under.  A model-level ``routing``
    block overrides it field by field; both are read through the same parsers,
    so a value the panel accepts is a value the router can honour.

    Args:
        config: The config being built.
        _routing: The ``routing`` object, or ``None`` when the key is absent.

    Raises:
        ValueError: If the section or one of its blocks is malformed.
    """
    from ..quota.rate_limit import RateLimitPolicy

    if _routing is None:
        _routing = {}
    if not isinstance(_routing, dict):
        raise ValueError(f"config: routing must be an object, got {_routing!r}")
    unknown = set(_routing) - {"rate_limit"}
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"config: routing has unknown key(s): {names}")
    config.routing_rate_limit = RateLimitPolicy.from_config(_routing.get("rate_limit"))


def apply_debug_settings(config: GatewayConfig, _debug: dict[str, Any]) -> None:
    """Parse debug/logging settings with env-var overrides.

    Env vars ``LLM_ROSETTA_VERBOSE``, ``LLM_ROSETTA_LOG_BODIES``,
    and ``LLM_ROSETTA_LOG_FORMAT`` override their config counterparts.
    """
    config.verbose = _debug.get("verbose", False) or os.environ.get(
        "LLM_ROSETTA_VERBOSE", ""
    ).lower() in ("1", "true", "yes")
    config.log_bodies = _debug.get("log_bodies", False) or os.environ.get(
        "LLM_ROSETTA_LOG_BODIES", ""
    ).lower() in ("1", "true", "yes")
    config.error_dumps_enabled = _debug.get("error_dumps", True)

    # Log format: "text" (colourised, default for TTY), "json" (structured
    # one-line JSON, default for non-TTY), or "auto" (detect from stderr
    # TTY status).  Env var LLM_ROSETTA_LOG_FORMAT overrides config.
    _env_log_format = os.environ.get("LLM_ROSETTA_LOG_FORMAT", "").strip().lower()
    _cfg_log_format = _debug.get("log_format", "auto")
    raw_log_format = _env_log_format or _cfg_log_format
    if raw_log_format not in ("json", "text", "auto"):
        logger.warning(
            "config: invalid log_format %r, falling back to 'auto'",
            raw_log_format,
        )
        raw_log_format = "auto"
    config.log_format = raw_log_format  # resolved later by setup_logging


def validate(config: GatewayConfig, raw_models: dict[str, Any]) -> None:
    if not config._raw_providers:
        logger.warning("config: no enabled providers — all providers may be disabled")
        return
    if not config.models:
        logger.warning(
            "config: no routable models — models may reference disabled providers"
        )
        return
    for model, route in config.models.items():
        entry = raw_models.get(model)
        # Typed models are moved out of the LLM pool later; an embedding
        # model legitimately points at an embedding provider.  The type may
        # be declared explicitly or, on a legacy entry, only as a capability.
        declared_type = declared_model_type(entry, f"models.{model}")
        for pname in route.provider_names:
            if pname not in config._raw_providers:
                raise ValueError(
                    f"config: model '{model}' references unknown provider '{pname}'"
                )
            if declared_type != "llm":
                continue
            identity = config.provider_identities.get(pname)
            if identity is not None and identity.model_type != "llm":
                raise ValueError(
                    f"config: model '{model}' is an LLM model but provider "
                    f"'{pname}' serves {identity.model_type} "
                    f"({identity.format})"
                )

    # Warn about potential routing loops.
    for warning in routing_loop_warnings(config):
        logger.warning("config: %s", warning)


def parse_custom_tools_overrides(
    raw_providers: dict[str, dict[str, str]],
) -> dict[str, bool]:
    """Extract per-provider supports_custom_tools overrides."""
    result: dict[str, bool] = {}
    for pname, pcfg in raw_providers.items():
        if isinstance(pcfg, dict) and "supports_custom_tools" in pcfg:
            result[pname] = bool(pcfg["supports_custom_tools"])
    return result


def parse_hoist_system_overrides(
    raw_providers: dict[str, dict[str, str]],
) -> dict[str, bool]:
    """Extract per-provider hoist_system_messages overrides."""
    result: dict[str, bool] = {}
    for pname, pcfg in raw_providers.items():
        if isinstance(pcfg, dict) and "hoist_system_messages" in pcfg:
            result[pname] = bool(pcfg["hoist_system_messages"])
    return result


def parse_allow_permission_widening(
    raw_providers: dict[str, dict[str, str]],
) -> dict[str, bool]:
    """Extract per-provider allow_permission_widening settings."""
    result: dict[str, bool] = {}
    for pname, pcfg in raw_providers.items():
        if isinstance(pcfg, dict) and "allow_permission_widening" in pcfg:
            result[pname] = bool(pcfg["allow_permission_widening"])
    return result


def parse_preflight_token_count_overrides(
    raw_providers: dict[str, dict[str, str]],
) -> dict[str, bool]:
    """Extract per-provider preflight_token_count overrides."""
    result: dict[str, bool] = {}
    for pname, pcfg in raw_providers.items():
        if isinstance(pcfg, dict) and "preflight_token_count" in pcfg:
            result[pname] = bool(pcfg["preflight_token_count"])
    return result


def parse_key_affinity_overrides(
    raw_providers: dict[str, dict[str, str]],
) -> dict[str, bool]:
    """Extract per-provider key_affinity overrides."""
    result: dict[str, bool] = {}
    for pname, pcfg in raw_providers.items():
        if isinstance(pcfg, dict) and "key_affinity" in pcfg:
            result[pname] = bool(pcfg["key_affinity"])
    return result


def parse_max_tool_description_length_overrides(
    raw_providers: dict[str, dict[str, str]],
) -> dict[str, int]:
    """Extract per-provider max_tool_description_length overrides."""
    result: dict[str, int] = {}
    for pname, pcfg in raw_providers.items():
        if isinstance(pcfg, dict) and "max_tool_description_length" in pcfg:
            val = pcfg["max_tool_description_length"]
            if val is not None:
                result[pname] = int(val)
    return result


def apply_connectivity_settings(config: GatewayConfig, section: Any) -> None:
    """Parse the top-level ``connectivity`` section.

    Args:
        config: The config being built.
        section: The raw ``connectivity`` mapping, or ``None`` when absent.

    Raises:
        ValueError: If the section is malformed.
    """
    from ..connectivity.settings import parse_connectivity_section

    config.connectivity = parse_connectivity_section(section)
