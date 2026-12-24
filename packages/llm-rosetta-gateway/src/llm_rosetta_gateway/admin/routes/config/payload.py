"""The config payload: the document the admin panel reads and writes."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any, cast

from llm_rosetta_gateway._vendor.httpserver import JSONResponse, Response
from llm_rosetta.api import (
    get_shim,
    list_shims,
    match_model_reasoning,
    reasoning_capability,
    spec_for,
)

from ....admin_api import RetiredNameError, admin_context, catalogue
from .._shared import (
    _TOKEN_COMMAND_MARKER,
    _expand_env,
    _get_config_io,
    _get_config_path,
    _mask_api_key,
    _mask_proxy_url,
    _sanitize_server_section,
    declared_fields,
)

from .shims import _shim_status_payload

if TYPE_CHECKING:
    from ....admin_api import GatewayConfig

logger = logging.getLogger("llm-rosetta-gateway")

#: Provider groups are still an internal development feature: the panel and
#: its config payload stay hidden for ordinary deployments until the feature is
#: ready.  Set this variable to run the feature locally (e.g. during
#: development); the config loader itself keeps reading ``provider_groups``.
_PROVIDER_GROUPS_DEV_ENV = "LLM_ROSETTA_DEV_PROVIDER_GROUPS"


def provider_groups_enabled() -> bool:
    """Whether the in-development provider-group UI/API is exposed."""
    return os.environ.get(_PROVIDER_GROUPS_DEV_ENV, "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _provider_groups_public_payload(gateway_config: Any) -> dict[str, Any]:
    """The provider-group payload only when the development gate is on."""
    if not provider_groups_enabled():
        return {}
    return _provider_groups_payload(gateway_config)


def _base_formats_payload() -> list[dict[str, Any]]:
    """Payload for the base-format options in the provider-type picker.

    The set of formats follows ``BASE_FORMATS`` (next to ``_PROVIDER_REGISTRY``)
    so a new base type is added in one place.  ``supports_custom_tools`` carries
    the format's own default so a bare format matches its vendor shim instead of
    silently dropping the toggle.
    ``placeholder_base_url`` / ``placeholder_api_key_env`` carry a vendor
    suggestion for the input's ``placeholder`` attribute only: a bare base
    format is vendor-neutral, so these are hints, never pre-filled values or
    runtime fallbacks.
    ``hoist_system_messages`` is not carried: every format defaults it to true
    (the JS reads ``!== false``), so there is nothing to override.
    ``requires_system_hoist`` carries the format-level fact that its wire has
    no inline system role, so the panel locks the hoist switch on.
    """
    out: list[dict[str, Any]] = []
    for name in catalogue().base_formats():
        hints = catalogue().base_type_hints(name)
        out.append(
            {
                "name": name,
                "placeholder_base_url": hints.get("base_url", ""),
                "placeholder_api_key_env": hints.get("api_key_env", ""),
                "supports_custom_tools": catalogue().default_supports_custom_tools(
                    name
                ),
                "requires_system_hoist": _requires_system_hoist("llm", name),
            }
        )
    return out


def _requires_system_hoist(model_type: str, fmt: str | None) -> bool:
    """Whether hoisting is the only representation this wire accepts.

    Reads the format catalog: the fact belongs to the format, not to a
    vendor shim, so a bare base format and every vendor shim for it answer
    the same way.
    """
    spec = spec_for(model_type, fmt) if fmt else None
    return bool(spec and spec.requires_system_hoist)


def _get_model_type_metadata() -> list[dict[str, Any]]:
    """Return metadata for all registered model types.

    Exposed via ``/admin/api/config`` so the admin UI can render type
    badges, seg-control options, and filters from server-provided data
    instead of hardcoding type names.
    """
    return [
        {
            "name": desc.name,
            "formats": desc.formats,
            "supports_streaming": desc.supports_streaming,
            "badge_class": desc.badge_class,
            "routes": [{"path": r.path, "methods": r.methods} for r in desc.routes],
            "config_format_key": desc.config_format_key,
            "config_path_key": desc.config_path_key,
            "config_shim_key": desc.config_shim_key,
            "default_format": desc.formats[0] if desc.formats else None,
            "default_path": desc.default_path,
            "default_paths": dict(desc.default_paths),
            "icon_svg": desc.icon_svg,
            "color": desc.color,
            "is_llm": desc.is_llm,
        }
        for desc in catalogue().model_types()
    ]


def _get_gateway_config(request: Any) -> GatewayConfig | None:
    """Return the live GatewayConfig from the app or module."""
    return admin_context(request).served_config()


def _get_version() -> str:
    """Return the gateway package version (the panel's own)."""
    try:
        return catalogue().gateway_version()
    except Exception:
        return "unknown"


def _get_core_version() -> str:
    """Return the conversion core's version, which the gateway depends on."""
    try:
        from llm_rosetta.api import __version__

        return __version__
    except Exception:
        return "unknown"


def _resolve_model_reasoning(
    model_name: str,
    entry: dict[str, Any],
    raw_models: dict[str, Any],
    providers: dict[str, Any],
) -> dict[str, Any]:
    """Resolve the effective reasoning config for a model.

    Resolution priority:
    1. config.jsonc model-level ``reasoning_override``
    2. Shim ``model_reasoning`` (exact upstream ID, then glob patterns)
    3. Shim provider-level ``reasoning``

    Returns a dict with ``source`` indicating where the config came from,
    plus the effective field values.
    """
    provider_name = entry.get("provider", "")
    provider_cfg = providers.get(provider_name, {})
    shim_name = provider_cfg.get("type") or provider_name
    upstream = entry.get("upstream_model") or model_name

    shim = get_shim(shim_name)
    if not shim or not shim.reasoning:
        return {"source": "none"}

    cap = shim.reasoning
    source = "provider"
    override = match_model_reasoning(shim, upstream)
    if override is not None:
        cap = override
        source = "model_override"

    # Check config-level override
    raw_model = raw_models.get(model_name, {})
    config_override = (
        raw_model.get("reasoning_override") if isinstance(raw_model, dict) else None
    )
    if config_override:
        source = "config"
        # Report what the request will use, not the shim's default: the override
        # is merged at request time, so an unmerged display would show a value
        # the gateway is not going to use.
        cap = reasoning_capability(shim, upstream, config_override) or cap

    return {
        "source": source,
        "thinking_modes": cap.thinking_modes,
        "effort_field": cap.effort_field,
        "effort_range": list(cap.effort_range) if cap.effort_range else None,
        "budget_ratio": cap.budget_ratio,
        "visibility_modes": cap.visibility_modes,
        "replay_missing": cap.replay_missing,
        "unsigned_blocks": cap.unsigned_blocks,
        "config_override": config_override,
    }


def _normalize_model_entry(value: Any, name: str | None = None) -> dict[str, Any]:
    """Normalize a single model config value to a dict for the admin UI.

    Args:
        value: The entry itself.
        name: The entry's key in the ``models`` section; a retired type
            spelling is then reported at ``models.<name>``.

    Raises:
        RetiredNameError: If the entry spells its type with a retired name;
            ``where`` holds the JSON path of the offending value.
    """
    if isinstance(value, str):
        return {
            "provider": value,
            "capabilities": ["text"],
            "type": "llm",
            "failover_on_error": True,
        }
    entry: dict[str, Any] = {
        "capabilities": value.get("capabilities", ["text"]),
    }
    if "providers" in value:
        entry["providers"] = value["providers"]
        if "strategy" in value:
            entry["strategy"] = value["strategy"]
        # For backward compat, set "provider" to the first entry
        first = value["providers"][0] if value["providers"] else ""
        entry["provider"] = first if isinstance(first, str) else first.get("name", "")
    else:
        entry["provider"] = value.get("provider", "")
    # The derived type, not only an explicit one: the console reads this field
    # and nothing else, so the panel and the pools cannot apply different
    # rules to a legacy capability-only entry.
    entry["type"] = catalogue().declared_model_type(
        value, f"models.{name}" if name is not None else None
    )
    # ``upstream_model`` is the lane's own once the entry lists ``providers[]``;
    # the entry-level one is the resolver's fallback for a lane that declares
    # none.  It is reported under its own key — read-only in the panel, never
    # re-posted by the editor — so the operator can see the value that is in
    # effect and delete it explicitly.
    if "providers" in value:
        if value.get("upstream_model"):
            entry["upstream_model_fallback"] = value["upstream_model"]
        echo_keys = (
            "reasoning_override",
            "flatten_system",
            "url_template",
            "stream_url_template",
        )
    else:
        echo_keys = (
            "upstream_model",
            "reasoning_override",
            "flatten_system",
            "url_template",
            "stream_url_template",
        )
    for key in echo_keys:
        if value.get(key):
            entry[key] = value[key]
    # Transform overrides keep a falsy written value (`false`, `0`): the
    # editor needs the difference between "explicitly off" and "inherit".
    for key in (
        "timeout",
        "max_tool_description_length",
        "supports_custom_tools",
        "hoist_system_messages",
        "preflight_token_count",
        "flatten_system",
    ):
        if key in value and key not in entry:
            entry[key] = value[key]
    # On is the default, so the editor gets the effective value rather than
    # inferring it from the key's absence.
    entry["failover_on_error"] = not (
        value.get("failover_on_error") is False
        or value.get("failover_on_quota") is False
    )
    if value.get("enabled") is not None:
        entry["enabled"] = value["enabled"]
    return entry


def _merge_typed_models(raw: dict[str, Any], models: dict[str, Any]) -> None:
    """Merge embeddings/rerank/decision models into the main models dict."""
    for model_type in ("embeddings", "rerank", "decisions"):
        section = raw.get(f"{model_type}_models")
        for model_name, provider_name in (section or {}).items():
            if model_name not in models:
                prov = (
                    provider_name
                    if isinstance(provider_name, str)
                    else provider_name.get("provider", "")
                )
                models[model_name] = {
                    "provider": prov,
                    "type": model_type,
                    "capabilities": [model_type],
                }


def _mask_endpoint_markers(endpoints: Any) -> dict[str, dict[str, str]]:
    """Sanitise per-endpoint degradation markers, keyed by model type.

    Same contract as the whole-provider marker: the reason and the category
    are configuration text and travel to the panel, nothing else does.
    """
    if not isinstance(endpoints, dict):
        return {}
    return {
        str(type_name): {
            key: str(marker[key])
            for key in ("reason", "category")
            if marker.get(key) is not None
        }
        for type_name, marker in endpoints.items()
        if isinstance(marker, dict)
    }


def _with_live_endpoint_markers(
    masked: dict[str, Any], name: str, gateway_config: Any
) -> None:
    """Overlay the endpoint markers the running parse recorded (#1106).

    ``config/typed.py`` writes ``_auto_disabled_endpoints`` onto the caller's
    provider mapping while the config is parsed; this payload reads the
    *document on disk*, so a degraded endpoint would never reach the panel.
    The whole-provider marker does not have that problem because the
    validation step persists it — this one is deliberately not persisted (a
    parse runs on every load, and a stale marker on disk would outlive the
    shim being fixed), so it is merged in from the live config instead.
    """
    if gateway_config is None:
        return
    live_providers = getattr(gateway_config, "raw_providers", None)
    if not isinstance(live_providers, dict):
        return
    live = live_providers.get(name)
    if not isinstance(live, dict):
        return
    markers = _mask_endpoint_markers(live.get("_auto_disabled_endpoints"))
    if markers:
        masked["_auto_disabled_endpoints"] = markers


def _normalise_endpoint_flags(masked: dict[str, Any]) -> None:
    """Spell every type-derived endpoint setting the way the panel reads it.

    The panel reads an endpoint's settings from its face block
    (``embeddings: {shim, format, path, enabled}``); this folds the flat
    ``embeddings_*`` keys into it, for the payload only.  The pre-rename
    ``embedding_*`` keys are not read any more: the loader rejects them with
    the key that replaces each and the ``llm-rosetta gateway migrate`` command.
    """
    for desc in catalogue().model_types():
        if desc.is_llm:
            continue
        _normalise_face_block(masked, desc)


def _normalise_face_block(masked: dict[str, Any], desc: Any) -> None:
    """Give the endpoint its face block when the file still spells it flat.

    The panel reads an endpoint's settings from ``<type>: {shim, format, path,
    enabled, base_url}`` (``config/typed.py::face_value``), and a config written
    before that block existed carries the flat ``<type>_shim`` keys instead.
    Folding them here — at read time, for the payload only — keeps the browser
    to one spelling, and keeps the migration and the read-side fallback from
    being the only two things that know both.

    The block is written only when the entry has no block of its own: an entry
    that already nests is the operator's own document, and a save from the
    panel writes it back unchanged.
    """
    if isinstance(masked.get(desc.name), dict):
        return
    block: dict[str, Any] = {}
    for field, canonical in (
        ("shim", desc.config_shim_key),
        ("format", desc.config_format_key),
        ("path", desc.config_path_key),
        ("enabled", f"{desc.name}_enabled"),
    ):
        if canonical and masked.get(canonical) not in (None, "", False):
            block[field] = masked[canonical]
        elif canonical and field == "enabled" and canonical in masked:
            block[field] = masked[canonical]
    if block:
        masked[desc.name] = block


def _mask_provider_entry(name: str, cfg: Any) -> dict[str, Any]:
    """Mask one provider's credentials and keep its diagnostics.

    The admin UI needs the validation reasons but never the API key, the
    proxy userinfo, or any other field a diagnostic mapping might carry.
    """
    masked = dict(cfg)
    # The old panel stored the literal word ``token_command`` in the key slot
    # as a card label.  Masking hides even that, so the flag the drawer needs
    # to offer the repair is recorded before the value is masked.  It says
    # nothing about a real key: the marker is a fixed string.
    if masked.get("api_key") == _TOKEN_COMMAND_MARKER:
        masked["legacy_credential_marker"] = True
    if "api_key" in masked:
        masked["api_key"] = _mask_api_key(masked["api_key"])
    if "proxy" in masked:
        masked["proxy"] = _mask_proxy_url(masked["proxy"])
    # Keep only the diagnostic fields needed by the admin UI.  Provider
    # validation reasons are configuration text, never credentials.
    marker = masked.get("_auto_disabled")
    if isinstance(marker, dict):
        masked["_auto_disabled"] = {
            key: str(marker[key])
            for key in ("reason", "category", "shim")
            if marker.get(key) is not None
        }
    else:
        masked.pop("_auto_disabled", None)
    # A provider can serve several model types; one endpoint having a bad
    # shim degrades that endpoint only.  Keep the same diagnostic shape,
    # keyed by model type.
    markers = _mask_endpoint_markers(masked.get("_auto_disabled_endpoints"))
    if markers:
        masked["_auto_disabled_endpoints"] = markers
    else:
        masked.pop("_auto_disabled_endpoints", None)
    # Ensure explicit type — fall back to provider name for legacy configs
    if "type" not in masked:
        masked["type"] = name
    _normalise_endpoint_flags(masked)
    return masked


def _models_per_runtime_id(gateway_config: Any) -> dict[str, int]:
    """How many model aliases name each runtime provider id.

    Counting from the live routes (not from string matching on the document)
    keeps a renamed or disabled lane out of the number, and a model that names
    one channel twice counts once for that channel.
    """
    counts: dict[str, int] = {}
    routes = getattr(gateway_config, "models", {}) or {}
    for route in routes.values():
        seen: set[str] = set()
        for lane in getattr(route, "providers", ()) or ():
            name = getattr(lane, "name", None)
            if not name or name in seen:
                continue
            seen.add(name)
            counts[name] = counts.get(name, 0) + 1
    return counts


def _group_channel_payload(
    *,
    compiled: str,
    channel: dict[str, Any],
    group: dict[str, Any],
    gateway_config: Any,
    provider_types: dict[str, Any],
    shim_names: dict[str, Any],
    providers: dict[str, Any],
    raw_providers: dict[str, Any],
    models_per_id: dict[str, int],
) -> dict[str, Any]:
    """One channel's card row: identity, endpoint, live status, model count.

    Nothing here is taken from the compiled entry wholesale: that entry carries
    the group's credential.  Only named fields travel, and the credential
    itself never does.
    """
    info = providers.get(compiled)
    raw_cfg = raw_providers.get(compiled)
    raw_cfg = raw_cfg if isinstance(raw_cfg, dict) else {}
    shim_name = shim_names.get(compiled) or channel.get("shim") or channel.get("type")
    shim = get_shim(shim_name) if isinstance(shim_name, str) and shim_name else None
    enabled = channel.get("enabled", True) is not False
    marker = raw_cfg.get("_auto_disabled")
    failed = isinstance(marker, dict)
    if enabled and info is None and compiled in raw_providers and not failed:
        # The entry was built from a valid document but the runtime factory
        # refused it; the reload records the reason on the raw entry.
        failed = True
    status = "failed" if failed else ("off" if not enabled else "ok")
    base_url = (
        getattr(info, "base_url", None)
        or channel.get("base_url")
        or (shim.connection.base_url if shim is not None else None)
    )
    models_path = (
        (getattr(gateway_config, "provider_models_paths", {}) or {}).get(compiled)
        or channel.get("models_path")
        or group.get("models_path")
        or (shim.connection.models_path if shim is not None else None)
    )
    payload: dict[str, Any] = {
        **channel,
        "id": compiled,
        "format": provider_types.get(compiled)
        or (shim.format if shim is not None else channel.get("type")),
        "shim": shim_name,
        "base_url": base_url,
        "models_path": models_path,
        "enabled": enabled,
        "status": status,
        "model_count": models_per_id.get(compiled, 0),
        "credential_source": getattr(info, "credential_source", None),
        "keyless": bool(getattr(info, "keyless", False)),
        "mints_credential": bool(getattr(info, "mints_credential", False)),
        "credentials_pending": bool(getattr(info, "credentials_pending", False)),
    }
    token_status = getattr(info, "token_status", None) if info is not None else None
    if token_status is not None:
        payload["token_status"] = catalogue().public_token_status(token_status)
    if isinstance(marker, dict):
        payload["_auto_disabled"] = {
            key: str(marker[key])
            for key in ("reason", "category", "shim")
            if marker.get(key) is not None
        }
    return payload


def _group_status(channels: dict[str, Any]) -> str:
    """Aggregate a card's status: a failed channel is the headline."""
    statuses = [row.get("status") for row in channels.values()]
    if "failed" in statuses:
        return "failed"
    if statuses and all(status == "off" for status in statuses):
        return "off"
    return "ok"


def _provider_groups_payload(gateway_config: Any) -> dict[str, Any]:
    """The compiled ``provider_groups`` view, ready for the provider card.

    The config builds this view while loading; it carries ids, labels, logos
    and channel metadata but no credential value.  Each channel is enriched
    here with the live format, shim, endpoint, status and model count, so the
    card does not have to re-resolve the shim layer or cross-reference the
    flat provider payload.

    Args:
        gateway_config: The served config, or ``None``.

    Returns:
        ``{group id: {...}}``; empty when the document declares no groups.
    """
    groups = getattr(gateway_config, "provider_groups", None)
    if not isinstance(groups, dict):
        return {}
    provider_types = getattr(gateway_config, "provider_types", {}) or {}
    shim_names = getattr(gateway_config, "provider_shim_names", {}) or {}
    providers = getattr(gateway_config, "providers", {}) or {}
    raw_providers = getattr(gateway_config, "raw_providers", {}) or {}
    models_per_id = _models_per_runtime_id(gateway_config)
    out: dict[str, Any] = {}
    for group_id, group in groups.items():
        if not isinstance(group, dict):
            continue
        channels: dict[str, Any] = {}
        member_models: set[str] = set()
        for channel_id, channel in (group.get("channels") or {}).items():
            if not isinstance(channel, dict):
                continue
            compiled = channel.get("id") or f"{group_id}/{channel_id}"
            channels[channel_id] = _group_channel_payload(
                compiled=compiled,
                channel=channel,
                group=group,
                gateway_config=gateway_config,
                provider_types=provider_types,
                shim_names=shim_names,
                providers=providers,
                raw_providers=raw_providers,
                models_per_id=models_per_id,
            )
            member_models.update(
                name
                for name, route in (getattr(gateway_config, "models", {}) or {}).items()
                if any(
                    getattr(lane, "name", None) == compiled
                    for lane in getattr(route, "providers", ()) or ()
                )
            )
        owner = providers.get(group.get("credential_owner"))
        out[group_id] = {
            **group,
            "channels": channels,
            "status": _group_status(channels),
            "model_count": len(member_models),
            # The account's credential source, never its value.
            "credential_source": getattr(owner, "credential_source", None),
            "keyless": bool(getattr(owner, "keyless", False)),
        }
    return out


def _effective_server_section(
    raw: dict[str, Any], config: GatewayConfig
) -> dict[str, Any]:
    """The ``server`` section the panel reads, with the resolved switch.

    ``open_on_no_keys`` defaults to ``False`` when the file omits it, and the
    API Keys page has to say which state is in force — the same answer the
    startup warning logs (#1502 §2.2).  Resolving it here rather than in JS
    keeps one source for a value two readers depend on.
    """
    safe = _sanitize_server_section(raw)
    safe["open_on_no_keys"] = bool(config.open_on_no_keys)
    return safe


async def get_config(request: Any) -> Response:
    """Return the current (raw) gateway configuration."""
    config_path = _get_config_path(request)

    try:
        raw = _get_config_io(request).load_raw(config_path)
    except Exception as exc:
        return JSONResponse({"error": f"Failed to read config: {exc}"}, status_code=500)

    # Mask API keys and ensure each provider has a "type" field
    providers = raw.get("providers", {})
    masked_providers: dict[str, Any] = {}
    gateway_config = admin_context(request).served_config()
    for name, cfg in providers.items():
        masked = _mask_provider_entry(name, cfg)
        _with_live_endpoint_markers(masked, name, gateway_config)
        # Inject token_status from the live ProviderInfo if available
        if gateway_config is not None:
            pinfo = gateway_config.providers.get(name)
            if pinfo is not None and pinfo.token_status is not None:
                # The same bounded view the credential endpoints return: this
                # payload is what the panel loads on open, so a command's
                # unbounded diagnostics would reach the browser here first.
                masked["token_status"] = catalogue().public_token_status(
                    pinfo.token_status
                )
            elif pinfo is not None and pinfo.mints_credential:
                masked["token_status"] = {
                    "enabled": True,
                    "last_refresh": None,
                    "consecutive_failures": 0,
                    "last_error": None,
                }
            if pinfo is not None:
                masked["keyless"] = pinfo.keyless
                # The provider editor shows a credential section instead of a
                # key box for a provider that mints its own.
                masked["mints_credential"] = pinfo.mints_credential
                # The editor still shows the sign-in section for a lane the
                # gateway never mints for; that exchange is the only surface.
                masked["vendor_managed"] = bool(
                    getattr(
                        getattr(pinfo, "auth_exchange", None),
                        "vendor_managed",
                        False,
                    )
                )
                masked["credentials_pending"] = pinfo.credentials_pending
                masked["credential_source"] = pinfo.credential_source
        masked_providers[name] = masked

    # Normalize models to dict format for consistent admin UI
    raw_models = raw.get("models", {})
    try:
        models_normalized = {
            name: _normalize_model_entry(value, name)
            for name, value in raw_models.items()
        }
    except RetiredNameError as exc:
        # The file was edited after the gateway loaded it (the loader refuses a
        # retired name at startup).  Name the file and the JSON path, as the
        # loader would, instead of failing the request without a location.
        located = exc.located(path=config_path)
        return JSONResponse(
            {
                "error": f"Failed to read config: {located}",
                "path": located.path,
                "where": located.where,
            },
            status_code=500,
        )

    # Merge typed models (embedding, rerank, decision) so the admin UI
    # shows all model types in one unified list.
    _merge_typed_models(raw, models_normalized)

    # Resolve effective reasoning config per model
    for model_name, entry in models_normalized.items():
        entry["reasoning"] = _resolve_model_reasoning(
            model_name, entry, raw_models, providers
        )

    config = cast("GatewayConfig", admin_context(request).served_config())
    server = _effective_server_section(raw.get("server", {}), config)
    connectivity = _mask_connectivity_section(raw.get("connectivity"))
    try:
        # The operator-only MCP settings, with the policy defaults filled in.
        # The loader expands ``${ENV}`` placeholders before parsing, so the
        # panel does the same; a value that is still malformed is reported
        # here rather than shown as a half-filled form.
        mcp = catalogue().mcp_settings(_expand_env(raw.get("mcp")))
    except ValueError as exc:
        return JSONResponse({"error": f"Failed to read config: {exc}"}, status_code=500)
    return JSONResponse(
        {
            "config_path": os.path.basename(config_path),
            "config_path_full": config_path,
            "providers": masked_providers,
            # Groups are read from the live compiled view, never flattened
            # into ``providers``: the panel edits the grouped document.
            "provider_groups": _provider_groups_public_payload(config),
            # Whether the in-development group UI/API is exposed, so the
            # panel can hide its entry point instead of showing a dead button.
            "provider_groups_enabled": provider_groups_enabled(),
            "models": models_normalized,
            "server": server,
            "mcp": mcp,
            "connectivity": connectivity,
            "shims": raw.get("shims", {}),
            "extensions": raw.get("extensions", {}),
            "shim_sources": _shim_status_payload(request),
            "debug": raw.get("debug", {}),
            "credential_visible": config.credential_visible,
            # Effective session lifetimes, defaults included, so the settings
            # form shows what the gateway will actually enforce.
            "admin_session": {
                "idle_minutes": config.admin_session_idle_minutes,
                "remember_days": config.admin_session_remember_days,
            },
            "has_admin_password": admin_context(request).admin_password_is_set(),
            "api_keys_db": config.api_keys_db,
            "version": _get_version(),
            "core_version": _get_core_version(),
            "known_provider_types": catalogue().known_provider_types(),
            "base_formats": _base_formats_payload(),
            "registered_shims": [
                {
                    "name": s.name,
                    # The admin picker (core/shim-tree.js) reads this key; it
                    # carries the same value as ``format``.
                    "base": s.format,
                    "format": s.format,
                    "model_type": s.model_type,
                    "logo": s.logo,
                    "logo_dark": s.logo_dark,
                    "display_name": s.display_name,
                    "group": s.group,
                    "group_label": s.group_label,
                    "hint_msg": s.hint_msg,
                    "free_source": s.free_source,
                    "keyless": s.connection.keyless,
                    # A shim mints a credential either through ``auth.py`` or
                    # through a declared command.  The editor shows one
                    # credential section for both; naming only ``auth`` made a
                    # command shim (ALCF, AskSage) look like a static-key one.
                    # A vendor-managed exchange is the exception: it drives the
                    # vendor CLI's sign-in, so it mints nothing.
                    "mints_credential": (
                        s.connection.token_command is not None
                        or (
                            s.auth is not None
                            and not getattr(s.auth, "vendor_managed", False)
                        )
                    ),
                    "credential_kind": (
                        getattr(s.auth, "kind", None)
                        or ("command" if s.connection.token_command else None)
                    ),
                    # The vendor CLI owns this lane's credential.  The shim
                    # still has an exchange (the sign-in surface), but it
                    # mints nothing for the gateway, so the lane stays keyless.
                    "vendor_managed": bool(getattr(s.auth, "vendor_managed", False)),
                    # A command shim's argv is the vendor's default: the editor
                    # renders it read-only and lets the interval be overridden.
                    "default_token_command": (
                        list(s.connection.token_command)
                        if s.connection.token_command
                        else None
                    ),
                    "default_token_refresh_interval": (
                        s.connection.token_refresh_interval
                    ),
                    "default_token_command_env": s.connection.token_command_env,
                    # The setup inputs this shim declares.  The list comes from
                    # ``fields:`` in the shim's own ``provider.yaml``, so a new
                    # vendor needs no gateway or panel change to get a credential
                    # form; the provider form renders them beside the key, and
                    # one Save writes the key and its account details together.
                    # The exchange reads them back from the entry under
                    # ``auth_fields``.
                    "fields": declared_fields(s),
                    "manage_usage_url": s.connection.manage_usage_url,
                    "key_label": s.connection.key_label,
                    "default_base_url": s.connection.base_url,
                    "default_api_key_env": s.connection.api_key_env,
                    "default_path": s.connection.default_path,
                    # The vendor manifest that supplied the shared defaults,
                    # when the shim inherits one.  The editor points an
                    # operator at the file that owns the credential rather
                    # than at the leaf that only inherits it.
                    "manifest_path": (
                        str(s.manifest.path) if s.manifest is not None else None
                    ),
                    # An exchange that takes the operator's key as its *input*
                    # (AskSage mints a token from the account key) keeps the
                    # key field: the key is not a second credential.
                    "consumes_key": bool(getattr(s.auth, "consumes_key", False)),
                    "supports_custom_tools": s.tools.custom_tools,
                    "hoist_system_messages": s.hoist_system_messages,
                    "requires_system_hoist": _requires_system_hoist(
                        s.model_type, s.format
                    ),
                    "max_tool_description_length": s.tools.max_description_length,
                }
                for s in list_shims()
            ],
            "embeddings_formats": catalogue().embeddings_formats(),
            "rerank_formats": catalogue().rerank_formats(),
            "model_types": _get_model_type_metadata(),
        }
    )


def _mask_connectivity_section(raw: Any) -> dict[str, Any]:
    """Return the connectivity section with its tunnel token masked."""
    if not isinstance(raw, dict):
        return {}
    masked = dict(raw)
    options = raw.get("options")
    if isinstance(options, dict):
        opts = dict(options)
        if "token" in opts:
            opts["token"] = _mask_api_key(str(opts["token"]))
        masked["options"] = opts
    return masked
