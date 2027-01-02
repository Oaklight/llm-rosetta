"""Runtime resolution: selection context, provider choice, loop detection.

What turns a request's model and source format into the provider that serves
it, plus the identity map the admin panel and the ops layer read.
"""

from __future__ import annotations

import ipaddress
import logging
import socket
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from ..routing import (
    ModelRoute,
    SelectionContext,
    classify_unavailable,
)
from llm_rosetta.api import ProviderType
from llm_rosetta.contracts.routing import ResolvedRoute

from .providers import BASE_FORMATS
from ..transport.provider_readiness import ProviderNotReady
from ..transport import ProviderInfo
from .errors import RetiredConfigName
from .model_capabilities import apply_measured, lookup, vendor_capabilities
from .schema import ProviderIdentity
from .typed import resolve_endpoint_shim

if TYPE_CHECKING:
    from .core import GatewayConfig


logger = logging.getLogger("llm-rosetta-gateway")


def identity_category(wire_format: str, cfg: dict[str, Any]) -> str | None:
    """Return the category a bare *wire_format* names, or ``None`` if unknown.

    Chat formats resolve to ``llm``.  A non-chat format name is known but
    may span categories (``cohere``, ``jina`` and ``voyage`` are both
    embedding and rerank formats), so prefer a category the provider
    declares an endpoint for and otherwise the registry order.  A name that
    appears in no category stays unknown, which lets the caller keep the
    legacy ``llm`` default for a provider with no declared type.
    """
    from llm_rosetta.api import FORMATS_BY_TYPE

    from ..model_types import all_model_types
    from .typed import face_value

    if wire_format in FORMATS_BY_TYPE["llm"]:
        return "llm"
    candidates = [
        model_type
        for model_type, formats in FORMATS_BY_TYPE.items()
        if wire_format in formats
    ]
    if not candidates:
        return None
    declared = {
        desc.name
        for desc in all_model_types()
        if not desc.is_llm
        and (
            (
                desc.config_format_key
                and face_value(cfg, str(desc.config_format_key), desc.name)
            )
            or (
                desc.config_shim_key
                and face_value(cfg, desc.config_shim_key, desc.name)
            )
        )
    }
    for candidate in candidates:
        if candidate in declared:
            return candidate
    return candidates[0]


def endpoint_identity(
    cfg: dict[str, Any],
    endpoint_types: list[tuple[str, str, str | None]],
    provider_shim_names: dict[str, str | None],
    name: str,
) -> tuple[str, str] | None:
    """Return the ``(model_type, format)`` a non-LLM endpoint declares.

    A populated ``<type>_format`` key declares the endpoint just as a
    ``<type>_shim`` does.  Reading only the shim keys left such a provider
    with the provider *name* as its format and an ``llm`` identity, which
    hid it from the admin picker and from the LLM-model validator.
    """
    from .typed import face_value

    for type_name, shim_key, format_key in endpoint_types:
        declared_format = (
            face_value(cfg, format_key, type_name) if format_key else ""
        ) or ""
        if not declared_format and not face_value(cfg, shim_key, type_name):
            continue
        shim = resolve_endpoint_shim(cfg, type_name=type_name, shim_key=shim_key)
        if shim is None and not declared_format:
            continue
        if declared_format:
            wire_format = declared_format
        else:
            assert shim is not None
            wire_format = shim.format
        if shim is not None:
            # The LLM-side ProviderInfo still needs the shim's connection
            # defaults (base_url, key env) so an endpoint-only provider
            # loads without duplicating them in the config.
            provider_shim_names[name] = shim.name
        return type_name, wire_format
    return None


def _check_face_shims(
    cfg: dict[str, Any],
    endpoint_types: list[tuple[str, str, str | None]],
    name: str,
) -> None:
    """Refuse a retired shim name in a per-face shim value.

    ``embeddings_shim`` (and every face key a descriptor declares) is read
    through :func:`face_value`, like ``shim:``; without this check a retired
    value silently disabled the endpoint as an unknown shim.

    Raises:
        RetiredConfigName: Naming the provider and the key.
    """
    from llm_rosetta.api import retired_names

    for type_name, shim_key, _format_key in endpoint_types:
        # Read the keys as written: ``face_value`` would run the face-block
        # guard first, which raises without the provider's location.
        block = cfg.get(type_name)
        values = [cfg.get(shim_key)]
        if isinstance(block, dict):
            values.append(block.get("shim"))
        for value in values:
            if not isinstance(value, str) or not value:
                continue
            try:
                retired_names.check_not_retired(
                    value, retired_names.SHIM, retired_names.PROVIDER_TYPE
                )
            except ValueError as exc:
                raise RetiredConfigName(
                    str(exc), where=f"providers.{name}.{shim_key}"
                ) from None


def resolve_provider_identities(
    raw_providers: dict[str, dict[str, str]],
) -> tuple[dict[str, ProviderIdentity], dict[str, str | None]]:
    """Resolve each provider's ``(model_type, format)`` identity.

    ``GatewayConfig.provider_types`` is derived from these values as the
    format, so the historical field keeps its meaning for existing
    consumers; read this mapping when the capability category matters.
    For the decision shims the format is the dialect (``systemone`` /
    ``openai_decisions``) rather than the category the old ``base`` field
    happened to carry.

    Resolution order per provider:
      1. ``shim`` field → the shim's pair
      2. ``type`` field → the shim's pair, or the format's category
      3. provider name itself (backward-compatible fallback)
      4. a non-LLM ``*_shim`` when the provider has no chat identity

    Step 4 matters for a provider configured only as an endpoint, e.g.
    ``{"embeddings_shim": "jina--embedding"}``.  It never overrides a chat
    identity: a provider named ``openai`` that also declares an embedding
    shim stays an LLM provider and serves embeddings through the endpoint
    config.

    A retired provider type or shim name (``type: google``, ``shim:
    volcengine--openai_chat``, or a bare provider key spelled that way) is not
    resolved: it raises a :class:`ValueError` that names its replacement (see
    :mod:`llm_rosetta.retired_names`).

    Returns:
        Tuple of (provider_identities, provider_shim_names).

    Raises:
        ValueError: If a provider names a retired type or shim.
    """
    from llm_rosetta.api import resolve_format, resolve_model_type, retired_names

    from ..model_types import all_model_types
    from .migrate.names import legacy_name_error

    # A retired name is an error that names its replacement; the gateway does
    # not rewrite the config or resolve the old spelling at runtime.
    error = legacy_name_error(raw_providers)
    if error is not None:
        raise RetiredConfigName(error)

    endpoint_types = [
        (desc.name, desc.config_shim_key, desc.config_format_key)
        for desc in all_model_types()
        if not desc.is_llm and desc.config_shim_key
    ]

    identities: dict[str, ProviderIdentity] = {}
    provider_shim_names: dict[str, str | None] = {}
    for name, cfg in raw_providers.items():
        # ``shim:`` / ``type:`` values were checked above; a provider *key*
        # read as a name is checked here, since keys are user identifiers and
        # are not covered by the guard.
        if "shim" in cfg:
            source = cfg["shim"]
            provider_shim_names[name] = source
        elif "type" in cfg:
            source = cfg["type"]
            provider_shim_names[name] = source
        else:
            kinds = (retired_names.PROVIDER_TYPE,)
            if name not in BASE_FORMATS:
                kinds += (retired_names.SHIM,)
            try:
                retired_names.check_not_retired(name, *kinds)
            except ValueError as exc:
                raise RetiredConfigName(str(exc), where=f"providers.{name}") from None
            # Resolve through the shim registry too: a provider named after
            # a shim (e.g. ``openai--open_responses``) uses that shim's base
            # and keeps its identity, rather than being read as a bare format
            # name.
            source = name
            provider_shim_names[name] = name

        _check_face_shims(cfg, endpoint_types, name)

        wire_format = resolve_format(source)
        model_type = resolve_model_type(source)

        # A provider with no chat identity may be defined by a non-LLM
        # endpoint alone.  The provider-wide shim/type wins when it names
        # a category, so this only fills in the unknown case.
        if model_type is None:
            endpoint = endpoint_identity(cfg, endpoint_types, provider_shim_names, name)
            if endpoint is not None:
                model_type, wire_format = endpoint

        if model_type is None:
            # A known non-chat format still names a category even when the
            # bare name is ambiguous.  Never turn that "I do not know the
            # chat format" into a confident ``llm`` identity.
            model_type = identity_category(wire_format, cfg)

        identities[name] = ProviderIdentity(
            model_type=model_type or "llm", format=wire_format
        )
    return identities, provider_shim_names


def selection_context(
    config: GatewayConfig,
    model: str,
    source_format: str,
    pinned_provider: str | None = None,
    pinned_lane: tuple[str, str | None] | None = None,
    capability_probe: bool = False,
) -> SelectionContext:
    """Build one request's selection state, carrying this config's tables.

    This is the one place the two halves of selection are assembled: the
    context is created here, used to choose a provider before any pipeline
    exists, and carried on to the proxy, which fills in what it learns from
    the converted request.

    Args:
        model: Model name as specified by the client.
        source_format: API standard the request arrived in.
        pinned_provider: Serve the request from this provider only.  The
            admin test path sets it to reach one provider of a
            multi-provider model; ordinary requests leave it unset.
        pinned_lane: Serve the request from this exact ``(provider, upstream)``
            lane only, when *pinned_provider* names a provider with more than
            one lane.  The upstream half may be ``None`` for a lane that
            inherits the model-level name.  Ignored without a provider pin.
        capability_probe: Mark an admin capability probe, whose route carries
            every capability so the pipeline does not strip the field being
            tested.

    Returns:
        A context holding the model's route and this config's provider
        tables.

    Raises:
        KeyError: If the model is not in the routing table.
    """
    ctx = SelectionContext(model, source_format)
    ctx.install_route(
        model_route=config.models[model],
        providers=config.providers,
        provider_types=config.provider_types,
        provider_shim_names=config.provider_shim_names,
        provider_account_tokens=config.provider_account_tokens,
        # Only the models whose capabilities were *declared*: routing narrows a
        # request on a declaration, never on an undeclared model's resolved
        # fallback (#1908) — an undeclared model has no key in
        # ``config.model_capabilities`` at all, so this comprehension already
        # excludes it.
        model_capabilities={
            name: config.model_capabilities[name]
            for name in config.declared_capability_models
        },
    )
    ctx.with_pinned_provider(pinned_provider, pinned_lane)
    if capability_probe:
        ctx.with_capability_probe()
    return ctx


def _model_capabilities(
    config: Any,
    *,
    provider_name: str,
    provider_type: str,
    shim_name: str | None,
    shim: Any,
    model: str,
    upstream_model: str | None,
) -> list[str]:
    """A model's resolved capabilities for one chosen lane.

    An explicit declaration wins outright; otherwise the built-in
    vendor/family default sets the line-up when the shim declared none, the
    vendor's listing measurement then adjusts ``vision``, and the remaining
    capabilities fall through to the shim/format baseline.
    """
    from llm_rosetta.api import resolve_capabilities, resolve_format

    declared = (
        config.model_capabilities.get(model)
        if model in config.declared_capability_models
        else None
    )
    caps = list(
        resolve_capabilities(
            declared=declared, shim=shim, format=resolve_format(provider_type)
        ).items
    )
    if declared is not None:
        return caps
    measured_id = upstream_model or model
    if shim is None or not shim.default_capabilities:
        vendor_caps = vendor_capabilities(
            shim_name=shim_name,
            provider_type=provider_type,
            provider_name=provider_name,
            model=measured_id,
        )
        if vendor_caps is not None:
            caps = list(vendor_caps)
    measured = lookup(provider_name, config.providers[provider_name], measured_id)
    if measured is not None:
        caps = apply_measured(caps, measured)
    return caps


def resolve(
    config: GatewayConfig, ctx: SelectionContext
) -> tuple[ResolvedRoute, ProviderInfo]:
    """Resolve *ctx* to a :class:`ResolvedRoute` and :class:`ProviderInfo`.

    Consolidates model lookup, provider type resolution, shim binding,
    capability detection, and reasoning overrides into a single typed
    result.

    Args:
        ctx: The request's selection state, as built by
            :meth:`selection_context`.  Its ``chosen`` provider is set —
            or left unset, which is reported as not-ready.

    Returns:
        ``(route, provider_info)`` — the route contains all
        pipeline-relevant fields; ``provider_info`` is the
        transport-level connection config.

    Raises:
        ProviderNotReady: If no provider for the model is ready.
    """
    from typing import cast

    model = ctx.model
    source_provider = cast(ProviderType, ctx.source_format)

    # The anchor is what routing would pick with the preference off, and the
    # full route's counter advances exactly as it would there.  Tier
    # selection can still move the served request onto another account
    # (tier 3), so what is preserved is the anchor selection, not the
    # per-account served share.
    config._selection.run(ctx)
    assert ctx.model_route is not None  # install_route() put it there
    if ctx.chosen is None:
        # The four reasons a route can be down are one question with one
        # answer, asked in one place (``routing.unavailable``); this function
        # only turns the answer into the exception the route layer raises.
        raise ProviderNotReady(model, **classify_unavailable(config, ctx).as_kwargs())

    entry = ctx.chosen
    provider_name = entry.name
    provider_type = config.provider_types[provider_name]
    shim_name = config.provider_shim_names.get(provider_name)
    upstream_model = entry.upstream_model or config.model_upstream_names.get(model)
    reasoning = config.model_reasoning_overrides.get(model)
    flatten_system = config.model_flatten_system.get(model, False)
    from llm_rosetta.api import (
        resolve_format,
        resolve_shim,
        spec_for,
    )

    _shim = resolve_shim(shim_name) if shim_name else None
    # One capability source (#1908): a model the operator (or a shim's
    # ``default_capabilities``) actually declared for wins outright, empty
    # included; an undeclared model resolves through the same function the
    # library's own ``convert()`` uses — the target shim's own declaration,
    # then the wire format's baseline — never the gateway's own hardcoded
    # ``["text"]``.  ``config.model_capabilities`` always holds a value for a
    # declared model (explicit or shim-filled, at parse time); it holds
    # nothing for an undeclared one, so ``declared_capability_models`` is
    # what actually tells the two apart here, the same set routing already
    # reads for eligibility.
    caps = _model_capabilities(
        config,
        provider_name=provider_name,
        provider_type=provider_type,
        shim_name=shim_name,
        shim=_shim,
        model=model,
        upstream_model=upstream_model,
    )
    if ctx.capability_probe:
        # A probe asks the upstream, not the declaration: every strip pass
        # must see the field under test.  This lives in resolution rather than
        # on the returned route so a failover re-resolution keeps it too.
        caps = ["text", "vision", "tools", "reasoning"]
    _model_custom_tools = getattr(config, "model_supports_custom_tools", {}).get(model)
    custom_tools = (
        _model_custom_tools
        if _model_custom_tools is not None
        else config.provider_supports_custom_tools.get(
            provider_name, _shim.tools.custom_tools if _shim else False
        )
    )
    allow_widening = config.provider_allow_permission_widening.get(provider_name, False)
    _model_hoist = getattr(config, "model_hoist_system_messages", {}).get(model)
    hoist_system = (
        _model_hoist
        if _model_hoist is not None
        else config.provider_hoist_system_messages.get(
            provider_name, _shim.hoist_system_messages if _shim else True
        )
    )
    # A format whose wire has no inline system role cannot honour an off
    # switch: the system message would be dropped.  Its requirement outranks
    # the shim, the per-provider and the per-model override, and the admin
    # panel shows the switch locked on for such a provider.
    _target_spec = spec_for("llm", resolve_format(provider_type))
    if _target_spec is not None and _target_spec.requires_system_hoist:
        hoist_system = True
    _model_preflight = getattr(config, "model_preflight_token_count", {}).get(model)
    preflight = (
        _model_preflight
        if _model_preflight is not None
        else config.provider_preflight_token_count.get(provider_name, False)
    )

    _mtdl_model = config.model_max_tool_description_length.get(model)
    _mtdl_prov = config.provider_max_tool_description_length.get(provider_name)
    _mtdl_shim = _shim.tools.max_description_length if _shim else None
    max_tool_desc = (
        _mtdl_model
        if _mtdl_model is not None
        else (_mtdl_prov if _mtdl_prov is not None else _mtdl_shim)
    )

    route = ResolvedRoute(
        source_provider=source_provider,
        target_provider=cast(ProviderType, provider_type),
        provider_name=provider_name,
        shim_name=shim_name,
        upstream_model=upstream_model,
        model_capabilities=caps,
        reasoning_override=reasoning,
        flatten_system=flatten_system,
        supports_custom_tools=custom_tools,
        allow_permission_widening=allow_widening,
        hoist_system_messages=hoist_system,
        preflight_token_count=preflight,
        max_tool_description_length=max_tool_desc,
        inference_error=_shim.inference_error if _shim else None,
        soft_error_patterns=_shim.soft_error_patterns if _shim else (),
        error_class_rules=_shim.error_class_rules if _shim else (),
    )

    pinfo = config.providers[provider_name]

    # Per-model URL template override: create a shallow copy of the
    # provider info with modified template(s) so the transport layer
    # hits the right endpoint.
    model_url_tpl = config.model_url_templates.get(model)
    model_stream_tpl = config.model_stream_url_templates.get(model)
    if model_url_tpl or model_stream_tpl:
        pinfo = pinfo.with_url_templates(model_url_tpl, model_stream_tpl)

    model_timeout = config.model_timeouts.get(model)
    if model_timeout is not None:
        pinfo = pinfo.with_timeout(model_timeout)

    return route, pinfo


def _normalize_host(host: str) -> str:
    """Lower-case a URL/config host and normalize loopback spellings."""
    value = host.strip().lower()
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    value = value.rstrip(".")
    if value.startswith("::ffff:"):
        mapped = value[len("::ffff:") :]
        try:
            if isinstance(ipaddress.ip_address(mapped), ipaddress.IPv4Address):
                value = mapped
        except ValueError:
            pass
    return value


def _is_loopback_host(host: str) -> bool:
    """Whether a normalized hostname is a loopback address or localhost."""
    if host in ("localhost", "::1"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _local_addresses() -> set[str]:
    """Best-effort addresses of this machine's own hostname.

    This catches the common LAN-address case when the gateway binds a wildcard,
    without third-party interface libraries.  Host aliases and secondary
    interfaces the resolver does not report are documented blind spots.
    """
    addresses: set[str] = set()
    try:
        hostname = socket.gethostname()
    except OSError:
        return addresses
    normalized_name = _normalize_host(hostname)
    if normalized_name:
        addresses.add(normalized_name)
    try:
        infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    except OSError:
        infos = []
    for info in infos:
        sockaddr = info[4] if len(info) > 4 else ()
        if sockaddr:
            addresses.add(_normalize_host(str(sockaddr[0])))
    try:
        _, _, ips = socket.gethostbyname_ex(hostname)
    except OSError:
        ips = []
    addresses.update(_normalize_host(str(ip)) for ip in ips)
    addresses.discard("")
    return addresses


def _host_names(host: str) -> set[str]:
    """Literal names that refer to *host* for self-route matching."""
    if not host:
        return set()
    if host == "localhost":
        return {"localhost", "127.0.0.1", "::1"}
    return {host}


def _points_at_gateway(base_url: str | None, host: str, port: int | None) -> bool:
    """Whether *base_url* addresses this gateway's own listen address.

    Matching is literal/best-effort: wildcard binds accept loopback, wildcard
    targets and addresses resolved from the local hostname; a specific bind
    accepts its own normalized host (including localhost and IPv4-mapped
    forms) without treating every ``127.*`` address as the same listener.
    URLs without a scheme are parsed with an explicit host/port when possible.
    DNS aliases and secondary interfaces the hostname does not report remain
    blind spots.
    """
    if not isinstance(base_url, str) or not base_url.strip():
        return False
    raw = base_url.strip()
    if "://" not in raw:
        raw = "//" + raw
        scheme = ""
    else:
        scheme = raw.split("://", 1)[0].lower()
    try:
        parts = urlsplit(raw)
        base_host = _normalize_host(parts.hostname or "")
        base_port = parts.port
    except ValueError:
        return False
    if not base_host:
        return False
    port_value = int(port) if port is not None else None
    if base_port is None:
        if scheme == "https":
            base_port = 443
        elif scheme == "http":
            base_port = 80
        elif port_value is not None:
            # A scheme-less or unknown-scheme URL without an explicit port
            # gives no port to compare; do not warn on a guess.
            return False
    if base_port is not None and port_value is not None:
        if int(base_port) != port_value:
            return False

    host = _normalize_host(host or "")
    host_wildcard = host in ("", "0.0.0.0", "::", "*")
    target_unspecified = base_host in ("0.0.0.0", "::", "*")
    target_loopback = _is_loopback_host(base_host)
    if host_wildcard:
        return target_loopback or target_unspecified or base_host in _local_addresses()
    if target_unspecified:
        return _is_loopback_host(host)
    return bool(_host_names(host) & _host_names(base_host))


def provider_base_urls(config: Any) -> dict[str, str]:
    """Every provider's upstream base URL, from raw entries and live infos."""
    urls: dict[str, str] = {}
    raw = getattr(config, "_raw_providers", None) or {}
    for name, cfg in raw.items():
        if isinstance(cfg, dict):
            base = cfg.get("base_url")
            if isinstance(base, str) and base:
                urls[name] = base
    infos = getattr(config, "providers", None) or {}
    for name, info in infos.items():
        base = getattr(info, "base_url", None)
        if isinstance(base, str) and base:
            urls[name] = base
    return urls


def routing_loop_warnings(config: GatewayConfig) -> list[str]:
    """Loop warnings for *config*, judged against each provider's base URL."""
    return detect_routing_loops(
        config.models,
        config.model_upstream_names,
        providers=provider_base_urls(config),
        host=getattr(config, "host", "0.0.0.0"),
        port=getattr(config, "port", 8765),
    )


def detect_routing_loops(
    models: dict[str, ModelRoute],
    upstream_names: dict[str, str],
    *,
    providers: dict[str, str] | None = None,
    host: str = "0.0.0.0",
    port: int | None = 8765,
) -> list[str]:
    """Detect potential routing loops in the model configuration.

    A loop risk exists when model A's upstream_model is also a registered
    model name and the provider serving that lane points back at this
    gateway: the request would be re-routed internally.  A collision on an
    external provider is an ordinary alias, not a loop.

    When *providers* maps provider names to base URLs, only lanes whose
    URL addresses this gateway are considered; a missing or blank base URL is
    skipped with a debug log.  Wildcard binds match loopback, wildcard targets
    and hostname-resolved local addresses; DNS aliases and unreported secondary
    interfaces remain best-effort blind spots.  Without *providers* every
    collision is reported, which keeps the function useful for callers that
    only have routes.

    Also detects transitive chains (A → B → C → A).

    Returns:
        Human-readable warning strings (empty if clean).
    """
    warnings: list[str] = []

    # Collect all edges: model_name → upstream_model (where upstream is
    # also a model key and the lane's provider can route back here).
    edges: dict[str, str] = {}
    for model_name, route in models.items():
        for entry in route.providers:
            up = entry.upstream_model or upstream_names.get(model_name)
            if not up or up not in models:
                continue
            if providers is not None:
                base_url = providers.get(entry.name)
                if not isinstance(base_url, str) or not base_url.strip():
                    logger.debug(
                        "routing loop check skipped %s -> %s: provider %r has no base_url",
                        model_name,
                        up,
                        entry.name,
                    )
                    continue
                if not _points_at_gateway(base_url, host, port):
                    continue
            edges[model_name] = up
            break

    # Report every edge as a potential loop — even non-cyclic chains like
    # A→B are dangerous when the upstream provider points back at this
    # gateway.  True cycles (A→B→A) get a stronger message.
    reported: set[str] = set()
    for source, target in edges.items():
        if source in reported:
            continue
        # Walk forward to detect cycles.
        chain = [source]
        node: str | None = target
        chain_set = {source}
        while node and node not in chain_set:
            chain.append(node)
            chain_set.add(node)
            node = edges.get(node)
        if node and node in chain_set:
            cycle_start = chain.index(node)
            cycle = chain[cycle_start:] + [node]
            warnings.append(f"routing loop: {' → '.join(cycle)}")
            reported.update(cycle)
        else:
            warnings.append(
                f"upstream_model collision: '{source}' maps to"
                f" '{target}' which is also a routable model"
            )
            reported.add(source)

    return warnings
