"""Gateway configuration: the parsed and validated runtime config.

:class:`GatewayConfig` itself.  Loading lives in :mod:`config.loader`, the
value types in :mod:`config.schema`, and the parsing / resolution it performs
in :mod:`config.parse`, :mod:`config.typed`, :mod:`config.settings` and
:mod:`config.resolve`.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from llm_rosetta_gateway.observability.maintenance import Registry
from llm_rosetta.contracts.routing import ResolvedRoute

from .providers import build_provider_info, share_group_credential
from .groups import (
    GroupCompilation,
    group_account_token,
    parse_provider_groups,
)
from ..routing import (
    AnchorStage,
    EligibilityStage,
    RoutingChain,
    RoutingStage,
    SameFormatStage,
    SelectionContext,
    RulesStage,
)
from ..transport.provider_readiness import ProviderNotReady
from ..transport import ProviderInfo
from .model_limits import resolve_model_limits
from .parse import (
    declared_model_lanes,
    distribute_typed_models,
    parse_model_failover,
    parse_model_overrides,
    parse_models,
    apply_shim_default_capabilities,
    declared_capability_models,
    warn_undeclared_capabilities,
)
from .resolve import (
    resolve,
    resolve_provider_identities,
    selection_context,
)
from .schema import TypedRoute
from .settings import (
    apply_auth_settings,
    apply_circuit_breaker_settings,
    apply_connectivity_settings,
    apply_debug_settings,
    apply_extensions_settings,
    apply_rate_limit_settings,
    apply_mcp_settings,
    apply_routing_settings,
    apply_server_settings,
    apply_tool_search_settings,
    parse_custom_tools_overrides,
    parse_hoist_system_overrides,
    parse_key_affinity_overrides,
    parse_max_tool_description_length_overrides,
    parse_allow_permission_widening,
    parse_preflight_token_count_overrides,
    validate,
)
from .typed import _typed_descriptors, parse_typed_config, reject_retired_sections

logger = logging.getLogger("llm-rosetta-gateway")

if TYPE_CHECKING:
    from ..connectivity.models import ConnectivityConfig
    from ..middleware.request_context import TrustedProxies
    from ..quota.rate_limit import RateLimitPolicy
    from ..shims.shim_sources import ShimSources
    from ..transport.mcp_exec import ExecPolicy
    from ..transport.mcp_fetch import FetchPolicy


def _compile_provider_groups(
    config: GatewayConfig, raw: dict[str, Any], flat_providers: dict[str, Any]
) -> tuple[dict[str, Any], GroupCompilation]:
    """Merge ``provider_groups`` into the flat entries the runtime pools read.

    The document itself is never touched: compiled ids exist only in the
    runtime pool, so saving the document cannot flatten a group.  The grouped
    document and its admin-safe view are kept on the config.
    """
    config.raw_provider_groups = raw.get("provider_groups")
    compilation = parse_provider_groups(config.raw_provider_groups, flat_providers)
    config.provider_groups = compilation.groups
    config.credential_scopes = compilation.scope_of
    config.provider_group_members = compilation.members
    entries = {**flat_providers, **compilation.runtime_entries()}
    return entries, compilation


def _credential_mechanism(pinfo: ProviderInfo, shim_name: str | None) -> Any:
    """What obtains this entry's credential, as a value two entries can compare.

    The shim's ``auth.py`` exchange is identified by its class, not by the
    leaf that attaches it: a vendor manifest attaches one exchange to every
    leaf, so two leaves of one vendor are one sign-in even though their shims
    differ.  Two different exchange classes stay distinct.  An argv
    ``token_command`` is identified by its command.  ``None`` for an entry
    that does not mint.
    """
    if pinfo.auth_exchange is not None:
        cls = type(pinfo.auth_exchange)
        return ("auth_exchange", cls.__module__, cls.__qualname__)
    command = pinfo.token_command
    if command is None:
        return None
    return (
        "token_command",
        tuple(command) if isinstance(command, (list, tuple)) else (command,),
    )


def _group_members(
    group_id: str,
    providers: dict[str, ProviderInfo],
    compilation: GroupCompilation,
) -> list[tuple[str, ProviderInfo]]:
    """The built entries of one group, owner candidates included."""
    return [
        (member_id, providers[member_id])
        for member_id in compilation.members.get(group_id, ())
        if member_id in providers
    ]


def _choose_group_owner(
    members: list[tuple[str, ProviderInfo]],
    compiled_owner_id: str,
    providers: dict[str, ProviderInfo],
) -> tuple[str, ProviderInfo | None]:
    """The first member that mints the credential, else the compiled owner."""
    for member_id, pinfo in members:
        if pinfo.mints_credential:
            return member_id, pinfo
    return compiled_owner_id, providers.get(compiled_owner_id)


def _check_group_credentials(
    group_id: str,
    members: list[tuple[str, ProviderInfo]],
    owner_id: str,
    owner: ProviderInfo,
    shim_names: dict[str, str | None],
) -> None:
    """Refuse a group whose channels cannot share one credential.

    Raises:
        ValueError: A member disagrees with the owner on being keyless, or
            mints through a different mechanism.
    """
    owner_mechanism = _credential_mechanism(owner, shim_names.get(owner_id))
    for member_id, member in members:
        if member_id == owner_id:
            continue
        if member.keyless != owner.keyless:
            raise ValueError(
                f"provider group {group_id!r}: channel {member_id!r} is "
                f"{'keyless' if member.keyless else 'credentialed'} while "
                f"its credential owner {owner_id!r} is not; a group is one "
                "credential"
            )
        if member.mints_credential and (
            _credential_mechanism(member, shim_names.get(member_id)) != owner_mechanism
        ):
            raise ValueError(
                f"provider group {group_id!r}: channels {owner_id!r} and "
                f"{member_id!r} mint credentials by different mechanisms; "
                "a group is one sign-in"
            )


def _share_group_credentials(
    providers: dict[str, ProviderInfo],
    compilation: GroupCompilation,
    shim_names: dict[str, str | None] | None = None,
) -> None:
    """Make every group channel read the group's one credential.

    The owner channel mints and refreshes; the others read the same key ring,
    account token and quota identity without starting a second sign-in.  This
    runs before quota binding (which re-derives the identity from the
    credential) and before the login-profile check (a non-owner has no exchange
    of its own, so it does not look like a duplicate profile).

    The owner is the first enabled channel that *mints*.  A channel's shim can
    ship an exchange while another's does not, and taking the first enabled
    channel regardless silently dropped the only sign-in the group had.  If
    two minting channels disagree about the mechanism (two different exchanges,
    or an exchange against a command), the group has no single credential
    source and the load is refused rather than picking one silently.

    Args:
        providers: The built LLM pool, keyed by compiled runtime id.
        compilation: The group compilation that names the members.
        shim_names: The shim each runtime id resolved to, for naming a
            credential mechanism.  ``None`` falls back to the exchange class.

    Raises:
        ValueError: A group's channels disagree on being keyless or on how
            they mint.
    """
    names = shim_names or {}
    for group_id, compiled_owner_id in list(compilation.credential_owners.items()):
        members = _group_members(group_id, providers, compilation)
        if not members:
            continue  # pragma: no cover - scope_of covers every entry
        owner_id, owner = _choose_group_owner(members, compiled_owner_id, providers)
        if owner is None:  # pragma: no cover - members is non-empty
            continue
        _check_group_credentials(group_id, members, owner_id, owner, names)
        compilation.credential_owners[group_id] = owner_id
        group_meta = compilation.groups.get(group_id)
        if group_meta is not None:
            group_meta["credential_owner"] = owner_id
        # A group is one account even before an exchange can name it: give it
        # a stable identity so tier-2 routing and quota ownership do not fall
        # back to one identity per channel.
        if owner.credential_token is None and not owner.keyless:
            owner.credential_token = group_account_token(group_id)
        for member_id, target in members:
            if member_id != owner_id:
                share_group_credential(target, owner)


class GatewayConfig:
    """Parsed and validated gateway configuration."""

    # Typed (non-LLM) endpoint pools.  The registry-driven loop in __init__
    # fills one set per registered type; the built-in three are declared here
    # so their attributes are visible to a type checker.  A further type reads
    # its pools through :meth:`typed_pool`.
    #: Per type, then per model: the providers that serve that type, with the
    #: weights the model declared.  The typed pools keep only the first one as
    #: ``<type>_models[model]``; this is the pool the selector scores.
    typed_model_candidates: dict[str, dict[str, list[Any]]]
    embeddings_providers: dict[str, dict[str, Any]]
    embeddings_provider_infos: dict[str, ProviderInfo]
    embeddings_models: dict[str, str]
    rerank_providers: dict[str, dict[str, Any]]
    rerank_provider_infos: dict[str, ProviderInfo]
    rerank_models: dict[str, str]
    decisions_providers: dict[str, dict[str, Any]]
    decisions_provider_infos: dict[str, ProviderInfo]
    decisions_models: dict[str, str]
    default_embeddings_format: str
    default_rerank_format: str
    default_decisions_format: str

    # Runtime state, filled by the parsing and resolution modules.
    _raw_providers: dict[str, Any]
    # ``provider_groups`` as written, kept so the grouped document survives a
    # load/save round trip; ``provider_groups`` below is the admin-safe
    # compiled view (label, logo, channel ids), never the raw credentials.
    raw_provider_groups: dict[str, Any] | None
    provider_groups: dict[str, dict[str, Any]]
    # The credential scope of each compiled channel, keyed by runtime id, and
    # the enabled runtime ids of each group, owner first.
    credential_scopes: dict[str, str]
    provider_group_members: dict[str, tuple[str, ...]]
    # Every lane each model names, disabled providers included: the Routing
    # board reads this so a lane the gateway took out does not disappear.
    declared_model_lanes: dict[str, list[dict[str, Any]]]
    # What the load-time provider validation did.  Written by the CLI startup
    # path before the ops log exists; run_gateway records it (issue #1386).
    provider_validation_result: dict[str, Any] | None
    _same_format: SameFormatStage
    _selection: RoutingChain
    admin_cors_origins: list[str]
    admin_custom_css: str
    admin_password: str | None
    admin_session_idle_minutes: int
    admin_session_remember_days: int
    admin_ab_variant: dict[str, float]
    api_keys_db: str | None
    circuit_breaker_registry: Any
    connectivity: ConnectivityConfig | None
    credential_visible: bool
    data_dir: str | None
    error_dumps_enabled: bool
    host: str
    log_bodies: bool
    log_format: str
    maintenance: Registry | None
    max_body_size: int
    model_capabilities: Any
    model_failover: Any
    model_flatten_system: Any
    model_hoist_system_messages: Any
    model_max_tool_description_length: Any
    model_max_output_tokens: Any
    model_preflight_token_count: Any
    model_supports_custom_tools: Any
    provider_models_paths: dict[str, str]
    model_context_windows: Any
    model_reasoning_overrides: Any
    model_stream_url_templates: Any
    model_timeouts: Any
    model_upstream_names: Any
    model_url_templates: Any
    open_on_no_keys: bool
    default_chat_model: str | None
    default_embeddings_model: str | None
    extension_install: bool
    prefix_cache_settings: Any
    prefix_cache: Any
    trusted_proxies: TrustedProxies
    ops_log: dict[str, Any]
    port: int
    prefer_same_format: bool
    provider_account_tokens: dict[str, str]
    provider_allow_permission_widening: Any
    provider_hoist_system_messages: Any
    provider_identities: Any
    provider_key_affinity: Any
    provider_max_tool_description_length: Any
    provider_preflight_token_count: Any
    provider_shim_names: Any
    provider_supports_custom_tools: Any
    provider_types: dict[str, str]
    proxy: str | None
    rate_limit_algorithm: str
    rate_limit_enabled: bool
    rate_limit_exclude: list[str]
    rate_limit_global: str | list[str] | None
    rate_limit_per_ip: str | list[str] | None
    rate_limit_per_key: str | list[str] | None
    rate_limit_per_model: str | list[str] | None
    raw_providers: dict[str, Any]
    read_timeout: float
    request_log: dict[str, Any]
    root_redirect: str | None
    routing_rate_limit: RateLimitPolicy
    mcp_fetch_policy: FetchPolicy
    mcp_exec_policy: ExecPolicy
    tool_search_bridge: bool
    tool_search_top_k: int
    tool_search_min_relative_score: float
    disabled_extensions: tuple[str, ...]
    #: Treat a client's read-side EOF as a disconnect while a handler is
    #: still running (a process lane's queue).  Off would leave a FIN-only
    #: client holding a slot until the queue deadline.
    disconnect_on_eof: bool
    self_update: bool
    shims: ShimSources
    socket: str | None
    tls_cert: str | None
    tls_key: str | None
    update_check: bool
    upstream_timeout: float
    verbose: bool

    @staticmethod
    def _formats_for_type(type_name: str) -> list[str]:
        """Return supported formats for a model type from the registry.

        Falls back to an empty list if the type is not registered.
        """
        from ..model_types import get_model_type

        desc = get_model_type(type_name)
        return list(desc.formats) if desc else []

    @staticmethod
    def embeddings_formats() -> list[str]:
        """Return supported embeddings formats from the model type registry."""
        return GatewayConfig._formats_for_type("embeddings")

    @staticmethod
    def embedding_formats() -> list[str]:
        """Deprecated alias for :meth:`embeddings_formats`."""
        return GatewayConfig.embeddings_formats()

    @staticmethod
    def rerank_formats() -> list[str]:
        """Return supported rerank formats from the model type registry."""
        return GatewayConfig._formats_for_type("rerank")

    def selection_context(
        self,
        model: str,
        source_provider: str,
        pinned_provider: str | None = None,
        pinned_lane: tuple[str, str | None] | None = None,
        capability_probe: bool = False,
    ) -> SelectionContext:
        """Build the selection context for one request."""
        return selection_context(
            self,
            model,
            source_provider,
            pinned_provider,
            pinned_lane,
            capability_probe,
        )

    def resolve(self, ctx: SelectionContext) -> tuple[ResolvedRoute, ProviderInfo]:
        """Pick the provider that serves *ctx*."""
        return resolve(self, ctx)

    def __init__(
        self,
        raw: dict[str, Any],
        *,
        maintenance: Registry | None = None,
        config_path: str | None = None,
    ) -> None:
        # What the load of *this* document ran, when a reader ran it: the
        # load-time steps' results, for the surface that reports them.  Passed
        # in by the caller that read the document rather than claimed from a
        # slot, so a config built from a literal reports nothing.
        self.maintenance: Registry | None = maintenance
        # Where this document lives, when the caller read it from a file: the
        # anchor a relative ``server.data_dir`` resolves against, and with it
        # every provider's credential-record directory.
        self.config_path: str | None = config_path

        # Declarative external shim sources, parsed and validated here so the
        # document the panel reads and the one the apply path loads cannot
        # disagree about its shape (#1330).  The signature is computed from
        # the raw document, because that is what the reload path compares.
        # The whole document is read, not only the section: a provider that
        # names a vendor that moved out of core installs it (#1660).
        from ..shims.shim_sources import parse_shims_section, shims_signature

        raw_shims = raw.get("shims")
        self.shims = parse_shims_section(raw_shims, config_path, document=raw)
        self.shims_signature = shims_signature(raw)

        flat_providers: dict[str, Any] = raw.get("providers", {})
        all_providers, groups = _compile_provider_groups(self, raw, flat_providers)

        # The unfiltered view, for consumers that have to see a *disabled*
        # provider too: the shim-removal advisory warns about a config that would
        # break the moment it is switched back on.  It holds the flat entries
        # and the compiled ``provider_groups`` channels; the document itself is
        # not this mapping, so a group is never flattened into it.
        self.raw_providers: dict[str, Any] = all_providers

        # Filter out disabled providers (enabled defaults to True)
        self._raw_providers: dict[str, Any] = {
            name: cfg
            for name, cfg in all_providers.items()
            if cfg.get("enabled", True) is not False
        }

        self.provider_identities, self.provider_shim_names = (
            resolve_provider_identities(self._raw_providers)
        )
        # ``provider_types`` keeps meaning the wire format for existing
        # consumers (routing, proxy, observability, admin).  Read the pair from
        # ``provider_identities`` when the category matters.
        self.provider_types: dict[str, str] = {
            name: ident.format for name, ident in self.provider_identities.items()
        }

        self.provider_supports_custom_tools = parse_custom_tools_overrides(
            self._raw_providers
        )

        self.provider_allow_permission_widening = parse_allow_permission_widening(
            self._raw_providers
        )

        self.provider_hoist_system_messages = parse_hoist_system_overrides(
            self._raw_providers
        )

        self.provider_preflight_token_count = parse_preflight_token_count_overrides(
            self._raw_providers
        )

        self.provider_max_tool_description_length = (
            parse_max_tool_description_length_overrides(self._raw_providers)
        )

        self.provider_key_affinity = parse_key_affinity_overrides(self._raw_providers)

        self.models, self.model_capabilities, self.model_upstream_names = parse_models(
            raw.get("models", {}),
            self._raw_providers,
            # The unfiltered map: a lane naming a switched-off provider is
            # skipped like a missing one, and the log has to say which it is.
            known_providers=all_providers,
        )
        shim_filled_capabilities = apply_shim_default_capabilities(
            raw.get("models", {}),
            self.models,
            self.model_capabilities,
            self.provider_shim_names,
        )
        # Which models actually *declared* capabilities (explicitly, or via a
        # shim's ``default_capabilities``).  ``model_capabilities`` alone cannot
        # answer this: ``parse_models`` gives every other model the generic
        # ``["text"]`` fallback (#1908).
        self.declared_capability_models = declared_capability_models(
            raw.get("models", {}),
            shim_filled_capabilities,
            self.model_capabilities,
        )
        # Make a model with no declared capabilities visible at load time: its
        # requests are not narrowed by capability (#1908).  The warning names
        # the providers and both ways to declare.
        self.undeclared_capability_providers = warn_undeclared_capabilities(
            self.models,
            self.declared_capability_models,
            self.provider_shim_names,
        )

        raw_models = raw.get("models", {})
        self.declared_model_lanes = declared_model_lanes(raw_models, all_providers)
        # Filled by the CLI's load-time validation run, read once by the
        # factory when it opens the ops log (issue #1386).
        self.provider_validation_result: dict[str, Any] | None = None
        (
            self.model_url_templates,
            self.model_stream_url_templates,
            self.model_reasoning_overrides,
            self.model_flatten_system,
            self.model_timeouts,
            self.model_max_tool_description_length,
            self.model_supports_custom_tools,
            self.model_hoist_system_messages,
            self.model_preflight_token_count,
        ) = parse_model_overrides(raw_models)
        self.model_context_windows, self.model_max_output_tokens = resolve_model_limits(
            raw_models, raw.get("model_defaults"), self.models
        )
        self.model_failover = parse_model_failover(raw_models)

        _server = raw.get("server", {})
        apply_server_settings(self, _server)
        apply_auth_settings(self, _server)
        apply_rate_limit_settings(self, _server)
        apply_circuit_breaker_settings(self, _server)

        apply_debug_settings(self, raw.get("debug", {}))

        # The top-level routing defaults.  Parsed here so a malformed section
        # fails the load, not the first request, and so the panel can show the
        # same values the router will apply.
        apply_routing_settings(self, raw.get("routing"))
        apply_mcp_settings(self, raw.get("mcp"))
        apply_tool_search_settings(self, raw.get("tool_search"))
        apply_extensions_settings(self, raw.get("extensions"))
        apply_connectivity_settings(self, raw.get("connectivity"))

        # An emulated batch spends the interactive pool, so its caps are read
        # here like every other load-time setting: a malformed section fails
        # the load, not the first batch create (#1509 B5).
        from .parse import parse_batch_settings, parse_emulated_batch

        self.emulated_batch = parse_emulated_batch(raw.get("emulated_batch"))
        # Result storage and its periodic purge (#2000).  Read here so a
        # malformed section fails the load rather than the first poll.
        self.batch = parse_batch_settings(raw.get("batch"))

        validate(self, raw.get("models", {}))

        # Build ProviderInfo objects (with key rotation support)
        self.providers: dict[str, ProviderInfo] = {
            name: build_provider_info(
                self.provider_types[name],
                cfg,
                global_proxy=self.proxy,
                shim_name=self.provider_shim_names.get(name),
                config_name=name,
                credential_scope=self.credential_scopes.get(name),
                data_dir=self.data_dir,
            )
            for name, cfg in self._raw_providers.items()
        }

        # One group is one credential scope; see _share_group_credentials for
        # why this runs before quota binding and the login-profile check.
        _share_group_credentials(self.providers, groups, self.provider_shim_names)

        # Two entries may not resolve to one login profile: a sign-in would
        # then serve both, which is the one thing a persistent profile must
        # never do silently.
        from .providers import validate_provider_profiles

        validate_provider_profiles(self.providers)

        # Where each provider's models catalogue is read from, resolved once:
        # the entry's own key, the shim's declaration, the format default.
        from .providers import resolve_models_path

        self.provider_models_paths: dict[str, str] = {
            name: resolve_models_path(
                self._raw_providers[name],
                self.provider_shim_names.get(name),
                self.provider_types.get(name, "unknown"),
            )
            for name in self.providers
        }

        # Attach the process-wide quota state: the key ring learns which
        # credentials a probe or an in-band 429 has demoted.  State outlives a
        # config reload, so it is bound here rather than owned by the config.
        from ..quota.service import bind_provider_quota

        from ..quota.service import quota_intervals

        intervals = quota_intervals(self)
        for provider_name, provider_info in self.providers.items():
            bind_provider_quota(provider_name, provider_info)
            provider_info.quota_interval = intervals.get(provider_name, 0)

        # Upstream-account identity per provider, derived from the credential
        # source at build time.  Two providers sharing a token front one
        # account — the key tier-2 same-format routing compares on.  Computed
        # here because the env var *name* is already expanded away by then.
        self.provider_account_tokens: dict[str, str] = {
            name: pinfo.account_token(name) for name, pinfo in self.providers.items()
        }

        # Provider selection, as stages over one request's selection context.
        # The order is checked when the chain is built, so a stage added later
        # fails at construction rather than on the first request.
        self._same_format = SameFormatStage()
        stages: list[RoutingStage] = [EligibilityStage(), AnchorStage()]
        if self.prefer_same_format:
            stages.append(self._same_format)
        # Rules run last: they start from the provider the anchor and the
        # tiers chose, so a rule composes with them instead of replacing them.
        stages.append(RulesStage())
        self._selection = RoutingChain(stages)

        # The typed pools' candidates, filled while the pools are built.
        self.typed_model_candidates = {}
        # Typed models are scored by the same two stages the chat route starts
        # with: eligibility, then the anchor.  No same-format tier and no rules
        # apply to them.
        self._typed_selection = RoutingChain([EligibilityStage(), AnchorStage()])
        self._typed_routes: dict[tuple[str, str], Any] = {}

        # --- Typed (non-LLM) endpoint pools ---
        # One loop over the model-type registry: every non-LLM type gets its
        # providers / provider_infos / models pools from the unified provider
        # entries plus its legacy ``<type>_providers`` section, and its
        # default format from the registry.  A newly registered type needs no
        # edit here.
        #
        # Order dependency: the typed endpoints of a ``providers:`` entry draw
        # their credential from that entry's ProviderInfo, so ``self.providers``
        # must already be built above.  The pool is read straight off the
        # attribute — no ``getattr`` fallback — so moving this loop earlier
        # fails the load with an AttributeError instead of quietly leaving every
        # typed endpoint without an owner.  A test pins the shared key ring.
        credential_owners = self.providers
        for descriptor in _typed_descriptors():
            name = descriptor.name
            # A retired spelling of the type (``embedding_providers``,
            # ``embedding_models``, ``default_embedding_format``) is an error
            # that names the key which replaces it, not a section read as the
            # same pools.
            reject_retired_sections(raw, name)
            pools = parse_typed_config(
                self._raw_providers,
                {},
                descriptor=descriptor,
                require_declared_format=True,
                map_models=False,
                global_proxy=self.proxy,
                credential_owner=credential_owners,
            )
            legacy = parse_typed_config(
                raw.get(f"{name}_providers") or {},
                raw.get(f"{name}_models") or {},
                descriptor=descriptor,
                format_key="format",
                global_proxy=self.proxy,
            )
            # Unified entries win; the legacy section fills the gaps.
            providers, provider_infos, models = pools
            for key, value in legacy[0].items():
                providers.setdefault(key, value)
            for key, value in legacy[1].items():
                provider_infos.setdefault(key, value)
            for key, value in legacy[2].items():
                models.setdefault(key, value)
            setattr(self, f"{name}_providers", providers)
            setattr(self, f"{name}_provider_infos", provider_infos)
            setattr(self, f"{name}_models", models)
            default_format = raw.get(f"default_{name}_format")
            setattr(
                self,
                f"default_{name}_format",
                default_format
                if default_format is not None
                else (descriptor.default_format or ""),
            )

        # --- Extract type-tagged models from unified models pool ---
        distribute_typed_models(self, raw.get("models", {}))

    _VALID_RL_ALGORITHMS = frozenset(
        {"token_bucket", "fixed_window", "sliding_window", "gcra"}
    )

    # ---- Unified endpoint extraction ------------------------------------

    def configured_secrets(self) -> frozenset[str]:
        """Every credential the gateway holds for its upstream providers.

        Read at call time, so keys refreshed or minted since startup are
        included.  For scrubbing text that may echo one, never for display.
        """
        pools = [self.providers]
        pools += [
            getattr(self, f"{d.name}_provider_infos") for d in _typed_descriptors()
        ]
        found: set[str] = set()
        for pool in pools:
            for info in pool.values():
                found.update(info.key_ring.keys())
                if info.token_input:
                    found.add(info.token_input)
        return frozenset(found)

    def typed_pool(
        self, type_name: str
    ) -> tuple[dict[str, dict[str, Any]], dict[str, ProviderInfo], dict[str, str]]:
        """The ``(providers, provider_infos, models)`` pools of *type_name*.

        The registry-driven counterpart of the per-type attributes, for a
        caller that only has the type's name.
        """
        return (
            getattr(self, f"{type_name}_providers"),
            getattr(self, f"{type_name}_provider_infos"),
            getattr(self, f"{type_name}_models"),
        )

    def _typed_model_route(self, type_name: str, model: str) -> Any:
        """The selection route for one typed model, built once per config.

        Raises:
            KeyError: If the model is not configured for that type.
        """
        from ..routing import ModelRoute, ProviderEntry

        key = (type_name, model)
        cached = self._typed_routes.get(key)
        if cached is not None:
            return cached
        models: dict[str, str] = getattr(self, f"{type_name}_models")
        infos: dict[str, ProviderInfo] = getattr(self, f"{type_name}_provider_infos")
        if model not in models:
            raise KeyError(model)
        entries = list(self.typed_model_candidates.get(type_name, {}).get(model) or [])
        if not entries:
            # A model from a legacy ``<type>_models`` section names one
            # provider and carries no weight.
            entries = [ProviderEntry(name=models[model])]
        entries = [entry for entry in entries if entry.name in infos]
        if not entries:
            raise KeyError(model)
        route = ModelRoute(providers=entries, route_id=f"{type_name}:{model}")
        self._typed_routes[key] = route
        return route

    def resolve_typed(
        self,
        type_name: str,
        model: str,
        *,
        excluded: frozenset[str] = frozenset(),
    ) -> TypedRoute:
        """Resolve *model* to its provider config for *type_name*.

        The one implementation behind ``resolve_embedding``, ``resolve_rerank``
        and ``resolve_decision``; a newly registered type resolves through it
        without a new method.  A typed model with several providers goes
        through the same selector the chat route uses: eligibility first, then
        the anchor over the configured weights, so a spent or blocked first
        provider is passed over instead of always being chosen.

        Args:
            type_name: The model type (``embeddings``, ``rerank``, …).
            model: The model name the client asked for.
            excluded: Providers this request already failed over from.

        Raises:
            KeyError: If the model is not configured for that type.
            ProviderNotReady: If no candidate can serve it right now.
        """
        from ..model_types import get_model_type

        descriptor = get_model_type(type_name)
        path_key = (
            descriptor.config_path_key if descriptor is not None else None
        ) or f"{type_name}_path"
        route = self._typed_model_route(type_name, model)
        providers: dict[str, dict[str, Any]] = getattr(self, f"{type_name}_providers")
        infos: dict[str, ProviderInfo] = getattr(self, f"{type_name}_provider_infos")

        ctx = SelectionContext(model, "")
        ctx.install_route(
            model_route=route,
            providers=infos,
            provider_types={},
            provider_shim_names={},
            provider_account_tokens={},
        )
        if excluded:
            ctx.with_failover_excluded(excluded)
        self._typed_selection.run(ctx)
        if ctx.chosen is None:
            from ..routing.unavailable import classify

            raise ProviderNotReady(
                model, **classify(self, ctx, providers=infos).as_kwargs()
            )

        provider_name = ctx.chosen.name
        pcfg = providers[provider_name]
        return TypedRoute(
            provider_name=provider_name,
            format=pcfg["format"],
            path=pcfg[path_key],
            provider_info=infos[provider_name],
            params=pcfg.get("params") or None,
            upstream_model=ctx.chosen.upstream_model
            or self.model_upstream_names.get(model),
        )

    def resolve_embedding(
        self, model: str, *, excluded: frozenset[str] = frozenset()
    ) -> TypedRoute:
        """Resolve an embedding model to its provider config.

        Args:
            model: The model name the client asked for.
            excluded: Providers this request already failed over from.

        Raises:
            KeyError: If the model is not in embeddings_models.
            ProviderNotReady: If no candidate can serve it right now.
        """
        return self.resolve_typed("embeddings", model, excluded=excluded)

    def resolve_rerank(
        self, model: str, *, excluded: frozenset[str] = frozenset()
    ) -> TypedRoute:
        """Resolve a rerank model to its provider config.

        Args:
            model: The model name the client asked for.
            excluded: Providers this request already failed over from.

        Raises:
            KeyError: If the model is not in rerank_models.
            ProviderNotReady: If no candidate can serve it right now.
        """
        return self.resolve_typed("rerank", model, excluded=excluded)

    def resolve_decision(
        self, model: str, *, excluded: frozenset[str] = frozenset()
    ) -> TypedRoute:
        """Resolve a decision model to its provider config.

        Args:
            model: The model name the client asked for.
            excluded: Providers this request already failed over from.

        Raises:
            KeyError: If the model is not in decisions_models.
            ProviderNotReady: If no candidate can serve it right now.
        """
        return self.resolve_typed("decisions", model, excluded=excluded)
