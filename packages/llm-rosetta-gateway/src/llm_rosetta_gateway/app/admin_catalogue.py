"""The stateless facts the admin panel reads: registries, constants, validators.

``admin/`` renders and validates against the gateway's model-type and
provider-type registries and a few constants.  Those are process-wide and need
no app, so they sit behind one object that ``create_app`` binds with
``admin_api.bind_catalogue`` instead of travelling through every helper.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractAsyncContextManager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import re


class GatewayCatalogue:
    """Answer the admin panel's questions about the gateway's registries."""

    def model_types(self) -> list[Any]:
        """Every registered model type descriptor, in registration order."""
        from ..model_types import all_model_types

        return all_model_types()

    def registered_type_names(self) -> list[str]:
        """The names of the registered model types."""
        from ..model_types import registered_type_names

        return registered_type_names()

    def retired_type_message(self, name: object) -> str | None:
        """The retired-names message when *name* is a retired model type."""
        from ..model_types import retired_type_message

        return retired_type_message(name)

    def entry_capabilities(self) -> frozenset[str]:
        """The capability names a ``models`` entry may declare."""
        from ..config.parse import ENTRY_CAPABILITIES

        return ENTRY_CAPABILITIES

    def model_capabilities(self, payload: Any) -> dict[str, list[str]]:
        """Capabilities measured from an upstream models listing body."""
        from ..transport.http.model_capabilities import normalize_capabilities

        order = ("text", "vision", "tools", "reasoning")
        return {
            model_id: [cap for cap in order if cap in caps]
            for model_id, caps in normalize_capabilities(payload).items()
        }

    def record_model_capabilities(
        self, provider_name: str, info: Any, measured: Mapping[str, Any]
    ) -> None:
        """Record a listing reading in the provider capability cache."""
        from ..config.model_capabilities import record

        record(
            provider_name,
            info,
            {model: frozenset(caps) for model, caps in measured.items()},
        )

    def vendor_model_capabilities(
        self,
        *,
        shim_name: str | None,
        provider_type: str | None,
        provider_name: str | None,
        model: str,
    ) -> list[str] | None:
        """The built-in vendor/family capability default for *model*."""
        from ..config.model_capabilities import vendor_capabilities

        found = vendor_capabilities(
            shim_name=shim_name,
            provider_type=provider_type,
            provider_name=provider_name,
            model=model,
        )
        return list(found) if found is not None else None

    def declared_model_type(self, entry: Any, where: str | None = None) -> str:
        """The model type a ``models`` entry declares."""
        from ..admin_api import RetiredNameError
        from ..config.errors import RetiredConfigName
        from ..config.parse import declared_model_type

        try:
            return declared_model_type(entry, where)
        except RetiredConfigName as exc:
            raise RetiredNameError(exc.detail, where=exc.where, path=exc.path) from exc

    def face_value(self, entry: dict[str, Any], key: str, type_name: str) -> Any:
        """One endpoint setting: the face block first, then the flat key."""
        from ..config.typed import face_value

        return face_value(entry, key, type_name)

    def endpoint_shim_name(
        self, entry: Mapping[str, Any], *, type_name: str, shim_key: str
    ) -> str | None:
        """The shim name a typed endpoint resolves to, or ``None``."""
        from ..config.typed import resolve_endpoint_shim

        try:
            shim = resolve_endpoint_shim(
                dict(entry), type_name=type_name, shim_key=shim_key
            )
        except ValueError:
            return None
        name = getattr(shim, "name", None) if shim is not None else None
        return name if isinstance(name, str) else None

    def declares_typed_endpoint(
        self, entry: Mapping[str, Any], *, type_name: str
    ) -> bool:
        """Whether *entry* declares the typed endpoint *type_name*."""
        from ..config.typed import declares_typed_endpoint

        desc = next(
            (d for d in self.model_types() if getattr(d, "name", None) == type_name),
            None,
        )
        if desc is None or getattr(desc, "is_llm", False):
            return False
        return bool(declares_typed_endpoint(dict(entry), desc))

    def base_formats(self) -> tuple[str, ...]:
        """The base formats a provider may use, in picker order."""
        from ..config.providers import BASE_FORMATS

        return BASE_FORMATS

    def base_type_hints(self, provider_type: str) -> dict[str, str]:
        """The placeholder ``base_url`` / ``api_key_env`` hints of a base format."""
        from ..config.providers import get_base_type_hints

        return get_base_type_hints(provider_type)

    def client_auth_example(self, auth: str | None) -> dict[str, str]:
        """The client header a wire's API Keys sample shows."""
        from ..transport.credential_schemes import client_example

        return client_example(auth)

    def default_supports_custom_tools(self, provider_type: str) -> bool:
        """Whether a base format supports custom tools by default."""
        from ..config.providers import get_default_supports_custom_tools

        return get_default_supports_custom_tools(provider_type)

    def known_provider_types(self) -> list[str]:
        """The built-in provider type names."""
        from ..config.providers import known_provider_types

        return known_provider_types()

    def default_models_path(self, provider_type: str) -> str:
        """The model-listing path appended to a provider's ``base_url``."""
        from ..config.providers import default_models_path

        return default_models_path(provider_type)

    def version_suffix_search(self, base_url: str) -> re.Match[str] | None:
        """Match a trailing ``/v1`` style version segment of *base_url*."""
        from ..transport.provider_info import VERSION_SUFFIXES

        return VERSION_SUFFIXES.search(base_url)

    def max_custom_css(self) -> int:
        """The most characters ``server.admin_custom_css`` may hold."""
        from ..config.settings import MAX_ADMIN_CUSTOM_CSS

        return MAX_ADMIN_CUSTOM_CSS

    def gateway_version(self) -> str:
        """The gateway distribution's version."""
        from .. import __version__

        return __version__

    def parse_quota(self, quota: str) -> dict[str, Any]:
        """Parse a rate quota such as ``"100/s"``; raises ``ValueError`` if bad."""
        from .._vendor.ratelimit import parse_quota

        return parse_quota(quota)

    def mcp_settings(self, raw: Any) -> dict[str, Any]:
        """The effective ``mcp`` settings, with the policy defaults filled in.

        The two parsers the loader uses are the ones the editor uses, so a
        value the panel accepts is a value the gateway can serve.
        """
        from dataclasses import fields

        from ..transport.mcp_exec import ExecPolicy
        from ..transport.mcp_fetch import FetchPolicy

        exec_policy = ExecPolicy.from_config(
            raw.get("exec") if isinstance(raw, dict) else None
        )
        fetch_policy = FetchPolicy.from_config(raw)
        return {
            "fetch": {
                # One list, in the operator's own sort, so a form that shows
                # both kinds together does not depend on which kind came first.
                "allow_hosts": sorted(
                    list(fetch_policy.allow_names)
                    + [str(network) for network in fetch_policy.allow_networks]
                ),
            },
            "exec": {
                field.name: getattr(exec_policy, field.name)
                for field in fields(ExecPolicy)
            },
        }

    def extension_exists(self, ext_id: str) -> bool:
        """Whether an extension of *ext_id* is loaded or installed on disk."""
        from ..shims.extension_view import extension_exists

        return extension_exists(ext_id)

    def detect_routing_loops(
        self,
        models: Mapping[str, Any],
        upstream_names: Mapping[str, str],
        *,
        providers: Mapping[str, str] | None = None,
        host: str = "0.0.0.0",
        port: int | None = 8765,
    ) -> list[str]:
        """Warnings for models whose upstream names route back into the gateway."""
        from ..config import detect_routing_loops

        return detect_routing_loops(
            dict(models),
            dict(upstream_names),
            providers=dict(providers) if providers is not None else None,
            host=host,
            port=port,
        )

    def embeddings_formats(self) -> list[str]:
        """The wire formats an ``embeddings`` provider may use."""
        from ..config import GatewayConfig

        return GatewayConfig.embeddings_formats()

    def rerank_formats(self) -> list[str]:
        """The wire formats a ``rerank`` provider may use."""
        from ..config import GatewayConfig

        return GatewayConfig.rerank_formats()

    def config_lock(self, path: str) -> AbstractAsyncContextManager[None]:
        """Hold the in-process and cross-process lock on the config file *path*."""
        from ..config import async_config_lock

        return async_config_lock(path)

    def config_document(self, data: dict[str, Any]) -> Any:
        """Wrap a raw config document with reference-aware mutations."""
        from ..config.document import ConfigDocument

        return ConfigDocument(data)

    def provider_channel_keys(self) -> tuple[str, ...]:
        """The keys one ``provider_groups`` channel may declare."""
        from ..config.groups import _CHANNEL_KEYS

        return _CHANNEL_KEYS

    def provider_group_setting_keys(self) -> tuple[str, ...]:
        """The group-level settings the panel may edit.

        The credential keys are deliberately absent: a group's key is edited
        through the credential surface, never rebuilt from a card form, and a
        card never receives its value.
        """
        return ("label", "logo", "logo_dark", "models_path", "proxy")

    def provider_id_problem(self, name: object) -> str | None:
        """Why *name* cannot be a flat provider id, or ``None`` when it can."""
        from ..config.groups import _ID_RE, RESERVED_IDS

        if not isinstance(name, str) or not _ID_RE.match(name):
            return f"{name!r} is not a valid provider id"
        if name in RESERVED_IDS:
            return f"{name!r} is a reserved config section name"
        return None

    def vendor_group_entry(self, preset: Any, **kwargs: Any) -> dict[str, Any]:
        """The grouped document entry a vendor preset declares."""
        from ..config.vendor_groups import group_entry_from_preset

        return group_entry_from_preset(preset, **kwargs)

    def vendor_group_single_entry(self, preset: Any, **kwargs: Any) -> dict[str, Any]:
        """One flat provider entry for a preset channel."""
        from ..config.vendor_groups import single_entry_from_preset

        return single_entry_from_preset(preset, **kwargs)

    def vendor_group_plan(self, preset: Any, **kwargs: Any) -> Any:
        """The whole write a group registration performs."""
        from ..config.vendor_groups import plan_registration

        return plan_registration(preset, **kwargs)

    def vendor_group_bind(
        self, preset: Any, discovered: dict[str, dict[str, Any]], **kwargs: Any
    ) -> tuple[dict[str, tuple[str, str | None]], tuple[str, ...]]:
        """Bind discovered models to their measured channel."""
        from ..config.vendor_groups import bind_discovered_models

        return bind_discovered_models(preset, discovered, **kwargs)

    def provider_groups_preflight_error(
        self, data: dict[str, Any], data_dir: str | None = None
    ) -> str | None:
        """Compile and build every group channel, returning the first refusal.

        ``provider_groups`` is validated by the same parser the loader uses,
        and the compiled channels are built with the same factory as a flat
        provider.  Without this the route would save first and discover a bad
        channel on reload, leaving a document the next start cannot load.
        """
        from ..config.groups import parse_provider_groups

        try:
            compilation = parse_provider_groups(
                data.get("provider_groups"), data.get("providers") or {}
            )
        except ValueError as exc:
            return str(exc)
        entries = {
            name: cfg
            for name, cfg in compilation.runtime_entries().items()
            if cfg.get("enabled", True) is not False
        }
        return self.provider_preflight_error(entries, data_dir, groups=compilation)

    def provider_preflight_error(
        self,
        providers: Mapping[str, Any],
        data_dir: str | None = None,
        *,
        groups: Any = None,
    ) -> str | None:
        """Build each provider in *providers* and return the first refusal.

        Args:
            providers: Provider configs keyed by runtime id.
            data_dir: The data directory the build reads.
            groups: The compiled ``provider_groups``, when *providers* holds
                compiled group entries.  The group credential rules run here
                too: the loader shares one credential across a group's
                channels and refuses a group that cannot, and a route must not
                save a document the next start rejects.
        """
        from ..config.core import _share_group_credentials
        from ..config.providers import build_provider_info, validate_provider_profiles
        from ..config.resolve import resolve_provider_identities

        enabled = dict(providers)
        try:
            identities, shim_names = resolve_provider_identities(enabled)
            built: dict[str, Any] = {}
            for name, cfg in enabled.items():
                identity = identities.get(name)
                if identity is None:  # pragma: no cover - resolver covers every entry
                    continue
                built[name] = build_provider_info(
                    identity.format,
                    cfg,
                    shim_name=shim_names.get(name),
                    config_name=name,
                    data_dir=data_dir,
                    # Every enabled provider is rebuilt on every save; its
                    # startup notices would otherwise repeat once per save.
                    quiet=True,
                )
            if groups is not None:
                _share_group_credentials(built, groups, shim_names)
            validate_provider_profiles(built)
        except Exception as exc:  # noqa: BLE001 - the message is the caller's to read
            return str(exc)
        return None

    def admin_cookie_name(self) -> str:
        """The name of the admin session cookie."""
        from ..middleware.auth import ADMIN_COOKIE_NAME

        return ADMIN_COOKIE_NAME

    def request_is_https(self, request: Any) -> bool:
        """Whether *request* arrived over HTTPS, as the trusted-proxy policy sees it."""
        from ..middleware.auth import request_is_https

        return request_is_https(request)

    def public_token_status(self, status: Any) -> dict[str, Any]:
        """A credential-minting provider's token status, without any secret."""
        from ..transport.token_refresh import public_token_status

        return public_token_status(status)

    async def refresh_credential(self, pinfo: Any, *, debounce: bool = True) -> bool:
        """Re-mint the credential of *pinfo*; ``False`` when it cannot be."""
        from ..transport.token_refresh import force_refresh

        return await force_refresh(pinfo, debounce=debounce)

    async def reseed_credential(self, pinfo: Any) -> str | None:
        """Reseed after an admin credential mutation and wake its refresher."""
        from ..transport.token_refresh import reseed_credential

        return await reseed_credential(pinfo)

    def token_pending_sentinel(self) -> str:
        """The key a credential-minting provider holds until its first mint."""
        from ..transport.provider_info import TOKEN_PENDING_SENTINEL

        return TOKEN_PENDING_SENTINEL

    def account_token_for(self, account_id: str) -> str | None:
        """The opaque token that names an account in the panel's URLs."""
        from ..config.providers import account_token_for

        return account_token_for(account_id)

    async def read_provider_quota(
        self, config: Any, name: str, *, force: bool = False
    ) -> dict[str, Any]:
        """Probe (or read the cached probe of) one provider's usage allowance.

        A provider that is switched off is not in the served pool, yet its
        allowance is still worth showing.  It is read from the last reading
        the process holds; only an explicit refresh (the operator pressing
        Quota) sends a probe upstream.
        """
        from ..quota.service import read_provider_quota

        if name in getattr(config, "providers", {}):
            return await read_provider_quota(config, name, force=force)
        view, reason = self._disabled_quota_view(config, name)
        if view is None:
            return {
                "provider": name,
                "supported": False,
                "status": "unsupported",
                "reason": reason,
                "credentials": [],
            }
        return await read_provider_quota(view, name, force=force, cached_only=not force)

    @staticmethod
    def _disabled_quota_view(config: Any, name: str) -> tuple[Any, str | None]:
        """A one-provider view of *config* for reading a disabled entry's quota.

        The provider is built the way the loader builds it, so its probe and
        credential come out the same, but it joins no pool and no route.
        """
        from types import SimpleNamespace

        from ..config.providers import build_provider_info
        from ..config.resolve import resolve_provider_identities
        from ..quota.service import bind_provider_quota

        cfg = (getattr(config, "raw_providers", None) or {}).get(name)
        if not isinstance(cfg, dict):
            return None, "provider is not loaded"
        try:
            identities, shim_names = resolve_provider_identities({name: cfg})
            pinfo = build_provider_info(
                identities[name].format,
                cfg,
                global_proxy=getattr(config, "proxy", None),
                shim_name=shim_names.get(name),
                config_name=name,
                credential_scope=getattr(config, "credential_scopes", {}).get(name),
                data_dir=getattr(config, "data_dir", None),
                quiet=True,
            )
            bind_provider_quota(name, pinfo)
        except Exception as exc:  # noqa: BLE001 - the reason is shown to the operator
            return None, str(exc)
        return (
            SimpleNamespace(
                providers={name: pinfo},
                _raw_providers={name: cfg},
                provider_shim_names=shim_names,
            ),
            None,
        )

    def provider_allowance(self, pinfo: Any) -> Any:
        """One provider's allowance as a yes/no and a comparable number."""
        from ..quota.service import provider_allowance

        return provider_allowance(pinfo)

    def provider_cooldown(self, name: str, pinfo: Any) -> dict[str, Any] | None:
        """A provider-wide block, or ``None``."""
        from ..quota.service import provider_cooldown

        return provider_cooldown(name, pinfo)

    def lane_eligibility(
        self, pinfo: Any, name: str | None = None, *, lane: str
    ) -> Any:
        """Whether one lane of *pinfo* may serve, and why not."""
        from ..routing import lane_eligibility

        return lane_eligibility(pinfo, name, lane=lane)

    def provider_eligibility(self, pinfo: Any, name: str | None = None) -> Any:
        """Whether *pinfo* may serve as a provider, and why not."""
        from ..routing import provider_eligibility

        return provider_eligibility(pinfo, name)

    def rate_limited_reason(self) -> str:
        """The eligibility reason code for a rate-limited lane."""
        from ..routing.eligibility import RATE_LIMITED

        return RATE_LIMITED

    def parse_model_routing(self, raw: Any, *, label: str) -> Any:
        """Parse one model's ``routing`` block; raises ``ValueError`` if invalid."""
        from ..routing import parse_model_routing

        return parse_model_routing(raw, label=label)

    def provider_shim_usage(self, config: Any) -> dict[str, list[dict[str, Any]]]:
        """Map each shim to its provider references, disabled ones included.

        ``GatewayConfig.provider_shim_names`` only holds enabled providers.
        The unfiltered ``raw_providers`` view is the one the inventory needs:
        a disabled lane still counts as a reference and is marked as off.
        """
        from collections.abc import Mapping

        from ..config.resolve import resolve_provider_identities

        raw_providers = getattr(config, "raw_providers", None)
        if isinstance(raw_providers, Mapping):
            try:
                _, shim_names = resolve_provider_identities(dict(raw_providers))
            except ValueError:
                shim_names = getattr(config, "provider_shim_names", {}) or {}
        else:
            shim_names = getattr(config, "provider_shim_names", {}) or {}
        usage: dict[str, list[dict[str, Any]]] = {}
        for provider, shim in shim_names.items():
            if not isinstance(shim, str) or not shim:
                continue
            entry = (
                raw_providers.get(provider)
                if isinstance(raw_providers, Mapping)
                else None
            )
            enabled = (
                entry.get("enabled", True) is not False
                if isinstance(entry, Mapping)
                else True
            )
            usage.setdefault(shim, []).append({"name": provider, "enabled": enabled})
        return usage

    def shims_signature(self, raw: Mapping[str, Any] | None) -> str:
        """A stable hash of the sections that decide what shims load."""
        from ..shims.shim_sources import shims_signature

        return shims_signature(raw)

    def extension_install_without(self, install: Any, ext_id: str) -> list[Any]:
        """The install selectors left after removing *ext_id*."""
        from ..shims.manifest_sources.plan import without_vendor

        return without_vendor(install if isinstance(install, list) else [], ext_id)

    def resolve_source_config(
        self,
        section: Mapping[str, Any] | None,
        config_path: str | None,
        *,
        shims_section: Mapping[str, Any] | None = None,
    ) -> str:
        """Resolve an ``extensions`` section into its cache root; raises if invalid."""
        from ..shims.shim_sources import resolve_source_config

        return resolve_source_config(section, config_path, shims_section=shims_section)

    def apply_shim_sources(
        self,
        raw: Mapping[str, Any],
        config_path: str | None = None,
        *,
        force_refresh: bool = False,
    ) -> Any:
        """Apply the declared sources and return the load report.  Blocking."""
        from ..shims.shim_sources import apply_shim_sources

        return apply_shim_sources(raw, config_path, force_refresh=force_refresh)

    def check_source_updates(self, report: Any, *, proxy: str | None = None) -> Any:
        """Compare each installed source with what it publishes.  Blocking."""
        from ..shims.sources import check_source_updates

        return check_source_updates(report, proxy=proxy)

    def http_client(self, **options: Any) -> Any:
        """An async HTTP client; use it as ``async with``."""
        from .._vendor import httpclient

        return httpclient.AsyncClient(**options)

    def is_http_response(self, value: Any) -> bool:
        """Whether *value* is a buffered response of :meth:`http_client`."""
        from .._vendor import httpclient

        return isinstance(value, httpclient.Response)

    def yaml_load(self, text: str) -> Any:
        """Parse a YAML document."""
        from .._vendor import yaml

        return yaml.load(text)

    def scrub_credential_patterns(self, text: str) -> str:
        """*text* with anything shaped like a credential removed."""
        from ..observability.sanitize import scrub_credential_patterns

        return scrub_credential_patterns(text)

    def decompress_error_dump_body(self, data: bytes) -> dict[str, Any]:
        """Decode one stored error-dump body."""
        from ..observability.error_dump import decompress_body

        return decompress_body(data)

    def ops_event_types(self) -> list[str]:
        """Every ops-log event type."""
        from ..observability.ops_log import ALL_EVENT_TYPES

        return ALL_EVENT_TYPES

    def ops_sources(self) -> list[str]:
        """Every ops-log source."""
        from ..observability.ops_log import ALL_SOURCES

        return ALL_SOURCES

    def internal_key_label(self) -> str:
        """The label under which the gateway's own requests are counted."""
        from ..keystore import INTERNAL_LABEL

        return INTERNAL_LABEL

    def internal_usage_bucket(self) -> str:
        """The usage subject of the gateway's own requests."""
        from ..keystore import INTERNAL_USAGE_BUCKET

        return INTERNAL_USAGE_BUCKET

    async def check_for_update(
        self, proxy: str | None = None, *, force: bool = False
    ) -> dict[str, Any]:
        """What PyPI offers and whether this process may update itself."""
        from .. import updates

        return await updates.check(proxy, force=force)

    async def running_status(self) -> dict[str, Any]:
        """The running versions and whether the core fits the gateway, no network."""
        from .. import updates

        current = updates.running_versions()
        return {"current": current, "compat": updates.core_compat(current)}

    def read_changelog(self, language: str) -> str:
        """The changelog bundled with this build, as markdown."""
        from .. import updates

        return updates.read_changelog(language)

    async def install_update(
        self, targets: dict[str, str] | str, proxy: str | None
    ) -> dict[str, Any]:
        """Install *targets* with pip; ``{"ok", "output", "dists", "versions"}``.

        *targets* is one version per distribution key (``core``, ``gateway``)
        or one version for both.
        """
        from .. import updates

        return await updates.install(targets, proxy)

    def restart_process(self) -> None:
        """Replace this process image with a fresh interpreter."""
        from .. import updates

        updates.restart_process()
