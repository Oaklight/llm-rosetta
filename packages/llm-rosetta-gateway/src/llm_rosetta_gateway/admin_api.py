"""The surface the admin panel depends on.

``admin/`` is served by the gateway but must not reach into its internals.
Everything it needs from the running gateway is declared here as a
:class:`~typing.Protocol`, grouped by capability, and implemented by one
adapter (``app/admin_context.py``) that ``create_app`` exposes as
``app.admin``.

Only members the admin code uses today belong here.  A new need adds a member
to the matching capability (or a new capability) and its adapter
implementation; it does not add a gateway import to ``admin/``.
``tests/gateway/test_admin_import_boundary.py`` enforces the boundary and
keeps the list of not-yet-migrated imports shrinking.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractAsyncContextManager
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable


if TYPE_CHECKING:
    import re

    from .config import ConfigIO, GatewayConfig

__all__ = [
    "AdminCatalogue",
    "AdminAudit",
    "AdminAuthState",
    "AdminConfigAccess",
    "AdminConfigDocument",
    "AdminConnectivity",
    "AdminContext",
    "AdminJobs",
    "AdminMaintenance",
    "AdminPanelState",
    "AdminRuntime",
    "AdminStores",
    "AdminExtensions",
    "AdminServices",
    "AdminShimSources",
    "ConfigIO",
    "ExtensionInstallRefused",
    "GatewayConfig",
    "MaintenanceLoadTimeStep",
    "RetiredNameError",
    "admin_context",
    "app_admin_context",
    "bind_catalogue",
    "catalogue",
]


@runtime_checkable
class AdminConfigAccess(Protocol):
    """Read and replace the config the gateway is serving."""

    def served_config(self) -> GatewayConfig | None:
        """Return the config the gateway serves, or ``None`` if none is set."""
        ...

    def publish_config(self, config: GatewayConfig) -> None:
        """Make *config* the one the gateway serves from now on."""
        ...

    async def reload_config(
        self, config_path: str, *, force_shims: bool = False
    ) -> GatewayConfig:
        """Re-read *config_path*, rebuild the config and swap it in everywhere.

        Reapplies the declarative shim sources when their section changed (or
        *force_shims* is set), serves the new config, updates the live settings
        that read it, records the reload and seeds credential-minting providers
        again.  Returns the config now served.
        """
        ...


class RetiredNameError(ValueError):
    """A config entry spells a name that was retired.

    Attributes:
        detail: The retired-names message alone (it ends with the
            ``llm-rosetta gateway migrate`` command).
        where: The JSON path of the offending value, or ``None``.
        path: The config file, or ``None`` until the caller adds it.
    """

    def __init__(
        self, detail: str, *, where: str | None = None, path: str | None = None
    ) -> None:
        self.detail = detail
        self.where = where
        self.path = path
        super().__init__(": ".join(part for part in (path, where, detail) if part))

    def located(
        self, *, where: str | None = None, path: str | None = None
    ) -> RetiredNameError:
        """A copy with *where* and *path* filled in where they were not known."""
        return RetiredNameError(
            self.detail, where=self.where or where, path=self.path or path
        )


@runtime_checkable
class AdminRegistries(Protocol):
    """What the gateway knows about model types, provider types and limits.

    Stateless facts: the registries and constants the config editor validates
    against and the panel renders from.
    """

    def model_types(self) -> list[Any]:
        """Every registered model type descriptor, in registration order."""
        ...

    def registered_type_names(self) -> list[str]:
        """The names of the registered model types."""
        ...

    def retired_type_message(self, name: object) -> str | None:
        """The retired-names message when *name* is a retired model type."""
        ...

    def entry_capabilities(self) -> frozenset[str]:
        """The capability names a ``models`` entry may declare."""
        ...

    def model_capabilities(self, payload: Any) -> dict[str, list[str]]:
        """Capabilities measured from an upstream models listing body.

        Reads the vendor-specific input-modality spellings into the gateway
        vocabulary, keyed by bare upstream model id.  An entry that states no
        modality is left out.
        """
        ...

    def record_model_capabilities(
        self, provider_name: str, info: Any, measured: Mapping[str, Any]
    ) -> None:
        """Record a listing reading in the provider capability cache."""
        ...

    def vendor_model_capabilities(
        self,
        *,
        shim_name: str | None,
        provider_type: str | None,
        provider_name: str | None,
        model: str,
    ) -> list[str] | None:
        """The built-in vendor/family capability default for *model*."""
        ...

    def declared_model_type(self, entry: Any, where: str | None = None) -> str:
        """The model type a ``models`` entry declares.

        Raises:
            RetiredNameError: The entry spells its type with a retired name.
        """
        ...

    def face_value(self, entry: dict[str, Any], key: str, type_name: str) -> Any:
        """One endpoint setting: the face block first, then the flat key."""
        ...

    def endpoint_shim_name(
        self, entry: Mapping[str, Any], *, type_name: str, shim_key: str
    ) -> str | None:
        """The shim name a typed endpoint resolves to, or ``None``.

        A provider is one account with several faces; the face's configured
        shim (or the provider-wide one when its category matches *type_name*)
        is what selects that face's model list and transforms.
        """
        ...

    def declares_typed_endpoint(
        self, entry: Mapping[str, Any], *, type_name: str
    ) -> bool:
        """Whether *entry* declares the typed endpoint *type_name*.

        Uses the loader's participation rule: the face (or its provider-wide
        shim) must name a shim or a format that the model type serves, and
        must not be switched off.
        """
        ...

    def base_formats(self) -> tuple[str, ...]:
        """The base formats a provider may use, in picker order."""
        ...

    def base_type_hints(self, provider_type: str) -> dict[str, str]:
        """The placeholder ``base_url`` / ``api_key_env`` hints of a base format."""
        ...

    def client_auth_example(self, auth: str | None) -> dict[str, str]:
        """The header an API Keys page sample shows for an auth scheme.

        Returns:
            ``{"name": <header name>, "value": <value template>}``.
        """
        ...

    def default_supports_custom_tools(self, provider_type: str) -> bool:
        """Whether a base format supports custom tools by default."""
        ...

    def known_provider_types(self) -> list[str]:
        """The built-in provider type names."""
        ...

    def default_models_path(self, provider_type: str) -> str:
        """The model-listing path appended to a provider's ``base_url``."""
        ...

    def version_suffix_search(self, base_url: str) -> re.Match[str] | None:
        """Match a trailing ``/v1`` style version segment of *base_url*."""
        ...

    def max_custom_css(self) -> int:
        """The most characters ``server.admin_custom_css`` may hold."""
        ...

    def gateway_version(self) -> str:
        """The gateway distribution's version."""
        ...

    def parse_quota(self, quota: str) -> dict[str, Any]:
        """Parse a rate quota such as ``"100/s"``; raises ``ValueError`` if bad."""
        ...

    def mcp_settings(self, raw: Any) -> dict[str, Any]:
        """Validate a top-level ``mcp`` section; return its effective values.

        The panel shows what the gateway will enforce, with the policy
        defaults filled in, so it never restates a default of its own.  The
        same call validates a candidate section before it is written.

        Raises:
            ValueError: If the section or one of its values is malformed.
        """
        ...

    def extension_exists(self, ext_id: str) -> bool:
        """Whether an extension of *ext_id* is loaded or installed on disk.

        The enable switch asks this before writing an id the loader would
        never see; unlike the listing it runs no external program check.
        """
        ...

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
        ...

    def embeddings_formats(self) -> list[str]:
        """The wire formats an ``embeddings`` provider may use."""
        ...

    def rerank_formats(self) -> list[str]:
        """The wire formats a ``rerank`` provider may use."""
        ...

    def config_lock(self, path: str) -> AbstractAsyncContextManager[None]:
        """Hold the in-process and cross-process lock on the config file *path*."""
        ...

    def provider_preflight_error(
        self, providers: Mapping[str, Any], data_dir: str | None = None
    ) -> str | None:
        """Build each provider in *providers* and return the first refusal.

        *providers* is the raw ``providers`` section with environment
        placeholders already expanded and disabled entries removed.  Nothing is
        kept: the point is to refuse a document the loader would reject before
        it is written.  *data_dir* is the resolved data directory.
        """
        ...

    def admin_cookie_name(self) -> str:
        """The name of the admin session cookie."""
        ...

    def request_is_https(self, request: Any) -> bool:
        """Whether *request* arrived over HTTPS, as the trusted-proxy policy sees it."""
        ...

    def public_token_status(self, status: Any) -> dict[str, Any]:
        """A credential-minting provider's token status, without any secret."""
        ...

    async def refresh_credential(self, pinfo: Any, *, debounce: bool = True) -> bool:
        """Re-mint the credential of *pinfo*; ``False`` when it cannot be."""
        ...

    async def reseed_credential(self, pinfo: Any) -> str | None:
        """Reseed after an admin credential mutation and wake its refresher."""
        ...

    def token_pending_sentinel(self) -> str:
        """The key a credential-minting provider holds until its first mint."""
        ...

    def account_token_for(self, account_id: str) -> str | None:
        """The opaque token that names an account in the panel's URLs."""
        ...


@runtime_checkable
class AdminQuotaRouting(Protocol):
    """What routing and quota say about a provider, read from process-wide state."""

    async def read_provider_quota(
        self, config: Any, name: str, *, force: bool = False
    ) -> dict[str, Any]:
        """Probe (or read the cached probe of) one provider's usage allowance."""
        ...

    def provider_allowance(self, pinfo: Any) -> Any:
        """One provider's allowance as a yes/no and a comparable number."""
        ...

    def provider_cooldown(self, name: str, pinfo: Any) -> dict[str, Any] | None:
        """A provider-wide block, or ``None``."""
        ...

    def lane_eligibility(
        self, pinfo: Any, name: str | None = None, *, lane: str
    ) -> Any:
        """Whether one lane of *pinfo* may serve, and why not."""
        ...

    def provider_eligibility(self, pinfo: Any, name: str | None = None) -> Any:
        """Whether *pinfo* may serve as a provider, and why not."""
        ...

    def rate_limited_reason(self) -> str:
        """The eligibility reason code for a rate-limited lane."""
        ...

    def parse_model_routing(self, raw: Any, *, label: str) -> Any:
        """Parse one model's ``routing`` block; raises ``ValueError`` if invalid."""
        ...


@runtime_checkable
class AdminShimSourceFacts(Protocol):
    """The declarative shim sources, read and applied without an app."""

    def provider_shim_usage(self, config: Any) -> dict[str, list[dict[str, Any]]]:
        """Map each shim to its provider references, disabled ones included.

        Each reference carries ``name`` and ``enabled`` so an admin row can
        show which provider is switched off without dropping it from the
        count.
        """
        ...

    def shims_signature(self, raw: Mapping[str, Any] | None) -> str:
        """A stable hash of the shim-deciding sections of *raw*."""
        ...

    def resolve_source_config(
        self,
        section: Mapping[str, Any] | None,
        config_path: str | None,
        *,
        shims_section: Mapping[str, Any] | None = None,
    ) -> str:
        """Resolve an ``extensions`` declaration into its cache root; raises if invalid."""
        ...

    def extension_install_without(self, install: Any, ext_id: str) -> list[Any]:
        """The ``extensions.install`` selectors left after removing *ext_id*.

        An explicit selector for it is dropped; a wildcard or tag selector
        gets an exclusion instead, so a reload cannot install it again.
        """
        ...

    def apply_shim_sources(
        self,
        raw: Mapping[str, Any],
        config_path: str | None = None,
        *,
        force_refresh: bool = False,
    ) -> Any:
        """Apply the declared sources and return the load report.  Blocking."""
        ...

    def check_source_updates(self, report: Any, *, proxy: str | None = None) -> Any:
        """Compare each installed source with what it publishes.  Blocking."""
        ...


@runtime_checkable
class AdminConfigDocument(Protocol):
    """A raw config document that keeps provider references in step.

    Every provider or lane reference is written through this surface, so no
    admin route keeps its own copy of the reference rules.  The methods change
    the wrapped document in place; persistence and audit stay with
    ``config_mutate``.
    """

    def provider_entry(self, name: str) -> Any:
        """Return one provider entry, or ``None`` when it is not configured."""
        ...

    def runtime_provider_entry(self, name: str) -> Any:
        """The entry a model may name: a flat provider or a compiled group id."""
        ...

    def set_provider(self, name: str, entry: Any) -> Any:
        """Store *entry* under *name* in the ``providers`` section."""
        ...

    def model_names(self) -> list[str]:
        """Return the configured model names in document order."""
        ...

    def has_model(self, name: str) -> bool:
        """Whether the document defines model *name*."""
        ...

    def model_entry(self, name: str) -> Any:
        """Return one model entry, or ``None`` when it is not defined."""
        ...

    def entry_lanes(self, entry: Any) -> list[tuple[str, str | None]]:
        """Return every lane a model entry declares, in declared order."""
        ...

    def model_lanes(self, model: str, provider: str) -> list[tuple[str, str | None]]:
        """Return every lane of *provider* model *model* declares."""
        ...

    def lane_outcome(
        self, model: str, provider: str, upstream: str | None = None
    ) -> str:
        """Say what adding one lane would do, without changing the document."""
        ...

    def normalize_model(self, name: str) -> Any:
        """Return model *name* as an object, converting a bare provider name."""
        ...

    def set_model(
        self,
        name: str,
        provider: str,
        *,
        upstream_model: str | None = None,
        fields: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Write a single-provider model entry."""
        ...

    def set_model_enabled(self, name: str, enabled: bool) -> bool:
        """Turn model *name* on or off."""
        ...

    def rename_model(self, old: str, new: str) -> bool:
        """Move model *old* to *new*, keeping every lane of the entry."""
        ...

    def delete_model(self, name: str) -> bool:
        """Remove model *name*, returning whether it was there."""
        ...

    def set_model_routing(self, model: str, routing: Any) -> None:
        """Write or clear a model's ``routing`` block."""
        ...

    def add_lane(
        self,
        model: str,
        provider: str,
        *,
        upstream: str | None = None,
        weight: int | None = None,
        capabilities: list[str] | None = None,
        string_capabilities: list[str] | None = None,
    ) -> str:
        """Add one provider lane to *model*, converting the entry if needed."""
        ...

    def resolve_lane(
        self, model: str, provider: str, upstream: str | None = None
    ) -> tuple[str, str | None]:
        """Return the lane a request addresses, or raise why it cannot."""
        ...

    def set_lane_attrs(
        self,
        model: str,
        provider: str,
        *,
        upstream: str | None = None,
        weight: int | None = None,
        enabled: bool | None = None,
        capabilities: Any = None,
        set_capabilities: bool = False,
    ) -> bool:
        """Change one lane's weight, switch or capability override."""
        ...

    def reorder_lanes(self, model: str, providers: Any) -> None:
        """Put a model's provider lanes in the order given."""
        ...

    def rename_provider(self, rename_from: str, name: str) -> None:
        """Rename a provider and rewrite every model reference to it."""
        ...

    def lanes(self, entry: Any, provider: str) -> list[tuple[str, str | None]]:
        """Return every lane of *provider* a model entry lists."""
        ...

    def remove_lane(
        self,
        model: str,
        provider: str,
        upstream: str | None = None,
        *,
        exact: bool = False,
    ) -> bool:
        """Remove one provider lane from *model*."""
        ...

    def remove_provider_lanes(self, model: str, provider: str) -> str | None:
        """Remove every lane of *provider* from *model*."""
        ...

    def remove_provider(self, name: str, *, cascade: str = "refuse") -> Any:
        """Remove a provider, trimming lanes or deleting models as asked."""
        ...

    def models_using_provider(self, provider: str) -> list[str]:
        """Return the model names that route through *provider*."""
        ...

    def delete_provider_entry(self, name: str) -> Any:
        """Remove and return one provider entry."""
        ...

    # ── provider groups ────────────────────────────────────────────────
    #
    # A group is one account with several LLM channels.  The panel edits the
    # grouped document; these methods keep the compiled ``<group>/<channel>``
    # ids and the model references that name them in step.

    def group_entry(self, group_id: str) -> Any:
        """Return one provider group's raw entry, or ``None``."""
        ...

    def set_group(self, group_id: str, entry: Any) -> Any:
        """Store *entry* under *group_id* in the ``provider_groups`` section."""
        ...

    def delete_group_entry(self, group_id: str) -> Any:
        """Remove one group's raw entry and return it."""
        ...

    def group_channels(self, group_id: str) -> dict[str, Any] | None:
        """Return one group's channel mapping, or ``None``."""
        ...

    def channel_entry(self, group_id: str, channel_id: str) -> Any:
        """Return one channel's raw entry, or ``None``."""
        ...

    def set_channel(self, group_id: str, channel_id: str, entry: Any) -> Any:
        """Store *entry* under *channel_id* in one group's channels."""
        ...

    def channel_runtime_id(self, group_id: str, channel_id: str) -> str:
        """The compiled runtime id of one channel."""
        ...

    def channel_models(self, group_id: str, channel_id: str) -> list[str]:
        """The models that route through one channel's compiled id."""
        ...

    def channel_lanes(self, group_id: str, channel_id: str) -> list[dict[str, str]]:
        """Every model lane that names one channel."""
        ...

    def channel_impact(self, group_id: str, channel_id: str) -> dict[str, Any]:
        """What removing one channel would do to the models that name it."""
        ...

    def rename_channel(
        self, group_id: str, rename_from: str, channel_id: str
    ) -> list[dict[str, str]]:
        """Rename one channel and rewrite every model reference to it."""
        ...

    def delete_channel(
        self, group_id: str, channel_id: str, *, cascade: str = "refuse"
    ) -> Any:
        """Remove one channel and the model lanes that name it."""
        ...

    def delete_group(self, group_id: str, *, cascade: str = "refuse") -> Any:
        """Remove a whole provider group and every lane that names it."""
        ...


@runtime_checkable
class AdminSupport(Protocol):
    """Vendored helpers, the update check and log vocabularies the panel uses."""

    def config_document(self, data: dict[str, Any]) -> AdminConfigDocument:
        """Wrap a raw config document with reference-aware mutations."""
        ...

    def provider_channel_keys(self) -> tuple[str, ...]:
        """The keys one ``provider_groups`` channel may declare."""
        ...

    def provider_group_setting_keys(self) -> tuple[str, ...]:
        """The group-level settings the panel may edit."""
        ...

    def provider_groups_preflight_error(
        self, data: dict[str, Any], data_dir: str | None = None
    ) -> str | None:
        """Compile and build every group channel, returning the first refusal."""
        ...

    def provider_id_problem(self, name: object) -> str | None:
        """Why *name* cannot be a flat provider id, or ``None`` when it can."""
        ...

    def vendor_group_entry(self, preset: Any, **kwargs: Any) -> dict[str, Any]:
        """The grouped document entry a vendor preset declares."""
        ...

    def vendor_group_single_entry(self, preset: Any, **kwargs: Any) -> dict[str, Any]:
        """One flat provider entry for a preset channel."""
        ...

    def vendor_group_plan(self, preset: Any, **kwargs: Any) -> Any:
        """The whole write a group registration performs."""
        ...

    def vendor_group_bind(
        self, preset: Any, discovered: dict[str, dict[str, Any]], **kwargs: Any
    ) -> tuple[dict[str, tuple[str, str | None]], tuple[str, ...]]:
        """Bind discovered models to their measured channel."""
        ...

    def http_client(self, **options: Any) -> Any:
        """An async HTTP client; use it as ``async with``."""
        ...

    def is_http_response(self, value: Any) -> bool:
        """Whether *value* is a buffered response of :meth:`http_client`."""
        ...

    def yaml_load(self, text: str) -> Any:
        """Parse a YAML document."""
        ...

    def scrub_credential_patterns(self, text: str) -> str:
        """*text* with anything shaped like a credential removed."""
        ...

    def decompress_error_dump_body(self, data: bytes) -> dict[str, Any]:
        """Decode one stored error-dump body."""
        ...

    def ops_event_types(self) -> list[str]:
        """Every ops-log event type."""
        ...

    def ops_sources(self) -> list[str]:
        """Every ops-log source."""
        ...

    def internal_key_label(self) -> str:
        """The label under which the gateway's own requests are counted."""
        ...

    def internal_usage_bucket(self) -> str:
        """The usage subject of the gateway's own requests."""
        ...

    async def check_for_update(
        self, proxy: str | None = None, *, force: bool = False
    ) -> dict[str, Any]:
        """What PyPI offers and whether this process may update itself."""
        ...

    async def running_status(self) -> dict[str, Any]:
        """The running versions and whether the core fits the gateway, no network."""
        ...

    def read_changelog(self, language: str) -> str:
        """The changelog bundled with this build, as markdown."""
        ...

    async def install_update(
        self, targets: dict[str, str] | str, proxy: str | None
    ) -> dict[str, Any]:
        """Install *targets* with pip; ``{"ok", "output", "dists", "versions"}``.

        *targets* is one version per distribution key (``core``, ``gateway``)
        or one version for both.
        """
        ...

    def restart_process(self) -> None:
        """Replace this process image with a fresh interpreter."""
        ...


@runtime_checkable
class AdminCatalogue(
    AdminRegistries,
    AdminQuotaRouting,
    AdminShimSourceFacts,
    AdminSupport,
    Protocol,
):
    """Everything the admin panel reads that needs no app.

    Process-wide facts and helpers: the registries and constants, the quota and
    eligibility state, the shim-source operations, and the vendored helpers.
    Bound once by ``create_app`` and reached with :func:`catalogue`.
    """


class MaintenanceLoadTimeStep(Exception):
    """A step that runs when a document is loaded, not on demand.

    Its context is the document a *previous* load read, so re-running it from a
    request would correct a stale copy and, for a caller that writes the result
    back, rewrite the config from it.  The surface refuses instead.
    """


@runtime_checkable
class AdminMaintenance(Protocol):
    """The maintenance steps of every store, for the maintenance page."""

    def maintenance_registries(self) -> list[Any]:
        """Every registry this app reports on, in the order an operator reads it.

        Each has ``name``, ``policy``, ``steps`` and ``results``.
        """
        ...

    async def run_maintenance_step(self, name: str) -> Any | None:
        """Run one step by name and return its result, or ``None`` if unknown.

        A step that fails still answers: the recorded result says why.

        Raises:
            MaintenanceLoadTimeStep: The step belongs to the load-time registry.
        """
        ...

    def step_is_load_time(self, name: str) -> bool | None:
        """Whether *name* may only run under a config load.

        Returns ``None`` when no registry owns *name*.  The answer is needed
        before a step is queued, so this never runs one.
        """
        ...


@runtime_checkable
class AdminJobs(Protocol):
    """Queue the destructive data operations as background jobs."""

    async def enqueue_rebuild(self, manager: Any) -> Any:
        """Queue the counter rebuild."""
        ...

    async def enqueue_clear(self, manager: Any, table: str) -> Any:
        """Hide every row of *table* and queue its deletion."""
        ...

    async def enqueue_cleanup(self, manager: Any, **options: Any) -> Any:
        """Hide the rows a cleanup selects and queue their deletion."""
        ...

    async def enqueue_delete_dumps(self, manager: Any, ids: Any) -> Any:
        """Queue the deletion of a selected set of error dumps."""
        ...

    async def enqueue_vacuum(self, manager: Any) -> Any:
        """Queue a database vacuum."""
        ...

    async def enqueue_trim(self, manager: Any) -> Any:
        """Queue a trim of the logs to their retention caps."""
        ...

    async def enqueue_backfill(self, manager: Any, step: str) -> Any:
        """Queue one maintenance step as a manual, reported repair."""
        ...


@runtime_checkable
class AdminAudit(Protocol):
    """Record what the operator did in the ops log.

    Each does nothing when the app has no ops context.
    """

    async def record_job_action(self, job_id: str, action: str) -> None:
        """An operator cancelled or retried a background job."""
        ...

    async def record_admin_login_failed(self, reason: str) -> None:
        """An admin sign-in failed; the reason names no password or address."""
        ...

    async def record_capture_change(self, action: str, **details: Any) -> None:
        """Capture was toggled or its results were cleared."""
        ...

    async def record_profiling_change(self, action: str, **details: Any) -> None:
        """Profiling was toggled or its results were cleared."""
        ...

    async def record_credential_change(self, provider: str, action: str) -> None:
        """A provider's credential was installed, removed, signed in or refreshed."""
        ...

    async def record_credential_access(self, provider: str, action: str) -> None:
        """A provider credential was revealed or copied for the operator."""
        ...

    async def record_config_change(self, *, before: Any, after: Any) -> None:
        """Audit one config save from its raw before and after documents.

        The implementation derives the entity, action and field paths; callers
        in ``admin/`` pass the documents and never see the ops layer.
        """
        ...

    async def record_password_change(self) -> None:
        """The admin password was changed."""
        ...

    async def record_token_rotation(self) -> None:
        """The internal proxy token was rotated."""
        ...

    async def record_sessions_cleared(self, count: int) -> None:
        """Every admin session was invalidated; *count* were open."""
        ...

    async def record_key_created(self, key_id: str, label: str) -> None:
        """A gateway API key was created."""
        ...

    async def record_key_updated(self, key_id: str, changed_fields: list[str]) -> None:
        """A gateway API key was edited."""
        ...

    async def record_key_deleted(self, key_id: str, label: str | None) -> None:
        """A gateway API key was deleted."""
        ...

    async def record_key_rotated(self, key_id: str, label: str | None) -> None:
        """A gateway API key was rotated."""
        ...

    async def record_self_update(self, version: str) -> None:
        """The gateway installed *version* and is restarting into it."""
        ...

    async def delete_error_dump(self, dump_id: str) -> bool | None:
        """Delete one error dump and audit it.

        Returns:
            ``True`` if it existed, ``False`` if not, ``None`` when the app has
            no persistence.
        """
        ...


@runtime_checkable
class AdminServices(Protocol):
    """The gateway services the admin panel runs on, started once per app."""

    async def start_services(
        self,
        config: GatewayConfig,
        config_path: str | None,
        config_io: ConfigIO | None,
        data_dir: str | None,
    ) -> None:
        """Build the metrics, logs, persistence, jobs and ops context.

        Stores them on the app (``metrics``, ``request_log``, ``ops_log``,
        ``persistence``, ``jobs``, ``ops_ctx``, ``config_path``, ``config_io``,
        ``profiler_state``, ``capture_state``).  *config_io* defaults to the
        JSONC reader; *data_dir* overrides the config's data directory.
        """
        ...

    async def record_admin_setup(self) -> None:
        """Write the audit row that says the admin panel is wired."""
        ...


@runtime_checkable
class AdminShimSources(Protocol):
    """What the manifest shim sources offer (#1660 S9)."""

    def shim_source_catalogue(
        self, config: Any, report: Any, *, refresh: bool = False
    ) -> dict[str, Any]:
        """Every manifest source *config* reads, with every vendor it publishes.

        Returns ``{"core": {surface, ir, version}, "sources": [...],
        "install": [...]}``.  Reads the manifests through the installer's
        cache; *refresh* refetches them.  Blocking: call it off the loop.
        """
        ...


@runtime_checkable
class AdminServiceState(Protocol):
    """The gateway's running services, which the observability routes read.

    Each returns the service the app holds, or ``None`` when the app was built
    without it (an in-memory gateway has no persistence and no job manager).
    """

    def persistence(self) -> Any | None:
        """The persistence manager, or ``None`` in memory mode."""
        ...

    def metrics(self) -> Any:
        """The metrics collector; ``None`` only for an app built by hand without it."""
        ...

    def request_log(self) -> Any:
        """The request log; ``None`` only for an app built by hand without it."""
        ...

    def ops_log(self) -> Any | None:
        """The ops log."""
        ...

    def job_manager(self) -> Any | None:
        """The background job manager, or ``None`` without persistence."""
        ...

    def rate_limit_state(self) -> Any | None:
        """The rate limiter state, or ``None`` when rate limiting is off."""
        ...

    def profiler_state(self) -> Any:
        """The request profiler's state; ``None`` only for an app built by hand without it."""
        ...

    def capture_state(self) -> Any:
        """The content capture state; ``None`` only for an app built by hand without it."""
        ...

    def admin_password_is_set(self) -> bool:
        """Whether an admin password protects the panel."""
        ...


class ExtensionInstallRefused(Exception):
    """An install the panel asked for did not happen.

    Attributes:
        status: The HTTP status that fits: 403 (``server.extension_install``
            is false), 404 (no such extension or program),
            400 (the program must be named), 409 (nothing to install, or one
            install of that extension is already running) or 502 (the install
            ran and failed).
        reason: A short code the panel can switch on.
        message: One sentence for the operator.
    """

    def __init__(self, status: int, reason: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.reason = reason
        self.message = message


@runtime_checkable
class AdminExtensions(Protocol):
    """What the installed extensions look like (epic #1703)."""

    def extension_listing(self) -> list[dict[str, Any]]:
        """Every extension found or installed, one JSON-safe record each.

        A record holds ``id``, ``version``, ``source`` (``entry point``,
        ``namespace`` or ``extensions directory``), ``origin`` (``directory``
        or ``image``), ``provenance`` (``directory``, ``image`` for a pip
        package, or ``manual`` for a hand-placed folder), ``removable``,
        ``disabled``, ``state`` (``loaded``, ``skipped``, ``failed`` or
        ``installed`` when it is on disk and not yet loaded), ``reason``,
        ``path``, ``maturity``, ``shims`` (the names it registered),
        ``transports``, ``external`` (one status per program it drives) and
        ``missing_dependencies``.  A disabled extension stays in the listing:
        the panel is where it is switched back on.  A program's status holds
        ``state`` (the check's: ``ok``, ``missing``, ``broken``, ``too_old``,
        ``unknown``), ``status`` (the card's: ``ready``, ``missing``, ``broken``,
        ``too_old``, ``unknown``), ``found``, ``minimum``, ``install`` (the pinned
        ``{version, source}`` or ``None``) and ``install_command`` (the
        ``llm-rosetta ext install-cli`` line that installs it, or ``None`` when
        it is ready or declares no install).  The check also looks in the
        directory ``ext install-cli`` fills.  Blocking: it runs the external
        programs' version checks, so call it off the loop.
        """
        ...

    async def install_extension_cli(
        self, ext_id: str, program: str | None
    ) -> dict[str, Any]:
        """Install a program an extension declares, at the version it pins.

        Only the extension id and the program's name come from the caller; the
        version, the source and the checksum are the manifest's.  One install
        per extension runs at a time.  The attempt is recorded in the ops log
        (extension, program, version and outcome; never the environment or the
        install's output).

        Returns:
            ``{"extension", "program", "state", "version", "found"}``; *state*
            is ``installed`` or ``unchanged``.

        Raises:
            ExtensionInstallRefused: The request names nothing installable, one
                install of that extension is running, or the install failed.
        """
        ...

    def extension_removal_plan(self, ext_id: str) -> dict[str, Any] | None:
        """What removing the extension deletes and keeps, or ``None`` if unknown.

        ``{"id", "version", "origin", "removable", "delete", "keep", "hint",
        "still_needed_by"}``; *delete* and *keep* are lists of
        ``{path, size, note}``.  *origin* is ``directory`` (removable) or
        ``image`` (provided by the image, e.g. a pip package; *hint* says how
        to remove it).  *still_needed_by* names the config paths that still
        reference this vendor's shim or quota probe, if any — informational
        only: removing the extension never fails because of it, and nothing
        reinstalls it on the next reload either.  Blocking: it measures sizes.
        """
        ...

    async def remove_extension(
        self, ext_id: str, *, replace: bool = False
    ) -> dict[str, Any]:
        """Remove an extension and the programs it installed, as the plan says.

        One operation per extension runs at a time.  The attempt is recorded in
        the ops log (extension, version, paths deleted or failed, paths kept).

        Returns:
            ``{"extension", "deleted", "failed"}``.

        Raises:
            ExtensionInstallRefused: The extension is unknown (404), provided by
                the image (409 ``not_removable``), busy (409) or the removal
                failed (502).
        """
        ...

    async def check_extension_updates(
        self, config: Any, report: Any, ids: list[str] | None = None
    ) -> list[dict[str, Any]]:
        """Compare installed extensions with the manifest sources, refetching them.

        One record per extension: ``id``, ``current``, ``available`` (the newest
        release this core runs), ``newest``, ``source``, ``versions`` and
        ``status`` (``update``, ``current``, ``not_published``,
        ``no_compatible`` or ``failed``) with ``error`` for a failure.  A source
        that cannot be read is named in the error, never skipped silently.
        """
        ...

    async def update_extension(
        self, ext_id: str, config: Any, report: Any, version: str | None = None
    ) -> dict[str, Any]:
        """Install the newest release (or *version*) of an extension from its source.

        Recorded in the ops log (extension, version before and after).

        Returns:
            ``{"extension", "before", "after"}``.

        Raises:
            ExtensionInstallRefused: Unknown extension or version (404/400),
                provided by the image (409), busy (409) or the install failed
                (502).
        """
        ...


@runtime_checkable
class AdminPanelState(Protocol):
    """The panel's own page state: its head fragment and the hidden tabs."""

    def admin_custom_head(self) -> str:
        """The HTML injected before ``</head>`` of the admin page (``""`` if none)."""
        ...

    def set_admin_custom_head(self, head: str) -> None:
        """Replace the head the admin page is served with."""
        ...

    def admin_head_prefix(self) -> str:
        """The head fragments built at setup, before the operator's CSS override."""
        ...

    def set_admin_head_prefix(self, prefix: str) -> None:
        """Store the head fragments a theme rebuild starts from."""
        ...

    def disabled_tabs(self) -> Any:
        """The tab identifiers hidden from the panel (a set; empty if none)."""
        ...

    def set_disabled_tabs(self, tabs: Any) -> None:
        """Set the tab identifiers hidden from the panel."""
        ...


@runtime_checkable
class AdminAuthState(Protocol):
    """The admin sign-in state and the token the panel calls the gateway with."""

    def auth_state(self) -> Any:
        """The mutable auth state: sessions, the password, the login limiter."""
        ...

    def internal_token(self) -> str:
        """The ephemeral token the panel's own test requests carry (``""`` if none)."""
        ...

    def set_internal_token(self, token: str) -> None:
        """Make *token* the internal token (after a rotation)."""
        ...


@runtime_checkable
class AdminStores(Protocol):
    """The key store the admin routes read, and the usage report's short cache."""

    def keystore(self) -> Any | None:
        """The API key store, or ``None`` when none is configured."""
        ...

    def usage_payload_cache(self) -> Any:
        """The cached per-key usage report as ``(monotonic time, payload)``, or ``None``."""
        ...

    def set_usage_payload_cache(self, value: Any) -> None:
        """Store the per-key usage report with the time it was built."""
        ...


@runtime_checkable
class AdminRuntime(Protocol):
    """What the running process offers the panel: where it listens and its lanes."""

    def bind_address(self) -> tuple[str, int]:
        """The host and port the gateway listens on (``127.0.0.1``, ``28765`` by default)."""
        ...

    def transports(self) -> dict[str, Any]:
        """The non-HTTP transports by the name a provider declares."""
        ...

    def transport_for(
        self, provider_name: str, model_type: str | None = None
    ) -> Any | None:
        """The transport serving *provider_name*'s lane, or ``None``.

        This is the admin panel's one lookup for a lane, HTTP included.  When
        *model_type* names a typed face (not ``"llm"``), the transport of that
        face's resolved provider info is returned instead of the provider's
        identity lane.  A provider that is not configured, or whose named lane
        is not installed, answers ``None``; the caller reports which one it was.
        """
        ...

    def provider_lane_key(self, provider: Any) -> str:
        """The lane key *provider* names, as the resolver reads it.

        The admin package may not import the transport layer, so the rule that
        turns a provider into ``"http"`` or ``"<extension>:<transport>"`` is
        asked for here.
        """
        ...

    def provider_transport_name(self, provider: Any) -> str:
        """The transport name *provider* declares, without its owner.

        The name answers "which protocol" (``"acp"``, ``"http"``), where the
        lane key answers "which lane instance" (``"acme:acp"``).  The admin
        package may not import the transport layer, so the rule is asked for
        here.
        """
        ...

    def missing_lane_message(
        self, provider_name: str, model_type: str | None = None
    ) -> str:
        """The sentence for a provider whose lane this app has no transport for.

        Built from the provider's (or the requested face's) resolved lane key
        and the one shared builder, so the chat routes and the panel report it
        identically.
        """
        ...

    def deferred_startup(self) -> Any | None:
        """The deferred-startup controller, or ``None`` when startup was not deferred."""
        ...

    def config_path(self) -> str | None:
        """The config file this gateway was started from, or ``None`` when it has none."""
        ...

    def config_io(self) -> Any | None:
        """The config reader and writer (``ConfigIO``), or ``None`` when none is set."""
        ...


@runtime_checkable
class AdminShimSourceState(Protocol):
    """The shim-source report the gateway holds, and what the last reload found wrong."""

    def shim_source_report(self) -> Any | None:
        """The report of the last shim-source apply, or ``None`` before one ran."""
        ...

    def shim_source_signature(self) -> str | None:
        """The signature of the ``shims`` section that report was built from."""
        ...

    def shim_update_check(self) -> Any | None:
        """The cached update verdicts for that report, or ``None`` when none are held."""
        ...

    def set_shim_update_check(self, payload: Any | None) -> None:
        """Cache the update verdicts for the current report, or drop them with ``None``."""
        ...

    def install_shim_report(self, report: Any, signature: str) -> None:
        """Record a freshly applied report; the verdicts cached for the old one are dropped."""
        ...

    def provider_validation_warnings(self) -> list[Any]:
        """The providers the last reload disabled, with the reason for each."""
        ...

    def shim_file_index(self) -> Any | None:
        """The cached ``(rebuild stamp, index)`` of the shim files, or ``None``."""
        ...

    def set_shim_file_index(self, value: Any) -> None:
        """Cache the shim-file index with the stamp of the report it was built from."""
        ...

    def shim_manifest_index(self) -> Any | None:
        """The cached ``(rebuild stamp, entries)`` of the vendor manifests, or ``None``."""
        ...

    def set_shim_manifest_index(self, value: Any) -> None:
        """Cache the vendor-manifest index with the stamp of the report it was built from."""
        ...


@runtime_checkable
class AdminConnectivity(Protocol):
    """The outbound connectivity exposure: status, config save and control.

    Exposure can be started and stopped without restarting the process; the
    same admission rules guard startup and every action here.
    """

    def connectivity_view(self) -> dict[str, Any]:
        """Return the exposure status, safe config view and refusal reasons.

        ``status`` is the manager's ``{provider, status, origin, error}``;
        ``connectivity`` is the config section with the tunnel token omitted
        and ``token_set`` telling whether one is stored; ``providers`` lists
        the registered provider names; ``password_error`` explains why the
        admin password is too weak for exposure (or ``None``); ``refusal`` is
        the reason exposure would be refused now (or ``None``).
        """
        ...

    def validate_connectivity_section(self, section: Any) -> dict[str, Any] | None:
        """Validate a submitted ``connectivity`` section before saving it.

        Returns the normalised section to write, or ``None`` when the section
        disables exposure (``provider: none`` / empty).

        Raises:
            ValueError: The section, provider options, password strength or
                listener protection refuses exposure.
        """
        ...

    async def connectivity_apply(self) -> dict[str, Any]:
        """Apply the served config's connectivity section to the live manager.

        Stops exposure when the section is disabled, otherwise validates and
        starts it.  Returns the refreshed :meth:`connectivity_view`.

        Raises:
            ValueError: Exposure is refused.
            RuntimeError: The provider failed to start or no manager exists.
        """
        ...

    async def connectivity_start(self) -> dict[str, Any]:
        """Start exposure from the served config; returns the refreshed view.

        Raises:
            ValueError: No provider is configured, or exposure is refused.
            RuntimeError: The provider failed to start or no manager exists.
        """
        ...

    async def connectivity_stop(self) -> dict[str, Any]:
        """Stop exposure without changing the config; returns the refreshed view."""
        ...

    async def connectivity_install_cloudflared(self) -> dict[str, Any]:
        """Install or update the pinned cloudflared release.

        Returns ``{"installed": {...}, **connectivity_view}``.

        Raises:
            ValueError: The platform is unsupported, an install is already
                running, or the download could not be verified.
            RuntimeError: The download or install failed.
        """
        ...


@runtime_checkable
class AdminContext(
    AdminAudit,
    AdminAuthState,
    AdminConfigAccess,
    AdminConnectivity,
    AdminExtensions,
    AdminJobs,
    AdminMaintenance,
    AdminPanelState,
    AdminRuntime,
    AdminServices,
    AdminServiceState,
    AdminShimSources,
    AdminShimSourceState,
    AdminStores,
    Protocol,
):
    """Everything the admin panel may ask of the running gateway.

    Capabilities are base classes, one per concern: the audit trail, config,
    extensions, jobs, maintenance, the services admin runs on, and shim sources.
    What needs no app (registries, constants, the quota and eligibility state,
    vendored helpers) is on :class:`AdminCatalogue` instead.
    """


_catalogue: AdminCatalogue | None = None


def bind_catalogue(impl: AdminCatalogue | None) -> None:
    """Set the :class:`AdminCatalogue` that :func:`catalogue` returns.

    ``create_app`` binds the gateway's own; a test binds a stand-in, or
    ``None`` to unbind.
    """
    global _catalogue
    _catalogue = impl


def catalogue() -> AdminCatalogue:
    """Return the bound :class:`AdminCatalogue`.

    The registries it reads are process-wide, so no app is needed.

    Raises:
        RuntimeError: Nothing is bound: ``create_app`` binds it.
    """
    if _catalogue is None:
        raise RuntimeError(
            "no admin catalogue is bound: create_app binds it, and admin needs it"
        )
    return _catalogue


def admin_context(request: Any) -> AdminContext:
    """Return the :class:`AdminContext` the app of *request* exposes.

    Raises:
        RuntimeError: The app has no ``admin`` context.
    """
    return app_admin_context(request.app)


def app_admin_context(app: Any) -> AdminContext:
    """Return the :class:`AdminContext` that *app* exposes.

    ``create_app`` sets ``app.admin``; an app that lacks it was not built by
    ``create_app``, and admin has nothing to fall back on.

    Raises:
        RuntimeError: The app has no ``admin`` context.
    """
    context = getattr(app, "admin", None)
    if context is None:
        raise RuntimeError(
            "app.admin is not set: create_app sets it, and admin needs it"
        )
    return context  # type: ignore[no-any-return]
