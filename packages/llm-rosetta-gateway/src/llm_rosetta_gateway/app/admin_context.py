"""The adapter that implements :class:`~llm_rosetta_gateway.admin_api.AdminContext`."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from ..quota.lane_allowance import bind_lane_allowance
from ..shims.extension_view import pick_release, update_report

if TYPE_CHECKING:
    from ..config import ConfigIO, GatewayConfig


_REFUSED = {
    "unknown_extension": 404,
    "unknown_program": 404,
    "program_required": 400,
    "no_install_spec": 409,
}

#: Refusal of an install while ``server.extension_install`` is false.
_INSTALL_OFF = (
    "installing extensions through the gateway is switched off: "
    "set server.extension_install to true to allow it"
)


class _AppStateMembers:
    """The app attributes the admin routes read, behind their typed members.

    Implements :class:`~llm_rosetta_gateway.admin_api.AdminPanelState`,
    ``AdminAuthState``, ``AdminStores`` and ``AdminRuntime``.  Each member reads
    the attribute when it is asked, so a value set after the context was built
    is seen.
    """

    _app: Any

    # -- AdminPanelState ----------------------------------------------------

    def admin_custom_head(self) -> str:
        return getattr(self._app, "admin_custom_head", "")  # type: ignore[no-any-return]

    def set_admin_custom_head(self, head: str) -> None:
        self._app.admin_custom_head = head

    def admin_head_prefix(self) -> str:
        return getattr(self._app, "_admin_head_prefix", "")  # type: ignore[no-any-return]

    def set_admin_head_prefix(self, prefix: str) -> None:
        self._app._admin_head_prefix = prefix

    def disabled_tabs(self) -> Any:
        return getattr(self._app, "disabled_tabs", frozenset())

    def set_disabled_tabs(self, tabs: Any) -> None:
        self._app.disabled_tabs = tabs

    # -- AdminAuthState -----------------------------------------------------

    def auth_state(self) -> Any:
        return self._app.auth_state

    def internal_token(self) -> str:
        return getattr(self._app, "internal_token", None) or ""

    def set_internal_token(self, token: str) -> None:
        self._app.internal_token = token

    # -- AdminStores --------------------------------------------------------

    def keystore(self) -> Any | None:
        return getattr(self._app, "keystore", None)

    def usage_payload_cache(self) -> Any:
        return getattr(self._app, "_usage_payload", None)

    def set_usage_payload_cache(self, value: Any) -> None:
        self._app._usage_payload = value

    # -- AdminRuntime -------------------------------------------------------

    def bind_address(self) -> tuple[str, int]:
        return (
            getattr(self._app, "_bind_host", "127.0.0.1"),
            getattr(self._app, "_bind_port", 28765),
        )

    def transports(self) -> dict[str, Any]:
        return getattr(self._app, "transports", {}) or {}

    def _provider_info(
        self, provider_name: str, model_type: str | None = None
    ) -> Any | None:
        """The resolved ProviderInfo for the requested lane or typed face."""
        config = getattr(self._app, "gateway_config", None)
        if config is None:
            return None
        if model_type and model_type != "llm":
            pool = getattr(config, f"{model_type}_provider_infos", None)
            if isinstance(pool, dict):
                face = pool.get(provider_name)
                if face is not None:
                    return face
        return config.providers.get(provider_name)

    def transport_for(
        self, provider_name: str, model_type: str | None = None
    ) -> Any | None:
        info = self._provider_info(provider_name, model_type)
        if info is None:
            return None
        from ..transport import MissingLaneTransport, resolver_for_app

        try:
            return resolver_for_app(self._app).for_provider(info)
        except MissingLaneTransport:
            return None

    def provider_lane_key(self, provider: Any) -> str:
        from ..transport import provider_lane_key as _provider_lane_key

        return _provider_lane_key(provider)

    def provider_transport_name(self, provider: Any) -> str:
        from ..transport import provider_transport_name as _provider_transport_name

        return _provider_transport_name(provider)

    def missing_lane_message(
        self, provider_name: str, model_type: str | None = None
    ) -> str:
        from ..transport import (
            lane_missing_message,
            provider_lane_key as _provider_lane_key,
        )

        info = self._provider_info(provider_name, model_type)
        key = _provider_lane_key(info) if info is not None else "http"
        return lane_missing_message(provider_name, key)

    def deferred_startup(self) -> Any | None:
        return getattr(self._app, "deferred_startup", None)

    def config_path(self) -> str | None:
        return getattr(self._app, "config_path", None)

    def config_io(self) -> Any | None:
        return getattr(self._app, "config_io", None)


class GatewayAdminContext(_AppStateMembers):
    """Serve the admin panel's needs from the gateway's own state.

    Args:
        app: The app this context belongs to; its ``ops_ctx`` (set once the
            admin panel is set up) is where installs are recorded.  ``None`` for
            the stock fallback of an app built by hand: nothing is recorded.
    """

    def __init__(self, app: Any = None) -> None:
        self._app = app
        self._installing: set[str] = set()
        self._connectivity_installing = False

    def served_config(self) -> GatewayConfig | None:
        """Return the config the gateway serves, or ``None`` if none is set."""
        return getattr(self._app, "gateway_config", None)

    def publish_config(self, config: GatewayConfig) -> None:
        """Make *config* the one the route handlers read."""
        store = getattr(self._app, "lane_allowance", None)
        if store is not None:
            bind_lane_allowance(config, store)
        self._app.gateway_config = config

    async def reload_config(
        self, config_path: str, *, force_shims: bool = False
    ) -> GatewayConfig:
        """Re-read the config from disk, rebuild it and swap it in everywhere.

        Declarative shim sources are (re)applied before the config is rebuilt,
        but only when the ``shims`` section changed (or *force_shims* is set),
        so an unrelated edit never triggers a remote refetch.  Applying them
        drops shims whose source was removed.  Then the new config is served,
        the live settings that read it are updated (auth, log level, rate
        limits, trusted proxies, retention caps), the reload is recorded in the
        ops log, and credential-minting providers are seeded again.

        Args:
            config_path: The config file to read.
            force_shims: Reapply the shim sources even if their section is
                unchanged.

        Returns:
            The config now served.

        Raises:
            RuntimeError: The app has no config reader.
        """
        import asyncio

        from ..observability.logging import setup_logging
        from ..ops import OpsConfigReload, OpsContext, OpsProviderValidation
        from ..shims.shim_sources import apply_shim_sources, shims_signature
        from ..config import GatewayConfig

        app = self._app
        config_io = getattr(app, "config_io", None)
        if config_io is None:
            raise RuntimeError("No ConfigIO adapter configured on this application")
        raw = config_io.load(config_path)
        # Taken in the same turn as the read, before anything can await: the
        # reader records the registry for the document it just read, and this is
        # the config object built from that document, so it is the one that
        # reports it.  A reader that runs no load-time steps has no such
        # attribute, and reports nothing — the same answer as a config built
        # from a literal.
        maintenance = getattr(config_io, "last_load_registry", None)

        report = getattr(app, "shim_source_report", None)
        signature = shims_signature(raw)
        if force_shims or signature != getattr(app, "shim_source_signature", None):
            loop = asyncio.get_running_loop()
            report = await loop.run_in_executor(
                None, apply_shim_sources, raw, config_path
            )
            # The update verdicts cached on ``shim_update_check`` describe the
            # previous report, which pinned other commits, so they go with it.
            app.shim_source_report = report
            app.shim_source_signature = signature
            app.shim_update_check = None

        # A disabled extension's shims go before provider recovery reads them,
        # so a provider that names one is disabled with the reason.  This runs
        # after any shim rebuild, which re-registers every extension.
        from ..config.settings import parse_disabled_extensions
        from .extension_state import apply_extension_disable

        apply_extension_disable(parse_disabled_extensions(raw.get("extensions")))

        recovery = OpsProviderValidation(
            getattr(app, "ops_ctx", None) or OpsContext(),
            raw,
            report=report,
            persist=True,
        )
        recovery_result = await recovery.execute()
        app.provider_validation_warnings = recovery_result.get("disabled", [])
        new_config = GatewayConfig(
            raw, maintenance=maintenance, config_path=config_path
        )
        # A provider the reload adds may name an extension transport that did
        # not exist in the table built at process start.  Build the new lanes
        # before publishing the config, so a request never sees one without the
        # other.  Unchanged lanes keep their instance and its live sessions.
        from .factory import refresh_lane_transports

        await refresh_lane_transports(app, new_config)
        old_config = getattr(app, "gateway_config", None)
        self.publish_config(new_config)
        await self._reconcile_connectivity(old_config, new_config)

        self._sync_auth(new_config)

        setup_logging(
            verbose=new_config.verbose,
            log_bodies=new_config.log_bodies,
            log_format=new_config.log_format,
        )

        # Rate limiting is rebuilt only if its settings changed.
        rate_limit_state = getattr(app, "rate_limit_state", None)
        if rate_limit_state is not None:
            old_config = getattr(app, "_prev_gateway_config", None)
            changed = old_config is None or any(
                getattr(new_config, name, None) != getattr(old_config, name, None)
                for name in (
                    "rate_limit_enabled",
                    "rate_limit_algorithm",
                    "rate_limit_global",
                    "rate_limit_per_ip",
                    "rate_limit_per_key",
                    "rate_limit_per_model",
                    "rate_limit_exclude",
                )
            )
            if changed:
                rate_limit_state.rebuild(new_config)
        app._prev_gateway_config = new_config
        proxy_policy = getattr(app, "proxy_policy", None)
        if proxy_policy is not None:
            proxy_policy.trusted = new_config.trusted_proxies

        persistence = getattr(app, "persistence", None)
        if persistence is not None:
            request_log_cfg = new_config.request_log or {}
            if "success_max" in request_log_cfg:
                persistence.success_max = int(request_log_cfg["success_max"])
            if "error_dump_max" in request_log_cfg:
                persistence.dump_max = int(request_log_cfg["error_dump_max"])
            ops_log_cfg = new_config.ops_log or {}
            if "info_max" in ops_log_cfg:
                persistence.retention.ops_info_max = max(
                    100, int(ops_log_cfg["info_max"])
                )
            if "warn_max" in ops_log_cfg:
                persistence.retention.ops_warn_max = max(
                    100, int(ops_log_cfg["warn_max"])
                )

        await OpsConfigReload(
            OpsContext(ops_log=getattr(app, "ops_log", None)), new_config
        ).execute()

        # The rebuild above replaced every ProviderInfo, so each credential-
        # minting provider is back on the pending sentinel with no refresh loop.
        # Seeding otherwise runs only at process start, so without this the
        # provider never obtains a credential and every request to it is
        # rejected until the process restarts.
        deferred = getattr(app, "deferred_startup", None)
        if deferred is not None:
            await deferred.apply_config_reload(new_config)

        # Warm the new config's capability readings without holding the
        # reload open: a vendor listing is a fact routing and enforcement
        # read, and an unreachable upstream must not block the swap.
        if getattr(app, "transport", None) is not None:
            from ..transport import resolver_for_app
            from .models_capabilities import prefetch_capabilities

            task = asyncio.create_task(
                prefetch_capabilities(new_config, resolver_for_app(app))
            )
            pending = getattr(app, "_capability_prefetch_tasks", None)
            if pending is None:
                pending = set()
                setattr(app, "_capability_prefetch_tasks", pending)
            pending.add(task)
            task.add_done_callback(pending.discard)

        return new_config

    # -- connectivity -------------------------------------------------------

    def _connectivity_refusal(self, config: Any) -> str | None:
        """Why exposure would be refused for *config*, or ``None`` when allowed."""
        from ..connectivity import exposure_refusal

        manager = getattr(self._app, "connectivity_manager", None)
        if manager is None:
            socket = None
            port = None
        else:
            socket = getattr(manager, "socket", None)
            port = getattr(manager, "port", None)
        auth_state = getattr(self._app, "auth_state", None)
        has_keys = bool(auth_state is not None and auth_state._has_keys())
        return exposure_refusal(
            admin_password=getattr(config, "admin_password", None),
            open_on_no_keys=bool(getattr(config, "open_on_no_keys", False)),
            has_api_keys=has_keys,
            socket=socket,
            port=port,
        )

    def _raw_connectivity_token(self) -> tuple[str | None, Any]:
        """Return the raw document's connectivity provider and stored token."""
        config_io = self.config_io()
        config_path = self.config_path()
        if config_io is None or not config_path:
            return None, None
        load_raw = getattr(config_io, "load_raw", None)
        if not callable(load_raw):
            return None, None
        try:
            raw = load_raw(config_path)
        except Exception:  # noqa: BLE001 - validation falls back to served config
            return None, None
        section = raw.get("connectivity") if isinstance(raw, dict) else None
        if not isinstance(section, dict):
            return None, None
        provider = str(section.get("provider") or "none").strip().lower()
        options = section.get("options")
        token = options.get("token") if isinstance(options, dict) else None
        return provider, token

    async def _reconcile_connectivity(self, old_config: Any, new_config: Any) -> None:
        """Stop exposure when a reload disables it, refuses it, or changes it."""
        import asyncio

        manager = getattr(self._app, "connectivity_manager", None)
        if manager is None:
            return
        new_cfg = getattr(new_config, "connectivity", None)
        old_cfg = getattr(old_config, "connectivity", None)
        should_stop = new_cfg is None or not new_cfg.enabled
        if not should_stop and self._connectivity_refusal(new_config) is not None:
            should_stop = True
        if (
            not should_stop
            and old_cfg is not None
            and old_cfg.enabled
            and old_cfg != new_cfg
        ):
            should_stop = True
        if should_stop:
            await asyncio.to_thread(manager.stop)

    def connectivity_view(self) -> dict[str, Any]:
        """Return exposure status, safe config view and refusal reasons."""
        from ..connectivity import (
            MIN_PASSWORD_LENGTH,
            PINNED_VERSION,
            available_providers,
            installed_version,
            password_strength_error,
            platform_key,
        )
        from ..connectivity.binary import resolve_cloudflared

        config = self.served_config()
        manager = getattr(self._app, "connectivity_manager", None)
        if manager is not None:
            status = manager.status()
        else:
            status = {
                "provider": "none",
                "status": "disabled",
                "origin": None,
                "error": None,
            }
        provider = "none"
        fallback = False
        options: dict[str, Any] = {}
        token_set = False
        cfg = getattr(config, "connectivity", None) if config is not None else None
        if cfg is not None:
            provider = cfg.provider
            fallback = bool(cfg.fallback)
            options = dict(cfg.options)
            if options.get("token"):
                token_set = True
                options.pop("token", None)
        password_error = (
            password_strength_error(getattr(config, "admin_password", None))
            if config is not None
            else None
        )
        refusal = None
        if config is not None and provider not in ("", "none"):
            refusal = self._connectivity_refusal(config)
        cloudflared: str | None = None
        cloudflared_error: str | None = None
        try:
            cloudflared = resolve_cloudflared(options.get("binary"))
        except Exception as exc:  # noqa: BLE001 - the view reports the reason
            cloudflared_error = str(exc)
        installed = installed_version(cloudflared) if cloudflared else None
        return {
            "status": status,
            "connectivity": {
                "provider": provider,
                "fallback": fallback,
                "options": options,
            },
            "token_set": token_set,
            "providers": list(available_providers()),
            "password_error": password_error,
            "refusal": refusal,
            "min_password_length": MIN_PASSWORD_LENGTH,
            "cloudflared": cloudflared,
            "cloudflared_error": cloudflared_error,
            "cloudflared_version": installed,
            "cloudflared_pinned": PINNED_VERSION,
            "cloudflared_update_available": bool(cloudflared)
            and installed != PINNED_VERSION,
            "cloudflared_supported": platform_key() is not None,
        }

    def validate_connectivity_section(self, section: Any) -> dict[str, Any] | None:
        """Validate a submitted connectivity section before it is saved."""
        from ..connectivity import (
            ConnectivityConfig,
            create_provider,
            parse_connectivity_section,
        )

        config = self.served_config()
        if config is None:
            raise RuntimeError("No config loaded")
        try:
            parsed = parse_connectivity_section(section)
        except ValueError as exc:
            raise ValueError(str(exc)) from None
        if parsed is None:
            return None
        options = dict(parsed.options)
        existing = getattr(config, "connectivity", None)
        # A blank token field in the panel keeps the stored token: only the
        # same provider inherits it, and an explicit token_file replaces it.
        # Prefer the raw document's token so an env placeholder stays a
        # placeholder instead of the served config's expanded secret.
        if (
            existing is not None
            and existing.provider == parsed.provider
            and "token" not in options
            and "token_file" not in options
        ):
            raw_provider, raw_token = self._raw_connectivity_token()
            if raw_provider == parsed.provider and raw_token not in (None, ""):
                options["token"] = raw_token
            elif existing.options.get("token"):
                options["token"] = existing.options["token"]
        candidate = ConnectivityConfig(
            provider=parsed.provider,
            options=options,
            fallback=parsed.fallback,
        )
        try:
            create_provider(candidate)
        except (ValueError, OSError) as exc:
            raise ValueError(str(exc)) from None
        refusal = self._connectivity_refusal(config)
        if refusal is not None:
            raise ValueError(refusal)
        return {
            "provider": candidate.provider,
            "fallback": bool(candidate.fallback),
            "options": options,
        }

    async def connectivity_apply(self) -> dict[str, Any]:
        """Apply the served config's connectivity section to the manager."""
        import asyncio

        config = self.served_config()
        if config is None:
            raise RuntimeError("No config loaded")
        manager = getattr(self._app, "connectivity_manager", None)
        cfg = getattr(config, "connectivity", None)
        if cfg is None or not cfg.enabled:
            if manager is not None:
                await asyncio.to_thread(manager.stop)
            return self.connectivity_view()
        if manager is None:
            raise RuntimeError("connectivity is not available in this process")
        refusal = self._connectivity_refusal(config)
        if refusal is not None:
            raise ValueError(refusal)
        try:
            await asyncio.to_thread(manager.start, cfg)
        except (ValueError, OSError) as exc:
            raise ValueError(str(exc)) from None
        except Exception as exc:
            raise RuntimeError(str(exc)) from None
        return self.connectivity_view()

    async def connectivity_start(self) -> dict[str, Any]:
        """Start exposure from the served config."""
        import asyncio

        config = self.served_config()
        if config is None:
            raise RuntimeError("No config loaded")
        cfg = getattr(config, "connectivity", None)
        if cfg is None or not cfg.enabled:
            raise ValueError(
                "No connectivity provider is configured; save a provider first"
            )
        manager = getattr(self._app, "connectivity_manager", None)
        if manager is None:
            raise RuntimeError("connectivity is not available in this process")
        refusal = self._connectivity_refusal(config)
        if refusal is not None:
            raise ValueError(refusal)
        try:
            await asyncio.to_thread(manager.start, cfg)
        except (ValueError, OSError) as exc:
            raise ValueError(str(exc)) from None
        except Exception as exc:
            raise RuntimeError(str(exc)) from None
        return self.connectivity_view()

    async def connectivity_stop(self) -> dict[str, Any]:
        """Stop exposure without changing the config."""
        import asyncio

        manager = getattr(self._app, "connectivity_manager", None)
        if manager is not None:
            await asyncio.to_thread(manager.stop)
        return self.connectivity_view()

    async def connectivity_install_cloudflared(self) -> dict[str, Any]:
        """Install or update the pinned cloudflared release."""
        import asyncio

        from ..connectivity import install_cloudflared

        if self._connectivity_installing:
            raise ValueError("a cloudflared installation is already running")
        config = self.served_config()
        self._connectivity_installing = True
        try:
            result = await asyncio.to_thread(
                install_cloudflared,
                proxy=getattr(config, "proxy", None) if config is not None else None,
            )
        except (ValueError, OSError) as exc:
            raise ValueError(str(exc)) from None
        except Exception as exc:
            raise RuntimeError(str(exc)) from None
        finally:
            self._connectivity_installing = False
        return {"installed": result, **self.connectivity_view()}

    def _sync_auth(self, config: GatewayConfig) -> None:
        """Update the auth hook's state for a reloaded config."""
        auth_state = getattr(self._app, "auth_state", None)
        if auth_state is not None:
            # An admin password changed through the CLI or a config edit.
            if config.admin_password != auth_state.admin_password:
                auth_state.change_password(config.admin_password or "")
            auth_state.configure_sessions(
                idle_minutes=config.admin_session_idle_minutes,
                remember_days=config.admin_session_remember_days,
            )
            auth_state.configure_ab_variant(config.admin_ab_variant)

    async def _audit(self, build: Any) -> None:
        """Run the op *build* makes from the ops context, if the app has one."""
        ctx = getattr(self._app, "ops_ctx", None)
        if ctx is not None:
            await build(ctx).execute()

    async def record_job_action(self, job_id: str, action: str) -> None:
        """An operator cancelled or retried a background job."""
        from ..ops.jobs import OpsJobAction

        await self._audit(lambda ctx: OpsJobAction(ctx, job_id=job_id, action=action))

    async def record_admin_login_failed(self, reason: str) -> None:
        """An admin sign-in failed; no password or client address is kept."""
        from ..ops.security import OpsAdminLoginFailed

        await self._audit(lambda ctx: OpsAdminLoginFailed(ctx, reason=reason))

    async def record_capture_change(self, action: str, **details: Any) -> None:
        """Capture was toggled or its results were cleared."""
        from ..ops.diagnostics import OpsCaptureChange

        await self._audit(lambda ctx: OpsCaptureChange(ctx, action=action, **details))

    async def record_profiling_change(self, action: str, **details: Any) -> None:
        """Profiling was toggled or its results were cleared."""
        from ..ops.diagnostics import OpsProfilingChange

        await self._audit(lambda ctx: OpsProfilingChange(ctx, action=action, **details))

    async def record_credential_change(self, provider: str, action: str) -> None:
        """A credential lifecycle action; the record itself is never logged.

        Actions ending in ``_failed`` use the warning-severity subclass, so a
        failed mint or a sign-in that could not be reseeded never reads as a
        success in the ops log.
        """
        from ..ops.credentials import OpsCredentialChange, OpsCredentialFailure

        op = OpsCredentialFailure if action.endswith("_failed") else OpsCredentialChange
        await self._audit(lambda ctx: op(ctx, provider=provider, action=action))

    async def record_credential_access(self, provider: str, action: str) -> None:
        """A high-risk credential read (reveal or copy); the value is never logged."""
        from ..ops.credentials import OpsCredentialAccess

        await self._audit(
            lambda ctx: OpsCredentialAccess(ctx, provider=provider, action=action)
        )

    async def record_config_change(self, *, before: Any, after: Any) -> None:
        """A saved config edit: derive its entity, action and field paths."""
        from ..ops.config import OpsConfigChange, describe_config_change

        entity, action, changed_fields = describe_config_change(before, after)
        await self._audit(
            lambda ctx: OpsConfigChange(
                ctx, entity=entity, action=action, changed_fields=changed_fields
            )
        )

    async def record_password_change(self) -> None:
        """The admin password was changed."""
        from ..ops.security import OpsPasswordChange

        await self._audit(OpsPasswordChange)

    async def record_token_rotation(self) -> None:
        """The internal proxy token was rotated."""
        from ..ops.security import OpsTokenRotate

        await self._audit(OpsTokenRotate)

    async def record_sessions_cleared(self, count: int) -> None:
        """Every admin session was invalidated; *count* were open."""
        from ..ops.security import OpsSessionLogoutAll

        await self._audit(lambda ctx: OpsSessionLogoutAll(ctx, count=count))

    async def record_key_created(self, key_id: str, label: str) -> None:
        """A gateway API key was created."""
        from ..ops.keys import OpsKeyCreate

        await self._audit(lambda ctx: OpsKeyCreate(ctx, key_id=key_id, label=label))

    async def record_key_updated(self, key_id: str, changed_fields: list[str]) -> None:
        """A gateway API key was edited."""
        from ..ops.keys import OpsKeyUpdate

        await self._audit(
            lambda ctx: OpsKeyUpdate(ctx, key_id=key_id, changed_fields=changed_fields)
        )

    async def record_key_deleted(self, key_id: str, label: str | None) -> None:
        """A gateway API key was deleted."""
        from ..ops.keys import OpsKeyDelete

        await self._audit(lambda ctx: OpsKeyDelete(ctx, key_id=key_id, label=label))

    async def record_key_rotated(self, key_id: str, label: str | None) -> None:
        """A gateway API key was rotated."""
        from ..ops.keys import OpsKeyRotate

        await self._audit(lambda ctx: OpsKeyRotate(ctx, key_id=key_id, label=label))

    async def record_self_update(self, version: str) -> None:
        """The gateway installed *version* and is restarting into it."""
        from ..ops.security import OpsSelfUpdate

        await self._audit(lambda ctx: OpsSelfUpdate(ctx, version=version))

    async def delete_error_dump(self, dump_id: str) -> bool | None:
        """Delete one error dump and audit it; ``None`` without persistence."""
        from ..ops.data import OpsDeleteErrorDump

        ctx = getattr(self._app, "ops_ctx", None)
        if ctx is None or ctx.persistence is None:
            return None
        return bool(await OpsDeleteErrorDump(ctx, dump_id=dump_id).execute())

    async def enqueue_rebuild(self, manager: Any) -> Any:
        """Queue the counter rebuild."""
        from ..jobs.enqueue import enqueue_rebuild

        return await enqueue_rebuild(manager)

    async def enqueue_clear(self, manager: Any, table: str) -> Any:
        """Hide every row of *table* and queue its deletion."""
        from ..jobs.enqueue import enqueue_clear

        return await enqueue_clear(manager, table)

    async def enqueue_cleanup(self, manager: Any, **options: Any) -> Any:
        """Hide the rows a cleanup selects and queue their deletion."""
        from ..jobs.enqueue import enqueue_cleanup

        return await enqueue_cleanup(manager, **options)

    async def enqueue_delete_dumps(self, manager: Any, ids: Any) -> Any:
        """Queue the deletion of a selected set of error dumps."""
        from ..jobs.enqueue import enqueue_delete_dumps

        return await enqueue_delete_dumps(manager, ids)

    async def enqueue_vacuum(self, manager: Any) -> Any:
        """Queue a database vacuum."""
        from ..jobs.enqueue import enqueue_vacuum

        return await enqueue_vacuum(manager)

    async def enqueue_trim(self, manager: Any) -> Any:
        """Queue a trim of the logs to their retention caps."""
        from ..jobs.enqueue import enqueue_trim

        return await enqueue_trim(manager)

    async def enqueue_backfill(self, manager: Any, step: str) -> Any:
        """Queue one maintenance step as a manual, reported repair."""
        from ..jobs.enqueue import enqueue_backfill

        return await enqueue_backfill(manager, step)

    def maintenance_registries(self) -> list[Any]:
        """Every registry this app reports on, in the order an operator reads it."""
        from .admin_maintenance import registries_for

        return registries_for(self._app)

    async def run_maintenance_step(self, name: str) -> Any | None:
        """Run one step by name and return its result, or ``None`` if unknown."""
        from .admin_maintenance import run_step

        return await run_step(self._app, name)

    def step_is_load_time(self, name: str) -> bool | None:
        """Whether *name* may only run under a config load; ``None`` if unknown."""
        from .admin_maintenance import step_is_load_time

        return step_is_load_time(self._app, name)

    async def start_services(
        self,
        config: GatewayConfig,
        config_path: str | None,
        config_io: ConfigIO | None,
        data_dir: str | None,
    ) -> None:
        """Build the services the admin panel runs on and store them on the app."""
        from .admin_services import start_admin_services

        await start_admin_services(self._app, config, config_path, config_io, data_dir)

    async def record_admin_setup(self) -> None:
        """Write the audit row that says the admin panel is wired."""
        from ..ops import OpsAdminSetup

        await OpsAdminSetup(self._app.ops_ctx).execute()

    def shim_source_catalogue(
        self, config: Any, report: Any, *, refresh: bool = False
    ) -> dict[str, Any]:
        """Every manifest source *config* reads, with every vendor it publishes."""
        from ..shims.source_view import catalogue_payload

        return catalogue_payload(config, report, refresh=refresh)

    def extension_listing(self) -> list[dict[str, Any]]:
        """Every extension found or installed, one JSON-safe record each."""
        from ..shims.extension_view import extension_listing

        config = self.served_config()
        disabled = config.disabled_extensions if config is not None else ()
        return extension_listing(disabled)

    @contextlib.contextmanager
    def _exclusive(self, ext_id: str) -> Iterator[None]:
        """Hold *ext_id* for one install, removal or update at a time."""
        from ..admin_api import ExtensionInstallRefused

        if ext_id in self._installing:
            raise ExtensionInstallRefused(
                409, "busy", f"an operation on {ext_id!r} is already running"
            )
        self._installing.add(ext_id)
        try:
            yield
        finally:
            self._installing.discard(ext_id)

    def _require_install_enabled(self) -> None:
        """Refuse an install or update when ``server.extension_install`` is off."""
        from ..admin_api import ExtensionInstallRefused

        config = self.served_config()
        if config is not None and not config.extension_install:
            raise ExtensionInstallRefused(403, "install_disabled", _INSTALL_OFF)

    def _ops_ctx(self) -> Any:
        from ..ops import OpsContext

        return getattr(self._app, "ops_ctx", None) or OpsContext()

    async def _exclude_install_selection(self, ext_id: str) -> None:
        """Persist the end of *ext_id*'s install selection before its files go.

        A reload rebuilds shims from ``extensions.install``.  Removing the
        folder without first changing that list would install the same vendor
        again on the next reload, so the selector change is saved before the
        removal starts.  A caller doing a replacement keeps the selection: the
        new release is meant to install the same extension.  Neither
        ``extensions.disabled`` nor ``shims.disabled`` is touched here.
        """
        config_io, config_path = self.config_io(), self.config_path()
        if config_io is None or config_path is None:
            return
        load_raw = getattr(config_io, "load_raw", None) or getattr(config_io, "load")
        save = getattr(config_io, "save", None)
        if not callable(load_raw) or not callable(save):
            return

        from ..admin_api import catalogue
        from ..shims.shim_sources import extensions_section

        async with catalogue().config_lock(config_path):
            raw = load_raw(config_path)
            if not isinstance(raw, dict):
                return
            install = extensions_section(raw).get("install")
            if not isinstance(install, list):
                return
            updated = catalogue().extension_install_without(install, ext_id)
            if updated == install:
                return
            section = raw.get("extensions")
            if not isinstance(section, dict):
                section = {}
                raw["extensions"] = section
            if updated:
                section["install"] = updated
            else:
                section.pop("install", None)
            if not section:
                raw.pop("extensions", None)
            save(config_path, raw)

    def extension_removal_plan(self, ext_id: str) -> dict[str, Any] | None:
        """What removing the extension deletes and keeps, or ``None`` if unknown.

        ``still_needed_by`` names the config paths that still reference
        *ext_id*'s vendor (:func:`_still_needed_wheres`), if any.  A removal
        also drops or excludes the vendor's ``extensions.install`` selector
        before deleting files, so a reload cannot install it again; this plan
        is read-only information for the operator, not a reason to refuse.
        The admin panel shows it in the removal confirmation so the operator
        decides, with the consequence named, rather than being told no.
        """
        from ..shims.extension_view import removal_view

        plan = removal_view(ext_id)
        if plan is not None:
            plan["still_needed_by"] = self._still_needed_wheres(ext_id)
        return plan

    def _still_needed_wheres(self, ext_id: str) -> list[str]:
        """The config paths that still name *ext_id*'s vendor, if any.

        Used only to inform: the server no longer refuses a removal because
        of what this returns (see :meth:`extension_removal_plan`'s
        docstring) — a vendor's shim is never reinstalled behind the
        operator's back any more.
        """
        config_io, config_path = self.config_io(), self.config_path()
        if config_io is None or config_path is None:
            return []
        from ..shims.moved import moved_references

        raw = config_io.load(config_path)
        return [ref.where for ref in moved_references(raw) if ref.vendor == ext_id]

    async def remove_extension(
        self, ext_id: str, *, replace: bool = False
    ) -> dict[str, Any]:
        """Remove an extension and the programs it installed, as the plan says."""
        from llm_rosetta.api import ExtensionInstallError, plan_removal

        from ..admin_api import ExtensionInstallRefused
        from ..ops import OpsExtensionRemove
        from ..shims.extension_view import locate_extension

        found = locate_extension(ext_id)
        if found is None:
            raise ExtensionInstallRefused(
                404, "unknown_extension", f"no extension {ext_id!r}"
            )
        plan = plan_removal(ext_id, path=found[0])
        if not plan.removable:
            raise ExtensionInstallRefused(
                409, "not_removable", plan.hint or f"{ext_id!r} cannot be removed here"
            )
        with self._exclusive(ext_id):
            if not replace:
                try:
                    await self._exclude_install_selection(ext_id)
                except Exception as exc:  # noqa: BLE001 - the answer names the fault
                    raise ExtensionInstallRefused(
                        500,
                        "config_write_failed",
                        f"could not remove {ext_id!r} from extensions.install: {exc}",
                    ) from exc
            try:
                done = await OpsExtensionRemove(
                    self._ops_ctx(), ext_id=ext_id, plan=plan, replace=replace
                ).execute()
            except ExtensionInstallError as exc:
                raise ExtensionInstallRefused(502, "failed", str(exc)) from None
        return {"extension": ext_id, **done}

    async def check_extension_updates(
        self, config: Any, report: Any, ids: list[str] | None = None
    ) -> list[dict[str, Any]]:
        """Compare installed extensions with the manifest sources, refetching them."""
        import asyncio

        loop = asyncio.get_running_loop()
        catalogue = await loop.run_in_executor(
            None, lambda: self.shim_source_catalogue(config, report, refresh=True)
        )
        from ..shims.extension_view import extension_versions

        return update_report(
            await loop.run_in_executor(None, extension_versions), catalogue, ids
        )

    async def update_extension(
        self, ext_id: str, config: Any, report: Any, version: str | None = None
    ) -> dict[str, Any]:
        """Install the newest release (or *version*) of an extension from its source."""
        import asyncio

        from llm_rosetta.api import (
            ExtensionInstallError,
            install_from_index,
            load_index,
            plan_removal,
        )

        from ..admin_api import ExtensionInstallRefused
        from ..ops import OpsExtensionUpdate
        from ..shims.extension_view import locate_extension

        self._require_install_enabled()
        found = locate_extension(ext_id)
        if found is None:
            raise ExtensionInstallRefused(
                404, "unknown_extension", f"no extension {ext_id!r}"
            )
        if not plan_removal(ext_id, path=found[0]).removable:
            raise ExtensionInstallRefused(
                409,
                "not_removable",
                "provided by the image: update it by rebuilding the image",
            )
        before = found[1]
        loop = asyncio.get_running_loop()
        catalogue = await loop.run_in_executor(
            None, lambda: self.shim_source_catalogue(config, report, refresh=False)
        )
        chosen = pick_release(catalogue, ext_id, version)
        if isinstance(chosen, str):
            raise ExtensionInstallRefused(
                404 if version is None else 400, "no_release", chosen
            )
        source_url, target = chosen

        def work() -> str | None:
            index = load_index(source_url)
            installed = install_from_index(ext_id, index, version=target)
            return next((i.version for i in installed if i.id == ext_id), target)

        with self._exclusive(ext_id):
            try:
                done = await OpsExtensionUpdate(
                    self._ops_ctx(), ext_id=ext_id, before=before, work=work
                ).execute()
            except ExtensionInstallError as exc:
                raise ExtensionInstallRefused(502, "failed", str(exc)) from None
        return {"extension": ext_id, "before": before, **done}

    async def install_extension_cli(
        self, ext_id: str, program: str | None
    ) -> dict[str, Any]:
        """Install a program an extension declares, at the version it pins."""
        from llm_rosetta.api import CliInstallError

        from ..admin_api import ExtensionInstallRefused
        from ..ops import OpsContext, OpsExtensionCliInstall
        from ..shims.extension_view import ProgramRequestError, declared_program

        self._require_install_enabled()
        try:
            declared = declared_program(ext_id, program)
        except ProgramRequestError as exc:
            raise ExtensionInstallRefused(
                _REFUSED[exc.reason], exc.reason, str(exc)
            ) from None
        if ext_id in self._installing:
            raise ExtensionInstallRefused(
                409, "busy", f"an install of {ext_id!r} is already running"
            )
        self._installing.add(ext_id)
        try:
            ops_ctx = getattr(self._app, "ops_ctx", None) or OpsContext()
            try:
                done = await OpsExtensionCliInstall(
                    ops_ctx, ext_id=ext_id, program=declared
                ).execute()
            except CliInstallError as exc:
                raise ExtensionInstallRefused(502, "failed", str(exc)) from None
        finally:
            self._installing.discard(ext_id)
        return {
            "extension": ext_id,
            "program": declared.name,
            "version": declared.install.version,
            **done,
        }

    # -- the running services (the observability routes) ---------------------

    def persistence(self) -> Any | None:
        """The persistence manager, or ``None`` in memory mode."""
        return getattr(self._app, "persistence", None)

    def metrics(self) -> Any:
        """The metrics collector."""
        return getattr(self._app, "metrics", None)

    def request_log(self) -> Any:
        """The request log."""
        return getattr(self._app, "request_log", None)

    def ops_log(self) -> Any | None:
        """The ops log."""
        return getattr(self._app, "ops_log", None)

    def job_manager(self) -> Any | None:
        """The background job manager, or ``None`` without persistence."""
        return getattr(self._app, "jobs", None)

    def rate_limit_state(self) -> Any | None:
        """The rate limiter state, or ``None`` when rate limiting is off."""
        return getattr(self._app, "rate_limit_state", None)

    def profiler_state(self) -> Any:
        """The request profiler's state."""
        return getattr(self._app, "profiler_state", None)

    def capture_state(self) -> Any:
        """The content capture state."""
        return getattr(self._app, "capture_state", None)

    def admin_password_is_set(self) -> bool:
        """Whether an admin password protects the panel."""
        auth_state = getattr(self._app, "auth_state", None)
        return bool(getattr(auth_state, "admin_password", None))

    # -- AdminShimSourceState -------------------------------------------------

    def shim_source_report(self) -> Any | None:
        """The report of the last shim-source apply."""
        return getattr(self._app, "shim_source_report", None)

    def shim_source_signature(self) -> str | None:
        """The signature of the ``shims`` section that report came from."""
        return getattr(self._app, "shim_source_signature", None)

    def shim_update_check(self) -> Any | None:
        """The cached update verdicts for the current report."""
        return getattr(self._app, "shim_update_check", None)

    def set_shim_update_check(self, payload: Any | None) -> None:
        """Cache the update verdicts for the current report."""
        self._app.shim_update_check = payload

    def install_shim_report(self, report: Any, signature: str) -> None:
        """Record a freshly applied report and drop the verdicts cached for the old one."""
        self._app.shim_source_report = report
        self._app.shim_source_signature = signature
        self._app.shim_update_check = None

    def provider_validation_warnings(self) -> list[Any]:
        """The providers the last reload disabled."""
        return list(getattr(self._app, "provider_validation_warnings", None) or [])

    def shim_file_index(self) -> Any | None:
        """The cached index of the shim files."""
        return getattr(self._app, "_shim_file_index", None)

    def set_shim_file_index(self, value: Any) -> None:
        """Cache the index of the shim files."""
        self._app._shim_file_index = value

    def shim_manifest_index(self) -> Any | None:
        """The cached index of the vendor manifests."""
        return getattr(self._app, "_shim_manifest_index", None)

    def set_shim_manifest_index(self, value: Any) -> None:
        """Cache the index of the vendor manifests."""
        self._app._shim_manifest_index = value
