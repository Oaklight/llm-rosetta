"""Deferred startup manager for the gateway.

Moves expensive initialization tasks — token-command execution, counter
rebuilds, and database backfills — out of the synchronous startup path
so the server socket starts accepting connections immediately.

All deferred work runs as ``asyncio.Task``s created by :meth:`start`
and cancelled by :meth:`shutdown`.  Heavy synchronous I/O (SQLite
queries) is dispatched to the default thread executor via
``run_in_executor``.

Provider readiness is tracked per-provider: the proxy routing layer
skips providers whose initial token fetch has not yet completed (or
has failed), and the ``/health/ready`` endpoint reflects overall
initialization progress.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any

from llm_rosetta_gateway.observability.maintenance import Registry, StepContext

from llm_rosetta_gateway.transport.provider_readiness import ProviderInitState

from .backfills import GATEWAY_DB, build_registry

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# DeferredStartup manager
# ---------------------------------------------------------------------------


class DeferredStartup:
    """Coordinates background initialization tasks after the server starts.

    Instantiated in :func:`~gateway.app.run_gateway` and attached to the
    app as ``app.deferred_startup``.
    """

    _RETRY_DELAY = 30  # seconds before retrying a failed token_command
    _QUOTA_TICK = 15  # seconds between due-provider checks

    def __init__(self, config: Any, app: Any) -> None:
        self._config = config
        self._app = app
        self._tasks: list[asyncio.Task] = []

        # The seeding pass, held in its own slot so the reload path can
        # supersede it without touching the other deferred tasks.  The
        # generation lets a pass that is already running notice it has been
        # replaced and stop before it registers refresh loops or clears the
        # readiness flag its replacement owns.
        self._seed_task: asyncio.Task[None] | None = None
        self._seed_generation = 0

        # Provider readiness: only providers that mint their own credential
        # (a ``token_command`` or a shim's ``auth.py`` exchange) need tracking
        self._provider_states: dict[str, ProviderInitState] = {}
        for name, pinfo in config.providers.items():
            if pinfo.mints_credential:
                self._provider_states[name] = ProviderInitState.PENDING

        # Task-level completion tracking
        self._pending_tasks: set[str] = set()

        # The deferred registry, once it has run: what the startup did, kept so
        # that an operator can be told without a log search.
        self.maintenance: Registry | None = None

    # -- Provider readiness -------------------------------------------------

    def provider_state(self, name: str) -> ProviderInitState:
        """Return the init state for *name*, defaulting to READY."""
        return self._provider_states.get(name, ProviderInitState.READY)

    async def provider_credential_ready(self, name: str, pinfo: Any) -> None:
        """Make a provider ready after an admin-installed credential.

        A provider that needed sign-in at startup is intentionally absent from
        the initial refresher set.  Credential completion is an application
        lifecycle event, so this method owns the readiness transition and the
        task registration instead of the admin route creating an orphan task.
        """
        if not pinfo.mints_credential:
            return
        live = [
            task
            for task in getattr(self._app, "_token_refresh_tasks", [])
            if not task.done()
        ]
        task_name = f"token-refresh-{name}"
        already_running = any(task.get_name() == task_name for task in live)
        self._provider_states[name] = ProviderInitState.READY
        status = dict(pinfo.token_status or {})
        status.update(
            {
                # A second completion replaces the record, not the loop: the
                # live task keeps renewing, so the panel must keep saying so.
                "enabled": already_running,
                "last_refresh": datetime.now(timezone.utc).isoformat(),
                "consecutive_failures": 0,
                "last_error": None,
            }
        )
        status.pop("interactive_setup_required", None)
        pinfo.token_status = status

        if already_running:
            return
        from ..transport.token_refresh import start_token_refreshers

        refresh_tasks = await start_token_refreshers({name: pinfo})
        live.extend(refresh_tasks)
        setattr(self._app, "_token_refresh_tasks", live)

    async def provider_credential_removed(self, name: str, pinfo: Any) -> None:
        """Stop the tracked refresher after an admin sign-out."""
        if not pinfo.mints_credential:
            # A keyless lane (including one whose sign-in a vendor CLI owns)
            # has no refresher to stop and no gateway credential whose absence
            # should mark it failed.  The CLI's own sign-out is reflected by
            # the exchange's status answer, not by the provider-init state.
            return
        self._provider_states[name] = ProviderInitState.FAILED
        status = dict(pinfo.token_status or {})
        status.update(
            {
                "enabled": False,
                "last_refresh": None,
                "last_error": None,
                "interactive_setup_required": True,
            }
        )
        pinfo.token_status = status
        task_name = f"token-refresh-{name}"
        tasks = list(getattr(self._app, "_token_refresh_tasks", []))
        owned = [task for task in tasks if task.get_name() == task_name]
        for task in owned:
            task.cancel()
        if owned:
            await asyncio.gather(*owned, return_exceptions=True)
        setattr(
            self._app,
            "_token_refresh_tasks",
            [task for task in tasks if task not in owned and not task.done()],
        )

    # -- Overall readiness --------------------------------------------------

    def is_fully_ready(self) -> bool:
        """True when all deferred work has completed."""
        if self._pending_tasks:
            return False
        return all(s == ProviderInitState.READY for s in self._provider_states.values())

    def status(self) -> dict[str, Any]:
        """Structured status dict for the ``/health/ready`` endpoint."""
        providers: dict[str, str] = {}
        for name, state in self._provider_states.items():
            providers[name] = state.value
        return {
            "ready": self.is_fully_ready(),
            "pending_tasks": sorted(self._pending_tasks),
            "providers": providers,
            "maintenance": self.maintenance_summary(),
        }

    # -- Lifecycle ----------------------------------------------------------

    async def start(self) -> None:
        """Launch all deferred tasks.  Returns immediately."""
        # Token seeding
        if self._provider_states:
            self._pending_tasks.add("token_seed")
            self._seed_task = asyncio.create_task(
                self._seed_tokens(), name="deferred-token-seed"
            )
            self._tasks.append(self._seed_task)

        # Counter rebuild
        if getattr(self._app, "_counter_rebuild_needed", False):
            self._pending_tasks.add("counter_rebuild")
            self._tasks.append(
                asyncio.create_task(
                    self._rebuild_counters(), name="deferred-counter-rebuild"
                )
            )

        # Quota polling — only providers that declared an interval
        from ..quota.service import quota_intervals

        if quota_intervals(self._config):
            self._tasks.append(
                asyncio.create_task(self._poll_quota(), name="quota-poller")
            )

        # Database backfills
        persistence = getattr(self._app, "persistence", None)
        if persistence is not None:
            self._pending_tasks.add("backfills")
            self._tasks.append(
                asyncio.create_task(self._run_backfills(), name="deferred-backfills")
            )

    async def _poll_quota(self) -> None:
        """Refresh the quota of providers that declared a poll interval.

        Reads share the same cache the admin card uses, so a page refresh and
        a poll never duplicate one vendor call within a TTL.  A provider whose
        shim or config declares ``quota.interval`` seconds is read at most
        that often; the loop wakes more frequently to notice due providers.
        """
        from ..quota.service import quota_intervals, read_provider_quota

        next_due: dict[str, float] = {}
        while True:
            await asyncio.sleep(self._QUOTA_TICK)
            config = getattr(self._app, "gateway_config", self._config)
            intervals = quota_intervals(config)
            now = asyncio.get_running_loop().time()
            for name, interval in intervals.items():
                if now < next_due.get(name, 0.0):
                    continue
                next_due[name] = now + interval
                try:
                    await read_provider_quota(
                        config, name, force=False, ttl=float(interval)
                    )
                except Exception:  # noqa: BLE001 - a poll must never kill the loop
                    logger.debug("Quota poll failed for %s", name, exc_info=True)

    async def shutdown(self) -> None:
        """Cancel any in-flight deferred tasks."""
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._tasks.clear()

    # -- Config reload ------------------------------------------------------

    async def apply_config_reload(self, new_config: Any) -> None:
        """Re-attach to a reloaded config and re-seed ``token_command`` providers.

        A hot config reload rebuilds :class:`GatewayConfig` and every
        :class:`ProviderInfo`, so each ``token_command`` provider comes back
        holding the pending sentinel with no refresh loop.  Seeding otherwise
        runs once, at process start, so without this the provider never
        obtains a token and every request to it is rejected until the process
        restarts.

        Refresh tasks bound to the superseded ``ProviderInfo`` objects are
        cancelled first: they would otherwise keep refreshing objects that the
        new config no longer references.
        """
        old_tasks = list(getattr(self._app, "_token_refresh_tasks", []))
        for task in old_tasks:
            task.cancel()
        for task in old_tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as exc:  # noqa: BLE001 - refreshers must not break reload
                logger.warning("Token refresh task failed during reload: %s", exc)
        setattr(self._app, "_token_refresh_tasks", [])

        # A seeding pass started before this reload would otherwise finish
        # against the config it is about to be replaced by: it reads
        # ``self._config`` and ``self._provider_states`` after the swap and
        # would register a second set of refresh loops over the same
        # providers.  Supersede it — the bump makes a pass that is already
        # running bail out at its next checkpoint — and wait for the old one
        # to stop before scheduling its replacement.
        self._seed_generation += 1
        stale_seed = self._seed_task
        self._seed_task = None
        if stale_seed is not None and not stale_seed.done():
            stale_seed.cancel()
            try:
                await stale_seed
            except asyncio.CancelledError:
                pass
            except Exception as exc:  # noqa: BLE001 - must not break the reload
                logger.warning("Token seeding failed during reload: %s", exc)

        self._config = new_config
        # ``resolve()`` reads provider states off the config it routes through,
        # so the replacement config needs the same back-reference.
        setattr(new_config, "_deferred_startup", self)

        self._provider_states = {
            name: ProviderInitState.PENDING
            for name, pinfo in new_config.providers.items()
            if pinfo.mints_credential
        }
        self._pending_tasks.discard("token_seed")
        if not self._provider_states:
            return

        # Deliberately not awaited: ``_seed_tokens`` sleeps up to
        # ``_RETRY_DELAY`` when a provider fails, and the reload handler must
        # not block on that.
        self._pending_tasks.add("token_seed")
        self._seed_task = asyncio.create_task(
            self._seed_tokens(), name="deferred-token-seed"
        )
        self._tasks.append(self._seed_task)

    # -- Token seeding (parallel async) -------------------------------------

    async def _seed_one_provider(self, name: str) -> None:
        """Fetch the initial credential for a single provider."""
        from ..transport.token_refresh import clip_error_text, mint_credential
        from llm_rosetta.contracts.auth import InteractiveSetupRequired

        pinfo = self._config.providers[name]
        assert pinfo.mints_credential

        try:
            token = await mint_credential(pinfo)
            pinfo.key_ring.refresh(token)
            pinfo.token_status = {
                "enabled": True,
                "last_refresh": datetime.now(timezone.utc).isoformat(),
                "consecutive_failures": 0,
                "last_error": None,
            }
            self._provider_states[name] = ProviderInitState.READY
            logger.info("Seeded credential for '%s'", name)
        except InteractiveSetupRequired as exc:
            # A sign-in is not a transient failure: report what is needed and
            # let the scheduled refresher pick up the record once it exists.
            self._provider_states[name] = ProviderInitState.FAILED
            pinfo.token_status = {
                # No refresh loop is started for a provider that failed to
                # seed, so the token will not renew until a human signs in and
                # a later pass succeeds.
                "enabled": False,
                "last_refresh": None,
                "consecutive_failures": 0,
                "last_error": clip_error_text(str(exc)),
                "interactive_setup_required": True,
            }
            logger.warning(
                "Provider '%s' needs an interactive sign-in before it can be used: %s",
                name,
                exc,
            )
        except Exception as exc:
            self._provider_states[name] = ProviderInitState.FAILED
            pinfo.token_status = {
                # Same reason as the sign-in branch: no loop is running yet.
                "enabled": False,
                "last_refresh": None,
                "consecutive_failures": 1,
                "last_error": clip_error_text(str(exc)),
            }
            logger.error("Failed to seed credential for '%s': %s", name, exc)

    async def _seed_tokens(self) -> None:
        """Seed all self-minting providers in parallel, then start refreshers.

        Failed providers get a single delayed retry before being marked
        permanently FAILED — this handles transient failures (network
        blips, slow auth services) without blocking startup.

        The generation captured here is re-checked at each checkpoint: a
        reload that supersedes this pass bumps it, and the stale pass then
        returns without registering refresh loops or clearing the readiness
        flag that now belongs to its replacement.
        """
        from ..transport.token_refresh import start_token_refreshers

        generation = self._seed_generation
        pending = [
            name
            for name, state in self._provider_states.items()
            if state == ProviderInitState.PENDING
        ]

        # Parallel initial fetch
        await asyncio.gather(
            *(self._seed_one_provider(name) for name in pending),
        )
        if generation != self._seed_generation:
            return

        # Retry failed providers once after a delay.  A provider waiting for an
        # interactive sign-in is not retried: nothing changes in 30 seconds,
        # and the scheduled refresher picks the record up when a human signs in.
        failed = [
            name
            for name in pending
            if self._provider_states.get(name) == ProviderInitState.FAILED
            and not (self._config.providers[name].token_status or {}).get(
                "interactive_setup_required"
            )
        ]
        if failed:
            logger.info(
                "Retrying %d failed provider(s) in %ds: %s",
                len(failed),
                self._RETRY_DELAY,
                ", ".join(failed),
            )
            await asyncio.sleep(self._RETRY_DELAY)
            if generation != self._seed_generation:
                return
            for name in failed:
                self._provider_states[name] = ProviderInitState.PENDING
            await asyncio.gather(
                *(self._seed_one_provider(name) for name in failed),
            )
            if generation != self._seed_generation:
                return

        # Start background refresh loops only for providers that succeeded.
        # A credential installed through the admin panel while this pass was
        # retrying arrives READY with its own loop already registered; a second
        # loop over the same key ring would only duplicate the refresh.
        live_names = {
            task.get_name()
            for task in getattr(self._app, "_token_refresh_tasks", [])
            if not task.done()
        }
        ready_providers = {
            name: pinfo
            for name, pinfo in self._config.providers.items()
            if (
                pinfo.mints_credential
                and self._provider_states.get(name) == ProviderInitState.READY
                and f"token-refresh-{name}" not in live_names
            )
        }
        if ready_providers:
            refresh_tasks = await start_token_refreshers(ready_providers)
            if generation != self._seed_generation:
                # Superseded while registering: stop the loops just started —
                # the superseding pass owns its own set.
                for task in refresh_tasks:
                    task.cancel()
                return
            # Store on app so run_gateway's finally block can cancel them
            existing = getattr(self._app, "_token_refresh_tasks", [])
            existing.extend(refresh_tasks)
            setattr(self._app, "_token_refresh_tasks", existing)

        self._pending_tasks.discard("token_seed")
        logger.info(
            "Token seeding complete: %d ready, %d failed",
            sum(
                1
                for s in self._provider_states.values()
                if s == ProviderInitState.READY
            ),
            sum(
                1
                for s in self._provider_states.values()
                if s == ProviderInitState.FAILED
            ),
        )

    # -- Counter rebuild (thread executor) ----------------------------------

    async def _rebuild_counters(self) -> None:
        """Rebuild metrics counters from the async persistence layer."""
        from llm_rosetta_gateway.observability import MetricsCollector

        metrics = getattr(self._app, "metrics", None)
        persistence = getattr(self._app, "persistence", None)
        if metrics is None or persistence is None:
            self._pending_tasks.discard("counter_rebuild")
            return

        try:
            # Snapshot current state *before* the rebuild starts
            pre_snapshot = metrics.export_counters()

            logger.info("Starting background counter rebuild")
            tmp = MetricsCollector()
            # Streamed: the log is scanned in the store's batches instead of
            # being materialised into one list on the event loop.
            count = await tmp.rebuild_from_stream(
                persistence.iter_log_rows_for_rebuild()
            )
            logger.info("Background counter rebuild processed %d rows", count)
            baseline = tmp.export_counters()

            # Merge back
            metrics.merge_rebuild(baseline, pre_snapshot)
            # One save writes the counters and the watermark they account for,
            # so the completed rebuild satisfies the check that triggered it:
            # counting before the export means a row that lands in between sits
            # above the mark and costs one more rebuild — never a missed one.
            await persistence.save_progress(metrics)
            logger.info("Counter rebuild complete, metrics merged")
        except Exception:
            logger.exception("Background counter rebuild failed")
        finally:
            self._pending_tasks.discard("counter_rebuild")

    # -- Backfills (thread executor) ----------------------------------------

    async def _run_backfills(self) -> None:
        """Run the deferred registry: every step, and a failure survives.

        The steps are the five repairs in
        :mod:`~llm_rosetta_gateway.maintenance.backfills`, under
        :attr:`Policy.DEFERRED <llm_rosetta_gateway.observability.maintenance.Policy.DEFERRED>`:
        one failing is logged, recorded against its own name, and the steps
        behind it still run.  They used to share one ``try``, which meant a
        failure in the first skipped the rest — including the two that repair
        the numbers an operator looks at.

        The registry stays on this manager (:attr:`maintenance`), so what the
        startup actually did is readable afterwards, from the log line, from
        ``/health/ready`` and from ``/admin/api/maintenance``.
        """
        persistence = getattr(self._app, "persistence", None)
        if persistence is None:
            self._pending_tasks.discard("backfills")
            return

        try:
            registry = build_registry(self._app)
            self.maintenance = registry
            logger.info("Starting deferred maintenance: %s", registry.name)
            # The rows the last completed pass processed.  ``None`` (first run
            # under this build) means every step scans its whole table once;
            # afterwards a step only looks above the mark, which is the rows
            # written since — bounded by serving traffic, not by the database.
            marks = await persistence.load_backfill_watermarks()
            results = await registry.run(
                StepContext(
                    config=self._config,
                    persistence=persistence,
                    keystore=getattr(self._app, "keystore", None),
                    app=self._app,
                    since_request_log_rowid=(marks or {}).get("request_log"),
                    since_error_dump_rowid=(marks or {}).get("error_dumps"),
                )
            )
            await self._record_backfill_watermark(persistence, results)
            failed = [result.name for result in results if not result.ok]
            # One line an alerting rule can key on: a run that repaired
            # everything is INFO, a run that did not is ERROR naming the steps,
            # because ``partial`` on /health/ready is only visible to whoever
            # curls it.  The per-step WARNINGs above are the detail.
            logger.log(
                logging.ERROR if failed else logging.INFO,
                "Deferred maintenance complete: %d step(s), %d changed, %d failed%s",
                len(results),
                sum(result.changed for result in results),
                len(failed),
                f" ({', '.join(failed)})" if failed else "",
            )
        finally:
            self._pending_tasks.discard("backfills")

    async def _record_backfill_watermark(
        self, persistence: Any, results: list[Any]
    ) -> None:
        """Remember how far a pass that repaired this store got.

        Advanced only when every ``gateway.db`` step succeeded: a failed step
        may have left rows behind it unrepaired, and moving the mark past them
        would skip that repair on every later start.  A failure to record the
        mark is logged, not raised — the next start simply scans again.
        """
        failed = [r.name for r in results if not r.ok and r.store == GATEWAY_DB]
        if failed:
            logger.warning(
                "Backfill watermark not advanced: %s did not complete",
                ", ".join(failed),
            )
            return
        try:
            marks = await persistence.table_max_rowids()
            await persistence.save_backfill_watermarks(marks)
            logger.info("Deferred maintenance watermark advanced to %s", marks)
        except Exception:  # noqa: BLE001 — a lost mark costs one rescan
            logger.warning("Failed to record the backfill watermark", exc_info=True)

    def backfill_mark_is_current(self) -> bool:
        """Whether a pass in *this* process completed and none is running.

        The runtime flush may move the backfill watermark to the table heads
        only under this condition.  Rows written while serving are correct in
        the columns the repairs fill, so moving past them is safe — but only
        once a pass has actually completed here: a cancelled or partly failed
        pass may not have reached rows the old mark still covers, and moving
        past them would skip that repair for good.
        """
        if "backfills" in self._pending_tasks:
            return False
        return self.maintenance_summary().get("state") == "done"

    def maintenance_summary(self) -> dict[str, Any]:
        """What the deferred steps did, for a probe or an operator.

        A deferred failure never means "not ready" — that is the policy, and
        withholding traffic over a repair that can be retried is the outage the
        policy exists to avoid — so this is how a caller tells "done" from
        "done, with three of the five repairs failed" without reading the log.

        Deliberately **without the failure text**: ``/health/ready`` is an
        unguarded route, and an exception string can carry a path, a file name
        or a fragment of SQL.  The probe needs the machine-readable answer
        (which state, which steps), the log line carries the text for whoever
        runs the process, and the authenticated admin surface carries it for
        whoever is looking at the panel.
        """
        registry = self.maintenance
        if registry is None:
            return {"state": "not_started", "steps": []}
        results = registry.results
        failed = [result.name for result in results if not result.ok]
        recorded = {result.name for result in results}
        if "backfills" in self._pending_tasks:
            state = "running"
        elif not results:
            # A registry holding steps but no results means nothing ran — it was
            # cancelled or raised before its first step.  That is not success.
            state = "not_started"
        elif failed or recorded < {step.name for step in registry.steps}:
            state = "partial"
        else:
            state = "done"
        return {
            "state": state,
            "registry": registry.name,
            "steps": [
                {
                    "name": result.name,
                    "store": result.store,
                    "ok": result.ok,
                    "changed": result.changed,
                    "seconds": round(result.seconds, 3),
                }
                for result in results
            ],
            "failed": failed,
        }
