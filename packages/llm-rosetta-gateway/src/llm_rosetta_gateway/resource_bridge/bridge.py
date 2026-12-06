"""Consume ``resource.request``, submit a durable job, publish the result.

The bridge is the transport between two protocols that both already own their
state: Mansio stores and delivers the envelope, the job manager stores and
runs the work.  The bridge therefore owns no job state of its own.  Its only
durable state is the read position in :mod:`.cursors`; the association between
an envelope key and a store job is recovered from the job row itself.

Idempotency rule
----------------

``(requester, job_id)`` is the logical identity of a request, and
``dedupe_key = f"resource:{requester}:{job_id}"`` is its durable lookup key.
Before submitting, the bridge asks the backend for that key.  A hit is reused
— active or terminal — so a replayed message, a second bridge process, or a
bridge restart cannot submit a second job for the same request.  A job row
keeps its ``dedupe_key`` after it finishes, which is why the lookup returns a
terminal row too.

Result delivery is at-least-once: the terminal publisher suppresses duplicates
within one bridge instance, and the consumer's documented rule (highest
attempt, then the message-id tie-break) absorbs a replay after a restart or a
crash between publish and cursor save.

Cancellation
------------

A ``status=cancel`` request names the envelope key, never the store id.  The
bridge resolves the key to ``Job.id``, checks that the job payload's requester
matches the sender, and only then calls ``JobManager.cancel``.  Cancellation is
cooperative: a queued job becomes ``cancelled`` immediately; a running job
records ``cancel_requested`` and stops at its next checkpoint.  The bridge
publishes whatever terminal the store eventually records.

Timeout
-------

The job payload carries ``deadline_at`` when the request's params set one.
Without it the bridge applies its own ``job_timeout_seconds`` from the job's
``created_at``.  A passed deadline requests cancellation; the terminal result
is published from the store, never guessed while the job is still running.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from ..jobs import JOB_CANCELLED, JOB_FAILED, JOB_SUCCEEDED
from .backend import ACTIVE_JOB_STATUSES, TERMINAL_JOB_STATUSES, JobBackend, JobLike
from .cursors import CursorStore, MemoryCursorStore
from .envelope import EnvelopeError, RequestEnvelope, parse_request

logger = logging.getLogger(__name__)

_START_FROM_OLDEST = "oldest"
_START_FROM_NEWEST = "newest"

_RESOURCE_KIND_PREFIX = "resource."
_RESULT_KIND = "resource.result"
_RESULT_STATUS = {
    JOB_SUCCEEDED: "succeeded",
    JOB_FAILED: "failed",
    JOB_CANCELLED: "cancelled",
}


class BridgeConfigError(ValueError):
    """The bridge configuration cannot produce a working transport."""


@dataclass(frozen=True, slots=True)
class BridgeConfig:
    """Everything the bridge needs besides the client and the job backend."""

    hub_user: str
    channels: tuple[str, ...] = ()
    dm_with: tuple[str, ...] = ()
    session_id: str | None = None
    poll_interval: float = 1.0
    batch_limit: int = 100
    job_timeout_seconds: float = 3600.0
    republish_window_seconds: float = 3600.0
    max_attempts: int = 3
    start_from: str = _START_FROM_NEWEST
    lane_by_resource: Mapping[str, str] = field(
        default_factory=lambda: {"tool": "sqlite", "board": "sqlite", "hpc": "network"}
    )

    def __post_init__(self) -> None:
        if not self.hub_user:
            raise BridgeConfigError("hub_user is required")
        if not self.channels and not self.dm_with:
            raise BridgeConfigError("at least one channel or dm_with peer is required")
        if self.poll_interval <= 0:
            raise BridgeConfigError("poll_interval must be positive")
        if self.batch_limit <= 0:
            raise BridgeConfigError("batch_limit must be positive")
        if self.max_attempts <= 0:
            raise BridgeConfigError("max_attempts must be positive")
        if self.start_from not in (_START_FROM_OLDEST, _START_FROM_NEWEST):
            raise BridgeConfigError("start_from must be 'oldest' or 'newest'")
        if self.session_id is not None:
            if not self.session_id or len(self.session_id) > 64:
                raise BridgeConfigError("session_id must be 1-64 characters")
            allowed = set(
                "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
            )
            if any(char not in allowed for char in self.session_id):
                raise BridgeConfigError(
                    "session_id contains a character outside [A-Za-z0-9._-]"
                )
        unknown = set(self.lane_by_resource) - {"tool", "board", "hpc"}
        if unknown:
            raise BridgeConfigError(
                f"lane_by_resource has unknown resources: {', '.join(sorted(unknown))}"
            )


def dedupe_key(requester: str, job_id: str) -> str:
    """The durable lookup key for one logical request."""
    return f"resource:{requester}:{job_id}"


def _user_level_dm(peer: str, hub_user: str) -> str:
    first, second = sorted((peer, hub_user))
    return f"dm:{first}:{second}"


def _directed_dm(peer: str, hub_user: str, session_id: str) -> str:
    return f"dm:{peer}:{hub_user}:{session_id}"


def _parse_timestamp(value: object) -> float | None:
    if not isinstance(value, str) or not value:
        return None
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


class ResourceBridge:
    """The resource-request transport.

    Args:
        client: A ``mansio_client.MansioClient``.  The bridge only uses
            ``channel_read`` and ``resource_manager``; it is passed in
            rather than constructed here so the manager and its supertoken
            stay the caller's choice.
        backend: The durable job backend.
        config: Channels, timings, and lane mapping.
        cursors: Read positions; defaults to an in-memory map.
        clock: Monotonic wall clock in seconds; tests can replace it.
    """

    def __init__(
        self,
        client: Any,
        backend: JobBackend,
        config: BridgeConfig,
        *,
        cursors: CursorStore | None = None,
        clock: Any = None,
    ) -> None:
        self._client = client
        self._backend = backend
        self._config = config
        self._cursors: CursorStore = cursors or MemoryCursorStore()
        self._clock = clock or (lambda: datetime.now(timezone.utc).timestamp())
        self._manager = client.resource_manager()
        self._tracked: set[str] = set()
        self._announced: set[tuple[str, int]] = set()
        self._cancel_requested: set[str] = set()
        self._unreadable_channels: set[str] = set()
        self._recovered = False

    # ------------------------------------------------------------------
    # Read positions
    # ------------------------------------------------------------------

    def _read_channels(self) -> list[str]:
        channels: list[str] = []
        for channel in self._config.channels:
            if channel not in channels:
                channels.append(channel)
        for peer in self._config.dm_with:
            for channel in (_user_level_dm(peer, self._config.hub_user),):
                if channel not in channels:
                    channels.append(channel)
            if self._config.session_id:
                channel = _directed_dm(
                    peer, self._config.hub_user, self._config.session_id
                )
                if channel not in channels:
                    channels.append(channel)
        return channels

    def _seed_channel(self, channel: str) -> None:
        """Start a new channel at its newest message unless replay was asked for."""
        if self._config.start_from == _START_FROM_OLDEST:
            return
        messages = self._read(channel, after=None, order="newest", limit=1)
        if messages:
            self._cursors.set(channel, messages[-1].id)

    def _read(
        self,
        channel: str,
        *,
        after: str | None,
        order: str,
        limit: int,
    ) -> list[Any]:
        return self._client.channel_read(
            channel,
            limit=limit,
            after=after,
            order=order,
            include_own=False,
        )

    async def _drain_channel(self, channel: str) -> int:
        processed = 0
        if self._cursors.get(channel) is None:
            try:
                await asyncio.to_thread(self._seed_channel, channel)
            except Exception as exc:
                self._note_unreadable(channel, exc)
                return 0
        while True:
            after = self._cursors.get(channel)
            try:
                messages = await asyncio.to_thread(
                    self._read,
                    channel,
                    after=after,
                    order="oldest",
                    limit=self._config.batch_limit,
                )
            except Exception as exc:
                self._note_unreadable(channel, exc)
                return processed
            self._unreadable_channels.discard(channel)
            if not messages:
                return processed
            for message in messages:
                try:
                    await self._handle_message(message)
                except EnvelopeError as exc:
                    logger.warning(
                        "resource bridge: skipping unreadable message %s on %s: %s",
                        getattr(message, "id", "?"),
                        channel,
                        exc,
                    )
                self._cursors.set(channel, message.id)
                processed += 1
            if len(messages) < self._config.batch_limit:
                return processed

    def _note_unreadable(self, channel: str, exc: Exception) -> None:
        key = channel
        if key not in self._unreadable_channels:
            self._unreadable_channels.add(key)
            logger.warning("resource bridge: cannot read %s: %s", channel, exc)

    # ------------------------------------------------------------------
    # One cycle
    # ------------------------------------------------------------------

    async def run_once(self) -> int:
        """Read and handle every new message, then sweep the tracked jobs."""
        if not self._recovered:
            await self._recover()
            self._recovered = True
        processed = 0
        for channel in self._read_channels():
            processed += await self._drain_channel(channel)
        await self._sweep()
        return processed

    async def run(self, stop: asyncio.Event | None = None) -> None:
        """Serve until *stop* is set (or forever when it is ``None``)."""
        stop = stop or asyncio.Event()
        await self._backend.start()
        try:
            while not stop.is_set():
                try:
                    await self.run_once()
                except Exception:  # pragma: no cover - operational safety net
                    logger.exception("resource bridge: a cycle failed")
                try:
                    await asyncio.wait_for(
                        stop.wait(), timeout=self._config.poll_interval
                    )
                except TimeoutError:
                    pass
        finally:
            await self._backend.stop()

    # ------------------------------------------------------------------
    # Recovery
    # ------------------------------------------------------------------

    async def _recover(self) -> None:
        """Reattach active jobs and republish recent terminals after a restart.

        A job submitted before the bridge crashed may already be terminal with
        no result delivered.  Republishing is safe because the consumer
        dedupes; skipping it would turn a crash into a lost result.  The
        window bounds the replay so a long-lived store does not re-announce
        its whole history on every start.
        """
        for status in sorted(ACTIVE_JOB_STATUSES):
            for job in await self._all_jobs(status=status):
                if job.kind.startswith(_RESOURCE_KIND_PREFIX):
                    self._tracked.add(job.id)

        if self._config.republish_window_seconds <= 0:
            return
        cutoff = self._clock() - self._config.republish_window_seconds
        for job in await self._all_jobs():
            created = _parse_timestamp(job.created_at)
            if created is not None and created < cutoff:
                break
            if not job.kind.startswith(_RESOURCE_KIND_PREFIX):
                continue
            if job.status in TERMINAL_JOB_STATUSES:
                await self._publish_terminal(job)

    async def _all_jobs(self, *, status: str | None = None) -> list[JobLike]:
        jobs: list[JobLike] = []
        offset = 0
        while True:
            page, total = await self._backend.list_jobs(
                status=status, limit=self._config.batch_limit, offset=offset
            )
            jobs.extend(page)
            offset += len(page)
            if not page or offset >= total:
                return jobs

    # ------------------------------------------------------------------
    # Message handling
    # ------------------------------------------------------------------

    async def _handle_message(self, message: Any) -> None:
        envelope = parse_request(message, hub_user=self._config.hub_user)
        if envelope.status == "cancel":
            await self._handle_cancel(envelope)
        else:
            await self._handle_request(envelope)

    async def _handle_request(self, envelope: RequestEnvelope) -> None:
        key = dedupe_key(envelope.requester, envelope.job_id)
        job = await self._backend.find_by_dedupe_key(key)
        if job is None:
            job = await self._submit(envelope, key)
        self._tracked.add(job.id)
        if job.status in TERMINAL_JOB_STATUSES:
            await self._publish_terminal(job)
        else:
            await self._publish_running(job)

    async def _submit(self, envelope: RequestEnvelope, key: str) -> JobLike:
        payload: dict[str, Any] = {
            "requester": envelope.requester,
            "job_id": envelope.job_id,
            "correlation": envelope.correlation or envelope.job_id,
            "reply_to": envelope.reply_to,
            "request_msg_id": envelope.message_id,
            "resource": envelope.resource,
            "deadline_at": envelope.deadline_at,
        }
        if envelope.params is not None:
            payload["params"] = envelope.params
        if envelope.params_ref is not None:
            payload["params_ref"] = envelope.params_ref
        lane = self._config.lane_by_resource.get(envelope.resource, "sqlite")
        try:
            job = await self._backend.submit(
                f"resource.{envelope.resource}",
                payload,
                lane=lane,
                dedupe_key=key,
                max_attempts=self._config.max_attempts,
            )
        except Exception:
            # A concurrent bridge may have won the dedupe race; its row is
            # the one to follow.
            existing = await self._backend.find_by_dedupe_key(key)
            if existing is None:
                raise
            return existing
        logger.info(
            "resource bridge: submitted %s for %s (job %s)",
            envelope.resource,
            envelope.requester,
            job.id,
        )
        return job

    async def _handle_cancel(self, envelope: RequestEnvelope) -> None:
        key = dedupe_key(envelope.requester, envelope.job_id)
        job = await self._backend.find_by_dedupe_key(key)
        if job is None:
            logger.warning(
                "resource bridge: cancel for unknown job %s from %s",
                envelope.job_id,
                envelope.requester,
            )
            return
        if job.payload.get("requester") != envelope.requester:
            logger.warning(
                "resource bridge: refusing cancel for %s: requester mismatch", job.id
            )
            return
        found, status = await self._backend.cancel(job.id)
        if not found:
            logger.warning("resource bridge: cancel found no store row for %s", job.id)
            return
        current = await self._backend.get(job.id) or job
        self._tracked.add(current.id)
        if current.status in TERMINAL_JOB_STATUSES:
            await self._publish_terminal(current)
        else:
            logger.info(
                "resource bridge: cancel requested for job %s (store status %s)",
                current.id,
                status,
            )

    # ------------------------------------------------------------------
    # Job sweep
    # ------------------------------------------------------------------

    async def _sweep(self) -> None:
        now = self._clock()
        for job_id in list(self._tracked):
            job = await self._backend.get(job_id)
            if job is None:
                self._tracked.discard(job_id)
                continue
            if job.status in TERMINAL_JOB_STATUSES:
                await self._publish_terminal(job)
                self._tracked.discard(job_id)
                continue
            await self._publish_running(job)
            if not self._expired(job, now):
                continue
            if job.cancel_requested or job_id in self._cancel_requested:
                continue
            self._cancel_requested.add(job_id)
            found, _status = await self._backend.cancel(job_id)
            if not found:
                continue
            job = await self._backend.get(job_id) or job
            if job.status in TERMINAL_JOB_STATUSES:
                await self._publish_terminal(job)
                self._tracked.discard(job_id)

    def _expired(self, job: JobLike, now: float) -> bool:
        deadline = _parse_timestamp(job.payload.get("deadline_at"))
        if deadline is None:
            created = _parse_timestamp(job.created_at)
            if created is None or self._config.job_timeout_seconds <= 0:
                return False
            deadline = created + self._config.job_timeout_seconds
        return now >= deadline

    # ------------------------------------------------------------------
    # Result publication
    # ------------------------------------------------------------------

    async def _publish_running(self, job: JobLike) -> None:
        announced = (job.id, job.attempts)
        if announced in self._announced:
            return
        self._announced.add(announced)
        try:
            metadata = self._build_result(job, "running")
            await asyncio.to_thread(self._manager.publish, metadata)
        except Exception as exc:  # pragma: no cover - best-effort progress
            logger.warning("resource bridge: cannot announce job %s: %s", job.id, exc)

    async def _publish_terminal(self, job: JobLike) -> None:
        status = _RESULT_STATUS.get(job.status)
        if status is None or job.status not in TERMINAL_JOB_STATUSES:
            return
        if not self._has_envelope_fields(job):
            logger.warning(
                "resource bridge: job %s has no resource envelope payload; not publishing",
                job.id,
            )
            return
        try:
            metadata = self._build_result(job, status)
        except Exception as exc:
            logger.warning(
                "resource bridge: cannot build a %s result for job %s: %s",
                status,
                job.id,
                exc,
            )
            if status == "succeeded":
                await self._publish_failed(job, f"result cannot be published: {exc}")
            return
        try:
            await asyncio.to_thread(self._manager.publish_terminal, metadata)
        except Exception:  # pragma: no cover - transport failure is retried
            logger.exception(
                "resource bridge: cannot publish result for job %s", job.id
            )
        else:
            self._announced = {key for key in self._announced if key[0] != job.id}
            self._cancel_requested.discard(job.id)

    async def _publish_failed(self, job: JobLike, error: str) -> None:
        try:
            metadata = self._build_result(job, "failed", error=error)
            await asyncio.to_thread(self._manager.publish_terminal, metadata)
        except Exception:
            logger.exception(
                "resource bridge: cannot publish failure for job %s", job.id
            )

    def _has_envelope_fields(self, job: JobLike) -> bool:
        payload = job.payload
        return all(
            isinstance(payload.get(field), str)
            for field in ("requester", "job_id", "resource", "request_msg_id")
        )

    def _build_result(
        self, job: JobLike, status: str, *, error: str | None = None
    ) -> dict[str, Any]:
        payload = job.payload
        result: dict[str, Any] | None = None
        if status == "succeeded":
            if isinstance(job.result, dict):
                result = job.result
            elif job.result is not None:
                result = {"value": job.result}
        elif status == "cancelled" and isinstance(job.result, dict):
            result = job.result
        if status == "failed":
            error = error or job.error or "job failed"
        return self._manager.build_result(
            job_id=payload["job_id"],
            requester=payload["requester"],
            resource=payload["resource"],
            request_msg_id=payload["request_msg_id"],
            status=status,
            result=result,
            attempt=job.attempts,
            manager_job_id=job.id,
            reply_to=payload.get("reply_to"),
            correlation=payload.get("correlation"),
            error=error,
        )
