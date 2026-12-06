"""The job-manager side of the bridge, and the small surface it needs.

``ResourceBridge`` talks to a :class:`JobBackend`, not to ``JobManager``
directly.  The protocol is deliberately narrow so the bridge can be tested
with a fake manager, and so a deployment can swap in another durable job store
without changing the envelope logic.

``JobManagerBackend`` is the real adapter.  It keeps the store id the bridge
must use for cancellation: ``JobManager.cancel`` takes ``Job.id``, while the
envelope's ``job_id`` is the requester's idempotency key.
"""

from __future__ import annotations

from typing import Any, Protocol, cast

from ..jobs import (
    JOB_CANCELLED,
    JOB_FAILED,
    JOB_QUEUED,
    JOB_RUNNING,
    JOB_SUCCEEDED,
    JobManager,
)


class JobLike(Protocol):
    """The attributes the bridge reads from one job row."""

    id: str
    kind: str
    payload: dict[str, Any]
    status: str
    attempts: int
    result: Any
    error: str | None
    created_at: str
    finished_at: str | None
    cancel_requested: bool


TERMINAL_JOB_STATUSES = frozenset({JOB_SUCCEEDED, JOB_FAILED, JOB_CANCELLED})
ACTIVE_JOB_STATUSES = frozenset({JOB_QUEUED, JOB_RUNNING})


class JobBackend(Protocol):
    """What the bridge needs from a durable job manager."""

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    async def submit(
        self,
        kind: str,
        payload: dict[str, Any],
        *,
        lane: str,
        dedupe_key: str,
        max_attempts: int,
    ) -> JobLike: ...

    async def get(self, job_id: str) -> JobLike | None: ...

    async def cancel(self, job_id: str) -> tuple[bool, str | None]: ...

    async def find_by_dedupe_key(self, dedupe_key: str) -> JobLike | None: ...

    async def list_jobs(
        self,
        *,
        status: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[JobLike], int]: ...


class JobManagerBackend:
    """Adapter from :class:`~llm_rosetta_gateway.jobs.JobManager` to the protocol."""

    def __init__(self, manager: JobManager) -> None:
        self.manager = manager

    async def start(self) -> None:
        await self.manager.start()

    async def stop(self) -> None:
        await self.manager.stop()

    async def submit(
        self,
        kind: str,
        payload: dict[str, Any],
        *,
        lane: str,
        dedupe_key: str,
        max_attempts: int,
    ) -> JobLike:
        return await self.manager.enqueue(
            kind,
            payload,
            lane=lane,
            dedupe_key=dedupe_key,
            max_attempts=max_attempts,
        )

    async def get(self, job_id: str) -> JobLike | None:
        return await self.manager.store.get(job_id)

    async def cancel(self, job_id: str) -> tuple[bool, str | None]:
        return await self.manager.cancel(job_id)

    async def find_by_dedupe_key(self, dedupe_key: str) -> JobLike | None:
        return await self.manager.store.get_by_dedupe_key(dedupe_key)

    async def list_jobs(
        self,
        *,
        status: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[JobLike], int]:
        jobs, total = await self.manager.store.list_jobs(
            status=status, limit=limit, offset=offset
        )
        return cast("tuple[list[JobLike], int]", (jobs, total))
