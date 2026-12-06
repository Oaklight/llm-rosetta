"""Live Mansio fixtures for the resource-bridge tests.

The bridge is tested against a real HTTP server with an in-memory backend, not
a mock: the envelope is validated by the same code production runs, and the
directed-DM delivery rules are the real ones.  The job manager is faked unless
a test explicitly asks for the SQLite store.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest


@pytest.fixture()
def mansio_server(tmp_path):
    """Start an in-process Mansio server on an ephemeral port."""
    mansio = pytest.importorskip("mansio")
    adapters = pytest.importorskip("mansio.adapters")
    backends = pytest.importorskip("mansio.backends")
    bus_module = pytest.importorskip("mansio.bus")
    token_module = pytest.importorskip("mansio.token_store")

    token_store = token_module.TokenStore(str(tmp_path / "tokens.db"))
    bus = bus_module.Bus(backend=backends.MemoryBackend())
    adapter = adapters.HttpAdapter(host="127.0.0.1", port=0, token_store=token_store)
    server = mansio.MansioServer(bus)
    server.add_adapter(adapter)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    host, port = adapter.address
    while port == 0:
        if time.monotonic() > deadline:
            raise TimeoutError("mansio test server did not bind")
        time.sleep(0.01)
        host, port = adapter.address
    try:
        yield f"http://{host}:{port}", token_store
    finally:
        server.shutdown()
        bus.close()


@pytest.fixture()
def clients(mansio_server):
    """A requester with a session and a privileged hub with its own session."""
    mansio_client = pytest.importorskip("mansio_client")
    MansioClient = mansio_client.MansioClient

    url, token_store = mansio_server
    hub_token = token_store.create_token(user_id=None, label="hub token")["token"]
    requester_token = token_store.create_token(
        user_id="requester-1", label="requester token"
    )["token"]
    hub = MansioClient(
        url,
        "hub-1",
        token=hub_token,
        session_id="hub-sess",
        derive_session_id=False,
    )
    requester = MansioClient(
        url,
        "requester-1",
        token=requester_token,
        session_id="requester-sess",
        derive_session_id=False,
    )
    try:
        yield hub, requester
    finally:
        hub.close()
        requester.close()


class FakeJob:
    """The attribute surface the bridge reads from a store job."""

    def __init__(
        self, job_id: str, kind: str, payload: dict[str, Any], lane: str, key: str
    ):
        self.id = job_id
        self.kind = kind
        self.payload = payload
        self.lane = lane
        self.status = "queued"
        self.attempts = 0
        self.result: Any = None
        self.error: str | None = None
        self.created_at = _now()
        self.finished_at: str | None = None
        self.cancel_requested = False
        self.dedupe_key = key


def _now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


class FakeJobBackend:
    """A deterministic job store: submit, inspect, finish, cancel."""

    def __init__(self) -> None:
        self.jobs: dict[str, FakeJob] = {}
        self.by_key: dict[str, str] = {}
        self.submissions: list[dict[str, Any]] = []
        self.cancels: list[str] = []
        self.started = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.started = False

    async def submit(
        self,
        kind: str,
        payload: dict[str, Any],
        *,
        lane: str,
        dedupe_key: str,
        max_attempts: int,
    ) -> FakeJob:
        existing_id = self.by_key.get(dedupe_key)
        if existing_id is not None:
            existing = self.jobs[existing_id]
            if existing.status in ("queued", "running"):
                return existing
        job = FakeJob(
            f"job-{len(self.jobs) + 1}", kind, dict(payload), lane, dedupe_key
        )
        self.jobs[job.id] = job
        self.by_key[dedupe_key] = job.id
        self.submissions.append(
            {
                "kind": kind,
                "payload": dict(payload),
                "lane": lane,
                "dedupe_key": dedupe_key,
                "max_attempts": max_attempts,
            }
        )
        return job

    async def get(self, job_id: str) -> FakeJob | None:
        return self.jobs.get(job_id)

    async def cancel(self, job_id: str) -> tuple[bool, str | None]:
        job = self.jobs.get(job_id)
        if job is None:
            return False, None
        self.cancels.append(job_id)
        if job.status == "queued":
            job.status = "cancelled"
            job.cancel_requested = True
            job.finished_at = _now()
        elif job.status == "running":
            job.cancel_requested = True
        return True, job.status

    async def find_by_dedupe_key(self, dedupe_key: str) -> FakeJob | None:
        job_id = self.by_key.get(dedupe_key)
        return self.jobs.get(job_id) if job_id else None

    async def list_jobs(
        self,
        *,
        status: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[FakeJob], int]:
        jobs = sorted(self.jobs.values(), key=lambda job: job.created_at, reverse=True)
        if status is not None:
            jobs = [job for job in jobs if job.status == status]
        return jobs[offset : offset + limit], len(jobs)

    # ── test controls ─────────────────────────────────────────────

    def finish(
        self,
        job_id: str,
        status: str,
        *,
        result: Any = None,
        error: str | None = None,
        attempts: int = 1,
    ) -> None:
        job = self.jobs[job_id]
        job.status = status
        job.attempts = attempts
        job.result = result
        job.error = error
        job.finished_at = _now()

    def only_job(self) -> FakeJob:
        assert len(self.jobs) == 1
        return next(iter(self.jobs.values()))


@pytest.fixture()
def fake_backend() -> FakeJobBackend:
    return FakeJobBackend()
