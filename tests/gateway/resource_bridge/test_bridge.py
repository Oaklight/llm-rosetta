"""Resource bridge against a live Mansio server and a fake or real job store."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from llm_rosetta_gateway.resource_bridge import (
    BridgeConfig,
    JobManagerBackend,
    MemoryCursorStore,
    ResourceBridge,
)

# Every test in this module needs the optional Mansio client; the pure
# envelope and cursor tests live in their own modules.
pytest.importorskip("mansio_client", reason="mansio-client is not installed")


def _config(**overrides: object) -> BridgeConfig:
    values: dict[str, Any] = {
        "hub_user": "hub-1",
        "channels": ("resources",),
        "start_from": "oldest",
        "job_timeout_seconds": 0,
        "republish_window_seconds": 0,
    }
    values.update(overrides)
    return BridgeConfig(**values)


def _results(client, *, limit: int = 50) -> list:
    return [
        message
        for message in client.dm_read("hub-1", limit=limit, directed=True)
        if isinstance(message.metadata, dict)
        and message.metadata.get("kind") == "resource.result"
    ]


def _terminal(client) -> dict:
    messages = [
        m
        for m in _results(client)
        if m.metadata.get("status") in ("succeeded", "failed", "cancelled")
    ]
    assert messages, "no terminal resource.result was delivered"
    return messages[-1].metadata


def _wait_for_terminal(client, *, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        messages = [
            message
            for message in _results(client)
            if message.metadata.get("status") in ("succeeded", "failed", "cancelled")
        ]
        if messages:
            return messages[-1].metadata
        time.sleep(0.02)
    raise AssertionError("no terminal resource.result arrived")


async def test_request_round_trip(clients, fake_backend) -> None:
    hub, requester = clients
    request_id = requester.resource_request(
        "resources",
        job_id="job-1",
        resource="tool",
        hub="hub-1",
        params={"x": 1},
        correlation="batch-1",
    )
    bridge = ResourceBridge(hub, fake_backend, _config())

    await bridge.run_once()

    assert len(fake_backend.submissions) == 1
    submission = fake_backend.submissions[0]
    assert submission["kind"] == "resource.tool"
    assert submission["lane"] == "sqlite"
    assert submission["dedupe_key"] == "resource:requester-1:job-1"
    job = fake_backend.only_job()
    assert job.payload["request_msg_id"] == request_id
    assert job.payload["reply_to"] == "dm:hub-1:requester-1:requester-sess"
    assert job.payload["correlation"] == "batch-1"
    assert job.payload["params"] == {"x": 1}

    running = _results(requester)
    assert running and running[-1].metadata["status"] == "running"
    assert running[-1].metadata["manager_job_id"] == job.id

    fake_backend.finish(job.id, "succeeded", result={"ok": True})
    await bridge.run_once()

    metadata = _terminal(requester)
    assert metadata["status"] == "succeeded"
    assert metadata["job_id"] == "job-1"
    assert metadata["requester"] == "requester-1"
    assert metadata["request_msg_id"] == request_id
    assert metadata["attempt"] == 1
    assert metadata["manager_job_id"] == job.id
    assert metadata["reply_to"] == "dm:hub-1:requester-1:requester-sess"
    assert metadata["correlation"] == "batch-1"
    assert metadata["result"] == {"ok": True}


async def test_duplicate_request_is_not_submitted_twice(clients, fake_backend) -> None:
    hub, requester = clients
    for _ in range(2):
        requester.resource_request(
            "resources",
            job_id="job-dup",
            resource="tool",
            hub="hub-1",
            params={},
        )

    first = ResourceBridge(hub, fake_backend, _config())
    await first.run_once()
    assert len(fake_backend.submissions) == 1

    # A restarted bridge with a fresh cursor replays history; the durable
    # dedupe key still finds the existing row.
    second = ResourceBridge(
        hub,
        fake_backend,
        _config(),
        cursors=MemoryCursorStore(),
    )
    await second.run_once()
    assert len(fake_backend.submissions) == 1


async def test_cancel_queued_job_publishes_cancelled(clients, fake_backend) -> None:
    hub, requester = clients
    request_id = requester.resource_request(
        "resources",
        job_id="job-cancel",
        resource="board",
        hub="hub-1",
        params={},
    )
    bridge = ResourceBridge(hub, fake_backend, _config())
    await bridge.run_once()
    job = fake_backend.only_job()

    requester.resource_request(
        "resources",
        job_id="job-cancel",
        resource="board",
        status="cancel",
    )
    await bridge.run_once()

    assert fake_backend.cancels == [job.id]
    metadata = _terminal(requester)
    assert metadata["status"] == "cancelled"
    assert metadata["request_msg_id"] == request_id
    assert metadata["manager_job_id"] == job.id
    assert metadata["attempt"] == 0


async def test_cancel_running_job_waits_for_the_terminal(clients, fake_backend) -> None:
    hub, requester = clients
    requester.resource_request(
        "resources",
        job_id="job-running",
        resource="tool",
        hub="hub-1",
        params={},
    )
    bridge = ResourceBridge(hub, fake_backend, _config())
    await bridge.run_once()
    job = fake_backend.only_job()
    job.status = "running"
    job.attempts = 1

    requester.resource_request(
        "resources",
        job_id="job-running",
        resource="tool",
        status="cancel",
    )
    await bridge.run_once()

    assert fake_backend.cancels == [job.id]
    assert not [
        message
        for message in _results(requester)
        if message.metadata.get("status") in ("succeeded", "failed", "cancelled")
    ]

    fake_backend.finish(job.id, "cancelled", attempts=1)
    await bridge.run_once()

    metadata = _terminal(requester)
    assert metadata["status"] == "cancelled"
    assert metadata["attempt"] == 1


async def test_failure_result_carries_the_error_and_attempt(
    clients, fake_backend
) -> None:
    hub, requester = clients
    requester.resource_request(
        "resources",
        job_id="job-fail",
        resource="hpc",
        hub="hub-1",
        params_ref="artifact:params",
    )
    bridge = ResourceBridge(hub, fake_backend, _config())
    await bridge.run_once()
    job = fake_backend.only_job()
    assert fake_backend.submissions[0]["lane"] == "network"

    fake_backend.finish(job.id, "failed", error="upstream exploded", attempts=2)
    await bridge.run_once()

    metadata = _terminal(requester)
    assert metadata["status"] == "failed"
    assert metadata["error"] == "upstream exploded"
    assert metadata["attempt"] == 2
    assert metadata["manager_job_id"] == job.id


async def test_past_deadline_cancels_the_job(clients, fake_backend) -> None:
    hub, requester = clients
    requester.resource_request(
        "resources",
        job_id="job-deadline",
        resource="tool",
        hub="hub-1",
        params={"deadline_at": "2020-01-01T00:00:00Z"},
    )
    bridge = ResourceBridge(hub, fake_backend, _config())
    await bridge.run_once()

    job = fake_backend.only_job()
    assert fake_backend.cancels == [job.id]
    metadata = _terminal(requester)
    assert metadata["status"] == "cancelled"
    assert metadata["manager_job_id"] == job.id


async def test_terminal_is_republished_after_a_restart(clients, fake_backend) -> None:
    hub, requester = clients
    requester.resource_request(
        "resources",
        job_id="job-restart",
        resource="tool",
        hub="hub-1",
        params={},
    )
    first = ResourceBridge(hub, fake_backend, _config())
    await first.run_once()
    job = fake_backend.only_job()
    fake_backend.finish(job.id, "succeeded", result={"ok": True})

    # A fresh instance with no cursor and no in-memory publish guard recovers
    # the recent terminal from the store.
    second = ResourceBridge(
        hub,
        fake_backend,
        _config(republish_window_seconds=3600),
        cursors=MemoryCursorStore(),
    )
    await second.run_once()

    metadata = _terminal(requester)
    assert metadata["status"] == "succeeded"
    assert metadata["manager_job_id"] == job.id
    assert len(fake_backend.submissions) == 1


async def test_directed_dm_request_is_consumed(clients, fake_backend) -> None:
    hub, requester = clients
    requester.resource_request_dm(
        "hub-1",
        job_id="job-dm",
        resource="board",
        session_id="hub-sess",
        params={},
    )
    bridge = ResourceBridge(
        hub,
        fake_backend,
        _config(channels=(), dm_with=("requester-1",), session_id="hub-sess"),
    )
    await bridge.run_once()

    assert len(fake_backend.submissions) == 1
    job = fake_backend.only_job()
    assert job.payload["job_id"] == "job-dm"
    fake_backend.finish(job.id, "succeeded", result={"ok": True})
    await bridge.run_once()

    metadata = _terminal(requester)
    assert metadata["status"] == "succeeded"
    assert metadata["job_id"] == "job-dm"


async def test_real_job_manager_adapter_executes_the_handler(clients, tmp_path) -> None:
    pytest.importorskip("llm_rosetta_gateway.observability.persistence")
    from llm_rosetta_gateway.jobs import JobManager
    from llm_rosetta_gateway.observability.persistence import PersistenceManager

    hub, requester = clients

    async def handler(ctx):
        return {"job_id": ctx.job.payload["job_id"], "ok": True}

    persistence = await PersistenceManager.create(str(tmp_path / "jobs"))
    manager = JobManager(
        persistence,
        handlers={"resource.tool": handler},
        owner="test",
        lanes={"sqlite": 1},
    )
    bridge = ResourceBridge(
        hub,
        JobManagerBackend(manager),
        _config(),
        cursors=MemoryCursorStore(),
    )
    await manager.start()
    try:
        request_id = requester.resource_request(
            "resources",
            job_id="job-real",
            resource="tool",
            hub="hub-1",
            params={},
        )
        deadline = time.monotonic() + 5
        metadata = None
        while time.monotonic() < deadline and metadata is None:
            await bridge.run_once()
            for message in _results(requester):
                if message.metadata.get("status") == "succeeded":
                    metadata = message.metadata
                    break
            await asyncio.sleep(0.02)
    finally:
        await manager.stop()
        await persistence.close()

    assert metadata is not None
    assert metadata["status"] == "succeeded"
    assert metadata["request_msg_id"] == request_id
    assert metadata["result"] == {"job_id": "job-real", "ok": True}
    assert metadata["attempt"] == 1
    assert metadata["manager_job_id"]
