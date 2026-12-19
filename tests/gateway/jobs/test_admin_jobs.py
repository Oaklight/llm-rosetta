"""The job routes: the payloads the admin panel reads and the actions it offers."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import pytest

from llm_rosetta_gateway.admin.routes import jobs as routes
from llm_rosetta_gateway.app.admin_context import GatewayAdminContext
from llm_rosetta_gateway.jobs import JOB_CANCELLED, JobManager
from llm_rosetta_gateway.observability.ops_log import EVENT_JOB_ACTION, OpsLog
from llm_rosetta_gateway.observability.persistence import PersistenceManager
from llm_rosetta_gateway.ops import OpsContext
from llm_rosetta_gateway.observability.visibility import MAX_TS, MIN_TS


class _App:
    def __init__(self, jobs: Any = None, *, ops_ctx: Any = None) -> None:
        self.jobs = jobs
        self.ops_ctx = ops_ctx
        self.admin = GatewayAdminContext(self)


class _Request:
    def __init__(self, app: _App, **path_params: str) -> None:
        self.app = app
        self.path_params = path_params
        self.query_params: dict[str, Any] = {}


def _body(response) -> dict[str, Any]:
    return json.loads(response.body)


@pytest.fixture
async def pm(tmp_path):
    manager = await PersistenceManager.create(str(tmp_path), success_max=1000)
    yield manager
    await manager.close()


@pytest.fixture
def manager(pm):
    return JobManager(pm)


async def test_listing_reports_the_active_count(manager):
    await manager.enqueue("data.clear")
    await manager.enqueue("data.trim")
    claimed = await manager.store.claim("sqlite", "owner")
    await manager.store.finish(claimed.id, "owner", "succeeded")

    body = _body(await routes.get_jobs(_Request(_App(manager))))

    assert body["total"] == 2
    assert body["active"] == 1
    assert {job["kind"] for job in body["jobs"]} == {"data.clear", "data.trim"}
    assert all("payload" in job for job in body["jobs"])


async def test_a_status_list_filters_and_pages_the_board(manager):
    await manager.enqueue("data.clear")
    await manager.enqueue("data.trim")
    await manager.enqueue("data.vacuum")
    await manager.enqueue("data.rebuild")
    await manager.store.claim("sqlite", "owner")
    failed = await manager.store.claim("sqlite", "owner")
    await manager.store.finish(failed.id, "owner", "failed", error="boom")

    request = _Request(_App(manager))
    request.query_params = {
        "status": ["queued,running"],
        "limit": ["2"],
        "offset": ["0"],
    }
    body = _body(await routes.get_jobs(request))
    assert body["total"] == 3
    assert len(body["jobs"]) == 2

    request.query_params = {
        "status": ["queued,running"],
        "limit": ["2"],
        "offset": ["2"],
    }
    body = _body(await routes.get_jobs(request))
    assert body["total"] == 3
    assert len(body["jobs"]) == 1

    request.query_params = {"status": ["failed"]}
    body = _body(await routes.get_jobs(request))
    assert body["total"] == 1
    assert body["jobs"][0]["status"] == "failed"


async def test_retry_wakes_the_lane(manager, monkeypatch):
    """Without the wake the job waits out the lane's 30-second poll."""
    woken: list[bool] = []
    monkeypatch.setattr(manager, "wake", lambda: woken.append(True))
    await manager.enqueue("data.clear")
    claimed = await manager.store.claim("sqlite", "owner")
    await manager.store.finish(claimed.id, "owner", "failed", error="boom")

    response = await routes.retry_job(_Request(_App(manager), job_id=claimed.id))

    assert _body(response)["status"] == "queued"
    assert woken == [True]


async def test_retry_is_picked_up_without_waiting_out_the_poll(pm):
    """The latency the wake exists for, measured through the route.

    A spy proves the call, not the effect; this drives a real lane with a
    2-second poll and requires the retried job to finish well inside it.
    """
    calls = {"n": 0}

    async def flaky(ctx):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("first run fails")
        return {"deleted": 1}

    lane_manager = JobManager(pm, handlers={"demo.flaky": flaky}, wait_seconds=2.0)
    await lane_manager.start()
    try:
        job = await lane_manager.enqueue("demo.flaky")
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            current = await lane_manager.store.get(job.id)
            assert current is not None
            if current.status == "failed":
                break
            await asyncio.sleep(0.01)

        started = time.monotonic()
        await routes.retry_job(_Request(_App(lane_manager), job_id=job.id))
        deadline = time.monotonic() + 1.5
        status = "queued"
        while time.monotonic() < deadline:
            current = await lane_manager.store.get(job.id)
            assert current is not None
            status = current.status
            if status == "succeeded":
                break
            await asyncio.sleep(0.01)
        elapsed = time.monotonic() - started
        assert status == "succeeded", f"retry left the job {status}"
        assert elapsed < 1.0, f"retry waited {elapsed:.2f}s with a 2s poll"
    finally:
        await lane_manager.stop()


async def test_an_unknown_job_is_a_404(manager):
    response = await routes.get_job(_Request(_App(manager), job_id="nope"))

    assert response.status_code == 404
    assert _body(response)["error"] == "Job not found"


async def test_cancelling_a_queued_job_unhides_its_rows(manager, pm):
    job = await manager.enqueue(
        "data.clear", hidden_ranges=[("request_log", MIN_TS, MAX_TS)]
    )

    response = await routes.cancel_job(_Request(_App(manager), job_id=job.id))

    assert _body(response) == {"ok": True, "status": JOB_CANCELLED}
    assert pm.visibility.ranges("request_log") == []


async def test_retry_rejects_a_job_that_has_not_failed(manager):
    job = await manager.enqueue("data.clear")

    response = await routes.retry_job(_Request(_App(manager), job_id=job.id))

    assert response.status_code == 409
    assert "Only a failed job can be retried" in _body(response)["error"]


async def test_retry_rejects_a_cancelled_job(manager):
    """Cancelling is final; the operation has to be submitted again."""
    job = await manager.enqueue("data.clear")
    await manager.store.request_cancel(job.id)

    response = await routes.retry_job(_Request(_App(manager), job_id=job.id))

    assert response.status_code == 409
    assert "Only a failed job can be retried" in _body(response)["error"]
    assert (await manager.store.get(job.id)).status == JOB_CANCELLED


async def test_without_persistence_the_routes_say_so():
    response = await routes.get_jobs(_Request(_App(None)))

    assert response.status_code == 400
    assert "persistence" in _body(response)["error"]


async def test_a_bad_limit_is_a_400(manager):
    request = _Request(_App(manager))
    request.query_params = {"limit": "many"}

    response = await routes.get_jobs(request)

    assert response.status_code == 400
    assert "integers" in _body(response)["error"]


async def test_the_category_filter_is_applied_before_the_page(manager):
    await manager.enqueue("batch.submit")
    await manager.enqueue("data.clear")

    request = _Request(_App(manager))
    request.query_params = {"category": ["requests"]}
    body = _body(await routes.get_jobs(request))
    assert body["total"] == 1
    assert body["active"] == 1
    assert [job["kind"] for job in body["jobs"]] == ["batch.submit"]

    request.query_params = {"category": ["ops"]}
    body = _body(await routes.get_jobs(request))
    assert body["total"] == 1
    assert body["active"] == 1
    assert [job["kind"] for job in body["jobs"]] == ["data.clear"]

    request.query_params = {"category": ["everything"]}
    response = await routes.get_jobs(request)
    assert response.status_code == 400
    assert "category" in _body(response)["error"]


async def test_retry_of_a_lost_window_is_a_409_with_the_reason(manager, pm):
    job = await manager.enqueue(
        "data.clear", hidden_ranges=[("request_log", MIN_TS, MAX_TS)]
    )
    await manager.store.claim("sqlite", "owner")
    await manager.store.finish(job.id, "owner", "failed", error="boom")
    raw = await pm.connection.execute_fetchone(
        "SELECT payload FROM jobs WHERE id = ?", (job.id,)
    )
    payload = json.loads(raw[0])
    payload.pop("_hide", None)
    await pm.connection.execute(
        "UPDATE jobs SET payload = ? WHERE id = ?", (json.dumps(payload), job.id)
    )
    await pm.connection.commit()

    response = await routes.retry_job(_Request(_App(manager), job_id=job.id))

    assert response.status_code == 409
    assert "no recorded hide window" in _body(response)["error"]


async def test_cancel_after_a_job_was_cleared_reports_its_state(manager):
    job = await manager.enqueue("data.clear")
    await manager.store.request_cancel(job.id)

    response = await routes.cancel_job(_Request(_App(manager), job_id=job.id))

    assert _body(response) == {"ok": True, "status": JOB_CANCELLED}
    assert (await manager.store.get(job.id)).status == JOB_CANCELLED


async def test_cancel_and_retry_record_the_action_and_job(manager, monkeypatch):
    monkeypatch.setattr(manager, "wake", lambda: None)
    log = OpsLog()
    app = _App(manager, ops_ctx=OpsContext(ops_log=log))
    retried = await manager.enqueue("data.trim")
    claimed = await manager.store.claim("sqlite", "owner")
    assert claimed is not None and claimed.id == retried.id
    await manager.store.finish(claimed.id, "owner", "failed", error="boom")
    cancelled = await manager.enqueue("data.clear")

    await routes.cancel_job(_Request(app, job_id=cancelled.id))
    await routes.retry_job(_Request(app, job_id=retried.id))

    rows = list(reversed((await log.get_entries())[0]))
    assert [row["event_type"] for row in rows] == [EVENT_JOB_ACTION] * 2
    assert [row["details"] for row in rows] == [
        {"job_id": cancelled.id, "action": "cancelled"},
        {"job_id": retried.id, "action": "retried"},
    ]
    assert all(row["source"] == "admin" for row in rows)
    assert all(row["severity"] == "info" for row in rows)


async def test_a_refused_job_action_records_nothing(manager):
    log = OpsLog()
    app = _App(manager, ops_ctx=OpsContext(ops_log=log))

    response = await routes.cancel_job(_Request(app, job_id="missing"))

    assert response.status_code == 404
    assert (await log.get_entries())[0] == []
