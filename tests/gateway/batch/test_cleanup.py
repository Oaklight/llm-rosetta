"""The expired-result purge job (#2000).

The job owns the one behaviour that makes retention mean something: a file
past its expiry is deleted, and a finished client job past its dialect's
retention loses its mapping row, so a later poll is a plain ``404`` rather
than a second materialization from rows that should no longer exist.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from llm_rosetta_gateway.app.batch_cleanup_job import run_cleanup
from llm_rosetta_gateway.app.batch_cross_routes import file_store
from llm_rosetta_gateway.batch import BatchClientJobStore
from llm_rosetta_gateway.config.parse import BatchResultsSettings
from llm_rosetta_gateway.observability.persistence import PersistenceManager


@pytest.fixture
async def pm(tmp_path):
    manager = await PersistenceManager.create(str(tmp_path), success_max=1000)
    yield manager
    await manager.close()


def _app(pm: PersistenceManager) -> SimpleNamespace:
    return SimpleNamespace(
        persistence=pm,
        gateway_config=SimpleNamespace(
            batch=SimpleNamespace(results=BatchResultsSettings())
        ),
    )


def _file_id(digit: str) -> str:
    return "bclf_" + digit * 32


async def _aged_finished_job(pm: PersistenceManager) -> str:
    store = BatchClientJobStore(pm)
    job, _ = await store.create(
        client_format="chat_completions",
        client_dialect="openai_file",
        provider="acme",
        upstream_format="chat_completions",
        upstream_dialect="openai_file",
        model="gpt-x",
        dedupe_key="expired",
    )
    await store.finish(job.client_batch_id)
    await pm.connection.execute(
        "UPDATE batch_client_jobs SET created_at = ? WHERE client_batch_id = ?",
        ("2000-01-01T00:00:00+00:00", job.client_batch_id),
    )
    await pm.connection.commit()
    return job.client_batch_id


async def test_the_job_purges_expired_files_and_finished_jobs(pm):
    app = _app(pm)
    files = file_store(app)
    dead = files.put_as(
        _file_id("1"),
        b"dead",
        filename="out.jsonl",
        purpose="batch_output",
        expires_at=1,
    )
    live = files.put_as(
        _file_id("2"),
        b"live",
        filename="out.jsonl",
        purpose="batch_output",
        expires_at=int(time.time()) + 3600,
    )
    expired_batch = await _aged_finished_job(pm)

    result = await run_cleanup(app)

    assert result == {"files": 1, "jobs": 1}
    assert files.get(dead.file_id) is None
    assert files.get(live.file_id) is not None
    assert await BatchClientJobStore(pm).get(expired_batch) is None


async def test_a_job_inside_its_retention_is_kept(pm):
    app = _app(pm)
    store = BatchClientJobStore(pm)
    job, _ = await store.create(
        client_format="chat_completions",
        client_dialect="openai_file",
        provider="acme",
        upstream_format="chat_completions",
        upstream_dialect="openai_file",
        model="gpt-x",
        dedupe_key="fresh",
    )
    await store.finish(job.client_batch_id)

    result = await run_cleanup(app)

    assert result == {"files": 0, "jobs": 0}
    assert await store.get(job.client_batch_id) is not None
