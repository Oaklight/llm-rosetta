"""The client-batch mapping store (#1509 B4).

The behaviours pinned here are the ones the acceptance names: a duplicate
create never double-submits, and a restart between create and poll neither
loses the mapping nor resubmits.
"""

from __future__ import annotations

import pytest

from llm_rosetta_gateway.batch import (
    STATE_FINISHED,
    STATE_SUBMITTED,
    STATE_SUBMITTING,
    UNKNOWN_OUTCOME,
    BatchClientJobStore,
)
from llm_rosetta_gateway.observability.persistence import PersistenceManager


@pytest.fixture
async def pm(tmp_path):
    manager = await PersistenceManager.create(str(tmp_path), success_max=1000)
    yield manager
    await manager.close()


@pytest.fixture
def store(pm):
    return BatchClientJobStore(pm)


async def _create(store: BatchClientJobStore, key: str = "key-1"):
    return await store.create(
        client_format="chat_completions",
        client_dialect="openai_file",
        provider="acme",
        upstream_format="messages",
        upstream_dialect="anthropic_inline",
        model="claude-haiku-4-5",
        dedupe_key=key,
    )


async def _count(pm: PersistenceManager) -> int:
    row = await pm.connection.execute_fetchone("SELECT COUNT(*) FROM batch_client_jobs")
    return int(row[0])


class TestCreate:
    async def test_a_new_row_is_submitting_and_readable(self, store, pm):
        job, created = await _create(store)

        assert created is True
        assert job.client_batch_id.startswith("bcl_")
        assert job.state == STATE_SUBMITTING
        assert job.retry_safe is True
        assert job.upstream_id is None
        assert job.created_at

        assert await store.get(job.client_batch_id) == job
        assert await _count(pm) == 1

    async def test_an_active_duplicate_returns_the_same_row(self, store, pm):
        first, _ = await _create(store)
        second, created = await _create(store)

        assert created is False
        assert second.client_batch_id == first.client_batch_id
        assert await _count(pm) == 1

    async def test_a_different_key_is_a_different_row(self, store, pm):
        first, _ = await _create(store, "a")
        second, created = await _create(store, "b")

        assert created is True
        assert second.client_batch_id != first.client_batch_id
        assert await _count(pm) == 2


class TestTransitions:
    async def test_record_submitted_moves_the_row_once(self, store):
        job, _ = await _create(store)

        assert await store.record_submitted(
            job.client_batch_id, "msgbatch_01", expires_at="2026-12-02T09:00:00Z"
        )
        moved = await store.get(job.client_batch_id)
        assert moved is not None
        assert moved.state == STATE_SUBMITTED
        assert moved.upstream_id == "msgbatch_01"
        assert moved.submitted_at
        assert moved.expires_at == "2026-12-02T09:00:00Z"

        assert not await store.record_submitted(job.client_batch_id, "msgbatch_02")

    async def test_a_clean_finish_releases_the_dedupe_key(self, store, pm):
        job, _ = await _create(store)
        assert await store.finish(job.client_batch_id)

        second, created = await _create(store)

        assert created is True
        assert second.client_batch_id != job.client_batch_id
        assert await _count(pm) == 2

    async def test_an_unknown_outcome_keeps_owning_the_key(self, store, pm):
        job, _ = await _create(store)
        assert await store.finish(job.client_batch_id, error="boom", retry_safe=False)

        second, created = await _create(store)

        assert created is False
        assert second.client_batch_id == job.client_batch_id
        assert await _count(pm) == 1
        assert second.last_error == "boom"

    async def test_finish_is_a_no_op_on_a_finished_row(self, store):
        job, _ = await _create(store)

        assert await store.finish(job.client_batch_id)
        assert not await store.finish(job.client_batch_id)

    async def test_allow_retry_releases_an_unknown_outcome(self, store, pm):
        job, _ = await _create(store)
        await store.finish(job.client_batch_id, error="boom", retry_safe=False)

        assert await store.allow_retry(job.client_batch_id)
        assert not await store.allow_retry(job.client_batch_id)

        second, created = await _create(store)
        assert created is True
        assert second.client_batch_id != job.client_batch_id
        assert await _count(pm) == 2


class TestRestart:
    async def test_reconcile_finishes_a_row_with_an_unknown_outcome(self, store):
        job, _ = await _create(store)
        assert len(await store.list_submitting()) == 1

        assert await store.reconcile_startup() == 1

        reconciled = await store.get(job.client_batch_id)
        assert reconciled is not None
        assert reconciled.state == STATE_FINISHED
        assert reconciled.retry_safe is False
        assert reconciled.last_error == UNKNOWN_OUTCOME
        assert reconciled.finished_at
        assert await store.list_submitting() == []

    async def test_reconcile_leaves_a_recorded_submission_alone(self, store):
        job, _ = await _create(store)
        await store.record_submitted(job.client_batch_id, "msgbatch_01")

        assert await store.reconcile_startup() == 0

        kept = await store.get(job.client_batch_id)
        assert kept is not None
        assert kept.state == STATE_SUBMITTED
        assert kept.retry_safe is True

    async def test_reconcile_is_idempotent(self, store):
        await _create(store)

        assert await store.reconcile_startup() == 1
        assert await store.reconcile_startup() == 0

    async def test_a_duplicate_after_a_restart_does_not_submit_again(self, store, pm):
        job, _ = await _create(store)
        await store.reconcile_startup()

        second, created = await _create(store)

        assert created is False
        assert second.client_batch_id == job.client_batch_id
        assert await _count(pm) == 1
