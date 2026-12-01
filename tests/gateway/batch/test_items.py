"""The emulated-batch item store (#1509 B5).

The rule the table exists for: an item is moved before it runs, and a
terminal item is never handed out again.  These tests pin the transitions the
handler relies on — claim, record, resume, drain, and the counts the client's
job body is built from.
"""

from __future__ import annotations

import pytest

from llm_rosetta_gateway.batch.items import (
    ITEM_CANCELED,
    ITEM_EXPIRED,
    ITEM_PENDING,
    ITEM_RUNNING,
    ITEM_SUCCEEDED,
    BatchEmulatedItemStore,
)
from llm_rosetta_gateway.observability.persistence import PersistenceManager

BATCH = "bcl_items"


@pytest.fixture
async def pm(tmp_path):
    manager = await PersistenceManager.create(str(tmp_path), success_max=1000)
    yield manager
    await manager.close()


@pytest.fixture
def store(pm):
    return BatchEmulatedItemStore(pm)


def _items(*refs: str):
    return [{"client_ref": ref, "request": {}} for ref in refs]


async def _seed(store: BatchEmulatedItemStore, *refs: str) -> None:
    await store.create_many(
        BATCH, _items(*refs), [{"model": "m", "messages": []} for _ in refs]
    )


class TestClaim:
    async def test_items_come_back_in_order_and_are_claimed_once(self, store):
        await _seed(store, "a", "b")

        first = await store.next_pending(BATCH)
        second = await store.next_pending(BATCH)
        assert first is not None and first.client_ref == "a"
        assert second is not None and second.client_ref == "b"
        assert first.state == ITEM_RUNNING
        assert first.request == {"model": "m", "messages": []}
        assert await store.next_pending(BATCH) is None

    async def test_a_restart_requeues_only_the_running_items(self, store):
        await _seed(store, "a", "b")
        claimed = await store.next_pending(BATCH)
        assert claimed is not None
        await store.record_success(BATCH, 1, {"id": "x"}, {"total_tokens": 1})

        assert await store.requeue_running(BATCH) == 1
        states = {item.client_ref: item.state for item in await store.items(BATCH)}
        assert states == {"a": ITEM_PENDING, "b": ITEM_SUCCEEDED}
        again = await store.next_pending(BATCH)
        assert again is not None and again.client_ref == "a"
        assert again.attempts == 2


class TestOutcomes:
    async def test_counts_keep_every_state(self, store):
        await _seed(store, "a", "b", "c")
        await store.next_pending(BATCH)
        await store.record_error(BATCH, 0, {"code": "400", "message": "bad"})
        await store.record_success(BATCH, 1, {"id": "x"}, {"total_tokens": 3})

        counts = await store.counts(BATCH)
        assert counts == {
            "total": 3,
            "pending": 1,
            "running": 0,
            "succeeded": 1,
            "errored": 1,
            "canceled": 0,
            "expired": 0,
        }

    async def test_usage_adds_up(self, store):
        await _seed(store, "a", "b")
        await store.record_success(
            BATCH, 0, {"id": "x"}, {"input_tokens": 2, "output_tokens": 1}
        )
        await store.record_success(
            BATCH, 1, {"id": "y"}, {"input_tokens": 3, "output_tokens": 1}
        )
        assert await store.total_usage(BATCH) == {
            "input_tokens": 5,
            "output_tokens": 2,
        }

    async def test_mark_remaining_moves_unfinished_items(self, store):
        await _seed(store, "a", "b", "c")
        await store.next_pending(BATCH)
        assert await store.mark_remaining(BATCH, ITEM_CANCELED) == 3
        counts = await store.counts(BATCH)
        assert counts["canceled"] == 3
        assert counts["succeeded"] == 0

    @pytest.mark.parametrize("state", [ITEM_CANCELED, ITEM_EXPIRED])
    async def test_canceled_and_expired_are_terminal(self, store, state):
        await _seed(store, "a")
        await store.record_error(BATCH, 0, {"code": "x", "message": "y"}, state=state)
        assert await store.next_pending(BATCH) is None

    async def test_a_non_terminal_state_is_refused(self, store):
        await _seed(store, "a")
        with pytest.raises(ValueError):
            await store.record_error(
                BATCH, 0, {"code": "x", "message": "y"}, state=ITEM_RUNNING
            )

    async def test_each_item_needs_one_body(self, store):
        with pytest.raises(ValueError):
            await store.create_many(BATCH, _items("a"), [])
