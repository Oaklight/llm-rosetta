# EVIDENCE ONLY: not collected by pytest (name), needs the prototype patch applied (cd packages: git apply ../benchmarks/gateway_db/prototypes/E-multiprocess-workers.patch) for the --workers path;
# the invariants themselves exercise stock classes. Copy into tests/gateway/ as test_*.py to run (remote pytest only).
"""What breaks when N gateway processes serve one data directory (candidate E).

``serve --workers N`` (prototypes/E-multiprocess-workers.patch) is a measured prototype.  Each test
below states an invariant that a multi-process deployment needs.  Two worker
processes are modelled by two instances of the class that holds the state: the
state lives in the instance (a dict, a cache, a counter), so two instances over
one SQLite file behave exactly as two processes would.

* ``test_*_holds``      — invariants that hold today (positive controls).
* ``xfail(strict=True)`` — invariants that do NOT hold: each documents one broken
  assumption and flips to a failure (so it must be removed) once it is fixed.
"""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
from types import SimpleNamespace
from typing import Any

import pytest

from llm_rosetta_gateway.observability.metrics import MetricsCollector
from llm_rosetta_gateway.observability.persistence import PersistenceManager

BROKEN = "multi-process invariant not implemented (see prototypes/E-multiprocess-workers.patch)"


def _broken(why: str):
    return pytest.mark.xfail(strict=True, reason=f"{BROKEN}: {why}")


# --------------------------------------------------------------------------
# 4. Startup migration happens exactly once
# --------------------------------------------------------------------------


def _start(path: str, barrier: Any, queue: Any, locked: bool) -> None:
    async def go() -> str:
        barrier.wait()
        try:
            if locked:
                import fcntl

                fd = os.open(
                    os.path.join(path, ".startup.lock"), os.O_RDWR | os.O_CREAT
                )
                fcntl.flock(fd, fcntl.LOCK_EX)
            pm = await PersistenceManager.create(path)
            await pm.close()
            return "ok"
        except Exception as exc:  # noqa: BLE001
            return f"{type(exc).__name__}: {exc}"

    queue.put(asyncio.run(go()))


async def _outdated_db(path: str) -> None:
    pm = await PersistenceManager.create(path)
    await pm._conn.execute("DELETE FROM schema_version WHERE version > 1")
    await pm._conn.commit()
    await pm.close()


def _concurrent_start(
    tmp_path, locked: bool, workers: int = 4, trials: int = 8
) -> list[str]:
    """Outcomes of *trials* rounds in which *workers* processes open one old DB.

    The race is timing dependent (one round can get lucky), so several rounds
    are taken; any failure in any round shows in the result.
    """
    ctx = mp.get_context("fork")
    out: list[str] = []
    for n in range(trials):
        path = str(tmp_path / f"data{n}")
        asyncio.run(_outdated_db(path))
        barrier, queue = ctx.Barrier(workers), ctx.Queue()
        procs = [
            ctx.Process(target=_start, args=(path, barrier, queue, locked))
            for _ in range(workers)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(60)
        out += [queue.get(timeout=5) for _ in procs]
    return out


@_broken("PersistenceManager.create has no cross-process mutex around its schema steps")
def test_unserialised_concurrent_start_migrates_cleanly(tmp_path):
    assert set(_concurrent_start(tmp_path, locked=False)) == {"ok"}


def test_startup_flock_serialises_the_migration_holds(tmp_path):
    assert set(_concurrent_start(tmp_path, locked=True)) == {"ok"}


# --------------------------------------------------------------------------
# 5. Metrics: the totals the dashboard shows and the restart restores
# --------------------------------------------------------------------------


def _one_request(metrics: MetricsCollector) -> None:
    metrics.record_request(
        model="m",
        source="chat_completions",
        target="chat_completions",
        status_code=200,
        duration_ms=10.0,
        is_stream=False,
    )


@pytest.mark.asyncio
@_broken("counters are one INSERT OR REPLACE row written from one process's memory")
async def test_persisted_counters_total_every_worker(tmp_path):
    a = await PersistenceManager.create(str(tmp_path))
    b = await PersistenceManager.create(str(tmp_path))
    ma, mb = MetricsCollector(), MetricsCollector()
    _one_request(ma)
    _one_request(mb)
    await a.save_progress(ma)
    await b.save_progress(mb)
    stored = await a.load_metrics()
    await a.close()
    await b.close()
    assert stored is not None and stored["total_requests"] == 2


@pytest.mark.xfail(
    strict=True, reason=f"{BROKEN}: the dashboard reads one worker's memory"
)
def test_dashboard_snapshot_totals_every_worker():
    ma, mb = MetricsCollector(), MetricsCollector()
    _one_request(ma)
    _one_request(mb)
    assert ma.snapshot()["total_requests"] == 2


# --------------------------------------------------------------------------
# 6. Admin sessions
# --------------------------------------------------------------------------


@_broken("AuthState._sessions is a per-process dict")
def test_a_session_created_on_one_worker_is_valid_on_another():
    from llm_rosetta_gateway.middleware.auth import AuthState

    a = AuthState(None, None, admin_password="pw")
    b = AuthState(None, None, admin_password="pw")
    assert b.validate_session(a.create_session("127.0.0.1"))


@_broken("AuthState._sessions is a per-process dict")
def test_logout_all_reaches_every_worker():
    from llm_rosetta_gateway.middleware.auth import AuthState

    a = AuthState(None, None, admin_password="pw")
    b = AuthState(None, None, admin_password="pw")
    sid = b.create_session("127.0.0.1")
    a.invalidate_all_sessions()
    assert not b.validate_session(sid)


# --------------------------------------------------------------------------
# 7. Config reload
# --------------------------------------------------------------------------


def _raw(tmp_path, *models: str) -> dict[str, Any]:
    return {
        "providers": {
            "Mock": {
                "type": "chat_completions",
                "base_url": "http://127.0.0.1:1/v1",
                "api_key": "x",
            }
        },
        "models": {name: {"provider": "Mock"} for name in models},
        "server": {"data_dir": str(tmp_path / "data"), "open_on_no_keys": True},
    }


@pytest.mark.asyncio
@_broken("reload_config swaps the config of the one app that handled the admin call")
async def test_a_config_reload_reaches_every_worker(tmp_path):
    from llm_rosetta_gateway.app import create_app
    from llm_rosetta_gateway.config import GatewayConfig

    a: Any = await create_app(GatewayConfig(_raw(tmp_path / "a", "m-one")))
    b: Any = await create_app(GatewayConfig(_raw(tmp_path / "b", "m-one")))
    a.config_io = SimpleNamespace(
        load=lambda _p: _raw(tmp_path / "a", "m-one", "m-two")
    )
    await a.admin.reload_config(str(tmp_path / "c.json"))
    assert set(b.admin.served_config().models) == {"m-one", "m-two"}


# --------------------------------------------------------------------------
# 8. API-key validation cache
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@_broken("KeyStore._cache is rebuilt only by the process that changed a key")
async def test_a_key_created_on_one_worker_authenticates_on_another(tmp_path):
    from llm_rosetta_gateway.keystore import KeyStore

    a = await KeyStore.create(tmp_path / "keys.db")
    b = await KeyStore.create(tmp_path / "keys.db")
    _id, raw = await a.create_key(label="k", manual_key="sk-test-multiproc")
    assert b.validate(raw) is not None
    await a.close()
    await b.close()


@pytest.mark.asyncio
@_broken("a revoked key stays in every other worker's validation cache")
async def test_a_key_deleted_on_one_worker_is_refused_on_another(tmp_path):
    from llm_rosetta_gateway.keystore import KeyStore

    a = await KeyStore.create(tmp_path / "keys.db")
    key_id, raw = await a.create_key(label="k", manual_key="sk-test-multiproc")
    b = await KeyStore.create(tmp_path / "keys.db")
    assert b.validate(raw) is not None
    await a.delete(key_id)
    assert b.validate(raw) is None
    await a.close()
    await b.close()


# --------------------------------------------------------------------------
# 13. ACP sessions must pin to one worker
# --------------------------------------------------------------------------


@_broken("the session ledger is process memory; a conversation can land on any worker")
def test_an_acp_conversation_is_known_to_every_worker():
    from llm_rosetta_gateway.transport.acp.ledger import (
        AcpSessionLedger,
        LedgerEntry,
        SessionKey,
    )

    key = SessionKey("acp-provider", "conv-1")
    a, b = AcpSessionLedger(), AcpSessionLedger()
    a.put(LedgerEntry(key=key, session_id="s1", cwd="/"))
    assert b.get(key) is not None


# --------------------------------------------------------------------------
# 3. Jobs: a claim is exclusive across workers (positive control)
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_two_workers_never_claim_the_same_job_holds(tmp_path):
    from llm_rosetta_gateway.jobs.store import JobStore

    pa = await PersistenceManager.create(str(tmp_path))
    pb = await PersistenceManager.create(str(tmp_path))
    sa, sb = JobStore(pa), JobStore(pb)
    for i in range(20):
        await sa.enqueue("noop", {"i": i})
    won: list[str] = []

    async def drain(store: JobStore, owner: str) -> None:
        while (job := await store.claim("sqlite", owner)) is not None:
            won.append(job.id)

    await asyncio.gather(drain(sa, "w1"), drain(sb, "w2"))
    await pa.close()
    await pb.close()
    assert len(won) == 20 and len(set(won)) == 20
