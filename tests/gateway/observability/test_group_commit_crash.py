"""Crash durability of the grouped commit: no acknowledged write is lost.

A child writes through :class:`PersistenceManager` with many concurrent writers
and records every acknowledgement in a file; the parent ``kill -9``s it at a
random moment and checks the database against that file.  A row may be missing
only if its write was never acknowledged.

``GC_CRASH_ITERS`` raises the number of kill points for a soak run.
"""

from __future__ import annotations

import os
import random
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ITERS = int(os.environ.get("GC_CRASH_ITERS", "4"))


def _run_and_kill(
    tmp_path: Path,
    delay: float,
    writers: int,
    env_extra=None,
    *,
    require_ack: bool = False,
):
    data = tmp_path / "data"
    data.mkdir()
    ack = tmp_path / "ack.log"
    env = dict(os.environ, **(env_extra or {}))
    proc = subprocess.Popen(
        [
            sys.executable,
            str(HERE / "_crash_writer.py"),
            str(data),
            str(ack),
            str(writers),
        ],
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "ready"
        if require_ack:
            # The write rate depends on the host.  Kill at a random point, but
            # never before the child has proved the write path can commit.
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                if ack.exists() and ack.read_text():
                    break
                if proc.poll() is not None:
                    raise AssertionError("the crash writer exited before writing")
                time.sleep(0.01)
            else:
                raise AssertionError("the crash writer acknowledged nothing in 20s")
        time.sleep(delay)
        proc.send_signal(signal.SIGKILL)
        proc.wait(10)
    finally:
        if proc.poll() is None:
            proc.kill()
    inserted, finalized = set(), set()
    for line in ack.read_text().splitlines():
        kind, _, rid = line.partition(" ")
        if kind == "I" and rid:
            inserted.add(rid)
        elif kind == "F" and rid:
            finalized.add(rid)
    db = sqlite3.connect(str(data / "gateway.db"))
    try:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        rows = {r[0]: r[1] for r in db.execute("SELECT id, ttft_ms FROM request_log")}
    finally:
        db.close()
    return inserted, finalized, rows


@pytest.mark.parametrize("seed", range(ITERS))
def test_no_acknowledged_write_is_lost_on_sigkill(tmp_path, seed):
    rng = random.Random(seed)
    inserted, finalized, rows = _run_and_kill(
        tmp_path,
        delay=rng.uniform(0.4, 1.6),
        writers=rng.choice([8, 64, 200]),
        require_ack=True,
    )
    assert inserted, "the child acknowledged nothing; the test proves nothing"
    assert inserted <= rows.keys(), f"{len(inserted - rows.keys())} acked rows lost"
    lost = [r for r in finalized if rows.get(r) != 7.0]
    assert not lost, f"{len(lost)} acked write-backs lost"


def test_the_test_detects_an_early_acknowledgement(tmp_path):
    """Negative control: acknowledging before the commit loses acked rows."""
    lost = 0
    for attempt in range(8):
        sub = tmp_path / f"a{attempt}"
        sub.mkdir()
        inserted, _, rows = _run_and_kill(
            sub,
            delay=0.6,
            writers=200,
            env_extra={"CRASH_WRITER_ACK_EARLY": "1"},
        )
        lost += len(inserted - rows.keys())
        if lost:
            break
    assert lost, "an early acknowledgement was not detected; the crash test is blind"
