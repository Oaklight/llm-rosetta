#!/usr/bin/env python3
"""Reopen check: candidate D split can read a body written in an earlier session."""

import asyncio
import hashlib
import os
import sqlite3
import tempfile
import shutil
from llm_rosetta_gateway.observability.persistence import PersistenceManager


async def main():
    d = tempfile.mkdtemp(prefix="split-reopen-")
    body = b"split-reopen-body" * 200
    h = hashlib.sha256(body).hexdigest()
    pm = await PersistenceManager.create(d, backup=False, split_dumps=True)
    await pm.insert_dump_body(h, body, len(body) * 2)
    await pm.insert_error_dump(
        dump_id="d1",
        request_log_id=None,
        timestamp="2026-12-01T00:00:00+00:00",
        model="m0",
        source_provider="chat_completions",
        target_provider="chat_completions",
        provider_name="mock",
        status_code=500,
        error_phase="upstream",
        body_hash=h,
        response_text="x" * 20,
        upstream_url="http://mock",
    )
    await pm.close()
    pm2 = await PersistenceManager.create(d, backup=False, split_dumps=True)
    got = await pm2.get_dump_body(h)
    await pm2.close()
    out = {
        "reopen_read_ok": got == body,
        "dumps_db_bodies": sqlite3.connect(os.path.join(d, "dumps.db"))
        .execute("select count(*) from dump_bodies")
        .fetchone()[0],
        "gateway_db_bodies": sqlite3.connect(os.path.join(d, "gateway.db"))
        .execute("select count(*) from dump_bodies")
        .fetchone()[0],
    }
    print(out)
    assert (
        out["reopen_read_ok"]
        and out["dumps_db_bodies"] == 1
        and out["gateway_db_bodies"] == 0
    )
    shutil.rmtree(d)


asyncio.run(main())
