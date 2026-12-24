"""Child process of ``test_group_commit_crash``: write rows and record each ack.

``python _crash_writer.py DATA_DIR ACK_FILE [WRITERS]``

Many concurrent writers each insert a request-log row, append ``I <id>`` to the
ack file once ``insert_log_entries`` returned, then write back a first-token
time and append ``F <id>``.  The ack file is written with ``os.write`` (no
buffering in this process), so a line is in the kernel when the call that
earned it returned, and survives ``kill -9`` of this process.
"""

from __future__ import annotations

import asyncio
import os
import sys
import uuid

from llm_rosetta_gateway.observability.persistence import PersistenceManager


async def main(data_dir: str, ack_path: str, writers: int) -> None:
    pm = await PersistenceManager.create(data_dir, backup=False, success_max=10**9)
    if os.environ.get("CRASH_WRITER_ACK_EARLY"):
        # Negative control for the test itself: acknowledge before the commit.
        orig = pm._group.run
        background: set[asyncio.Future[object]] = set()

        async def early(work, after=None):
            task = asyncio.ensure_future(orig(work, after))
            background.add(task)
            task.add_done_callback(background.discard)
            await asyncio.sleep(0)
            return None

        pm._group.run = early  # ty: ignore[invalid-assignment]
    fd = os.open(ack_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    print("ready", flush=True)

    async def writer(w: int) -> None:
        n = 0
        while True:
            rid = f"{w:03d}-{n:07d}-{uuid.uuid4().hex[:8]}"
            n += 1
            await pm.insert_log_entries(
                [
                    {
                        "id": rid,
                        "timestamp": "2026-01-01T00:00:00+00:00",
                        "model": "m",
                        "source_provider": "chat_completions",
                        "target_provider": "chat_completions",
                        "is_stream": True,
                        "status_code": 200,
                        "duration_ms": 1.0,
                    }
                ]
            )
            os.write(fd, f"I {rid}\n".encode())
            await pm.finalize_entry(rid, ttft_ms=7.0, profile={"k": 1})
            os.write(fd, f"F {rid}\n".encode())

    await asyncio.gather(*(writer(w) for w in range(writers)))


if __name__ == "__main__":
    asyncio.run(
        main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 64)
    )
