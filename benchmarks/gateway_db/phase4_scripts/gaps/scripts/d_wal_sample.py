#!/usr/bin/env python3
"""Candidate D: sample gateway.db WAL and dumps.db WAL separately during active writes.

Also calls PersistenceManager.wal_checkpoint() and records whether the split
dumps.db WAL is checkpointed (prototype only registers a gateway.db checkpoint).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import threading
import time
from datetime import datetime, timezone


def _size(p: str) -> int:
    try:
        return os.path.getsize(p)
    except OSError:
        return 0


def _stats(xs):
    if not xs:
        return None
    xs = sorted(xs)
    return {
        "n": len(xs),
        "min": xs[0],
        "p50": xs[len(xs) // 2],
        "p95": xs[min(len(xs) - 1, int(len(xs) * 0.95))],
        "max": xs[-1],
    }


async def workload(data_dir: str, split: bool, n: int, body_bytes: int) -> dict:
    from llm_rosetta_gateway.observability.persistence import PersistenceManager

    shutil.rmtree(data_dir, ignore_errors=True)
    os.makedirs(data_dir, exist_ok=True)
    pm = await PersistenceManager.create(
        data_dir,
        backup=False,
        split_dumps=split,
        success_max=1_000_000,
        dump_max=1_000_000,
        ops_info_max=100_000,
        ops_warn_max=100_000,
    )
    gw_wal = os.path.join(data_dir, "gateway.db-wal")
    dp_wal = os.path.join(data_dir, "dumps.db-wal")
    samples = []
    stop = threading.Event()
    t0 = time.time()

    def sampler():
        while not stop.is_set():
            samples.append(
                {
                    "t": round(time.time() - t0, 4),
                    "gateway_wal": _size(gw_wal),
                    "dumps_wal": _size(dp_wal),
                    "gateway_db": _size(os.path.join(data_dir, "gateway.db")),
                    "dumps_db": _size(os.path.join(data_dir, "dumps.db")),
                }
            )
            time.sleep(0.02)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    payload = b"p" * body_bytes
    for i in range(n):
        rid = f"r{i:08d}"
        await pm.insert_log_entries(
            [
                {
                    "id": rid,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "model": "m0",
                    "source_provider": "chat_completions",
                    "target_provider": "chat_completions",
                    "is_stream": True,
                    "status_code": 200,
                    "duration_ms": 10.0,
                }
            ]
        )
        await pm.update_entry_profile(rid, {"stream_ttfb_ms": float(i)})
        await pm.update_entry_ttft(rid, float(i))
        await pm.update_entry_usage(rid, i, 2, i + 2)
        if i % 2 == 0:
            h = hashlib.sha256(f"wal-{i}".encode()).hexdigest()
            await pm.insert_dump_body(h, payload, len(payload))
            await pm.insert_error_dump(
                dump_id=f"d{i:08d}",
                request_log_id=rid,
                timestamp=datetime.now(timezone.utc).isoformat(),
                model="m0",
                source_provider="chat_completions",
                target_provider="chat_completions",
                provider_name="mock",
                status_code=500,
                error_phase="upstream",
                body_hash=h,
                response_text="err",
                upstream_url="http://mock",
            )
    stop.set()
    th.join(timeout=5)
    pre_ckpt = {"gateway_wal": _size(gw_wal), "dumps_wal": _size(dp_wal)}
    ckpt = await pm.wal_checkpoint()
    post_ckpt = {"gateway_wal": _size(gw_wal), "dumps_wal": _size(dp_wal)}
    await pm.close()
    final = {
        "gateway_wal": _size(gw_wal),
        "dumps_wal": _size(dp_wal),
        "gateway_db": _size(os.path.join(data_dir, "gateway.db")),
        "dumps_db": _size(os.path.join(data_dir, "dumps.db")),
    }
    return {
        "mode": "split" if split else "base",
        "n_rows": n,
        "body_bytes": body_bytes,
        "sample_count": len(samples),
        "gateway_wal": _stats([s["gateway_wal"] for s in samples]),
        "dumps_wal": _stats([s["dumps_wal"] for s in samples]),
        "dumps_wal_max_sample": max(
            samples, key=lambda s: s["dumps_wal"], default=None
        ),
        "pre_checkpoint": pre_ckpt,
        "wal_checkpoint_result": ckpt,
        "post_checkpoint": post_ckpt,
        "final": final,
        "samples_tail": samples[-5:],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--rows", type=int, default=200)
    ap.add_argument("--body-bytes", type=int, default=65536)
    a = ap.parse_args()
    out = {"mode": "d_wal_sample", "results": {}}
    for split in (True, False):
        name = "split" if split else "base"
        r = asyncio.run(
            workload(
                os.path.join(a.workdir, f"wal-{name}"), split, a.rows, a.body_bytes
            )
        )
        out["results"][name] = r
        print(json.dumps(r), flush=True)
    with open(os.path.join(a.workdir, "d_wal_sample.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
