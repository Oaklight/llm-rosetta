"""Build a synthetic historical gateway.db of a target size (default ~1 GiB).

Synthetic content only (random text, generated ids/labels); no production data.
Shape: request_log at its retention cap with realistic profile JSON, error_dumps
with compressed random bodies in dump_bodies (the bulk of the size), ops_log.
Usage: python make_synthetic_db.py DATA_DIR [--gib 1.0] [--seed 7]
"""

import argparse
import asyncio
import hashlib
import json
import os
import random
import zlib


async def main(a):
    from llm_rosetta_gateway.observability.persistence import PersistenceManager

    rng = random.Random(a.seed)
    os.makedirs(a.data_dir, exist_ok=True)
    pm = await PersistenceManager.create(a.data_dir, backup=False)
    words = [
        hashlib.md5(str(i).encode()).hexdigest()[: rng.randint(3, 9)]
        for i in range(4000)
    ]

    def text(n):
        return " ".join(rng.choice(words) for _ in range(n))

    rows = []
    for i in range(50000):
        rows.append(
            {
                "id": f"syn{i:07d}",
                "timestamp": f"2026-{1 + i // 5000 % 12:02d}-{1 + i % 28:02d}T{i % 24:02d}:{i // 24 % 60:02d}:{i % 60:02d}.{i % 1000:03d}+00:00",
                "model": f"m{i % 8}",
                "source_provider": "chat_completions",
                "target_provider": "chat_completions",
                "is_stream": bool(i % 2),
                "status_code": 200 if i % 20 else 500,
                "duration_ms": rng.random() * 900,
                "api_key_label": f"bench{i % 32}",
                "input_tokens": 100 + i % 900,
                "output_tokens": 50 + i % 400,
                "total_tokens": 150 + i % 1300,
                "model_type": "llm",
                "request_id": f"req{i}",
                "profile": {
                    "usage": {"input_tokens": 100},
                    "stages": [{"n": text(6), "ms": rng.random()} for _ in range(12)],
                    "note": text(120),
                },
            }
        )
    for j in range(0, len(rows), 1000):
        await pm.insert_log_entries(rows[j : j + 1000])
    target = int(a.gib * 2**30)
    c = pm._conn
    i = 0
    while os.path.getsize(pm.db_path) < target and i < 40000:
        body = zlib.compress(
            os.urandom(48 * 1024)
        )  # incompressible-ish bodies, as zstd/gzip'd prompts are
        h = hashlib.sha256(body + str(i).encode()).hexdigest()
        await c.execute(
            "INSERT OR IGNORE INTO dump_bodies (hash,data,orig_bytes,created) VALUES (?,?,?,?)",
            (h, body, len(body) * 3, "2026-01-01T00:00:00+00:00"),
        )
        await c.execute(
            "INSERT OR IGNORE INTO error_dumps (id,request_log_id,timestamp,model,source_provider,target_provider,provider_name,status_code,error_phase,body_hash,response_text,upstream_url) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                f"dmp{i}",
                f"syn{i % 50000:07d}" if a.link_dumps else None,
                "2026-01-01T00:00:00+00:00",
                "m0",
                "chat_completions",
                "chat_completions",
                "mock",
                500,
                "upstream",
                h,
                text(40),
                "http://mock/v1",
            ),
        )
        i += 1
        if i % 200 == 0:
            await c.commit()
    await c.commit()
    await c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    await pm.close()
    print(
        json.dumps(
            {
                "db_bytes": os.path.getsize(pm.db_path),
                "error_dumps": i,
                "request_log": len(rows),
            }
        )
    )


ap = argparse.ArgumentParser()
ap.add_argument("data_dir")
ap.add_argument("--gib", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument(
    "--link-dumps",
    action="store_true",
    help="give every dump a valid request_log_id (steady state)",
)
asyncio.run(main(ap.parse_args()))
