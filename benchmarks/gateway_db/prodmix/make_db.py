"""Build a production-shaped synthetic data dir (gateway.db + keys.db).

Shape (aggregates of a real deployment; content is random/generated):
181k request_log rows over 15 days (76% stream, ~2.3% errors, 33 provider
groups, tokens), 2.4k linked error_dumps over 2.6k dump_bodies (stored size
lognormal p50 112 KB / p99 ~2 MB, cap 5.4 MB, incompressible), 11k ops_log.
``--scale N`` multiplies request_log rows (retention-cap what-ifs: 5, 10).
Usage: python make_db.py DATA_DIR [--scale 1] [--seed 7]
"""

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone

NKEYS, NMODELS = 32, 8


async def create_schema_and_keys(data_dir):
    from llm_rosetta_gateway.keystore import KeyStore
    from llm_rosetta_gateway.observability.persistence import PersistenceManager

    ks = await KeyStore.create(os.path.join(data_dir, "keys.db"))
    keys = []
    for i in range(NKEYS):
        _id, raw = await ks.create_key(
            label=f"bench{i}", manual_key=f"sk-bench-{i:04d}-synthetic"
        )
        keys.append(raw)
    await ks.close()
    pm = await PersistenceManager.create(data_dir, backup=False)
    await pm.close()
    return keys


def fill(data_dir, scale, seed):
    rng = random.Random(seed)
    db = sqlite3.connect(os.path.join(data_dir, "gateway.db"))
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=OFF")
    now = datetime.now(timezone.utc)
    n = 181_341 * scale
    span = 15 * 86400
    groups = [f"g{i + 1}" for i in range(33)]
    gw = [20, 17, 15, 15, 13, 5, 4.6, 3.4, 1.7, 1.5] + [0.1] * 23
    ua = [f"client-{i}/1.{i}" for i in range(6)]
    err_rows = []

    def rows():
        for i in range(n):
            ts = (now - timedelta(seconds=rng.random() * span)).isoformat()
            stream = rng.random() < 0.76
            r = rng.random()
            status = (
                200 if r < 0.977 else rng.choice([401, 404, 400, 429, 501, 502, 503])
            )
            itok = int(
                rng.lognormvariate(
                    math.log(139000 if stream else 133), 0.9 if stream else 1.4
                )
            )
            otok = int(rng.lognormvariate(math.log(314 if stream else 87), 1.3))
            dur = rng.lognormvariate(math.log(1900 if stream else 280), 0.8)
            rid = f"syn{i:08d}"
            if status >= 400:
                err_rows.append(rid)
            yield (
                rid,
                ts,
                f"m{rng.randrange(NMODELS)}",
                "messages" if rng.random() < 0.68 else "chat_completions",
                "chat_completions",
                int(stream),
                status,
                dur,
                f"upstream error {status}" if status >= 400 else None,
                f"bench{rng.randrange(NKEYS)}",
                rng.choices(groups, gw)[0],
                "10.0.0.1",
                None,
                itok,
                otok,
                itok + otok,
                int(itok * 0.6),
                0,
                int(otok * 0.2),
                f"b{rng.randrange(NKEYS)}",
                "llm",
                f"req{i}",
                dur * 0.95 if stream else None,
                rng.choice(ua),
                f"conv{rng.randrange(max(1, n // 12))}",
                f"m{rng.randrange(NMODELS)}",
                "10.0.0.1",
                None,
            )

    db.executemany(
        "INSERT INTO request_log (id,timestamp,model,source_provider,target_provider,is_stream,status_code,"
        "duration_ms,error_detail,api_key_label,target_provider_name,client_ip,profile,input_tokens,output_tokens,"
        "total_tokens,cache_read_tokens,cache_creation_tokens,reasoning_tokens,api_key_bucket,model_type,request_id,"
        "ttft_ms,user_agent,conversation_id,upstream_model,peer_ip,forwarded_for) VALUES "
        "(" + ",".join("?" * 28) + ")",
        rows(),
    )
    db.commit()
    nd = 2631
    for i in range(nd):
        size = int(
            min(5_400_000, max(2_000, rng.lognormvariate(math.log(112_000), 1.35)))
        )
        data = os.urandom(size)
        h = hashlib.sha256(data[:64] + str(i).encode()).hexdigest()
        ts = (now - timedelta(seconds=rng.random() * span)).isoformat()
        db.execute(
            "INSERT INTO dump_bodies (hash,data,orig_bytes,created) VALUES (?,?,?,?)",
            (h, data, size * 3, ts),
        )
        if i < len(err_rows) and i < 2400:
            db.execute(
                "INSERT INTO error_dumps (id,request_log_id,timestamp,model,source_provider,target_provider,provider_name,"
                "status_code,error_phase,body_hash,response_text,upstream_url) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    uuid.uuid4().hex,
                    err_rows[i],
                    ts,
                    "m0",
                    "messages",
                    "chat_completions",
                    rng.choice(groups),
                    500,
                    rng.choice(
                        ["stream_header", "upstream", "stream_chunk", "body_parse"]
                    ),
                    h,
                    "synthetic body " * 20,
                    "http://mock/v1",
                ),
            )
        if i % 200 == 0:
            db.commit()
    for i in range(11_000):
        db.execute(
            "INSERT INTO ops_log (id,timestamp,event_type,severity,message,details,source) VALUES (?,?,?,?,?,?,?)",
            (
                uuid.uuid4().hex,
                (now - timedelta(seconds=rng.random() * span)).isoformat(),
                "data_trimmed" if i % 10 else "config_reload",
                "info",
                "synthetic",
                json.dumps({"n": i}),
                "bench",
            ),
        )
    db.commit()
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    stats = {
        "request_log": db.execute("select count(*) from request_log").fetchone()[0],
        "error_dumps": db.execute("select count(*) from error_dumps").fetchone()[0],
        "dump_bodies": db.execute("select count(*) from dump_bodies").fetchone()[0],
        "db_bytes": os.path.getsize(os.path.join(data_dir, "gateway.db")),
    }
    db.close()
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--scale", type=int, default=1)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(a.data_dir, exist_ok=True)
    asyncio.run(create_schema_and_keys(a.data_dir))
    print(json.dumps(fill(a.data_dir, a.scale, a.seed)))
