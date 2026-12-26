#!/usr/bin/env python3
"""Build a split-state template from a prodmix base template (evidence harness only).

Moves all dump_bodies rows into dumps.db and deletes them from gateway.db,
leaving the same logical data so candidate D's split connection is active on
both pre-existing and newly written dump bodies.  Synthetic benchmark data only.
"""

import os
import shutil
import sqlite3
import sys
import json

base, split = sys.argv[1], sys.argv[2]
os.makedirs(split, exist_ok=True)
for f in ("gateway.db", "keys.db"):
    shutil.copy2(os.path.join(base, f), os.path.join(split, f))

g = os.path.join(split, "gateway.db")
d = os.path.join(split, "dumps.db")
con = sqlite3.connect(g)
con.execute("PRAGMA journal_mode=WAL")
schemas = con.execute(
    "SELECT name, sql FROM sqlite_master WHERE type='table' AND name IN "
    "('request_log','error_dumps','dump_bodies','ops_log') ORDER BY name"
).fetchall()
counts_before = {
    n: con.execute(f"SELECT COUNT(*) FROM {n}").fetchone()[0] for n, _ in schemas
}
body_sql = dict(schemas)["dump_bodies"]
assert body_sql.lower().startswith("create table"), body_sql[:80]
con.execute("ATTACH DATABASE ? AS d", (d,))
con.execute("PRAGMA d.journal_mode=WAL")
con.execute("PRAGMA d.synchronous=NORMAL")
attach_sql = body_sql.replace(
    "CREATE TABLE dump_bodies", "CREATE TABLE d.dump_bodies", 1
)
if attach_sql == body_sql:
    attach_sql = body_sql.replace(
        'CREATE TABLE "dump_bodies"', 'CREATE TABLE d."dump_bodies"', 1
    )
assert attach_sql != body_sql, body_sql[:120]
con.execute(attach_sql)
con.execute(
    "INSERT INTO d.dump_bodies SELECT hash, data, orig_bytes, created FROM main.dump_bodies"
)
con.commit()
con.execute("DELETE FROM main.dump_bodies")
con.commit()
moved = con.execute("SELECT COUNT(*) FROM d.dump_bodies").fetchone()[0]
con.execute("PRAGMA d.wal_checkpoint(TRUNCATE)")
con.execute("PRAGMA d.synchronous=NORMAL")
con.execute("DETACH DATABASE d")
con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
con.commit()
con.execute("VACUUM")
con.commit()
con.close()
# verify
cg = sqlite3.connect(f"file:{g}?mode=ro", uri=True)
cd = sqlite3.connect(f"file:{d}?mode=ro", uri=True)
out = {
    "counts_before": counts_before,
    "moved": moved,
    "gateway_counts": {
        n: cg.execute(f"SELECT COUNT(*) FROM {n}").fetchone()[0] for n, _ in schemas
    },
    "dumps_db_bodies": cd.execute("SELECT COUNT(*) FROM dump_bodies").fetchone()[0],
    "gateway_integrity": cg.execute("PRAGMA integrity_check").fetchone()[0],
    "dumps_db_integrity": cd.execute("PRAGMA integrity_check").fetchone()[0],
    "gateway_db_bytes": os.path.getsize(g),
    "dumps_db_bytes": os.path.getsize(d),
    "keys_db_bytes": os.path.getsize(os.path.join(split, "keys.db")),
}
cg.close()
cd.close()
print(json.dumps(out, indent=1, sort_keys=True))
assert out["gateway_counts"]["dump_bodies"] == 0
assert out["dumps_db_bodies"] == counts_before["dump_bodies"]
assert out["gateway_counts"]["request_log"] == counts_before["request_log"]
assert out["gateway_counts"]["error_dumps"] == counts_before["error_dumps"]
assert out["gateway_integrity"] == "ok" and out["dumps_db_integrity"] == "ok"
