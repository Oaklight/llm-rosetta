"""prodmix server.py for ``--workers N``: one stats file per worker."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import server  # noqa: E402,F401  (patches bench_server's snapshot/reset)
import bench_server as B  # noqa: E402

_dump = B.dump


def dump(*a):
    idx, base = (
        os.environ.get("LLM_ROSETTA_WORKER_INDEX"),
        os.environ.get("BENCH_STATS_PATH"),
    )
    if idx is None or not base:
        return _dump(*a)
    os.environ["BENCH_STATS_PATH"] = f"{base}.w{idx}"
    try:
        _dump(*a)
    finally:
        os.environ["BENCH_STATS_PATH"] = base


B.dump = dump
if __name__ == "__main__":
    sys.exit(B.main())
