"""bench_server with an optional cProfile of the event-loop thread.

BENCH_PROFILE=1: profiling starts at SIGUSR2 (the harness' measurement reset)
and the pstats are written to $BENCH_SCRATCH/prof.pstats at SIGUSR1.
"""

import cProfile
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bench_server as bs  # noqa: E402

if os.environ.get("BENCH_PROFILE") == "1":
    prof = cProfile.Profile()
    _dump, _reset = bs.dump, bs.reset

    def reset(*a):
        _reset(*a)
        prof.enable()

    def dump(*a):
        prof.disable()
        try:
            prof.dump_stats(
                os.environ.get("BENCH_PROF_OUT")
                or os.path.join(os.environ["BENCH_SCRATCH"], "prof.pstats")
            )
        except OSError:
            pass
        _dump(*a)

    bs.dump, bs.reset = dump, reset
_idx = os.environ.get("LLM_ROSETTA_WORKER_INDEX")


def _worker_dump(*a, _orig=bs.dump):
    # Workers are forked after import; the index is set in the child only.
    idx = os.environ.get("LLM_ROSETTA_WORKER_INDEX")
    base = os.environ.get("BENCH_STATS_PATH")
    if idx is not None and base:
        os.environ["BENCH_STATS_PATH"] = f"{base}.w{idx}"
        try:
            _orig(*a)
        finally:
            os.environ["BENCH_STATS_PATH"] = base
    else:
        _orig(*a)


bs.dump = _worker_dump
if __name__ == "__main__":
    sys.exit(bs.main())
