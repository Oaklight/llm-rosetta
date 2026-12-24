"""In-process streaming bench: Chat Completions chunks -> Messages SSE text.

SYNTHETIC chunks (stream_shape.py).  Measures CPU us/chunk of
``StreamProcessor.process_chunk`` + the SSE formatter, with output sha256 so
variants can be compared byte for byte.  usage: bench_stream.py [--chunks 400]
[--reps 30] [--cprofile] [--target messages|open_responses|chat_completions]
"""

import argparse
import cProfile
import hashlib
import json
import os
import pstats
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from llm_rosetta import ConversionPipeline  # noqa: E402
from llm_rosetta_gateway.transport.sse_format import SSE_FORMATTERS  # noqa: E402
from stream_shape import realistic_chunk  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--chunks", type=int, default=400)
ap.add_argument("--reps", type=int, default=30)
ap.add_argument("--source", default="messages")
ap.add_argument("--cprofile", action="store_true")
ap.add_argument("--out", default=None)
a = ap.parse_args()

chunks = [
    json.loads(json.dumps(realistic_chunk(i, a.chunks + 1)))
    for i in range(a.chunks + 1)
]
fmt = SSE_FORMATTERS[a.source]


def one() -> str:
    pipe = ConversionPipeline(
        a.source, "chat_completions", upstream_model="m", log_warnings=False
    )
    pipe.convert_request(
        {
            "model": "m",
            "max_tokens": 1024,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {
                    "name": "read_file",
                    "description": "read",
                    "input_schema": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                    },
                }
            ],
        }
    )
    proc = pipe.create_stream_processor()
    out = []
    for c in chunks:
        for ev in proc.process_chunk(c):
            out.append(fmt(ev))
    for ev in proc.process_chunk(None):
        out.append(fmt(ev))
    return "".join(out)


digest = hashlib.sha256(one().encode()).hexdigest()[:16]
times = []
for _ in range(a.reps):
    t = time.process_time()
    one()
    times.append((time.process_time() - t) * 1e6 / (a.chunks + 1))
if a.cprofile:
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(5):
        one()
    pr.disable()
    pstats.Stats(pr).sort_stats("tottime").print_stats(22)
res = {
    "source": a.source,
    "chunks": a.chunks,
    "us_per_chunk_median": round(statistics.median(times), 2),
    "min": round(min(times), 2),
    "max": round(max(times), 2),
    "sha": digest,
}
print(json.dumps(res))
if a.out:
    open(a.out, "w").write(json.dumps(res))


# --- the gateway's generator layers around the same chunks -----------------
# ``_stream_event_generator`` -> ``_forward_stream_chunks`` -> ``stream_chunks``
# -> the transport iterator, fed from memory: the cost the gateway's own code
# adds per chunk beyond process_chunk + format (no sockets, no vendored HTTP).
import asyncio  # noqa: E402

from llm_rosetta_gateway.proxy.streaming import _stream_event_generator  # noqa: E402


class _MemStream:
    status_code = 200

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def __aiter__(self):
        async def gen():
            for c in chunks:
                yield c

        return gen()


async def _layered() -> str:
    pipe = ConversionPipeline(
        a.source, "chat_completions", upstream_model="m", log_warnings=False
    )
    pipe.convert_request(
        {
            "model": "m",
            "max_tokens": 1024,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    proc = pipe.create_stream_processor()
    out = []
    async for text in _stream_event_generator(
        source_provider=a.source,
        stream=_MemStream(),
        processor=proc,
        model="m",
        format_sse=fmt,
    ):
        out.append(text)
    return "".join(out)


async def _layered_bench():
    d = hashlib.sha256((await _layered()).encode()).hexdigest()[:16]
    ts = []
    for _ in range(a.reps):
        t = time.process_time()
        await _layered()
        ts.append((time.process_time() - t) * 1e6 / (a.chunks + 1))
    return d, ts


d2, ts2 = asyncio.run(_layered_bench())
res2 = {
    "layered_us_per_chunk_median": round(statistics.median(ts2), 2),
    "min": round(min(ts2), 2),
    "max": round(max(ts2), 2),
    "sha": d2,
}
print(json.dumps(res2))
