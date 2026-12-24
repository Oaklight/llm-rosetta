"""Fake Chat Completions upstream: fixed latency, SSE chunks, near-zero CPU.

Reads the whole request body (the gateway's converted body), waits ``--ttft``
seconds, then streams ``--chunks`` SSE chunks ``--gap`` seconds apart.  Every
request's server-side service time is appended to ``--log`` so the upstream
share of the end-to-end latency can be subtracted.
"""

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=18081)
ap.add_argument("--ttft", type=float, default=0.30)
ap.add_argument("--chunks", type=int, default=40)
ap.add_argument("--gap", type=float, default=0.02)
ap.add_argument("--log", default="/dev/null")
ap.add_argument(
    "--shape",
    choices=("simple", "realistic"),
    default="simple",
    help="realistic: role chunk, 1-6 word deltas, tool-call fragments, "
    "finish chunk and a separate usage chunk (SYNTHETIC, seeded)",
)
ap.add_argument("--digests", default="/dev/null", help="sha1 of each request body")
args = ap.parse_args()
logf = open(args.log, "a", buffering=1)
digf = open(args.digests, "a", buffering=1)


sys.path.insert(0, os.path.dirname(__file__))
from stream_shape import realistic_chunk  # noqa: E402


def chunk(i, last=False):
    if args.shape == "realistic":
        return f"data: {json.dumps(realistic_chunk(i, args.chunks + 1))}\n\n".encode()
    d = {
        "id": "chatcmpl-x",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "delta": {"content": f"tok{i} "} if not last else {},
                "finish_reason": "stop" if last else None,
            }
        ],
    }
    if last:
        d["usage"] = {
            "prompt_tokens": 1000,
            "completion_tokens": args.chunks,
            "total_tokens": 1000 + args.chunks,
        }
    return f"data: {json.dumps(d)}\n\n".encode()


async def handle(reader, writer):
    try:
        while True:
            head = await reader.readuntil(b"\r\n\r\n")
            t0 = time.monotonic()
            lines = head.decode("latin1").split("\r\n")
            hdr = {
                row.split(":", 1)[0].lower(): row.split(":", 1)[1].strip()
                for row in lines[1:]
                if ":" in row
            }
            n = int(hdr.get("content-length", 0))
            raw = b""
            if hdr.get("transfer-encoding", "").lower() == "chunked":
                parts = []
                while True:
                    size = int((await reader.readline()).strip() or b"0", 16)
                    if size == 0:
                        await reader.readline()
                        break
                    parts.append((await reader.readexactly(size + 2))[:-2])
                raw = b"".join(parts)
            elif n:
                raw = await reader.readexactly(n)
            if raw:
                digf.write(hashlib.sha1(raw).hexdigest() + "\n")
            if lines[0].split()[1].endswith("/models"):
                body = b'{"object":"list","data":[]}'
                writer.write(
                    b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: %d\r\n\r\n"
                    % len(body)
                    + body
                )
                await writer.drain()
                continue
            await asyncio.sleep(args.ttft)
            writer.write(
                b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncache-control: no-cache\r\ntransfer-encoding: chunked\r\n\r\n"
            )
            for i in range(args.chunks + 1):
                c = chunk(i, last=i == args.chunks)
                writer.write(b"%x\r\n" % len(c) + c + b"\r\n")
                await writer.drain()
                await asyncio.sleep(args.gap)
            c = b"data: [DONE]\n\n"
            writer.write(b"%x\r\n" % len(c) + c + b"\r\n0\r\n\r\n")
            await writer.drain()
            logf.write(f"{time.monotonic() - t0:.4f}\n")
    except (asyncio.IncompleteReadError, ConnectionError):
        pass
    finally:
        writer.close()


async def main():
    srv = await asyncio.start_server(handle, "127.0.0.1", args.port, limit=1 << 26)
    async with srv:
        await srv.serve_forever()


asyncio.run(main())
