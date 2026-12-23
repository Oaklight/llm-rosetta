"""Mock Chat Completions upstream whose behaviour is chosen per request.

The load generator prefixes the user message with ``bench:<kind>:<ttft_ms>:<total_ms>:<status>:<ptoks>:<otoks>|``
(the gateway drops unknown top-level fields such as ``user`` but forwards content); this server reads it with a regex on the first bytes (no
full JSON parse of a multi-hundred-KB prompt) and replies accordingly:
``ok`` waits ``ttft_ms`` then answers (stream: chunks spread over the rest of
``total_ms``); ``err`` waits ``ttft_ms`` and returns HTTP ``status``.
Synthetic only; no provider, no credentials.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re

_SPEC = re.compile(rb"bench:([a-z]+):(\d+):(\d+):(\d+):(\d+):(\d+)\|")


def _chunk(model: str, delta: dict, finish=None, usage=None) -> bytes:
    d = {
        "id": "chatcmpl-pm",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    if usage:
        d["usage"] = usage
    return b"data: " + json.dumps(d).encode() + b"\n\n"


def _frame(b: bytes) -> bytes:
    return f"{len(b):x}\r\n".encode() + b + b"\r\n"


_dbg = [0]


async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
    try:
        while True:
            head = await reader.readuntil(b"\r\n\r\n")
            clen = 0
            for ln in head.split(b"\r\n")[1:]:
                if ln.lower().startswith(b"content-length:"):
                    clen = int(ln.split(b":")[1])
            raw = await reader.readexactly(clen) if clen else b""
            if os.environ.get("PM_DEBUG") and _dbg[0] < 3:
                _dbg[0] += 1
                open(os.environ["PM_DEBUG"], "ab").write(
                    head[:300]
                    + b"\n--\n"
                    + raw[:200]
                    + b"\n..TAIL..\n"
                    + raw[-500:]
                    + b"\n====\n"
                )
            m = _SPEC.search(raw[:2000])
            kind, ttft, total, status, ptok, otok = (
                (m.group(1).decode(), *(int(m.group(i)) for i in range(2, 7)))
                if m
                else ("ok", 5, 10, 500, 100, 50)
            )
            stream = b'"stream": true' in raw[-700:] or b'"stream": true' in raw[:700]
            model = "m"
            await asyncio.sleep(ttft / 1000)
            if kind == "err":
                body = json.dumps(
                    {"error": {"message": "synthetic upstream failure", "code": status}}
                ).encode()
                writer.write(
                    f"HTTP/1.1 {status} X\r\ncontent-type: application/json\r\n"
                    f"content-length: {len(body)}\r\n\r\n".encode()
                    + body
                )
            elif stream:
                usage = {
                    "prompt_tokens": ptok,
                    "completion_tokens": otok,
                    "total_tokens": ptok + otok,
                }
                writer.write(
                    b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n"
                    b"transfer-encoding: chunked\r\n\r\n"
                )
                writer.write(_frame(_chunk(model, {"role": "assistant"})))
                await writer.drain()
                n = 20
                gap = max(0.0, (total - ttft) / 1000) / n
                for _ in range(n):
                    if gap:
                        await asyncio.sleep(gap)
                    writer.write(_frame(_chunk(model, {"content": "lorem ipsum "})))
                    await writer.drain()
                writer.write(_frame(_chunk(model, {}, "stop", usage)))
                writer.write(_frame(b"data: [DONE]\n\n"))
                writer.write(b"0\r\n\r\n")
            else:
                await asyncio.sleep(max(0, total - ttft) / 1000)
                out = json.dumps(
                    {
                        "id": "chatcmpl-pm",
                        "object": "chat.completion",
                        "created": 1,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "lorem ipsum",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": ptok,
                            "completion_tokens": otok,
                            "total_tokens": ptok + otok,
                        },
                    }
                ).encode()
                writer.write(
                    b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n"
                    + f"content-length: {len(out)}\r\n\r\n".encode()
                    + out
                )
            await writer.drain()
    except (asyncio.IncompleteReadError, ConnectionError):
        pass
    finally:
        writer.close()


async def main(port: int) -> None:
    srv = await asyncio.start_server(
        handle, "127.0.0.1", port, backlog=4096, limit=2**24
    )
    async with srv:
        await srv.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("port", type=int)
    asyncio.run(main(ap.parse_args().port))
