"""Deterministic mock Chat Completions upstream (no real provider, no credentials).

Usage: python mock_upstream.py PORT [--latency-ms 5] [--chunks 20] [--chunk-ms 2]
"""

from __future__ import annotations

import argparse
import asyncio
import json

BODY_TEXT = "The quick brown fox jumps over the lazy dog. " * 8  # ~360 B reply


def _nonstream(model: str) -> bytes:
    return json.dumps(
        {
            "id": "chatcmpl-bench",
            "object": "chat.completion",
            "created": 1,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": BODY_TEXT},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 90,
                "total_tokens": 210,
            },
        }
    ).encode()


def _chunk(model: str, delta: dict, finish=None, usage=None) -> bytes:
    d = {
        "id": "chatcmpl-bench",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    if usage:
        d["usage"] = usage
    return b"data: " + json.dumps(d).encode() + b"\n\n"


async def main(port: int, latency: float, chunks: int, chunk_ms: float) -> None:
    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            while True:
                head = await reader.readuntil(b"\r\n\r\n")
                lines = head.split(b"\r\n")
                clen = 0
                for ln in lines[1:]:
                    if ln.lower().startswith(b"content-length:"):
                        clen = int(ln.split(b":")[1])
                body = json.loads(await reader.readexactly(clen)) if clen else {}
                model = body.get("model", "m")
                await asyncio.sleep(latency)
                if lines[0].split()[1].endswith(b"/chat/completions") and body.get(
                    "stream"
                ):
                    writer.write(
                        b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n"
                        b"transfer-encoding: chunked\r\n\r\n"
                    )

                    def frame(b: bytes) -> bytes:
                        return f"{len(b):x}\r\n".encode() + b + b"\r\n"

                    writer.write(frame(_chunk(model, {"role": "assistant"})))
                    await writer.drain()
                    piece = BODY_TEXT[: max(1, len(BODY_TEXT) // chunks)]
                    for _ in range(chunks):
                        await asyncio.sleep(chunk_ms / 1000)
                        writer.write(frame(_chunk(model, {"content": piece})))
                        await writer.drain()
                    usage = {
                        "prompt_tokens": 120,
                        "completion_tokens": 90,
                        "total_tokens": 210,
                    }
                    writer.write(frame(_chunk(model, {}, "stop", usage)))
                    writer.write(frame(b"data: [DONE]\n\n"))
                    writer.write(b"0\r\n\r\n")
                else:
                    out = _nonstream(model)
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

    srv = await asyncio.start_server(handle, "127.0.0.1", port, backlog=4096)
    async with srv:
        await srv.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("port", type=int)
    ap.add_argument("--latency-ms", type=float, default=5)
    ap.add_argument("--chunks", type=int, default=20)
    ap.add_argument("--chunk-ms", type=float, default=2)
    a = ap.parse_args()
    asyncio.run(main(a.port, a.latency_ms / 1000, a.chunks, a.chunk_ms))
