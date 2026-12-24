"""A request pays for the token estimate only when a rule reads it.

The estimate serializes the whole history (as large as the request), and the
facts are built on every request of a model that declares capabilities.  This
route-level test pins which models ask for it: capability routing alone needs the
image, tool and reasoning facts, and a ``tokens_gte`` rule needs the estimate too.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from llm_rosetta_gateway.app import create_app, routes_llm
from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.transport._base import UpstreamResponse

_CHAT = {"messages": [{"role": "user", "content": "hi " * 400}]}
_PAYLOAD = {
    "id": "r",
    "object": "chat.completion",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
}


class _Http:
    async def send(self, provider_info: Any, url: str, body: Any, **kw: Any) -> Any:
        raw = json.dumps(_PAYLOAD).encode()
        return UpstreamResponse(status_code=200, body=_PAYLOAD, raw_content=raw)

    async def send_streaming(self, *args: Any, **kw: Any) -> Any:
        raise AssertionError("not streamed")

    async def close(self) -> None:
        """Nothing to close."""


def _config(tmp_path: Any) -> GatewayConfig:
    providers = {
        n: {"type": "chat_completions", "api_key": "k", "base_url": f"http://{n}.local"}
        for n in ("a", "b")
    }
    caps = ["text", "tools"]
    return GatewayConfig(
        {
            "providers": providers,
            "models": {
                "caps_only": {"providers": ["a", "b"], "capabilities": caps},
                "renamed": {
                    "providers": [{"name": "a", "upstream_model": "up-x"}],
                    "capabilities": caps,
                },
                "tokens_rule": {
                    "providers": ["a", "b"],
                    "capabilities": caps,
                    "routing": {"rules": [{"when": {"tokens_gte": 50}, "use": "b"}]},
                },
                "images_rule": {
                    "providers": ["a", "b"],
                    "routing": {"rules": [{"when": {"images": True}, "use": "b"}]},
                },
            },
            "server": {"data_dir": str(tmp_path / "data"), "open_on_no_keys": True},
        }
    )


async def _post(port: int, body: dict[str, Any]) -> int:
    raw = json.dumps(body).encode()
    request = (
        "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nConnection: close\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(raw)}\r\n\r\n"
    ).encode() + raw
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(request)
    await writer.drain()
    writer.write_eof()
    data = await reader.read()
    writer.close()
    return int(data.split(b"\r\n")[0].decode().split()[1])


@pytest.mark.parametrize(
    ("model", "need_tokens"),
    [("caps_only", False), ("tokens_rule", True), ("images_rule", False)],
)
async def test_the_estimate_is_requested_only_for_a_tokens_rule(
    tmp_path, monkeypatch, model, need_tokens
):
    seen: list[dict[str, Any]] = []
    original = routes_llm._rule_facts

    def spy(*args: Any, **kwargs: Any) -> Any:
        facts, pre = original(*args, **kwargs)
        seen.append({**kwargs, "tokens": facts.tokens})
        return facts, pre

    monkeypatch.setattr(routes_llm, "_rule_facts", spy)
    app = await create_app(_config(tmp_path))
    wired: Any = app
    wired.transport = _Http()
    listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
    try:
        status = await _post(
            listener.sockets[0].getsockname()[1], {"model": model, **_CHAT}
        )
    finally:
        listener.close()
        await listener.wait_closed()

    assert status == 200
    assert len(seen) == 1
    assert seen[0]["need_tokens"] is need_tokens
    assert (seen[0]["tokens"] > 0) is need_tokens


async def _adoptions(
    tmp_path: Any, monkeypatch: Any, config: GatewayConfig, model: str
):
    """Post one request and say whether the pipeline adopted the rules' IR."""
    from llm_rosetta.api import ConversionPipeline

    adopted: list[bool] = []
    original = ConversionPipeline.read_request

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(self, *args, **kwargs)
        adopted.append(self.preread_adopted)
        return result

    monkeypatch.setattr(ConversionPipeline, "read_request", spy)
    app = await create_app(config)
    wired: Any = app
    wired.transport = _Http()
    listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
    try:
        status = await _post(
            listener.sockets[0].getsockname()[1], {"model": model, **_CHAT}
        )
    finally:
        listener.close()
        await listener.wait_closed()
    assert status == 200
    return adopted


async def test_the_rules_read_is_the_conversions_read(tmp_path, monkeypatch):
    adopted = await _adoptions(tmp_path, monkeypatch, _config(tmp_path), "caps_only")

    assert adopted == [True]


async def test_a_renamed_upstream_model_is_read_again(tmp_path, monkeypatch):
    # The body's model is rewritten to the upstream name after routing, so the
    # first read no longer describes the body the conversion sees.
    adopted = await _adoptions(tmp_path, monkeypatch, _config(tmp_path), "renamed")

    assert adopted == [False]
