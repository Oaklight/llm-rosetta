"""An extension's transport at app creation: built once, scoped, served (epic #1703 E6)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from _ext_wheels import build_wheel
from llm_rosetta.api import configure_extensions_dir, install_wheel, load_providers
from llm_rosetta_gateway.app import create_app
from llm_rosetta_gateway.app.factory import GatewayExtensions, close_lane_transports
from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.transport import registry
from llm_rosetta_gateway.transport._base import UpstreamResponse

TRANSPORT = """\
class Pigeon:
    def __init__(self, *, timeout=1.0):
        self.timeout = timeout
        self.closed = False

    async def close(self):
        self.closed = True

TRANSPORTS = {"pigeon": Pigeon}
"""

_CHAT = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


def _install(
    tmp_path: Path, transport_module: str = TRANSPORT, *, default: bool = True
) -> None:
    ext_dir = tmp_path / "extensions"
    ext_dir.mkdir()
    configure_extensions_dir(ext_dir)
    wheel = build_wheel(
        "acme",
        "0.1.0",
        ["acme--chat_completions"],
        members={"transport.py": transport_module},
        transport_of={"acme--chat_completions": "pigeon"} if default else None,
        transports=("pigeon",),
    )
    install_wheel(wheel, dest=ext_dir)
    load_providers()


def _install_messages(tmp_path: Path, *, default: bool = True) -> None:
    """Install an extension whose ``acme--messages`` shim names ``pigeon``."""
    ext_dir = tmp_path / "extensions"
    ext_dir.mkdir()
    configure_extensions_dir(ext_dir)
    wheel = build_wheel(
        "acme",
        "0.1.0",
        ["acme--messages"],
        members={"transport.py": TRANSPORT},
        transport_of={"acme--messages": "pigeon"} if default else None,
        transports=("pigeon",),
    )
    install_wheel(wheel, dest=ext_dir)
    load_providers()


def _config(tmp_path: Path, **provider: Any) -> GatewayConfig:
    return GatewayConfig(
        {
            "providers": {
                "p": {"type": "acme--chat_completions", "api_key": "k", **provider}
            },
            "models": {"m": {"providers": [{"name": "p"}]}},
            "server": {"data_dir": str(tmp_path / "data"), "open_on_no_keys": True},
        }
    )


def _raw(tmp_path: Path, provider: dict[str, Any]) -> dict[str, Any]:
    """A raw config document, for the reload path that reads a file."""
    return {
        "providers": {"p": provider},
        "models": {"m": {"providers": [{"name": "p"}]}},
        "server": {"data_dir": str(tmp_path / "data"), "open_on_no_keys": True},
    }


async def _post(port: int, path: str, body: dict[str, Any]) -> tuple[int, Any]:
    raw = json.dumps(body).encode()
    request = (
        f"POST {path} HTTP/1.1\r\nHost: t\r\nConnection: close\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(raw)}\r\n\r\n"
    ).encode() + raw
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(request)
    await writer.drain()
    writer.write_eof()
    data = await reader.read()
    writer.close()
    head, _, payload = data.partition(b"\r\n\r\n")
    return int(head.decode().split("\r\n")[0].split()[1]), json.loads(payload or b"{}")


def _imported() -> bool:
    return "llm_rosetta_ext.acme.transport" in sys.modules


async def test_the_app_builds_the_extensions_transport_and_serves_the_lane(tmp_path):
    _install(tmp_path)
    config = _config(tmp_path)
    assert config.providers["p"].transport_key == "acme:pigeon"
    assert not _imported()

    app: Any = await create_app(config, load_shim_sources=False)

    pigeon = app.transports["acme:pigeon"]
    assert type(pigeon).__name__ == "Pigeon"
    assert pigeon.timeout == config.upstream_timeout
    assert app.transports["acp"] is not pigeon
    calls: list[Any] = []

    async def send(provider_info, url, body, **kw):
        calls.append(provider_info.transport_key)
        payload = {
            "id": "r1",
            "object": "chat.completion",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "hi"}}
            ],
        }
        return UpstreamResponse(
            status_code=200, body=payload, raw_content=json.dumps(payload).encode()
        )

    class Http:
        async def send(self, *a, **k):
            raise AssertionError("the lane must not use the HTTP transport")

        async def close(self):
            return None

    pigeon.send = send
    app.transport = Http()
    listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
    try:
        status, payload = await _post(
            listener.sockets[0].getsockname()[1], "/v1/chat/completions", _CHAT
        )
    finally:
        listener.close()
        await listener.wait_closed()

    assert status == 200 and calls == ["acme:pigeon"]
    assert payload["choices"][0]["message"]["content"] == "hi"


async def test_a_broken_transport_module_fails_startup_naming_the_extension(tmp_path):
    _install(tmp_path, "raise ImportError('no module named acme_lib')\n")

    with pytest.raises(registry.TransportPluginError, match="Extension 'acme'"):
        await create_app(_config(tmp_path), load_shim_sources=False)


async def test_an_embedder_transport_overrides_every_lane_and_imports_nothing(tmp_path):
    _install(tmp_path)
    mine = object()

    app: Any = await create_app(
        _config(tmp_path),
        extensions=GatewayExtensions(transport=mine),
        load_shim_sources=False,
    )

    assert app.transports["acme:pigeon"] is mine and app.transports["acp"] is mine
    assert not _imported()


async def test_a_provider_that_names_the_transport_in_config_gets_it_built(tmp_path):
    """The shim declares no transport: only the provider's config asks for it."""
    _install(tmp_path, default=False)
    config = _config(tmp_path, transport="pigeon")
    assert config.providers["p"].transport_key == "acme:pigeon"

    app: Any = await create_app(config, load_shim_sources=False)

    assert type(app.transports["acme:pigeon"]).__name__ == "Pigeon"


async def test_an_unreferenced_transport_is_not_imported_at_startup(tmp_path):
    _install(tmp_path, default=False)

    app: Any = await create_app(_config(tmp_path), load_shim_sources=False)

    assert set(app.transports) == {"acp"}
    assert not _imported()


async def test_a_config_reload_builds_a_lane_added_after_startup(tmp_path):
    """A provider added by a reload gets its extension transport (#2006)."""
    plain = _raw(
        tmp_path,
        {
            "type": "chat_completions",
            "base_url": "http://127.0.0.1:1/v1",
            "api_key": "k",
        },
    )
    app: Any = await create_app(GatewayConfig(plain), load_shim_sources=False)
    assert "acme:pigeon" not in app.transports

    _install(tmp_path, default=False)
    added = _raw(
        tmp_path,
        {"type": "acme--chat_completions", "api_key": "k", "transport": "pigeon"},
    )
    app.config_io = SimpleNamespace(load=lambda _path: added)

    config = await app.admin.reload_config(str(tmp_path / "config.jsonc"))

    assert config.providers["p"].transport_key == "acme:pigeon"
    pigeon = app.transports["acme:pigeon"]
    assert type(pigeon).__name__ == "Pigeon"

    calls: list[Any] = []

    async def send(provider_info, url, body, **kw):
        calls.append(provider_info.transport_key)
        payload = {
            "id": "r1",
            "object": "chat.completion",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "hi"}}
            ],
        }
        return UpstreamResponse(
            status_code=200, body=payload, raw_content=json.dumps(payload).encode()
        )

    class Http:
        async def send(self, *a, **k):
            raise AssertionError("the reloaded lane must not use the HTTP transport")

        async def close(self):
            return None

    pigeon.send = send
    app.transport = Http()
    listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
    try:
        status, payload = await _post(
            listener.sockets[0].getsockname()[1], "/v1/chat/completions", _CHAT
        )
    finally:
        listener.close()
        await listener.wait_closed()

    assert status == 200 and calls == ["acme:pigeon"]
    assert payload["choices"][0]["message"]["content"] == "hi"


async def test_a_reload_keeps_an_unchanged_lane_and_closes_a_removed_one(tmp_path):
    _install(tmp_path, default=False)
    app: Any = await create_app(
        _config(tmp_path, transport="pigeon"), load_shim_sources=False
    )
    pigeon = app.transports["acme:pigeon"]
    acp = app.transports["acp"]

    same = _raw(
        tmp_path,
        {"type": "acme--chat_completions", "api_key": "k", "transport": "pigeon"},
    )
    app.config_io = SimpleNamespace(load=lambda _path: same)
    await app.admin.reload_config(str(tmp_path / "config.jsonc"))

    assert app.transports["acme:pigeon"] is pigeon
    assert not pigeon.closed, "an unrelated reload must not interrupt the lane"
    assert app.transports["acp"] is acp

    plain = _raw(
        tmp_path,
        {
            "type": "chat_completions",
            "base_url": "http://127.0.0.1:1/v1",
            "api_key": "k",
        },
    )
    app.config_io = SimpleNamespace(load=lambda _path: plain)
    await app.admin.reload_config(str(tmp_path / "config.jsonc"))

    assert "acme:pigeon" not in app.transports
    assert not pigeon.closed, "a removed lane drains before it closes"
    assert app.transports["acp"] is acp

    # Shutdown closes the retired instance without waiting out its grace.
    await close_lane_transports(app)
    assert pigeon.closed


async def test_a_missing_non_http_lane_does_not_fall_back_to_http(tmp_path):
    _install(tmp_path, default=False)
    app: Any = await create_app(
        _config(tmp_path, transport="pigeon"), load_shim_sources=False
    )
    app.transports.pop("acme:pigeon")

    class Http:
        async def send(self, *a, **k):
            raise AssertionError("a missing lane must not dial the HTTP transport")

        async def close(self):
            return None

    app.transport = Http()
    listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
    try:
        status, payload = await _post(
            listener.sockets[0].getsockname()[1], "/v1/chat/completions", _CHAT
        )
    finally:
        listener.close()
        await listener.wait_closed()

    assert status == 503
    assert "acme:pigeon" in json.dumps(payload)


_COUNT_TOKENS = {
    "model": "m",
    "messages": [{"role": "user", "content": "hi"}],
}


def _messages_raw(tmp_path: Path, provider: dict[str, Any]) -> dict[str, Any]:
    """A raw config whose one provider speaks Messages (count_tokens' target)."""
    return {
        "providers": {"p": provider},
        "models": {"m": {"providers": [{"name": "p"}]}},
        "server": {"data_dir": str(tmp_path / "data"), "open_on_no_keys": True},
    }


class _NoHttp:
    """An HTTP slot that fails the test when a lane wrongly falls back to it."""

    closed = False

    async def send(self, *a, **k):
        raise AssertionError("the lane must not use the HTTP transport")

    async def close(self):
        self.closed = True


async def test_count_tokens_uses_the_reloaded_lane(tmp_path):
    """The Claude Code path: count_tokens must follow the provider's lane."""
    plain = _raw(
        tmp_path,
        {
            "type": "chat_completions",
            "base_url": "http://127.0.0.1:1/v1",
            "api_key": "k",
        },
    )
    app: Any = await create_app(GatewayConfig(plain), load_shim_sources=False)

    _install_messages(tmp_path)
    added = _messages_raw(
        tmp_path,
        {"type": "acme--messages", "api_key": "k", "transport": "pigeon"},
    )
    app.config_io = SimpleNamespace(load=lambda _path: added)
    await app.admin.reload_config(str(tmp_path / "config.jsonc"))

    calls: list[tuple[str, str]] = []

    # The capability, not ``send``: a lane forwards a count only when it
    # declares one.  Its ``send`` may be a whole agent turn that ignores the
    # URL (``ClaudeCliTransport`` is), so the route never reaches for it here.
    async def count_tokens(provider_info, url, body, *, extra_headers=None):
        calls.append((provider_info.transport_key, url))
        payload = {"input_tokens": 7}
        return UpstreamResponse(
            status_code=200, body=payload, raw_content=json.dumps(payload).encode()
        )

    app.transports["acme:pigeon"].count_tokens = count_tokens
    app.transport = _NoHttp()
    listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
    try:
        status, payload = await _post(
            listener.sockets[0].getsockname()[1],
            "/v1/messages/count_tokens",
            _COUNT_TOKENS,
        )
    finally:
        listener.close()
        await listener.wait_closed()

    assert status == 200
    assert payload["input_tokens"] == 7
    assert len(calls) == 1
    assert calls[0][0] == "acme:pigeon"
    assert calls[0][1].endswith("/count_tokens")


async def test_count_tokens_refuses_a_missing_non_http_lane(tmp_path):
    _install_messages(tmp_path)
    app: Any = await create_app(
        GatewayConfig(
            _messages_raw(
                tmp_path,
                {"type": "acme--messages", "api_key": "k", "transport": "pigeon"},
            )
        ),
        load_shim_sources=False,
    )
    app.transports.pop("acme:pigeon")
    app.transport = _NoHttp()
    listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
    try:
        status, payload = await _post(
            listener.sockets[0].getsockname()[1],
            "/v1/messages/count_tokens",
            _COUNT_TOKENS,
        )
    finally:
        listener.close()
        await listener.wait_closed()

    assert status == 503
    assert "acme:pigeon" in json.dumps(payload)


async def test_shutdown_closes_every_lane_once_and_leaves_http_alone():
    class Lane:
        def __init__(self):
            self.closed = 0

        def close(self):
            self.closed += 1

    acp, shared, http = Lane(), Lane(), Lane()
    app: Any = SimpleNamespace(
        transport=http,
        transports={"acp": acp, "acme:pigeon": shared, "alias:pigeon": shared},
    )

    await close_lane_transports(app)

    assert acp.closed == 1
    assert shared.closed == 1, "a shared instance is closed once, not per key"
    assert http.closed == 0, "the HTTP slot belongs to the embedder"
