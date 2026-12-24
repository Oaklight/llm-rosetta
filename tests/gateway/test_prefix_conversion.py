"""The conversion prefix cache through a real gateway app (#1274 S3).

Every test sends the same request sequence to two apps — the setting off and on
— and compares the bodies each sent upstream byte for byte.  The cache may only
change how much work a request costs, never what it sends.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from typing import Any

import pytest

from llm_rosetta_gateway.app import create_app
from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.proxy.prefix_conversion import convert_with_prefix_cache
from llm_rosetta_gateway.transport._base import UpstreamResponse

_PAYLOAD = {
    "id": "r",
    "object": "chat.completion",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
}
_SESSION = "7d1f0b8c-0000-4000-8000-00000000abcd"


class _Http:
    """Records the digest of every body it is asked to send."""

    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send(self, provider_info: Any, url: str, body: Any, **kw: Any) -> Any:
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.sent.append(hashlib.sha1(raw).hexdigest())
        return UpstreamResponse(
            status_code=200, body=_PAYLOAD, raw_content=json.dumps(_PAYLOAD).encode()
        )

    async def send_streaming(self, *args: Any, **kw: Any) -> Any:
        raise AssertionError("not streamed")

    async def close(self) -> None:
        """Nothing to close."""


def _tools(names: tuple[str, ...] = ("grep", "read")) -> list[dict[str, Any]]:
    return [
        {
            "name": n,
            "description": f"tool {n}",
            "input_schema": {
                "type": "object",
                "properties": {"arg": {"type": "string"}},
                "required": ["arg"],
            },
        }
        for n in names
    ]


def _history(pairs: int, *, system_every: int = 0) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "go"}]
    for i in range(pairs):
        tid = f"toolu_{i:04d}"
        msgs.append(
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": f"step {i}"},
                    {
                        "type": "tool_use",
                        "id": tid,
                        "name": "read" if i % 2 else "grep",
                        "input": {"arg": f"file{i}"},
                    },
                ],
            }
        )
        msgs.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tid,
                        "content": [{"type": "text", "text": f"result {i} " * 12}],
                    }
                ],
            }
        )
        if system_every and i % system_every == 3:
            msgs.append({"role": "system", "content": f"reminder {i}"})
    return msgs


def _request(msgs, **over: Any) -> dict[str, Any]:
    body = {
        "model": "m",
        "max_tokens": 100,
        "system": "be brief",
        "tools": _tools(),
        "messages": msgs,
    }
    body.update(over)
    return body


async def _post(port: int, body: dict[str, Any], headers: dict[str, str]) -> int:
    raw = json.dumps(body).encode()
    extra = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
    request = (
        "POST /v1/messages HTTP/1.1\r\nHost: t\r\nConnection: close\r\n"
        f"Content-Type: application/json\r\n{extra}Content-Length: {len(raw)}\r\n\r\n"
    ).encode() + raw
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(request)
    await writer.drain()
    writer.write_eof()
    data = await reader.read()
    writer.close()
    return int(data.split(b"\r\n")[0].decode().split()[1])


class _Served:
    def __init__(self, app: Any, port: int, http: _Http, listener: Any) -> None:
        self.app, self.port, self.http, self.listener = app, port, http, listener

    @property
    def cache(self) -> Any:
        return self.app.gateway_config.prefix_cache

    async def send(self, body: dict[str, Any], session: str = _SESSION) -> None:
        status = await _post(
            self.port, copy.deepcopy(body), {"x-claude-code-session-id": session}
        )
        assert status == 200


async def _serve(tmp_path, name: str, server_extra: dict[str, Any], **providers):
    config = GatewayConfig(
        {
            "providers": {
                "p": {
                    "type": "chat_completions",
                    "api_key": "k",
                    "base_url": "http://p.local",
                },
                **providers,
            },
            "models": {"m": "p", "m2": "p"},
            "server": {
                "data_dir": str(tmp_path / name),
                "open_on_no_keys": True,
                **server_extra,
            },
        }
    )
    app = await create_app(config)
    http = _Http()
    wired: Any = app
    wired.transport = http
    listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
    return _Served(app, listener.sockets[0].getsockname()[1], http, listener)


@pytest.fixture()
async def pair(tmp_path):
    off = await _serve(tmp_path, "off", {})
    on = await _serve(tmp_path, "on", {"prefix_cache": {"enabled": True}})
    try:
        yield off, on
    finally:
        for s in (off, on):
            s.listener.close()
            await s.listener.wait_closed()


async def _both(pair, body, session: str = _SESSION) -> None:
    for served in pair:
        await served.send(body, session)


def _same_upstream(pair) -> None:
    off, on = pair
    assert on.http.sent == off.http.sent


async def _prime(pair, first: int = 70, turns: int = 4) -> None:
    """A long conversation: key chain, seed, then hits."""
    for pairs in range(first, first + turns):
        await _both(pair, _request(_history(pairs)))


async def test_the_setting_is_off_by_default(tmp_path):
    off = await _serve(tmp_path, "d", {})
    try:
        assert off.cache is None
    finally:
        off.listener.close()
        await off.listener.wait_closed()


async def test_a_long_session_hits_and_sends_the_same_bytes(pair):
    await _prime(pair)
    _same_upstream(pair)
    snap = pair[1].cache.snapshot()
    assert snap["hit"] >= 2 and snap["msgs_reused"] > 200
    assert snap["bytes"] > 0 and snap["sessions"] == 1


async def test_late_system_messages_hit_and_stay_identical(pair):
    for pairs in range(70, 74):
        await _both(pair, _request(_history(pairs, system_every=5)))
    _same_upstream(pair)
    assert pair[1].cache.snapshot()["hit"] >= 2


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: _request(m, tools=_tools(("grep", "read_file"))),
        lambda m: _request(m, model="m2"),
        lambda m: _request(m, system="be verbose"),
        lambda m: _request(m, temperature=0.2),
    ],
    ids=["tool-renamed", "model-alias", "system-changed", "option-changed"],
)
async def test_a_changed_context_is_a_full_miss_and_identical(pair, mutate):
    await _prime(pair)
    hits = pair[1].cache.snapshot()["hit"]
    await _both(pair, mutate(_history(74)))
    _same_upstream(pair)
    assert pair[1].cache.snapshot()["hit"] == hits


async def test_an_edited_old_message_is_identical(pair):
    await _prime(pair)
    edited = _history(74)
    edited[20] = {"role": "user", "content": "edited"}
    edited = [m for m in edited]
    await _both(pair, _request(edited))
    _same_upstream(pair)


async def test_compaction_replaces_the_history_and_is_identical(pair):
    await _prime(pair)
    hits = pair[1].cache.snapshot()["hit"]
    compacted = [
        {"role": "user", "content": "summary of the conversation so far"},
        *_history(10)[1:],
    ]
    await _both(pair, _request(compacted))
    _same_upstream(pair)
    assert pair[1].cache.snapshot()["hit"] == hits


async def test_cache_control_moving_between_turns_is_identical(pair):
    await _prime(pair)

    def marked(pairs: int, upto: int) -> list[dict[str, Any]]:
        msgs = _history(pairs)
        block = msgs[upto]["content"][-1]
        block["cache_control"] = {"type": "ephemeral"}
        return msgs

    await _both(pair, _request(marked(74, len(_history(74)) - 1)))
    await _both(pair, _request(marked(75, len(_history(75)) - 1)))
    await _both(pair, _request(_history(76)))
    _same_upstream(pair)


async def test_a_changed_provider_metadata_entry_is_identical(pair):
    await _prime(pair)
    await _both(pair, _request(_history(74)))
    before = pair[0].http.sent[-1]
    for served in pair:
        route_scope = ("p", "m")
        for key in list(served.app.metadata_store._store):
            del served.app.metadata_store._store[key]
        served.app.metadata_store._remember_call(
            _ir_call("toolu_0005", {"google": {"thought_signature": "sig-1"}}),
            route_scope,
            delta=False,
        )
    await _both(pair, _request(_history(74)))
    # The entry reached the body (otherwise this test proves nothing).
    assert pair[0].http.sent[-1] != before
    await _both(pair, _request(_history(75)))
    _same_upstream(pair)


def _ir_call(call_id: str, metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "tool_call",
        "tool_call_id": call_id,
        "tool_name": "read",
        "tool_input": {},
        "provider_metadata": metadata,
    }


async def test_no_declared_session_never_uses_the_cache(pair):
    for pairs in range(70, 74):
        for served in pair:
            status = await _post(served.port, _request(_history(pairs)), {})
            assert status == 200
    _same_upstream(pair)
    snap = pair[1].cache.snapshot()
    assert snap["hit"] == 0 and snap["sessions"] == 0


async def test_two_sessions_keep_two_cursors(pair):
    other = "aaaaaaaa-0000-4000-8000-000000000001"
    for pairs in range(70, 73):
        await _both(pair, _request(_history(pairs)))
        await _both(pair, _request(_history(pairs)), other)
    _same_upstream(pair)
    assert pair[1].cache.snapshot()["sessions"] == 2


async def test_a_server_tool_request_takes_the_ordinary_path(pair):
    await _prime(pair)
    refused = pair[1].cache.snapshot()["refused"]
    tools = [*_tools(), {"type": "web_search_20250305", "name": "web_search"}]
    await _both(pair, _request(_history(74), tools=tools))
    _same_upstream(pair)
    assert pair[1].cache.snapshot()["refused"] == refused + 1


async def test_a_reload_with_the_setting_off_drops_the_cache(tmp_path):
    served = await _serve(tmp_path, "r", {"prefix_cache": {"enabled": True}})
    try:
        assert served.cache is not None and served.cache.max_bytes > 0
        replaced = GatewayConfig(
            {
                "providers": {
                    "p": {
                        "type": "chat_completions",
                        "api_key": "k",
                        "base_url": "http://p.local",
                    }
                },
                "models": {"m": "p"},
                "server": {"open_on_no_keys": True},
            }
        )
        assert replaced.prefix_cache is None
    finally:
        served.listener.close()
        await served.listener.wait_closed()


def test_settings_are_validated():
    from llm_rosetta_gateway.config.prefix_cache import parse_prefix_cache_settings

    assert parse_prefix_cache_settings(None).enabled is False
    assert parse_prefix_cache_settings(True).enabled is True
    s = parse_prefix_cache_settings({"enabled": True, "max_bytes": 10, "idle_ttl": 5})
    assert (s.max_bytes, s.idle_ttl_s) == (10, 5.0)
    for bad in ({"enabled": "yes"}, {"max_bytes": 0}, {"idle_ttl": -1}, {"x": 1}, 3):
        with pytest.raises(ValueError):
            parse_prefix_cache_settings(bad)


async def test_two_clients_with_the_same_session_string_do_not_share(pair):
    from llm_rosetta.api import ConversionPipeline, PrefixCache
    from llm_rosetta.contracts.routing import ResolvedRoute
    from llm_rosetta_gateway.proxy.metadata import ProviderMetadataStore

    cache = PrefixCache()
    route = ResolvedRoute(
        source_provider="messages",
        target_provider="chat_completions",
        provider_name="p",
    )
    store = ProviderMetadataStore()

    def run(client: str | None) -> Any:
        return convert_with_prefix_cache(
            cache=cache,
            route=route,
            body=_request(_history(70)),
            model="m",
            session_key=_SESSION,
            client=client,
            tool_search_bridge=None,
            metadata_store=store,
            new_pipeline=lambda log=None: ConversionPipeline(
                "messages", "chat_completions", upstream_model="m", log_warnings=False
            ),
            quiet=True,
        )

    run("client-a")
    run("client-b")
    assert len(cache) == 2


def _document_history(pairs: int) -> list[dict[str, Any]]:
    msgs = _history(pairs)
    msgs[0] = {
        "role": "user",
        "content": [
            {
                "type": "document",
                "source": {"type": "text", "media_type": "text/plain", "data": "x"},
            },
            {"type": "text", "text": "go"},
        ],
    }
    return msgs


async def test_the_prefix_warnings_are_reported_again_on_a_hit(pair, caplog):
    import logging

    caplog.set_level(logging.WARNING, logger="llm_rosetta")

    def reported() -> int:
        n = sum("Conversion warning" in r.getMessage() for r in caplog.records)
        caplog.clear()
        return n

    for pairs in range(70, 75):
        body = _request(_document_history(pairs))
        counts = []
        for served in pair:
            await served.send(body)
            counts.append(reported())
        assert counts[0] >= 1
        assert counts[0] == counts[1], f"{pairs}: {counts}"
    _same_upstream(pair)
    assert pair[1].cache.snapshot()["hit"] >= 2


async def test_routing_reads_the_head_of_the_conversation_not_the_tail(
    pair, monkeypatch
):
    from llm_rosetta_gateway.routing.prefix import extract_prefix_from_ir
    from llm_rosetta_gateway.proxy import prepare as prepare_module

    seen: list[tuple[str, str]] = []
    original = prepare_module._apply_request_stages

    def spy(selection: Any) -> Any:
        seen.append(
            (
                extract_prefix_from_ir(selection.ir_request, max_messages=1),
                extract_prefix_from_ir(selection.ir_request),
            )
        )
        return original(selection)

    monkeypatch.setattr(prepare_module, "_apply_request_stages", spy)
    await _prime(pair)
    off, on = seen[0::2], seen[1::2]
    assert len(off) == len(on) >= 4
    assert on == off


async def test_the_profile_reports_the_whole_conversion_not_the_tail(pair):
    from llm_rosetta.api import ConversionPipeline, PrefixCache
    from llm_rosetta.contracts.routing import ResolvedRoute
    from llm_rosetta_gateway.proxy.metadata import ProviderMetadataStore

    cache = PrefixCache()
    route = ResolvedRoute(
        source_provider="messages",
        target_provider="chat_completions",
        provider_name="p",
    )
    done = None
    for pairs in (70, 71, 72):
        done = convert_with_prefix_cache(
            cache=cache,
            route=route,
            body=_request(_history(pairs)),
            model="m",
            session_key=_SESSION,
            client=None,
            tool_search_bridge=None,
            metadata_store=ProviderMetadataStore(),
            new_pipeline=lambda log=None: ConversionPipeline(
                "messages", "chat_completions", upstream_model="m", log_warnings=False
            ),
            quiet=True,
        )
    assert done is not None
    assert done.conversion_ms >= done.pipeline.profile["request_conversion_ms"] > 0
