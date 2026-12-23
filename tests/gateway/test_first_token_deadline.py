"""The model's first-token deadline: a quiet lane is not a serving lane.

``first_token_ms`` is the one routing-block key an operator can set that says
"a provider that answers headers and then stalls is not usable".  The deadline
is enforced before the ``StreamingResponse`` exists, which is the only point
where the request can still be answered by another provider or with an honest
``504``.
"""

from __future__ import annotations

import asyncio
import json
import socket
import struct
from typing import Any

import pytest

from llm_rosetta_gateway._vendor.httpserver import StreamingResponse
from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.proxy import ProviderMetadataStore, handle_streaming

_REQUEST: dict[str, Any] = {
    "model": "m",
    "messages": [{"role": "user", "content": "hello"}],
}

_CHUNK: dict[str, Any] = {
    "id": "chatcmpl-1",
    "object": "chat.completion.chunk",
    "created": 1,
    "model": "m",
    "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}],
}


class _StalledStream:
    """An upstream that accepted the request and then sent nothing."""

    status_code = 200
    is_error = False

    def __init__(self) -> None:
        self.closed = False

    async def read_error(self) -> str:  # pragma: no cover - never an error
        return ""

    async def close(self) -> None:
        self.closed = True

    async def __aenter__(self) -> Any:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    def __aiter__(self) -> Any:
        return self

    async def __anext__(self) -> Any:
        await asyncio.sleep(5)
        raise StopAsyncIteration  # pragma: no cover - the wait never ends


class _StalledStreamThatFailsToClose(_StalledStream):
    """A quiet stream whose socket also refuses a clean close."""

    async def close(self) -> None:
        raise ConnectionResetError("peer reset during close")


class _ChunkStream:
    """An upstream that sends the scripted chunks, then ends."""

    status_code = 200
    is_error = False

    def __init__(self, *chunks: Any) -> None:
        self._chunks = list(chunks)
        self.closed = False

    async def read_error(self) -> str:  # pragma: no cover - never an error
        return ""

    async def close(self) -> None:
        self.closed = True

    async def __aenter__(self) -> Any:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    def __aiter__(self) -> Any:
        return self

    async def __anext__(self) -> Any:
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


class _Transport:
    """An upstream whose streaming calls answer from the scripted streams."""

    def __init__(self, *streams: Any) -> None:
        self._streams = list(streams)
        self.calls: list[str] = []

    async def send_streaming(
        self, provider_info: Any, url: str, body: Any, **kw: Any
    ) -> Any:
        provider_info.auth_headers()
        self.calls.append(provider_info.base_url)
        return self._streams.pop(0)

    async def send(self, provider_info: Any, url: str, body: Any, **kw: Any) -> Any:
        raise AssertionError("this test never takes the non-streaming path")

    async def close(self) -> None:
        """Nothing to close: no sockets are opened."""


def _config(
    *,
    providers: tuple[str, ...] = ("a", "b"),
    budget: int | None = 50,
    opt_in: bool = True,
) -> GatewayConfig:
    entry: dict[str, Any] = {"providers": list(providers)}
    if budget is not None:
        entry["routing"] = {"first_token_ms": budget}
    if not opt_in:
        # The switch belongs to the model entry, and master turns it on by
        # default, so only the opt-out case says anything.
        entry["failover_on_error"] = False
    config = GatewayConfig(
        {
            "providers": {
                name: {
                    "type": "chat_completions",
                    "api_key": f"sk-{name}",
                    "base_url": f"https://{name}.test",
                }
                for name in providers
            },
            "models": {"m": entry},
        }
    )
    return config


def _run_stream(config: GatewayConfig, transport: _Transport):
    selection = config.selection_context("m", "chat_completions")
    route, pinfo = config.resolve(selection)
    body = {**_REQUEST, "stream": True}

    async def _go():
        return await handle_streaming(
            route,
            pinfo,
            body,
            reported_model="m",
            selection=selection,
            transport=transport,
            metadata_store=ProviderMetadataStore(),
            config=config,
        )

    return asyncio.run(_go())


class TestTheDeadline:
    def test_budget_cancels_header_wait(self):
        class SlowHeaders(_Transport):
            cancelled = False

            async def send_streaming(self, *args: Any, **kwargs: Any) -> Any:
                try:
                    await asyncio.sleep(0.3)
                except asyncio.CancelledError:
                    self.cancelled = True
                    raise
                return await super().send_streaming(*args, **kwargs)

        transport = SlowHeaders(_ChunkStream(_CHUNK))
        response, _ = _run_stream(_config(providers=("a",), budget=40), transport)
        assert response.status_code == 504
        assert transport.cancelled

    def test_each_lane_gets_its_own_header_and_chunk_deadline(self):
        class SlowFirstHeaders(_Transport):
            cancelled = False

            async def send_streaming(self, provider_info, url, body, **kw):
                if provider_info.base_url == "https://a.test":
                    self.calls.append(provider_info.base_url)
                    try:
                        await asyncio.sleep(1)
                    except asyncio.CancelledError:
                        self.cancelled = True
                        raise
                return await super().send_streaming(provider_info, url, body, **kw)

        transport = SlowFirstHeaders(_ChunkStream(_CHUNK))
        response, profile = _run_stream(_config(budget=40), transport)
        assert isinstance(response, StreamingResponse)
        assert transport.cancelled
        assert transport.calls == ["https://a.test", "https://b.test"]
        assert profile["failover"]["reason"] == "no first token within 40 ms"

    @pytest.mark.asyncio
    async def test_http_header_deadline_releases_the_upstream_socket(self):
        from llm_rosetta_gateway.transport.http.transport import HttpTransport

        disconnected = asyncio.Event()
        request_seen = asyncio.Event()

        async def upstream(reader, writer):
            try:
                await reader.readuntil(b"\r\n\r\n")
                request_seen.set()
                await reader.read()
                disconnected.set()
            finally:
                writer.close()
                await writer.wait_closed()

        server = await asyncio.start_server(upstream, "127.0.0.1", 0)
        transport = HttpTransport()
        async with server:
            config = _config(providers=("a",), budget=100)
            config.providers[
                "a"
            ].base_url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            selection = config.selection_context("m", "chat_completions")
            route, provider = config.resolve(selection)
            try:
                response, _ = await asyncio.wait_for(
                    handle_streaming(
                        route,
                        provider,
                        {**_REQUEST, "stream": True},
                        selection=selection,
                        config=config,
                        transport=transport,
                    ),
                    timeout=2,
                )
                assert response.status_code == 504
                assert request_seen.is_set()
                await asyncio.wait_for(disconnected.wait(), timeout=1)
            finally:
                await transport.close()

    @pytest.mark.asyncio
    async def test_incomplete_http_body_is_a_transport_failure(self):
        from llm_rosetta_gateway.transport import UpstreamConnectionError
        from llm_rosetta_gateway.transport.http.transport import HttpTransport

        async def upstream(reader, writer):
            await reader.readuntil(b"\r\n\r\n")
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 50\r\n\r\npartial")
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        server = await asyncio.start_server(upstream, "127.0.0.1", 0)
        transport = HttpTransport()
        async with server:
            config = _config(providers=("a",))
            url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            try:
                stream = await transport.send_streaming(config.providers["a"], url, {})
                async with stream:
                    with pytest.raises(UpstreamConnectionError):
                        await anext(aiter(stream))
            finally:
                await transport.close()

    @pytest.mark.parametrize("budget", [None, 50])
    def test_first_read_reset_closes_and_retries(self, budget):
        class ResetStream(_StalledStream):
            async def __anext__(self) -> Any:
                raise ConnectionResetError("reset before first chunk")

        failed = ResetStream()
        transport = _Transport(failed, _ChunkStream(_CHUNK))
        response, profile = _run_stream(_config(budget=budget), transport)
        assert isinstance(response, StreamingResponse)
        assert transport.calls == ["https://a.test", "https://b.test"]
        assert failed.closed
        assert profile["failover"]["to"] == "b"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failover", [False, True])
    async def test_first_mcp_stream_step_has_the_sse_deadline(
        self, monkeypatch, failover
    ):
        from _mcp_world import _body, _World, install

        install(monkeypatch, _World([]))
        config = _config(budget=40, opt_in=failover)
        for provider in config.providers.values():
            provider.stream_required = True
        transport = _Transport(_StalledStream(), _ChunkStream(_CHUNK))
        selection = config.selection_context("m", "open_responses")
        route, provider = config.resolve(selection)
        response, profile = await asyncio.wait_for(
            handle_streaming(
                route,
                provider,
                _body(stream=True),
                selection=selection,
                config=config,
                transport=transport,
            ),
            timeout=1,
        )
        if failover:
            assert isinstance(response, StreamingResponse)
            assert "hi" in str([part async for part in response._generator])
            assert profile["failover"]["reason"] == "no first token within 40 ms"
        else:
            assert response.status_code == 504
            assert profile["first_token_timeout_ms"] == 40

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mcp", [False, True], ids=["plain", "mcp"])
    @pytest.mark.parametrize("slow_b", [False, True], ids=["fresh-budget", "timeout"])
    async def test_reset_then_header_wait_gets_a_new_deadline(
        self, monkeypatch, mcp, slow_b
    ):
        from _mcp_world import _body, _World, install
        from llm_rosetta_gateway.quota.state import QUOTA_STATE

        install(monkeypatch, _World([]))
        config = _config(budget=100)
        for provider in config.providers.values():
            provider.stream_required = True

        class ResetThenWait(_Transport):
            async def send_streaming(self, provider_info, url, body, **kw):
                provider_info.auth_headers()
                self.calls.append(provider_info.base_url)
                if provider_info.base_url == "https://a.test":
                    await asyncio.sleep(0.06)
                    raise ConnectionResetError("reset before headers")
                await asyncio.sleep(0.25 if slow_b else 0.06)
                return _ChunkStream(_CHUNK)

        transport = ResetThenWait()
        selection = config.selection_context("m", "open_responses")
        route, provider = config.resolve(selection)
        body = (
            _body(stream=True) if mcp else {"model": "m", "input": "hi", "stream": True}
        )
        response, profile = await handle_streaming(
            route,
            provider,
            body,
            selection=selection,
            config=config,
            transport=transport,
        )
        assert transport.calls == ["https://a.test", "https://b.test"]
        reset = QUOTA_STATE.rate_limits.upstream_record("a", "m")
        assert reset is not None and reset.refusals == 1
        assert profile["failover"]["to"] == "b"
        assert "reset before headers" in profile["failover"]["reason"]
        if slow_b:
            assert not isinstance(response, StreamingResponse)
            assert response.status_code == 504
            assert (
                "'b' sent no first token within 100 ms"
                in json.loads(response.body)["error"]["message"]
            )
            assert profile["failover"]["profile"]["first_token_timeout_ms"] == 100
        else:
            assert isinstance(response, StreamingResponse)
            assert "hi" in str([part async for part in response._generator])

    @pytest.mark.asyncio
    async def test_retry_deadline_stops_after_initial_mcp_step(self, monkeypatch):
        from _mcp_world import _body, _World, install

        world = install(monkeypatch, _World([]))
        config = _config(budget=40)
        for provider in config.providers.values():
            provider.stream_required = True
        call_chunk = {
            **_CHUNK,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "type": "function",
                                "id": "c1",
                                "function": {"name": "ask", "arguments": "{}"},
                            }
                        ]
                    },
                }
            ],
        }

        class RetryThenTool(_Transport):
            async def send_streaming(self, provider_info, url, body, **kw):
                provider_info.auth_headers()
                self.calls.append(provider_info.base_url)
                if len(self.calls) == 1:
                    raise ConnectionResetError("reset")
                if len(self.calls) == 2:
                    return _ChunkStream(call_chunk)
                await asyncio.sleep(0.12)
                return _ChunkStream(_CHUNK)

        transport = RetryThenTool()
        selection = config.selection_context("m", "open_responses")
        route, provider = config.resolve(selection)
        response, _ = await handle_streaming(
            route,
            provider,
            _body(stream=True),
            selection=selection,
            config=config,
            transport=transport,
        )
        assert isinstance(response, StreamingResponse)
        assert "hi" in str([part async for part in response._generator])
        assert world.mcp_calls == [("ask", {})]
        assert transport.calls == ["https://a.test", "https://b.test", "https://b.test"]

    @pytest.mark.asyncio
    async def test_json_mcp_step_has_no_first_event_deadline(self, monkeypatch):
        from _mcp_world import _body, _World, install
        from llm_rosetta_gateway.proxy import handle_non_streaming

        install(monkeypatch, _World([]))
        config = _config(providers=("a",), budget=40)
        config.providers["a"].stream_required = True
        selection = config.selection_context("m", "open_responses")
        route, provider = config.resolve(selection)

        class SlowStart(_Transport):
            async def send_streaming(self, *args, **kwargs):
                await asyncio.sleep(0.12)
                return await super().send_streaming(*args, **kwargs)

        response, profile = await handle_non_streaming(
            route,
            provider,
            _body(stream=False),
            selection=selection,
            config=config,
            transport=SlowStart(_ChunkStream(_CHUNK)),
        )
        assert response.status_code == 200
        assert b"hi" in bytes(response.body)
        assert "first_token_timeout_ms" not in profile

    @pytest.mark.asyncio
    async def test_client_cancellation_while_waiting_never_retries(self):
        entered = asyncio.Event()

        class Waiting(_StalledStream):
            async def __anext__(self):
                entered.set()
                return await super().__anext__()

        stream = Waiting()
        transport = _Transport(stream)
        config = _config(budget=None)
        selection = config.selection_context("m", "chat_completions")
        route, provider = config.resolve(selection)
        task = asyncio.create_task(
            handle_streaming(
                route,
                provider,
                {**_REQUEST, "stream": True},
                selection=selection,
                config=config,
                transport=transport,
            )
        )
        await asyncio.wait_for(entered.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stream.closed
        assert transport.calls == ["https://a.test"]

    @pytest.mark.asyncio
    async def test_slow_cleanup_does_not_hold_the_next_lane(self):
        release = asyncio.Event()
        closed = asyncio.Event()

        class SlowClose(_StalledStream):
            async def close(self):
                await release.wait()
                closed.set()

        config = _config(budget=40)
        selection = config.selection_context("m", "chat_completions")
        route, provider = config.resolve(selection)
        try:
            response, profile = await asyncio.wait_for(
                handle_streaming(
                    route,
                    provider,
                    {**_REQUEST, "stream": True},
                    selection=selection,
                    config=config,
                    transport=_Transport(SlowClose(), _ChunkStream(_CHUNK)),
                ),
                timeout=0.8,
            )
            assert profile["failover"]["to"] == "b"
            assert isinstance(response, StreamingResponse)
            assert "hi" in str([part async for part in response._generator])
        finally:
            release.set()
        await asyncio.wait_for(closed.wait(), timeout=1)

    @pytest.mark.asyncio
    async def test_stream_duration_includes_the_prefetched_event(self):
        from unittest.mock import AsyncMock

        class SlowFirst(_ChunkStream):
            async def __anext__(self):
                if self._chunks:
                    await asyncio.sleep(0.1)
                return await super().__anext__()

        config = _config(budget=None)
        selection = config.selection_context("m", "chat_completions")
        route, provider = config.resolve(selection)
        log = AsyncMock()
        response, _ = await handle_streaming(
            route,
            provider,
            {**_REQUEST, "stream": True},
            selection=selection,
            config=config,
            transport=_Transport(SlowFirst(_CHUNK)),
            entry_id="test",
            request_log=log,
        )
        assert isinstance(response, StreamingResponse)
        assert "hi" in str([part async for part in response._generator])
        profile = log.finalize_stream.await_args.kwargs["profile"]
        assert profile["stream_duration_ms"] >= profile["stream_ttfb_ms"] >= 90

    def test_a_stalled_lane_answers_504(self):
        """No other lane: the client gets the deadline, not a dead stream."""
        config = _config(providers=("a",))
        transport = _Transport(_StalledStream())

        response, profile = _run_stream(config, transport)

        assert response.status_code == 504
        error = json.loads(response.body)["error"]
        assert "no first token within 50 ms" in error["message"]
        assert "'a'" in error["message"]
        assert profile["first_token_timeout_ms"] == 50

    def test_the_stalled_stream_is_closed(self):
        config = _config(providers=("a",))
        stalled = _StalledStream()

        _run_stream(config, _Transport(stalled))

        assert stalled.closed is True

    def test_a_failed_close_does_not_replace_the_504(self):
        """The socket that went quiet is the one likely to refuse a close."""
        config = _config(providers=("a",))

        response, profile = _run_stream(
            config, _Transport(_StalledStreamThatFailsToClose())
        )

        assert response.status_code == 504
        assert profile["first_token_timeout_ms"] == 50

    def test_the_deadline_budget_is_bounded_to_three_attempts(self):
        """The deadline is a content-level refusal, so it earns the same steps.

        Every provider here has one lane, which is the shape where counting
        kinds instead of steps would walk the whole route.
        """
        config = _config(providers=("a", "b", "c", "d"))
        transport = _Transport(
            _StalledStream(),
            _StalledStream(),
            _StalledStream(),
            _ChunkStream(_CHUNK),
        )

        response, _profile = _run_stream(config, transport)

        assert response.status_code == 504
        assert transport.calls == [
            "https://a.test",
            "https://b.test",
            "https://c.test",
        ]

    def test_the_second_lane_serves_when_the_first_stalls(self):
        config = _config()
        transport = _Transport(_StalledStream(), _ChunkStream(_CHUNK))

        response, profile = _run_stream(config, transport)

        assert isinstance(response, StreamingResponse)
        assert transport.calls == ["https://a.test", "https://b.test"]
        assert profile["failover"]["from"] == "a"
        assert profile["failover"]["to"] == "b"
        # A lane that went quiet is a content-level failure: the credential
        # is fine, so the exclusion it earns is the lane's, not the key's.
        assert profile["failover"]["scope"] == "lane"
        assert profile["failover"]["reason"] == "no first token within 50 ms"

    def test_a_model_with_failover_off_keeps_the_504(self):
        config = _config(opt_in=False)
        transport = _Transport(_StalledStream(), _ChunkStream(_CHUNK))

        response, profile = _run_stream(config, transport)

        assert response.status_code == 504
        assert transport.calls == ["https://a.test"]
        assert "failover" not in profile

    def test_reset_without_failover_or_deadline_refuses_the_lane(self):
        from llm_rosetta_gateway.routing.eligibility import lane_eligibility

        class ResetStream(_StalledStream):
            async def __anext__(self) -> Any:
                raise ConnectionResetError("reset before first chunk")

        config = _config(budget=None, opt_in=False)
        failed = ResetStream()
        transport = _Transport(failed)
        response, profile = _run_stream(config, transport)

        assert response.status_code == 502
        assert transport.calls == ["https://a.test"]
        assert failed.closed
        assert lane_eligibility(config.providers["a"], "a", lane="m").sunk
        assert "failover" not in profile

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [True, False], ids=["sse", "buffered"])
    @pytest.mark.parametrize(
        "failure", ["error_body", "header_reset", "partial_event", "invalid_gzip"]
    )
    async def test_http_failure_at_client_commit_boundary(self, streaming, failure):
        from llm_rosetta_gateway.proxy import handle_non_streaming
        from llm_rosetta_gateway.routing.eligibility import lane_eligibility
        from llm_rosetta_gateway.transport import UpstreamConnectionError
        from llm_rosetta_gateway.transport.http.transport import HttpTransport

        paths = []

        async def upstream(reader, writer):
            headers = await reader.readuntil(b"\r\n\r\n")
            path = headers.split(b" ")[1]
            paths.append(path)
            if path.startswith(b"/a/") and failure == "header_reset":
                sock = writer.get_extra_info("socket")
                sock.setsockopt(
                    socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
                )
                writer.transport.abort()
                return
            if path.startswith(b"/a/") and failure == "partial_event":
                chunk = (
                    b"data: "
                    + json.dumps(_CHUNK).replace('"hi"', '"partial-A"').encode()
                    + b"\n\n"
                )
                reply = (
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
                    + f"{len(chunk):x}\r\n".encode()
                    + chunk
                    + b"\r\n"
                )
                # The upstream disconnects while sending the next HTTP chunk.
                reply += b"30\r\ndata:"
            elif path.startswith(b"/a/") and failure == "invalid_gzip":
                reply = b"HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nContent-Length: 3\r\n\r\nbad"
            elif path.startswith(b"/a/"):
                reply = b"HTTP/1.1 503 Unavailable\r\nContent-Length: 50\r\n\r\npartial"
            else:
                body = b"data: " + json.dumps(_CHUNK).encode() + b"\n\ndata: [DONE]\n\n"
                reply = (
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                    + body
                )
            writer.write(reply)
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        server = await asyncio.start_server(upstream, "127.0.0.1", 0)
        transport = HttpTransport()
        async with server:
            config = _config(budget=None if failure == "partial_event" else 1000)
            for name, provider in config.providers.items():
                provider.base_url = (
                    f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/{name}"
                )
                provider.stream_required = True
            selection = config.selection_context("m", "chat_completions")
            route, provider = config.resolve(selection)
            handle = handle_streaming if streaming else handle_non_streaming
            try:
                response, profile = await handle(
                    route,
                    provider,
                    {**_REQUEST, "stream": streaming},
                    selection=selection,
                    config=config,
                    transport=transport,
                )
                assert response.status_code == 200
                if streaming:
                    assert isinstance(response, StreamingResponse)
                    if failure == "partial_event":
                        chunks = []
                        with pytest.raises(UpstreamConnectionError):
                            async for chunk in response._generator:
                                chunks.append(chunk)
                        assert "partial-A" in str(chunks)
                        assert [path.split(b"/")[1] for path in paths] == [b"a"]
                        assert "failover" not in profile
                        return
                    chunks = [chunk async for chunk in response._generator]
                    assert "hi" in str(chunks)
                else:
                    assert not isinstance(response, StreamingResponse)
                    assert (
                        json.loads(response.body)["choices"][0]["message"]["content"]
                        == "hi"
                    )
                assert [path.split(b"/")[1] for path in paths] == [b"a", b"b"]
                assert profile["failover"]["scope"] == "lane"
                assert lane_eligibility(config.providers["a"], "a", lane="m").sunk
            finally:
                await transport.close()


class TestThePrefetchedChunk:
    def test_the_first_chunk_reaches_the_client(self):
        """The deadline consumes the first chunk; the stream must replay it."""
        config = _config(providers=("a",))
        transport = _Transport(_ChunkStream(_CHUNK))

        response, _profile = _run_stream(config, transport)

        async def _drain() -> str:
            parts: list[str] = []
            async for chunk in response._generator:  # noqa: SLF001 - the only reader
                parts.append(chunk if isinstance(chunk, str) else chunk.decode())
            return "".join(parts)

        body = asyncio.run(_drain())

        assert "hi" in body

    def test_an_empty_stream_is_not_a_missed_deadline(self):
        """The upstream closed without an event: an empty stream, not a 504."""
        config = _config(providers=("a",))

        response, profile = _run_stream(config, _Transport(_ChunkStream()))

        assert isinstance(response, StreamingResponse)
        assert "first_token_timeout_ms" not in profile


@pytest.fixture(autouse=True)
def _clean_quota_state():
    """The quota state is process-wide; a failure here must not leak."""
    from llm_rosetta_gateway.quota.state import QUOTA_STATE

    QUOTA_STATE.clear()
    yield
    QUOTA_STATE.clear()
