"""Resolving the tools of an MCP server a client declared (#1862).

The tools come from a listing the client carried back, then the cache, then a
live fetch.  A server that stays unresolved refuses the request with one error
shape: the server's name and a category.  A credential or a query keeps a
listing out of the cache.
"""

from __future__ import annotations

import asyncio
import copy
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from llm_rosetta.api import ConversionPipeline, builtin_providers_dir
from llm_rosetta.api import load_providers_from_dir
from llm_rosetta.contracts.routing import ResolvedRoute
from llm_rosetta_gateway.observability.persistence import PersistenceManager
from llm_rosetta_gateway.proxy import ProviderMetadataStore, handle_non_streaming
from llm_rosetta_gateway.proxy import mcp_resolve
from llm_rosetta_gateway.proxy.mcp_resolve import (
    McpListingCache,
    resolve_mcp_groups,
)
from llm_rosetta_gateway.routing import SelectionContext
from llm_rosetta_gateway.transport._base import UpstreamResponse
from llm_rosetta_gateway.transport.mcp_fetch import (
    BLOCKED_ADDRESS,
    FETCH_FAILED,
    TIMEOUT,
    FetchedListing,
    FetchPolicy,
    FetchRefused,
)

TOKEN = "fake-resolution-token"
URL = "https://mcp.example.com/secret-path/mcp"


class _Tool:
    """The part of the vendored ``Tool`` the resolver reads."""

    def __init__(self, name: str, read_only: bool = False) -> None:
        self.name = name
        self.read_only = read_only

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "inputSchema": {"type": "object"}}
        if self.read_only:
            out["annotations"] = {"readOnlyHint": True}
        return out


class _Fetcher:
    """A fetcher that records what it was asked and answers from a table."""

    def __init__(self, tools: list[_Tool] | None = None, ttl_s: float = 60.0) -> None:
        self.tools = tools if tools is not None else [_Tool("ask"), _Tool("read", True)]
        self.ttl_s = ttl_s
        self.calls: list[dict[str, Any]] = []
        self.error: Exception | None = None

    async def __call__(self, url: str, *, headers: Any, policy: FetchPolicy) -> Any:
        self.calls.append({"url": url, "headers": dict(headers), "policy": policy})
        if self.error is not None:
            raise self.error
        return FetchedListing(tools=self.tools, ttl_s=self.ttl_s)


def _responses(url: str = URL, **tool: Any) -> dict[str, Any]:
    return {
        "model": "m",
        "input": "hi",
        "tools": [{"type": "mcp", "server_label": "wiki", "server_url": url, **tool}],
    }


def _ir(body: dict[str, Any], source: str = "open_responses") -> dict[str, Any]:
    pipe = ConversionPipeline(source, "chat_completions", baseline=False)
    return pipe.read_request(copy.deepcopy(body))


def _resolve(
    ir: dict[str, Any], fetch: Any, cache: McpListingCache | None = None, **kw: Any
):
    return asyncio.run(
        resolve_mcp_groups(
            ir,
            policy=kw.pop("policy", FetchPolicy()),
            carries_non_url_origins=kw.pop("carries_non_url_origins", False),
            cache=cache if cache is not None else McpListingCache(),
            fetch=fetch,
        )
    )


class TestTheOrderOfSources:
    def test_a_live_fetch_is_the_last_resort(self) -> None:
        fetch = _Fetcher()
        listings = _resolve(_ir(_responses()), fetch)
        assert [t["name"] for t in listings["wiki"]] == ["ask", "read"]
        assert len(fetch.calls) == 1

    def test_the_hint_is_read_in_the_one_spelling(self) -> None:
        listings = _resolve(_ir(_responses()), _Fetcher())
        read = next(t for t in listings["wiki"] if t["name"] == "read")
        assert read["annotations"] == {"read_only": True}

    def test_a_listing_the_client_carried_back_needs_no_fetch(self) -> None:
        body = _responses()
        body["input"] = [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hi"}],
            },
            {
                "type": "mcp_list_tools",
                "id": "mcpl_1",
                "server_label": "wiki",
                "tools": [{"name": "carried", "input_schema": {"type": "object"}}],
            },
        ]
        fetch = _Fetcher()
        listings = _resolve(_ir(body), fetch)
        assert [t["name"] for t in listings["wiki"]] == ["carried"]
        assert fetch.calls == []

    def test_a_carried_listing_that_reports_an_error_is_not_used(self) -> None:
        body = _responses()
        body["input"] = [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hi"}],
            },
            {
                "type": "mcp_list_tools",
                "id": "mcpl_1",
                "server_label": "wiki",
                "tools": [],
                "error": "down",
            },
        ]
        fetch = _Fetcher()
        assert [t["name"] for t in _resolve(_ir(body), fetch)["wiki"]] == [
            "ask",
            "read",
        ]
        assert len(fetch.calls) == 1

    def test_the_cache_answers_the_second_request(self) -> None:
        cache, fetch = McpListingCache(), _Fetcher()
        _resolve(_ir(_responses()), fetch, cache)
        _resolve(_ir(_responses()), fetch, cache)
        assert len(fetch.calls) == 1

    def test_an_expired_entry_is_fetched_again(self) -> None:
        now = [0.0]
        cache = McpListingCache(clock=lambda: now[0])
        fetch = _Fetcher(ttl_s=10.0)
        _resolve(_ir(_responses()), fetch, cache)
        now[0] = 11.0
        _resolve(_ir(_responses()), fetch, cache)
        assert len(fetch.calls) == 2

    def test_a_listing_with_no_reuse_time_is_not_kept(self) -> None:
        cache, fetch = McpListingCache(), _Fetcher(ttl_s=0.0)
        _resolve(_ir(_responses()), fetch, cache)
        assert len(cache) == 0

    def test_the_request_time_fetch_is_held_to_five_seconds(self) -> None:
        fetch = _Fetcher()
        _resolve(_ir(_responses()), fetch, policy=FetchPolicy(total_timeout=15.0))
        assert fetch.calls[0]["policy"].total_timeout == 5.0


class TestWhatIsNeverCached:
    def test_a_malformed_url_is_never_a_cache_key(self) -> None:
        """A port that is not a number refused the fetch, and now the cache."""
        assert McpListingCache.key_for("https://h.example:notaport/mcp") is None
        assert McpListingCache.key_for("https://[::1/mcp") is None

    def test_a_request_with_a_credential(self) -> None:
        cache, fetch = McpListingCache(), _Fetcher()
        body = _responses(authorization=TOKEN)
        _resolve(_ir(body), fetch, cache)
        _resolve(_ir(body), fetch, cache)
        assert len(fetch.calls) == 2 and len(cache) == 0

    def test_a_header_credential_too(self) -> None:
        cache, fetch = McpListingCache(), _Fetcher()
        body = _responses(headers={"X-Key": TOKEN})
        _resolve(_ir(body), fetch, cache)
        assert len(cache) == 0

    def test_a_url_with_a_query(self) -> None:
        cache, fetch = McpListingCache(), _Fetcher()
        body = _responses(url=URL + "?key=" + TOKEN)
        _resolve(_ir(body), fetch, cache)
        _resolve(_ir(body), fetch, cache)
        assert len(fetch.calls) == 2 and len(cache) == 0

    def test_no_key_holds_a_credential_or_a_digest_of_one(self) -> None:
        cache = McpListingCache()
        _resolve(_ir(_responses()), _Fetcher(), cache)
        keys = list(cache._entries)
        assert keys == [("https", "mcp.example.com", 443, "/secret-path/mcp")]

    def test_the_credential_reaches_the_fetch_and_only_the_fetch(self) -> None:
        fetch = _Fetcher()
        _resolve(_ir(_responses(authorization=TOKEN)), fetch)
        assert fetch.calls[0]["headers"] == {"Authorization": f"Bearer {TOKEN}"}


class TestARefusalIsOneShape:
    @pytest.mark.parametrize(
        "error,category",
        [
            (FetchRefused("x", BLOCKED_ADDRESS), "blocked address"),
            (FetchRefused("x", TIMEOUT), "timeout"),
            (FetchRefused("x", FETCH_FAILED), "fetch failed"),
            (RuntimeError(f"boom {TOKEN} {URL}"), "fetch failed"),
        ],
    )
    def test_the_message_is_the_server_and_the_category(
        self, error: Exception, category: str
    ) -> None:
        from llm_rosetta.api import ConversionError

        fetch = _Fetcher()
        fetch.error = error
        with pytest.raises(ConversionError) as info:
            _resolve(_ir(_responses(authorization=TOKEN)), fetch)
        assert str(info.value) == f"MCP server 'wiki' was refused: {category}"
        assert info.value.phase == "mcp_resolution"

    def test_a_declaration_with_no_url_is_refused_on_a_target_that_cannot_take_it(
        self,
    ) -> None:
        from llm_rosetta.api import ConversionError

        body = {
            "model": "m",
            "input": "hi",
            "tools": [{"type": "mcp", "server_label": "s", "connector_id": "c1"}],
        }
        with pytest.raises(ConversionError) as info:
            _resolve(_ir(body), _Fetcher())
        assert str(info.value) == "MCP server 's' was refused: no URL"

    def test_an_openai_target_takes_it_unresolved_and_without_a_fetch(self) -> None:
        fetch = _Fetcher()
        body = {
            "model": "m",
            "input": "hi",
            "tools": [{"type": "mcp", "server_label": "s", "tunnel_id": "t1"}],
        }
        assert _resolve(_ir(body), fetch, carries_non_url_origins=True) == {}
        assert fetch.calls == []

    def test_a_request_with_no_mcp_server_costs_nothing(self) -> None:
        fetch = _Fetcher()
        body = {"model": "m", "input": "hi"}
        assert _resolve(_ir(body), fetch) == {}
        assert fetch.calls == []


# ---------------------------------------------------------------- the gateway


@pytest.fixture
def openai_shim():
    shims = load_providers_from_dir(builtin_providers_dir())
    yield
    from llm_rosetta.api import unregister_shim

    for shim in shims:
        unregister_shim(shim.name)


OK_RESPONSE = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1,
    "status": "completed",
    "model": "m",
    "output": [
        {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "hello"}],
        }
    ],
    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
}

MESSAGES_BODY: dict[str, Any] = {
    "model": "test-model",
    "max_tokens": 10,
    "messages": [{"role": "user", "content": "hi"}],
    "mcp_servers": [
        {
            "type": "url",
            "url": URL + "?k=" + TOKEN,
            "name": "ex",
            "authorization_token": TOKEN,
        }
    ],
    "tools": [
        {
            "type": "mcp_toolset",
            "mcp_server_name": "ex",
            "configs": {"danger": {"enabled": False}},
        }
    ],
}


def _route() -> ResolvedRoute:
    return ResolvedRoute(
        source_provider="messages",
        target_provider="open_responses",
        provider_name="oai",
        upstream_model="test-model",
        shim_name="openai--open_responses",
    )


async def _run(tmp_path: Any, fetch: Any) -> tuple[Any, list[dict[str, Any]], list]:
    pm = await PersistenceManager.create(str(tmp_path))
    sent: list[dict[str, Any]] = []
    await pm._conn.execute(
        "INSERT INTO request_log "
        "(id, timestamp, model, source_provider, target_provider, "
        "is_stream, status_code, duration_ms) VALUES (?, ?, ?, ?, ?, 0, 400, 1.0)",
        ("e1", "2026-01-01T00:00:00+00:00", "test-model", "messages", "open_responses"),
    )
    await pm._conn.commit()

    async def send(provider_info, url, body, *, extra_headers=None):
        sent.append(body)
        return UpstreamResponse(
            status_code=200,
            body=OK_RESPONSE,
            raw_content=json.dumps(OK_RESPONSE).encode(),
        )

    transport = MagicMock()
    transport.send = AsyncMock(side_effect=send)
    info = MagicMock()
    info.upstream_url.return_value = "https://api.example.com/v1/responses"
    info.auth_headers.return_value = {"authorization": "Bearer sk-up"}
    info.proxy_url = None
    original = mcp_resolve.fetch_tools
    mcp_resolve.fetch_tools = fetch
    try:
        result = await handle_non_streaming(
            _route(),
            info,
            json.loads(json.dumps(MESSAGES_BODY)),
            selection=SelectionContext("test-model", "messages"),
            transport=transport,
            metadata_store=ProviderMetadataStore(),
            persistence=pm,
            entry_id="e1",
        )
    finally:
        mcp_resolve.fetch_tools = original
    entries, _ = await pm.query_error_dumps()
    await pm.close()
    return result, sent, entries


def _text(result: Any) -> str:
    response = result[0] if isinstance(result, tuple) else result
    return bytes(response.body).decode()


def test_a_resolved_server_reaches_the_upstream_with_its_denial_as_an_allow_list(
    tmp_path: Any, openai_shim: None
) -> None:
    fetch = _Fetcher([_Tool("safe"), _Tool("danger"), _Tool("other")])
    result, sent, entries = asyncio.run(_run(tmp_path, fetch))
    response = result[0] if isinstance(result, tuple) else result
    assert response.status_code == 200
    (tool,) = [t for t in sent[0]["tools"] if t["type"] == "mcp"]
    assert tool["allowed_tools"] == ["safe", "other"]
    assert tool["authorization"] == TOKEN
    assert entries == []


def test_an_unresolved_server_is_a_400_that_names_the_server_and_the_cause_only(
    tmp_path: Any, openai_shim: None
) -> None:
    fetch = _Fetcher()
    fetch.error = FetchRefused("secret detail " + URL, BLOCKED_ADDRESS)
    result, sent, entries = asyncio.run(_run(tmp_path, fetch))
    response = result[0] if isinstance(result, tuple) else result
    assert response.status_code == 400
    text = _text(result)
    assert "MCP server 'ex' was refused: blocked address" in text
    for secret in (TOKEN, "secret-path", "secret detail", "mcp.example.com"):
        assert secret not in text
    assert sent == []
    assert len(entries) == 1 and entries[0]["error_phase"] == "conversion"
    assert TOKEN not in json.dumps(entries)
