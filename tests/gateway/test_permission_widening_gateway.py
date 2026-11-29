"""The gateway refuses a request that would lose a restriction (#1862).

A request whose ``allowed_tools`` cannot be stated on the upstream wire used to
be forwarded with a warning; it now gets a 400 and an error dump, unless the
provider sets ``allow_permission_widening``.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from llm_rosetta.contracts.routing import ResolvedRoute
from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.observability.persistence import PersistenceManager
from llm_rosetta_gateway.proxy import ProviderMetadataStore, handle_non_streaming
from llm_rosetta_gateway.routing import SelectionContext
from llm_rosetta_gateway.transport._base import UpstreamResponse

# A Responses client; the upstream is Anthropic Messages, which has no list.
BODY: dict[str, Any] = {
    "model": "test-model",
    "input": [{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
    "tools": [
        {"type": "function", "name": n, "parameters": {"type": "object"}}
        for n in ("get_weather", "get_time")
    ],
    "tool_choice": {
        "type": "allowed_tools",
        "mode": "auto",
        "tools": [{"type": "function", "name": "get_weather"}],
    },
}

OK_RESPONSE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "m",
    "content": [{"type": "text", "text": "hello"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


def _route(**overrides: Any) -> ResolvedRoute:
    return ResolvedRoute(
        source_provider="open_responses",
        target_provider="messages",
        provider_name="test-provider",
        upstream_model="test-model",
        **overrides,
    )


def _provider_info() -> MagicMock:
    info = MagicMock()
    info.upstream_url.return_value = "https://api.example.com/v1/messages"
    info.auth_headers.return_value = {"x-api-key": "sk-secret-credential"}
    info.proxy_url = None
    return info


def _transport(sent: list[dict[str, Any]]) -> MagicMock:
    async def send(provider_info, url, body, *, extra_headers=None):
        sent.append(body)
        return UpstreamResponse(
            status_code=200,
            body=OK_RESPONSE,
            raw_content=json.dumps(OK_RESPONSE).encode(),
        )

    transport = MagicMock()
    transport.send = AsyncMock(side_effect=send)
    return transport


async def _run(route: ResolvedRoute, tmp_path) -> tuple[Any, list[dict], list]:
    pm = await PersistenceManager.create(str(tmp_path))
    sent: list[dict[str, Any]] = []
    entry_id = "entry-1862"
    await pm._conn.execute(
        "INSERT INTO request_log "
        "(id, timestamp, model, source_provider, target_provider, "
        "is_stream, status_code, duration_ms) VALUES (?, ?, ?, ?, ?, 0, 400, 1.0)",
        (
            entry_id,
            "2026-01-01T00:00:00+00:00",
            "test-model",
            "open_responses",
            "messages",
        ),
    )
    await pm._conn.commit()
    result = await handle_non_streaming(
        route,
        _provider_info(),
        json.loads(json.dumps(BODY)),
        selection=SelectionContext("test-model", "open_responses"),
        transport=_transport(sent),
        metadata_store=ProviderMetadataStore(),
        persistence=pm,
        entry_id=entry_id,
    )
    entries, _ = await pm.query_error_dumps()
    await pm.close()
    return result, sent, entries


def test_the_client_gets_a_400_naming_the_item_and_the_key(tmp_path):
    result, sent, _ = asyncio.run(_run(_route(), tmp_path))
    response = result[0] if isinstance(result, tuple) else result
    assert response.status_code == 400
    text = bytes(response.body).decode() if hasattr(response, "body") else str(response)
    assert "allowed_tools" in text
    assert "allow_permission_widening" in text
    assert "sk-secret-credential" not in text
    assert sent == []


def test_the_refusal_is_dumped_as_a_conversion_error(tmp_path):
    _, _, entries = asyncio.run(_run(_route(), tmp_path))
    assert len(entries) == 1
    assert entries[0]["error_phase"] == "conversion"
    assert entries[0]["status_code"] == 400
    assert entries[0]["request_log_id"] == "entry-1862"


def test_an_allowing_route_forwards_the_request_upstream(tmp_path):
    result, sent, entries = asyncio.run(
        _run(_route(allow_permission_widening=True), tmp_path)
    )
    assert len(sent) == 1
    assert entries == []


class TestTheConfigKey:
    @staticmethod
    def _raw(**provider_overrides: Any) -> dict[str, Any]:
        provider = {
            "api_key": "sk-test",
            "base_url": "https://api.example.com",
            "type": "openai--chat_completions",
        }
        provider.update(provider_overrides)
        return {
            "providers": {"test": provider},
            "models": {"gpt-test": "test"},
            "server": {},
        }

    def _route(self, **overrides: Any) -> ResolvedRoute:
        cfg = GatewayConfig(self._raw(**overrides))
        route, _ = cfg.resolve(cfg.selection_context("gpt-test", "chat_completions"))
        return route

    def test_the_default_is_off(self):
        assert self._route().allow_permission_widening is False

    def test_the_provider_key_turns_it_on(self):
        assert self._route(allow_permission_widening=True).allow_permission_widening
