"""The ``/v1/responses/compact`` route.

Compaction has no neutral form: the request is a Responses request and the
answer carries an opaque ``compaction`` item only its upstream can read.  The
route therefore relays both verbatim, and refuses outright when the resolved
target is not a Responses upstream.  Both halves are pinned here, including
the endpoint it is sent to.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from llm_rosetta_gateway.app.routes_compact import handle_responses_compact
from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.quota.state import QUOTA_STATE
from llm_rosetta_gateway.transport._base import (
    UpstreamConnectionError,
    UpstreamResponse,
    UpstreamTimeoutError,
)

COMPACTION_BODY: dict[str, Any] = {
    "model": "gpt-5-nano",
    "input": [
        {"type": "message", "role": "user", "content": "we agreed on Tuesday"},
        {"type": "message", "role": "assistant", "content": "understood"},
    ],
}

COMPACTED: dict[str, Any] = {
    "id": "resp_1",
    "object": "response.compaction",
    "created_at": 1,
    "output": [
        {
            "id": "cmp_1",
            "type": "compaction",
            "encrypted_content": "gAAAA-opaque",
        }
    ],
    "usage": {"input_tokens": 11, "output_tokens": 3, "total_tokens": 14},
}


def _config(
    target_format: str = "open_responses",
    upstream_model: str | None = None,
    *,
    breaker: int | None = None,
) -> GatewayConfig:
    model_entry: dict[str, Any] = {"provider": "p", "type": target_format}
    if upstream_model:
        model_entry["upstream_model"] = upstream_model
    raw: dict[str, Any] = {
        "providers": {
            "p": {
                "api_key": "k",
                "base_url": "https://api.example.com/v1",
                "type": target_format,
            }
        },
        "models": {"gpt-5-nano": model_entry},
    }
    if breaker is not None:
        raw["server"] = {
            "circuit_breaker": {
                "enabled": True,
                "error_threshold": breaker,
                "cooldown_seconds": 60.0,
            }
        }
    return GatewayConfig(raw)


def _request(body: dict[str, Any], transport: Any) -> MagicMock:
    request = MagicMock()
    request.json.return_value = body
    request.headers = {}
    request.app.metrics = None
    request.app.request_log = None
    # A bare handler call has no ops context, so it records nothing (the
    # lifecycle tests below cover the ledger).
    request.app.ops_ctx = None
    request.app.transport = transport
    return request


def _transport(response: UpstreamResponse) -> MagicMock:
    transport = MagicMock()
    transport.send = AsyncMock(return_value=response)
    return transport


def _sent(transport: MagicMock) -> tuple[Any, str, dict[str, Any]]:
    args, kwargs = transport.send.call_args
    return args[0], args[1], args[2]


def _error_body(response: Any) -> dict[str, Any]:
    """The ``error`` object of a JSON refusal body."""
    return json.loads(response.body)["error"]


class TestPassThrough:
    def test_the_answer_is_relayed_unchanged(self):
        raw = json.dumps(COMPACTED).encode()
        transport = _transport(
            UpstreamResponse(status_code=200, body=COMPACTED, raw_content=raw)
        )

        response = asyncio.run(
            handle_responses_compact(_request(COMPACTION_BODY, transport), _config())
        )

        assert response.status_code == 200
        assert response.body == raw
        assert response.headers["x-rosetta-conversion"] == "passthrough"

    def test_a_parsed_body_without_raw_bytes_is_still_relayed(self):
        """The one helper serves a lane that hands back only the parsed body."""
        transport = _transport(
            UpstreamResponse(status_code=200, body=COMPACTED, raw_content=b"")
        )

        response = asyncio.run(
            handle_responses_compact(_request(COMPACTION_BODY, transport), _config())
        )

        assert response.status_code == 200
        assert json.loads(response.body) == COMPACTED
        assert response.headers["Content-Type"] == "application/json"
        assert response.headers["x-rosetta-conversion"] == "passthrough"

    def test_it_is_sent_to_the_compact_sibling_of_the_responses_endpoint(self):
        transport = _transport(
            UpstreamResponse(status_code=200, body=COMPACTED, raw_content=b"{}")
        )

        asyncio.run(
            handle_responses_compact(_request(COMPACTION_BODY, transport), _config())
        )

        _, url, _ = _sent(transport)
        assert url == "https://api.example.com/v1/responses/compact"

    def test_the_body_is_forwarded_verbatim(self):
        transport = _transport(
            UpstreamResponse(status_code=200, body=COMPACTED, raw_content=b"{}")
        )

        asyncio.run(
            handle_responses_compact(_request(COMPACTION_BODY, transport), _config())
        )

        _, _, body = _sent(transport)
        assert body == COMPACTION_BODY

    def test_the_upstream_model_alias_replaces_the_client_name(self):
        transport = _transport(
            UpstreamResponse(status_code=200, body=COMPACTED, raw_content=b"{}")
        )

        asyncio.run(
            handle_responses_compact(
                _request(COMPACTION_BODY, transport),
                _config(upstream_model="gpt-5-nano-2025-08-07"),
            )
        )

        _, _, body = _sent(transport)
        assert body["model"] == "gpt-5-nano-2025-08-07"
        assert body["input"] == COMPACTION_BODY["input"]

    def test_a_non_json_error_body_is_not_relabelled_as_json(self):
        """The transport keeps no headers, so the relay infers the type."""
        transport = _transport(
            UpstreamResponse(
                status_code=502,
                body=None,
                raw_content=b"<html>bad gateway</html>",
            )
        )

        response = asyncio.run(
            handle_responses_compact(_request(COMPACTION_BODY, transport), _config())
        )

        assert response.status_code == 502
        assert response.headers["Content-Type"].startswith("text/plain")

    def test_an_upstream_error_is_relayed_with_its_status(self):
        error = {"error": {"message": "nope", "type": "invalid_request_error"}}
        transport = _transport(
            UpstreamResponse(
                status_code=400,
                body=error,
                raw_content=json.dumps(error).encode(),
            )
        )

        response = asyncio.run(
            handle_responses_compact(_request(COMPACTION_BODY, transport), _config())
        )

        assert response.status_code == 400
        assert json.loads(response.body) == error


class TestRefusals:
    def test_a_target_that_is_not_a_responses_upstream_gets_501(self):
        transport = _transport(
            UpstreamResponse(status_code=200, body={}, raw_content=b"{}")
        )

        response = asyncio.run(
            handle_responses_compact(
                _request(COMPACTION_BODY, transport), _config("chat_completions")
            )
        )

        assert response.status_code == 501
        assert "open_responses" in _error_body(response)["message"]
        transport.send.assert_not_called()

    def test_a_missing_model_is_rejected_before_any_upstream_call(self):
        transport = _transport(
            UpstreamResponse(status_code=200, body={}, raw_content=b"{}")
        )
        body = {k: v for k, v in COMPACTION_BODY.items() if k != "model"}

        response = asyncio.run(
            handle_responses_compact(_request(body, transport), _config())
        )

        assert response.status_code == 400
        assert "model" in _error_body(response)["message"]
        transport.send.assert_not_called()

    def test_an_unknown_model_is_a_404(self):
        transport = _transport(
            UpstreamResponse(status_code=200, body={}, raw_content=b"{}")
        )

        response = asyncio.run(
            handle_responses_compact(
                _request({**COMPACTION_BODY, "model": "nope"}, transport), _config()
            )
        )

        assert response.status_code == 404
        transport.send.assert_not_called()


class TestRefusalEnvelope:
    """Every refusal this route answers itself is the shared dialect body.

    The compact route speaks ``open_responses``, so its envelope is the same
    OpenAI shape a chat route emits: ``type`` from the status class, ``code``
    only when the answer names one, and no ``param`` key.
    """

    def _refuse(self, body: dict[str, Any], config: Any | None = None) -> Any:
        transport = _transport(
            UpstreamResponse(status_code=200, body={}, raw_content=b"{}")
        )
        return asyncio.run(
            handle_responses_compact(_request(body, transport), config or _config())
        )

    def test_the_404_is_the_chat_routes_404(self):
        """The same unknown model, the same bytes, whichever route answers."""
        from llm_rosetta_gateway.app.routes_llm import _unknown_model_response

        compact = self._refuse({**COMPACTION_BODY, "model": "nope"})
        chat = _unknown_model_response(_config(), "open_responses", "nope", "rid")

        assert compact.status_code == chat.status_code
        assert compact.body == chat.body
        assert set(dict(compact.headers)) == set(dict(chat.headers))

    def test_the_404_names_the_code_where_the_chat_route_does(self):
        body = _error_body(self._refuse({**COMPACTION_BODY, "model": "nope"}))

        assert body["type"] == "invalid_request_error"
        assert body["code"] == "model_not_found"
        assert "param" not in body

    def test_the_400_is_an_invalid_request_error(self):
        body = {k: v for k, v in COMPACTION_BODY.items() if k != "model"}

        refusal = _error_body(self._refuse(body))

        assert refusal["type"] == "invalid_request_error"
        assert refusal["code"] is None

    def test_the_403_is_an_invalid_request_error_not_a_permission_token(self):
        from llm_rosetta_gateway.keystore import KeyContext
        from llm_rosetta_gateway.middleware.auth import api_key_context_var

        key = KeyContext(
            label="scoped",
            allowed_models=frozenset({"another-model"}),
            key_hash="h",
        )

        token = api_key_context_var.set(key)
        try:
            refusal = _error_body(self._refuse(COMPACTION_BODY))
        finally:
            api_key_context_var.reset(token)

        assert refusal["type"] == "invalid_request_error"
        assert refusal["code"] is None
        assert refusal["message"] == (
            "This API key is not allowed to use model 'gpt-5-nano'"
        )

    def test_the_501_is_a_server_error(self):
        refusal = _error_body(
            self._refuse(COMPACTION_BODY, _config("chat_completions"))
        )

        assert refusal["type"] == "server_error"
        assert refusal["code"] is None

    def test_a_transport_failure_is_an_upstream_api_error(self):
        transport = MagicMock()
        transport.send = AsyncMock(side_effect=UpstreamConnectionError("refused"))

        response = asyncio.run(
            handle_responses_compact(_request(COMPACTION_BODY, transport), _config())
        )

        refusal = _error_body(response)
        assert refusal["type"] == "api_error"
        assert refusal["code"] is None

    def test_a_timeout_is_an_upstream_api_error(self):
        transport = MagicMock()
        transport.send = AsyncMock(side_effect=UpstreamTimeoutError("slow"))

        response = asyncio.run(
            handle_responses_compact(_request(COMPACTION_BODY, transport), _config())
        )

        assert response.status_code == 504
        refusal = _error_body(response)
        assert refusal["type"] == "api_error"
        assert refusal["code"] is None


class TestTheLedger:
    def test_the_compaction_counters_are_recorded(self, monkeypatch):
        recorded: list[dict[str, Any]] = []

        async def _capture(_request_, **kwargs):
            recorded.append(kwargs)

        monkeypatch.setattr(
            "llm_rosetta_gateway.app.routes_compact.finish_typed", _capture
        )
        transport = _transport(
            UpstreamResponse(status_code=200, body=COMPACTED, raw_content=b"{}")
        )

        asyncio.run(
            handle_responses_compact(_request(COMPACTION_BODY, transport), _config())
        )

        assert recorded[0]["usage"] == {
            "prompt_tokens": 11,
            "completion_tokens": 3,
            "total_tokens": 14,
        }
        assert recorded[0]["model_type"] == "llm"
        assert recorded[0]["status_code"] == 200

    def test_a_cached_and_reasoning_answer_keeps_its_breakdown(self, monkeypatch):
        recorded: list[dict[str, Any]] = []

        async def _capture(_request_, **kwargs):
            recorded.append(kwargs)

        monkeypatch.setattr(
            "llm_rosetta_gateway.app.routes_compact.finish_typed", _capture
        )
        answer = {
            **COMPACTED,
            "usage": {
                "input_tokens": 11,
                "output_tokens": 3,
                "total_tokens": 14,
                "input_tokens_details": {"cached_tokens": 7},
                "output_tokens_details": {"reasoning_tokens": 2},
            },
        }
        transport = _transport(
            UpstreamResponse(status_code=200, body=answer, raw_content=b"{}")
        )

        asyncio.run(
            handle_responses_compact(_request(COMPACTION_BODY, transport), _config())
        )

        assert recorded[0]["usage"] == {
            "prompt_tokens": 11,
            "completion_tokens": 3,
            "total_tokens": 14,
            "cache_read_tokens": 7,
            "reasoning_tokens": 2,
        }


class TestThroughTheLifecycle:
    """The route as the router runs it: lifecycle, breaker and ledger.

    A unit call cannot see the breaker, and the breaker is where a gateway-side
    refusal can be mistaken for a provider failure.
    """

    def _lifecycle_request(
        self, body: dict[str, Any], transport: Any, config: Any
    ) -> MagicMock:
        request = _request(body, transport)
        request.app.gateway_config = config
        request.app.persistence = None
        request.app.profiler_state = None
        request.app.ops_ctx = None
        return request

    def test_a_501_is_not_charged_to_the_provider(self, monkeypatch):
        from llm_rosetta_gateway.app.routes_compact import route_responses_compact
        from llm_rosetta_gateway.middleware.circuit_breaker import CircuitState

        config = _config("chat_completions", breaker=2)
        transport = _transport(
            UpstreamResponse(status_code=200, body={}, raw_content=b"{}")
        )
        request = self._lifecycle_request(COMPACTION_BODY, transport, config)

        for _ in range(3):
            response = asyncio.run(route_responses_compact(request))
            assert response.status_code == 501

        assert transport.send.await_count == 0
        breaker = config.circuit_breaker_registry.get_or_create("p")
        assert breaker.state == CircuitState.CLOSED

    def test_the_501_row_names_the_lane_too(self, monkeypatch, tmp_path):
        """The format refusal is answered before the shared flow ever runs.

        Its own note is the only place that path records the lane, so a row
        for it would otherwise name the provider and nothing else.
        """
        from llm_rosetta_gateway.app.routes_compact import route_responses_compact
        from llm_rosetta_gateway.observability import PersistenceManager, RequestLog
        from llm_rosetta_gateway.ops import OpsContext

        config = _config("chat_completions", upstream_model="upstream-compact")
        transport = _transport(
            UpstreamResponse(status_code=200, body={}, raw_content=b"{}")
        )

        async def scenario() -> dict[str, Any]:
            pm = await PersistenceManager.create(str(tmp_path / "gateway.db"))
            request_log = RequestLog(persistence=pm)
            request = self._lifecycle_request(COMPACTION_BODY, transport, config)
            request.app.persistence = pm
            request.app.ops_ctx = OpsContext(request_log=request_log, persistence=pm)
            request.app.request_log = request_log

            response = await route_responses_compact(request)
            assert response.status_code == 501
            rows, _total = await pm.query_log_entries(limit=5)
            await pm.close()
            return rows[0]

        row = asyncio.run(scenario())

        assert transport.send.await_count == 0
        assert (
            row["status_code"],
            row["target_provider_name"],
            row["upstream_model"],
        ) == (
            501,
            "p",
            "upstream-compact",
        )

    def test_the_lane_is_named_on_both_the_served_and_the_rejected_path(
        self, monkeypatch, tmp_path
    ):
        """The lane is noted before the breaker, so an early 503 carries it.

        The row is the acceptance surface, so this reads it: the normal path
        used to note the lane again after the call, and that second note is
        gone — the rejection never reaches the code after the call at all.
        """
        from llm_rosetta_gateway.app.routes_compact import route_responses_compact
        from llm_rosetta_gateway.observability import PersistenceManager, RequestLog
        from llm_rosetta_gateway.ops import OpsContext

        config = _config("open_responses", upstream_model="upstream-compact", breaker=2)
        transport = _transport(
            UpstreamResponse(
                status_code=200,
                body=COMPACTED,
                raw_content=json.dumps(COMPACTED).encode(),
            )
        )
        request = self._lifecycle_request(COMPACTION_BODY, transport, config)
        request.path = "/v1/responses/compact"

        async def scenario() -> list[dict[str, Any]]:
            pm = await PersistenceManager.create(str(tmp_path / "gateway.db"))
            request_log = RequestLog(persistence=pm)
            request.app.persistence = pm
            request.app.ops_ctx = OpsContext(request_log=request_log, persistence=pm)
            request.app.request_log = request_log

            response = await route_responses_compact(request)
            assert response.status_code == 200
            served, _total = await pm.query_log_entries(limit=10)

            # Trip the breaker, then ask again: the rejection is answered
            # before the code after the call, where the served path ends up.
            breaker = config.circuit_breaker_registry.get_or_create("p")
            breaker.record_failure()
            breaker.record_failure()
            response = await route_responses_compact(request)
            assert response.status_code == 503
            rejected, _total = await pm.query_log_entries(limit=10)
            await pm.close()
            return [served[0], rejected[0]]

        served_row, rejected_row = asyncio.run(scenario())

        for row in (served_row, rejected_row):
            assert (row["target_provider_name"], row["upstream_model"]) == (
                "p",
                "upstream-compact",
            )
        assert rejected_row["status_code"] == 503

    def test_an_upstream_failure_still_counts(self, monkeypatch):
        """The breaker keeps doing its job for failures that are the provider's."""
        from llm_rosetta_gateway.app.routes_compact import route_responses_compact
        from llm_rosetta_gateway.middleware.circuit_breaker import CircuitState

        config = _config(breaker=2)
        transport = _transport(
            UpstreamResponse(status_code=500, body=None, raw_content=b"boom")
        )
        request = self._lifecycle_request(COMPACTION_BODY, transport, config)

        for _ in range(2):
            response = asyncio.run(route_responses_compact(request))
            assert response.status_code == 500

        breaker = config.circuit_breaker_registry.get_or_create("p")
        assert breaker.state == CircuitState.OPEN


class TestATransportFailureIsCounted:
    """A host that does not answer is evidence about the lane.

    The route relays the failure itself, so it has no failover to offer; what
    it must not do is answer 502 and leave the routing panel calling the
    provider available while every request pays the whole timeout.
    """

    @pytest.fixture(autouse=True)
    def _clean_quota_state(self):
        QUOTA_STATE.clear()
        yield
        QUOTA_STATE.clear()

    @staticmethod
    def _dead() -> MagicMock:
        transport = MagicMock()
        transport.send = AsyncMock(side_effect=UpstreamConnectionError("refused"))
        return transport

    def test_the_lane_is_sunk(self):
        transport = self._dead()

        response = asyncio.run(
            handle_responses_compact(_request(COMPACTION_BODY, transport), _config())
        )

        assert response.status_code == 502
        assert QUOTA_STATE.rate_limits.upstream_sunk("p", "gpt-5-nano")

    def test_a_served_request_clears_the_record(self):
        asyncio.run(
            handle_responses_compact(_request(COMPACTION_BODY, self._dead()), _config())
        )
        assert QUOTA_STATE.rate_limits.upstream_sunk("p", "gpt-5-nano")

        served = _transport(
            UpstreamResponse(
                status_code=200,
                body=COMPACTED,
                raw_content=json.dumps(COMPACTED).encode(),
            )
        )
        response = asyncio.run(
            handle_responses_compact(_request(COMPACTION_BODY, served), _config())
        )

        assert response.status_code == 200
        assert not QUOTA_STATE.rate_limits.upstream_sunk("p", "gpt-5-nano")
