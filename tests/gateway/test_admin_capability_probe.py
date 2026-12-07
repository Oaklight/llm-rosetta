"""The admin capability probe: what it asks, what it believes, what it refuses.

The probe is deliberately tri-state.  A 2xx without the expected field, an
authentication or quota failure, and a timeout are ``unknown``: none of them
says the model lacks the capability.  Only a rejection shaped like the
capability itself may narrow the entry.
"""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from typing import Any

import pytest
from _admin_app import fake_app

from llm_rosetta_gateway._vendor import httpclient
from llm_rosetta_gateway._vendor.httpclient import (
    CaseInsensitiveDict,
    Response as HttpResponse,
)
from llm_rosetta_gateway.admin.routes import testing
from llm_rosetta_gateway.app import routes_llm
from llm_rosetta_gateway.keystore import INTERNAL_LABEL, KeyContext
from llm_rosetta_gateway.routing import ModelRoute, ProviderEntry, SelectionContext
from llm_rosetta_gateway.routing.failover import reselect_after_lane_refusal


def _text_body(**extra: Any) -> dict[str, Any]:
    return {"choices": [{"message": {"content": "ok", **extra}}]}


def _tool_body() -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": "{}"},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ]
    }


class TestInterpretProbe:
    @pytest.mark.parametrize(
        ("capability", "body"),
        [
            ("text", _text_body()),
            ("vision", _text_body()),
            ("tools", _tool_body()),
            ("reasoning", _text_body(reasoning_content="15 * 37 = 555")),
            (
                "reasoning",
                {
                    "choices": [{"message": {"content": "555"}}],
                    "usage": {"completion_tokens_details": {"reasoning_tokens": 8}},
                },
            ),
        ],
    )
    def test_a_matching_2xx_is_supported(self, capability: str, body: Any) -> None:
        assert testing.interpret_probe(capability, 200, body)["result"] == "supported"

    def test_a_2xx_without_the_expected_field_is_unknown(self) -> None:
        result = testing.interpret_probe("tools", 200, _text_body())
        assert result["result"] == "unknown"
        assert "did not show" in result["reason"]

    @pytest.mark.parametrize(
        ("capability", "error"),
        [
            ("vision", "the model does not support image input"),
            ("tools", "tool_choice is not supported"),
            ("reasoning", "reasoning_effort is not supported"),
        ],
    )
    def test_a_capability_shaped_4xx_is_unsupported(
        self, capability: str, error: str
    ) -> None:
        result = testing.interpret_probe(capability, 400, {"error": error})
        assert result["result"] == "unsupported"

    def test_a_bare_4xx_is_not_evidence(self) -> None:
        result = testing.interpret_probe("text", 400, {"error": "bad request"})
        assert result["result"] == "unknown"

    def test_an_unrelated_400_on_vision_is_unknown(self) -> None:
        result = testing.interpret_probe("vision", 400, {"error": "bad model"})
        assert result["result"] == "unknown"

    @pytest.mark.parametrize("status", [401, 403, 429, 500, 502, 504])
    def test_a_failure_status_is_unknown(self, status: int) -> None:
        result = testing.interpret_probe("vision", status, {"error": "image"})
        assert result["result"] == "unknown"

    def test_no_response_is_unknown(self) -> None:
        assert testing.interpret_probe("text", None, None)["result"] == "unknown"


class TestProbePayload:
    def test_text_asks_for_a_short_answer(self) -> None:
        payload = testing._probe_payload("m", "text")
        assert payload["messages"][0]["content"]
        assert "tools" not in payload

    def test_vision_carries_an_inline_image(self) -> None:
        payload = testing._probe_payload("m", "vision")
        parts = payload["messages"][0]["content"]
        assert [part["type"] for part in parts] == ["text", "image_url"]
        assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")

    def test_tools_requires_a_call(self) -> None:
        payload = testing._probe_payload("m", "tools")
        assert payload["tool_choice"] == "required"
        assert payload["tools"][0]["function"]["name"] == "get_weather"

    def test_reasoning_asks_for_effort(self) -> None:
        payload = testing._probe_payload("m", "reasoning")
        assert payload["reasoning_effort"] == "low"


class TestProbeRun:
    def _client(
        self,
        monkeypatch: pytest.MonkeyPatch,
        response: HttpResponse | list[HttpResponse],
    ) -> list[tuple[str, Any, dict[str, str]]]:
        calls: list[tuple[str, Any, dict[str, str]]] = []
        replies = response if isinstance(response, list) else [response]

        class _Client:
            def __init__(self, **kwargs: Any) -> None:
                pass

            async def post(
                self, url: str, json: Any = None, headers: Any = None
            ) -> HttpResponse:
                calls.append((url, json, dict(headers or {})))
                return replies[min(len(calls), len(replies)) - 1]

            async def aclose(self) -> None:
                return None

        monkeypatch.setattr(httpclient, "AsyncClient", _Client)
        return calls

    @pytest.mark.asyncio
    async def test_a_probe_travels_on_its_header_and_records_support(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = self._client(
            monkeypatch,
            HttpResponse(
                200,
                CaseInsensitiveDict(),
                json.dumps(_text_body()).encode(),
                "http://x",
            ),
        )
        testing._test_tasks["t"] = {
            "started": time.monotonic(),
            "_base_url": "http://127.0.0.1:1",
        }

        await testing._run_test_task(
            "t",
            "/v1/chat/completions",
            {"model": "m", "messages": [{"role": "user", "content": "ok"}]},
            "internal",
            None,
            provider="p",
            probe="text",
            upstream="up",
        )

        assert calls[0][2]["X-Rosetta-Capability-Probe"] == "text"
        assert calls[0][2]["X-Rosetta-Provider-Pin"] == "p"
        assert calls[0][2]["X-Rosetta-Upstream-Pin"] == "up"
        assert testing._test_tasks["t"]["probe_result"] == {"result": "supported"}

    @pytest.mark.asyncio
    async def test_a_failed_cleanup_does_not_erase_a_proven_capability(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._client(
            monkeypatch,
            [
                HttpResponse(
                    200,
                    CaseInsensitiveDict(),
                    json.dumps(_tool_body()).encode(),
                    "http://x",
                ),
                HttpResponse(
                    400,
                    CaseInsensitiveDict(),
                    json.dumps({"error": "the tool result was refused"}).encode(),
                    "http://x",
                ),
            ],
        )
        testing._test_tasks["t"] = {
            "started": time.monotonic(),
            "_base_url": "http://127.0.0.1:1",
        }

        await testing._run_test_task(
            "t",
            "/v1/chat/completions",
            {
                "model": "m",
                "messages": [{"role": "user", "content": "weather?"}],
                "tools": [testing._PROBE_WEATHER_TOOL],
            },
            "internal",
            None,
            provider="p",
            probe="tools",
        )

        assert testing._test_tasks["t"]["probe_result"] == {"result": "supported"}

    @pytest.mark.asyncio
    async def test_a_quota_refusal_stays_unknown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._client(
            monkeypatch,
            HttpResponse(
                429,
                CaseInsensitiveDict(),
                json.dumps({"error": {"message": "slow down"}}).encode(),
                "http://x",
            ),
        )
        testing._test_tasks["t"] = {
            "started": time.monotonic(),
            "_base_url": "http://127.0.0.1:1",
        }

        await testing._run_test_task(
            "t",
            "/v1/chat/completions",
            {"model": "m", "messages": [{"role": "user", "content": "ok"}]},
            "internal",
            None,
            probe="text",
        )

        result = testing._test_tasks["t"]["probe_result"]
        assert result["result"] == "unknown"
        assert "429" in result["reason"]


def _entry(name: str = "p", upstream: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(name=name, upstream_model=upstream)


def _config(
    *entries: SimpleNamespace,
    providers: dict[str, Any] | None = None,
    fallback: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        models={"m": SimpleNamespace(providers=list(entries))},
        providers=providers
        if providers is not None
        else {
            entry.name: SimpleNamespace(credentials_pending=False) for entry in entries
        },
        model_upstream_names={"m": fallback} if fallback else {},
        proxy=None,
    )


def _request(config: Any, body: Any, name: str = "m") -> SimpleNamespace:
    return SimpleNamespace(
        app=fake_app(gateway_config=config, internal_token="tok"),
        path_params={"name": name},
        json=lambda: body,
    )


@pytest.fixture(autouse=True)
def _clean_tasks():
    testing._test_tasks.clear()
    yield
    testing._test_tasks.clear()


@pytest.fixture
def _fake_run(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []

    async def run(
        task_id: str,
        endpoint: str,
        payload: dict[str, Any],
        token: str,
        proxy: str | None,
        provider: str | None = None,
        probe: str | None = None,
        upstream: str | None = None,
    ) -> None:
        seen.append(
            {
                "task_id": task_id,
                "endpoint": endpoint,
                "payload": payload,
                "token": token,
                "provider": provider,
                "probe": probe,
                "upstream": upstream,
            }
        )

    monkeypatch.setattr(testing, "_run_test_task", run)
    return seen


class TestStartCapabilityProbe:
    @pytest.mark.asyncio
    async def test_it_starts_a_task_for_the_named_lane(
        self, _fake_run: list[dict[str, Any]]
    ) -> None:
        response = await testing.start_capability_probe(
            _request(
                _config(_entry(upstream="up")),
                {"capability": "vision", "provider": "p", "upstream_model": "up"},
            )
        )

        body = json.loads(response.body)
        assert response.status_code == 200
        assert body["provider"] == "p"
        assert body["capability"] == "vision"
        await asyncio.sleep(0)
        assert len(_fake_run) == 1
        assert _fake_run[0]["probe"] == "vision"
        assert _fake_run[0]["provider"] == "p"
        assert _fake_run[0]["upstream"] == "up"
        assert (
            _fake_run[0]["payload"]["messages"][0]["content"][1]["type"] == "image_url"
        )

    @pytest.mark.asyncio
    async def test_an_unknown_capability_is_refused(self) -> None:
        response = await testing.start_capability_probe(
            _request(_config(_entry()), {"capability": "audio"})
        )
        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_an_unknown_model_is_refused(self) -> None:
        response = await testing.start_capability_probe(
            _request(_config(_entry()), {"capability": "text"}, name="missing")
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_two_lanes_need_both_halves_of_the_key(self) -> None:
        config = _config(_entry(upstream="a"), _entry(upstream="b"))
        response = await testing.start_capability_probe(
            _request(config, {"capability": "text", "provider": "p"})
        )
        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_the_upstream_half_selects_one_lane(
        self, _fake_run: list[dict[str, Any]]
    ) -> None:
        config = _config(_entry(upstream="a"), _entry(upstream="b"))
        response = await testing.start_capability_probe(
            _request(
                config,
                {"capability": "text", "provider": "p", "upstream_model": "b"},
            )
        )
        assert response.status_code == 200
        await asyncio.sleep(0)
        assert _fake_run[0]["provider"] == "p"

    @pytest.mark.asyncio
    async def test_the_model_level_fallback_names_its_lane(
        self, _fake_run: list[dict[str, Any]]
    ) -> None:
        config = _config(_entry(upstream=None), fallback="fb")
        response = await testing.start_capability_probe(
            _request(
                config,
                {"capability": "text", "provider": "p", "upstream_model": "fb"},
            )
        )
        assert response.status_code == 200
        await asyncio.sleep(0)
        # The lane itself has no upstream; the model's fallback is what routed
        # the request, so the task must not pin a lane that does not exist.
        assert _fake_run[0]["upstream"] is None

    @pytest.mark.asyncio
    async def test_a_missing_provider_is_refused(self) -> None:
        config = _config(_entry(), providers={})
        response = await testing.start_capability_probe(
            _request(config, {"capability": "text", "provider": "p"})
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_a_credential_still_starting_is_refused(self) -> None:
        config = _config(
            _entry(),
            providers={"p": SimpleNamespace(credentials_pending=True)},
        )
        response = await testing.start_capability_probe(
            _request(config, {"capability": "text", "provider": "p"})
        )
        assert response.status_code == 409


class TestProbeHeader:
    def test_only_the_internal_key_can_turn_the_gate_off(self) -> None:
        request = SimpleNamespace(
            headers={routes_llm.PROBE_CAPABILITY_HEADER: "vision"}
        )
        assert (
            routes_llm._probe_capability(request, KeyContext(INTERNAL_LABEL))
            == "vision"
        )
        assert routes_llm._probe_capability(request, KeyContext("client")) is None
        assert routes_llm._probe_capability(request, None) is None

    def test_only_the_internal_key_can_pin_a_lane(self) -> None:
        request = SimpleNamespace(headers={routes_llm.PINNED_UPSTREAM_HEADER: "eco"})
        assert routes_llm._pinned_upstream(request, KeyContext(INTERNAL_LABEL)) == "eco"
        assert routes_llm._pinned_upstream(request, KeyContext("client")) is None
        assert routes_llm._pinned_upstream(request, None) is None


class TestPinnedLane:
    def _ctx(self) -> SelectionContext:
        ctx = SelectionContext("m", "chat_completions")
        ctx.install_route(
            model_route=ModelRoute(
                [
                    ProviderEntry("p", upstream_model="full"),
                    ProviderEntry("p", upstream_model="eco"),
                ],
                "m",
            ),
            providers={},
            provider_types={},
            provider_shim_names={},
            provider_account_tokens={},
        )
        return ctx

    def test_a_lane_pin_leaves_only_that_lane(self) -> None:
        ctx = self._ctx()
        ctx.with_pinned_provider("p", "eco")

        assert ctx.excluded_providers() == frozenset({("p", "full")})

    def test_a_provider_pin_without_an_upstream_keeps_every_lane(self) -> None:
        ctx = self._ctx()
        ctx.with_pinned_provider("p")

        assert ctx.excluded_providers() == frozenset()
        assert ctx.pinned_lane is None

    def test_a_lane_pin_is_not_widened_after_a_refusal(self) -> None:
        ctx = self._ctx()
        ctx.with_pinned_provider("p", "eco")
        calls: list[SelectionContext] = []

        def resolve(selection: SelectionContext) -> Any:
            calls.append(selection)
            return None

        result = reselect_after_lane_refusal(ctx, lane=("p", "eco"), resolve=resolve)

        assert result is None
        assert calls == []
