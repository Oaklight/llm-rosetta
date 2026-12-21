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
from unittest.mock import MagicMock

import pytest
from _admin_app import fake_app

from llm_rosetta_gateway._vendor import httpclient
from llm_rosetta_gateway._vendor.httpclient import (
    CaseInsensitiveDict,
    Response as HttpResponse,
)
from llm_rosetta_gateway._vendor.httpserver import JSONResponse
from llm_rosetta_gateway.admin.routes import testing
from llm_rosetta_gateway.app import routes_llm
from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.config.resolve import resolve, selection_context
from llm_rosetta_gateway.keystore import INTERNAL_LABEL, KeyContext
from llm_rosetta_gateway.middleware.auth import api_key_context_var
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
            (
                "vision",
                {"choices": [{"message": {"content": "The top-left quarter is red."}}]},
            ),
            (
                "vision",
                {"choices": [{"message": {"content": "Reddish."}}]},
            ),
            (
                "vision",
                {
                    "choices": [
                        {
                            "message": {
                                "content": [{"type": "text", "text": "It is red."}]
                            }
                        }
                    ]
                },
            ),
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

    @pytest.mark.parametrize(
        "body",
        [
            {"choices": [{"message": {"content": ""}}]},
            {"choices": [{"message": {"content": "I cannot see images."}}]},
            {"choices": [{"message": {"content": "I see a picture."}}]},
        ],
    )
    def test_a_vision_2xx_without_image_evidence_is_unknown(self, body: Any) -> None:
        result = testing.interpret_probe("vision", 200, body)
        assert result["result"] == "unknown"
        assert "did not show" in result["reason"]

    def test_a_binary_vision_json_with_control_claims_is_supported(self) -> None:
        body = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "top_left_red": True,
                                "top_left_green": False,
                                "top_right_red": False,
                                "top_right_green": True,
                                "bottom_left_blue": True,
                                "bottom_left_white": False,
                                "bottom_right_blue": False,
                                "bottom_right_white": True,
                            }
                        )
                    }
                }
            ]
        }
        assert testing.interpret_probe("vision", 200, body)["result"] == "supported"

    def test_a_fenced_binary_vision_json_is_supported(self) -> None:
        body = {
            "choices": [
                {
                    "message": {
                        "content": "```json\n"
                        + json.dumps(
                            {
                                "top_left_red": True,
                                "top_left_green": False,
                                "top_right_red": False,
                                "top_right_green": True,
                                "bottom_left_blue": True,
                                "bottom_left_white": False,
                                "bottom_right_blue": False,
                                "bottom_right_white": True,
                            }
                        )
                        + "\n```"
                    }
                }
            ]
        }
        assert testing.interpret_probe("vision", 200, body)["result"] == "supported"

    @pytest.mark.parametrize(
        "payload",
        [
            # Guessing true everywhere fails the false control claims.
            {
                "top_left_red": True,
                "top_left_green": True,
                "top_right_red": True,
                "top_right_green": True,
                "bottom_left_blue": True,
                "bottom_left_white": True,
                "bottom_right_blue": True,
                "bottom_right_white": True,
            },
            # String booleans are not JSON booleans.
            {
                "top_left_red": "true",
                "top_left_green": "false",
                "top_right_red": "false",
                "top_right_green": "true",
                "bottom_left_blue": "true",
                "bottom_left_white": "false",
                "bottom_right_blue": "false",
                "bottom_right_white": "true",
            },
            # A partial answer does not prove the image was read.
            {"top_left_red": True},
            # The mirrored quadrants are wrong.
            {
                "top_left_red": True,
                "top_left_green": False,
                "top_right_red": False,
                "top_right_green": True,
                "bottom_left_blue": False,
                "bottom_left_white": True,
                "bottom_right_blue": True,
                "bottom_right_white": False,
            },
        ],
    )
    def test_a_wrong_binary_vision_json_is_unknown(self, payload: dict) -> None:
        body = {"choices": [{"message": {"content": json.dumps(payload)}}]}
        result = testing.interpret_probe("vision", 200, body)
        assert result["result"] == "unknown"
        assert "did not show" in result["reason"]

    def test_a_2xx_without_the_expected_field_is_unknown(self) -> None:
        result = testing.interpret_probe("tools", 200, _text_body())
        assert result["result"] == "unknown"
        assert "did not show" in result["reason"]

    @pytest.mark.parametrize(
        "message",
        [
            {"content": "678", "reasoning_text": "15 * 37 is 555; plus 123 is 678."},
            {
                "content": "678",
                "reasoning_details": [{"type": "reasoning.text", "text": "555+123"}],
            },
            {
                "content": "678",
                "thinking_blocks": [{"type": "thinking", "thinking": "555+123"}],
            },
            {
                "content": [
                    {"type": "reasoning", "text": "15 * 37 = 555"},
                    {"type": "text", "text": "678"},
                ]
            },
        ],
    )
    def test_alternate_reasoning_fields_are_evidence(self, message: dict) -> None:
        body = {"choices": [{"message": message}]}
        assert testing.interpret_probe("reasoning", 200, body)["result"] == "supported"

    @pytest.mark.parametrize(
        ("usage", "message"),
        [
            (
                {"output_tokens_details": {"reasoning_tokens": 12}},
                {"content": "678"},
            ),
            ({"reasoning_tokens": 12}, {"content": "678"}),
            (
                {"usage_metadata": {"thoughtsTokenCount": 12}},
                {"content": "678"},
            ),
        ],
    )
    def test_alternate_reasoning_usage_counts_are_evidence(
        self, usage: dict, message: dict
    ) -> None:
        body = {"choices": [{"message": message}], "usage": usage}
        assert testing.interpret_probe("reasoning", 200, body)["result"] == "supported"

    def test_empty_reasoning_fields_are_not_evidence(self) -> None:
        body = {
            "choices": [
                {
                    "message": {
                        "content": "678",
                        "reasoning_content": "",
                        "reasoning_details": [],
                        "thinking_blocks": [],
                    }
                }
            ]
        }
        assert testing.interpret_probe("reasoning", 200, body)["result"] == "unknown"

    def test_a_zero_reasoning_count_is_not_evidence(self) -> None:
        """A reported zero is the same as no reasoning reported."""
        body = {
            "choices": [{"message": {"content": "555"}}],
            "usage": {"completion_tokens_details": {"reasoning_tokens": 0}},
        }
        result = testing.interpret_probe("reasoning", 200, body)
        assert result["result"] == "unknown"
        assert "did not show" in result["reason"]

    def test_a_numeric_string_reasoning_count_is_evidence(self) -> None:
        """A provider that JSON-strings its counters still showed reasoning."""
        body = {
            "choices": [{"message": {"content": "555"}}],
            "usage": {"completion_tokens_details": {"reasoning_tokens": "8"}},
        }
        result = testing.interpret_probe("reasoning", 200, body)
        assert result["result"] == "supported"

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

    def test_vision_asks_for_a_binary_json_object(self) -> None:
        payload = testing._probe_payload("m", "vision")
        text = payload["messages"][0]["content"][0]["text"]
        assert "JSON object" in text
        for key, _ in testing._VISION_BINARY_CLAIMS:
            assert key in text
        assert "tools" not in payload

    def test_tools_requires_a_call(self) -> None:
        payload = testing._probe_payload("m", "tools")
        assert payload["tool_choice"] == "required"
        assert payload["tools"][0]["function"]["name"] == "get_weather"

    def test_reasoning_asks_for_medium_effort_and_a_usable_budget(self) -> None:
        payload = testing._probe_payload("m", "reasoning")
        assert payload["reasoning_effort"] == "medium"
        assert payload["max_tokens"] > 1024
        assert "Explain" in payload["messages"][0]["content"]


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
            lane=("p", "up"),
        )

        assert calls[0][2]["X-Rosetta-Capability-Probe"] == "text"
        assert calls[0][2]["X-Rosetta-Provider-Pin"] == "p"
        assert calls[0][2]["X-Rosetta-Lane-Pin"] == "1"
        assert calls[0][2]["X-Rosetta-Upstream-Pin"] == "up"
        assert testing._test_tasks["t"]["probe_result"] == {"result": "supported"}

    @pytest.mark.asyncio
    async def test_an_inherited_lane_is_pinned_without_an_upstream_header(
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
            probe="text",
            lane=("p", None),
        )

        assert calls[0][2]["X-Rosetta-Provider-Pin"] == "p"
        assert calls[0][2]["X-Rosetta-Lane-Pin"] == "1"
        assert "X-Rosetta-Upstream-Pin" not in calls[0][2]

    @pytest.mark.asyncio
    async def test_an_unsaved_lane_travels_on_the_probe_headers(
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
            {"model": "fresh", "messages": [{"role": "user", "content": "ok"}]},
            "internal",
            None,
            probe="text",
            probe_lane=("p", "up-1"),
        )

        assert calls[0][2]["X-Rosetta-Capability-Probe"] == "text"
        assert calls[0][2]["X-Rosetta-Probe-Provider"] == "p"
        assert calls[0][2]["X-Rosetta-Probe-Upstream"] == "up-1"
        assert "X-Rosetta-Provider-Pin" not in calls[0][2]

    @pytest.mark.asyncio
    async def test_an_unsaved_lane_without_an_upstream_sends_no_upstream_header(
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
            {"model": "fresh", "messages": [{"role": "user", "content": "ok"}]},
            "internal",
            None,
            probe="text",
            probe_lane=("p", None),
        )

        assert calls[0][2]["X-Rosetta-Probe-Provider"] == "p"
        assert "X-Rosetta-Probe-Upstream" not in calls[0][2]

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
        lane: tuple[str, str | None] | None = None,
        probe_lane: tuple[str, str | None] | None = None,
    ) -> None:
        seen.append(
            {
                "task_id": task_id,
                "endpoint": endpoint,
                "payload": payload,
                "token": token,
                "provider": provider,
                "probe": probe,
                "lane": lane,
                "probe_lane": probe_lane,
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
        assert _fake_run[0]["lane"] == ("p", "up")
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
        assert _fake_run[0]["lane"] == ("p", "b")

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
        # the request, so the task pins (provider, None) — the lane's real key.
        # Without the lane pin this would become a provider pin and a sibling
        # could answer instead.
        assert _fake_run[0]["lane"] == ("p", None)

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


class TestStartProviderCapabilityProbe:
    @staticmethod
    def _request(config: Any, body: Any, provider: str = "p") -> SimpleNamespace:
        return SimpleNamespace(
            app=fake_app(gateway_config=config, internal_token="tok"),
            path_params={"provider": provider},
            json=lambda: body,
        )

    @pytest.mark.asyncio
    async def test_it_probes_an_unsaved_model_on_the_named_provider(
        self, _fake_run: list[dict[str, Any]]
    ) -> None:
        config = _config(_entry(name="p"))

        response = await testing.start_provider_capability_probe(
            self._request(
                config,
                {
                    "model": "fresh-model",
                    "capability": "vision",
                    "upstream_model": "up-1",
                },
            )
        )

        body = json.loads(response.body)
        assert response.status_code == 200
        assert body["provider"] == "p"
        assert body["model"] == "fresh-model"
        assert body["capability"] == "vision"
        await asyncio.sleep(0)
        assert len(_fake_run) == 1
        assert _fake_run[0]["probe"] == "vision"
        assert _fake_run[0]["lane"] is None
        assert _fake_run[0]["probe_lane"] == ("p", "up-1")
        assert _fake_run[0]["payload"]["model"] == "fresh-model"
        assert (
            _fake_run[0]["payload"]["messages"][0]["content"][1]["type"] == "image_url"
        )

    @pytest.mark.asyncio
    async def test_the_upstream_defaults_to_the_model_id(
        self, _fake_run: list[dict[str, Any]]
    ) -> None:
        response = await testing.start_provider_capability_probe(
            self._request(
                _config(_entry(name="p")),
                {"model": "fresh-model", "capability": "text"},
            )
        )

        assert response.status_code == 200
        await asyncio.sleep(0)
        assert _fake_run[0]["probe_lane"] == ("p", "fresh-model")

    @pytest.mark.asyncio
    async def test_an_unknown_capability_is_refused(self) -> None:
        response = await testing.start_provider_capability_probe(
            self._request(_config(_entry()), {"model": "m", "capability": "audio"})
        )
        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_a_missing_model_is_refused(self) -> None:
        response = await testing.start_provider_capability_probe(
            self._request(_config(_entry()), {"capability": "text"})
        )
        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_an_unknown_provider_is_refused(self) -> None:
        response = await testing.start_provider_capability_probe(
            self._request(
                _config(_entry(), providers={}),
                {"model": "m", "capability": "text"},
            )
        )
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_a_credential_still_starting_is_refused(self) -> None:
        config = _config(
            _entry(),
            providers={"p": SimpleNamespace(credentials_pending=True)},
        )
        response = await testing.start_provider_capability_probe(
            self._request(config, {"model": "m", "capability": "text"})
        )
        assert response.status_code == 409


class TestProbeHeader:
    def _request(self, **headers: str) -> SimpleNamespace:
        return SimpleNamespace(headers=headers)

    def test_only_the_internal_token_can_turn_the_gate_off(self) -> None:
        request = self._request(**{routes_llm.PROBE_CAPABILITY_HEADER: "vision"})
        internal = KeyContext(INTERNAL_LABEL, internal=True)

        assert routes_llm._probe_capability(request, internal) == "vision"
        assert routes_llm._probe_capability(request, KeyContext("client")) is None
        assert routes_llm._probe_capability(request, None) is None

    def test_a_client_key_cannot_forge_internal_with_its_label(self) -> None:
        """A label is operator-chosen display text, not an authority."""
        request = self._request(
            **{
                routes_llm.PROBE_CAPABILITY_HEADER: "vision",
                routes_llm.PINNED_PROVIDER_HEADER: "p",
                routes_llm.LANE_PIN_HEADER: "1",
            }
        )
        forged = KeyContext(INTERNAL_LABEL, internal=False)

        assert routes_llm._probe_capability(request, forged) is None
        assert routes_llm._pinned_provider(request, forged) is None
        assert routes_llm._pinned_lane(request, forged) is None

    def test_only_the_internal_token_can_pin_an_exact_lane(self) -> None:
        request = self._request(
            **{
                routes_llm.PINNED_PROVIDER_HEADER: "p",
                routes_llm.LANE_PIN_HEADER: "1",
                routes_llm.PINNED_UPSTREAM_HEADER: "eco",
            }
        )
        internal = KeyContext(INTERNAL_LABEL, internal=True)

        assert routes_llm._pinned_lane(request, internal) == ("p", "eco")
        assert routes_llm._pinned_lane(request, KeyContext("client")) is None
        assert routes_llm._pinned_lane(request, None) is None

    def test_inherited_lanes_need_the_lane_flag(self) -> None:
        request = self._request(**{routes_llm.PINNED_PROVIDER_HEADER: "p"})
        internal = KeyContext(INTERNAL_LABEL, internal=True)
        assert routes_llm._pinned_lane(request, internal) is None

        request.headers[routes_llm.LANE_PIN_HEADER] = "1"
        assert routes_llm._pinned_lane(request, internal) == ("p", None)

    def test_an_unsaved_probe_lane_needs_the_probe_header(self) -> None:
        request = self._request(
            **{
                routes_llm.PROBE_CAPABILITY_HEADER: "vision",
                routes_llm.PROBE_PROVIDER_HEADER: "p",
                routes_llm.PROBE_UPSTREAM_HEADER: "up",
            }
        )
        internal = KeyContext(INTERNAL_LABEL, internal=True)

        assert routes_llm._probe_lane(request, internal) == ("p", "up")
        assert routes_llm._probe_lane(request, KeyContext("client")) is None
        assert routes_llm._probe_lane(request, None) is None

    def test_a_probe_lane_without_an_upstream_names_the_provider_only(self) -> None:
        request = self._request(
            **{
                routes_llm.PROBE_CAPABILITY_HEADER: "vision",
                routes_llm.PROBE_PROVIDER_HEADER: "p",
            }
        )
        internal = KeyContext(INTERNAL_LABEL, internal=True)
        assert routes_llm._probe_lane(request, internal) == ("p", None)

    def test_a_provider_header_without_the_probe_header_is_ignored(self) -> None:
        request = self._request(**{routes_llm.PROBE_PROVIDER_HEADER: "p"})
        internal = KeyContext(INTERNAL_LABEL, internal=True)
        assert routes_llm._probe_lane(request, internal) is None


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
        ctx.with_pinned_provider("p", ("p", "eco"))

        assert ctx.excluded_providers() == frozenset({("p", "full")})

    def test_a_lane_pin_with_no_upstream_still_names_one_lane(self) -> None:
        ctx = self._ctx()
        ctx.install_route(
            model_route=ModelRoute(
                [
                    ProviderEntry("p", upstream_model="full"),
                    ProviderEntry("p"),
                ],
                "m",
            ),
            providers={},
            provider_types={},
            provider_shim_names={},
            provider_account_tokens={},
        )
        ctx.with_pinned_provider("p", ("p", None))

        assert ctx.excluded_providers() == frozenset({("p", "full")})

    def test_a_provider_pin_without_a_lane_keeps_every_lane(self) -> None:
        ctx = self._ctx()
        ctx.with_pinned_provider("p")

        assert ctx.excluded_providers() == frozenset()
        assert ctx.pinned_lane is None

    def test_a_lane_pin_is_not_widened_after_a_refusal(self) -> None:
        ctx = self._ctx()
        ctx.with_pinned_provider("p", ("p", "eco"))
        calls: list[SelectionContext] = []

        def resolve(selection: SelectionContext) -> Any:
            calls.append(selection)
            return None

        result = reselect_after_lane_refusal(ctx, lane=("p", "eco"), resolve=resolve)

        assert result is None
        assert calls == []


class TestCapabilityProbeBypass:
    """The probe asks the upstream, not the entry's own declaration."""

    @staticmethod
    def _config(**models: Any) -> GatewayConfig:
        return GatewayConfig(
            {
                "providers": {
                    "a": {"type": "chat_completions", "base_url": "https://a.test"},
                    "b": {"type": "chat_completions", "base_url": "https://b.test"},
                },
                "models": models,
            }
        )

    def test_a_probe_resolves_every_capability(self) -> None:
        config = self._config(m={"provider": "a", "capabilities": ["text"]})
        ctx = selection_context(config, "m", "chat_completions", capability_probe=True)

        route, _ = resolve(config, ctx)

        assert set(route.model_capabilities) == {"text", "vision", "tools", "reasoning"}

    def test_an_ordinary_request_keeps_the_entry_declaration(self) -> None:
        config = self._config(m={"provider": "a", "capabilities": ["text"]})
        ctx = selection_context(config, "m", "chat_completions")

        route, _ = resolve(config, ctx)

        assert route.model_capabilities == ["text"]

    def test_the_bypass_survives_a_failover_re_resolution(self) -> None:
        config = self._config(m={"providers": ["a", "b"], "capabilities": ["text"]})
        ctx = selection_context(config, "m", "chat_completions", capability_probe=True)
        first, _ = resolve(config, ctx)

        ctx.with_lane_excluded({(first.provider_name, None)})
        second, _ = resolve(config, ctx)

        assert second.provider_name != first.provider_name
        assert set(second.model_capabilities) == {
            "text",
            "vision",
            "tools",
            "reasoning",
        }


class TestProbeSelection:
    def test_an_unsaved_probe_resolves_one_lane_with_every_capability(self) -> None:
        config = GatewayConfig(
            {
                "providers": {
                    "a": {"type": "chat_completions", "base_url": "https://a.test"},
                    "b": {"type": "chat_completions", "base_url": "https://b.test"},
                },
                "models": {},
            }
        )

        ctx = routes_llm._probe_selection(
            config, "fresh-model", "chat_completions", ("b", "up-1")
        )
        route, _ = resolve(config, ctx)

        assert route.provider_name == "b"
        assert route.upstream_model == "up-1"
        assert set(route.model_capabilities) == {
            "text",
            "vision",
            "tools",
            "reasoning",
        }


class TestHandleLlmProbeHeader:
    """Drive the real chat route: the header is the only gate into the bypass."""

    @staticmethod
    def _request(headers: dict[str, str]) -> Any:
        request = MagicMock()
        request.headers = headers
        request.json.return_value = {
            "model": "m",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What color is the top-left quarter?"},
                        {
                            "type": "image_url",
                            "image_url": {"url": testing._PROBE_IMAGE},
                        },
                    ],
                }
            ],
        }
        request.app.gateway_config = GatewayConfig(
            {
                "providers": {
                    "a": {"type": "chat_completions", "base_url": "https://a.test"}
                },
                "models": {"m": {"provider": "a", "capabilities": ["text"]}},
            }
        )
        request.app.metadata_store = MagicMock()
        request.app.metrics = None
        request.app.request_log = None
        request.app.persistence = None
        request.app.profiler_state = None
        return request

    @staticmethod
    def _capture(seen: list[list[str]]) -> Any:
        async def capture(route: Any, *args: Any, **kwargs: Any) -> Any:
            seen.append(list(route.model_capabilities))
            return JSONResponse({"ok": True}), {}

        return capture

    @pytest.mark.parametrize(
        ("probe", "expected"),
        [
            (None, []),
            ("vision", [["text", "vision", "tools", "reasoning"]]),
        ],
    )
    @pytest.mark.asyncio
    async def test_the_internal_header_is_the_gate(
        self,
        monkeypatch: pytest.MonkeyPatch,
        probe: str | None,
        expected: list[list[str]],
    ) -> None:
        seen: list[list[str]] = []
        monkeypatch.setattr(routes_llm, "handle_non_streaming", self._capture(seen))
        headers = {routes_llm.PROBE_CAPABILITY_HEADER: probe} if probe else {}
        request = self._request(headers)
        token = api_key_context_var.set(KeyContext(INTERNAL_LABEL, internal=True))
        try:
            response = await routes_llm._proxy_handler(request, "chat_completions")
        finally:
            api_key_context_var.reset(token)

        # Without the probe header the declared text-only lane refuses the
        # image before any proxy call; with it the gate is skipped entirely.
        assert response.status_code == (200 if expected else 400)
        assert seen == expected

    @pytest.mark.asyncio
    async def test_a_client_key_cannot_use_the_header(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[list[str]] = []
        monkeypatch.setattr(routes_llm, "handle_non_streaming", self._capture(seen))
        request = self._request({routes_llm.PROBE_CAPABILITY_HEADER: "vision"})
        token = api_key_context_var.set(KeyContext("client"))
        try:
            response = await routes_llm._proxy_handler(request, "chat_completions")
        finally:
            api_key_context_var.reset(token)

        assert response.status_code == 400
        assert seen == []
