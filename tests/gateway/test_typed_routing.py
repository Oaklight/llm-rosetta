"""Typed endpoints resolve through the selector, not a dictionary lookup.

An embedding, rerank or decision model may name several providers.  Before
this slice the pool kept only the first, so weights, quota and a spent first
lane meant nothing to those routes.  These tests pin the three answers that
matter: a typed model's candidates carry their weights, a first provider a
reading removed is passed over, and a route with nothing left reports the same
"not ready" the chat route does.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.transport.provider_readiness import ProviderNotReady
from llm_rosetta_gateway.quota.models import (
    QuotaReading,
    QuotaWindow,
    credential_fingerprint,
)
from llm_rosetta_gateway.quota.state import QUOTA_STATE
from llm_rosetta_gateway.pipelines.embeddings import handle_embeddings
from llm_rosetta_gateway.routing import ProviderEntry
from llm_rosetta_gateway.transport._base import (
    UpstreamConnectionError,
    UpstreamResponse,
)


def _raw(*, model: dict | None = None) -> dict:
    """Two providers that both declare a Jina embedding endpoint."""
    return {
        "providers": {
            "jina-a": {
                "api_key": "key-a",
                "base_url": "https://a.example.test",
                "type": "chat_completions",
                "embeddings_format": "jina",
            },
            "jina-b": {
                "api_key": "key-b",
                "base_url": "https://b.example.test",
                "type": "chat_completions",
                "embeddings_format": "jina",
            },
        },
        "models": {
            "emb": model
            if model is not None
            else {"providers": ["jina-a", "jina-b"], "type": "embeddings"},
        },
    }


class _CollectingHandler(logging.Handler):
    """Collect the gateway logger's own records; it does not propagate."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture()
def gateway_warnings():
    logger = logging.getLogger("llm-rosetta-gateway")
    handler = _CollectingHandler()
    logger.addHandler(handler)
    try:
        yield handler.records
    finally:
        logger.removeHandler(handler)


def _spend(config: GatewayConfig, provider: str, probe: str = "p-typed") -> None:
    """Give *provider* a fresh reading that says its window is spent."""
    pinfo = config.embeddings_provider_infos[provider]
    pinfo.quota_probe = probe
    key = pinfo.key_ring.keys()[0]
    QUOTA_STATE.put_reading(
        QuotaReading(
            probe=probe,
            credential=credential_fingerprint(key),
            windows=[
                QuotaWindow(
                    name="5h",
                    used_percent=100,
                    span_seconds=18000,
                    resets_at=datetime.now(timezone.utc) + timedelta(hours=1),
                )
            ],
            read_at=datetime.now(timezone.utc) - timedelta(seconds=5),
        )
    )


@pytest.fixture(autouse=True)
def _clean_quota_state():
    QUOTA_STATE.clear()
    yield
    QUOTA_STATE.clear()


class TestTheCandidatePool:
    """The pool is the declared list, not its first element."""

    def test_both_providers_are_candidates(self):
        config = GatewayConfig(_raw())

        entries = config.typed_model_candidates["embeddings"]["emb"]

        assert [entry.name for entry in entries] == ["jina-a", "jina-b"]
        assert all(entry.weight == 1.0 for entry in entries)

    def test_declared_weights_survive(self):
        raw = _raw(
            model={
                "providers": [{"name": "jina-a", "weight": 3}, {"name": "jina-b"}],
                "type": "embeddings",
            }
        )

        entries = GatewayConfig(raw).typed_model_candidates["embeddings"]["emb"]

        assert entries == [
            ProviderEntry(name="jina-a", weight=3.0),
            ProviderEntry(name="jina-b", weight=1.0),
        ]

    def test_a_provider_without_the_endpoint_is_not_a_candidate(self):
        raw = _raw(model={"providers": ["chat-only", "jina-b"], "type": "embeddings"})
        raw["providers"]["chat-only"] = {
            "api_key": "key-c",
            "base_url": "https://c.example.test",
            "type": "chat_completions",
        }

        entries = GatewayConfig(raw).typed_model_candidates["embeddings"]["emb"]

        assert [entry.name for entry in entries] == ["jina-b"]

    def test_a_single_provider_model_still_resolves(self):
        raw = _raw(model={"provider": "jina-a", "type": "embeddings"})

        route = GatewayConfig(raw).resolve_typed("embeddings", "emb")

        assert route.provider_name == "jina-a"
        assert route.format == "jina"

    def test_the_first_provider_serves_an_untouched_route(self):
        route = GatewayConfig(_raw()).resolve_typed("embeddings", "emb")

        assert route.provider_name == "jina-a"

    def test_a_lane_turned_off_is_not_a_candidate(self):
        """The Models page switch is one control for every model type.

        A typed route that kept reading a closed lane would serve traffic the
        operator just turned off, so the pool drops it — and a model whose
        first lane is off resolves to the second, not to the first.
        """
        raw = _raw(
            model={
                "providers": [
                    {"name": "jina-a", "enabled": False},
                    {"name": "jina-b"},
                ],
                "type": "embeddings",
            }
        )
        config = GatewayConfig(raw)

        entries = config.typed_model_candidates["embeddings"]["emb"]
        route = config.resolve_typed("embeddings", "emb")

        assert [entry.name for entry in entries] == ["jina-b"]
        assert route.provider_name == "jina-b"
        # The panel lists a typed model with the provider from this map; a
        # closed first lane left here shows the wrong provider beside the model.
        assert config.embeddings_models["emb"] == "jina-b"

    def test_a_model_with_every_lane_off_has_no_route(self):
        """Closing all lanes is the typed half of "no candidate is usable".

        The model stays in the document, so this is a route that cannot be
        built — the same answer the chat pool gives when every lane is off.
        """
        raw = _raw(
            model={
                "providers": [
                    {"name": "jina-a", "enabled": False},
                    {"name": "jina-b", "enabled": False},
                ],
                "type": "embeddings",
            }
        )
        config = GatewayConfig(raw)

        assert "emb" not in config.typed_model_candidates.get("embeddings", {})
        with pytest.raises(KeyError):
            config.resolve_typed("embeddings", "emb")

    def test_the_all_off_warning_names_the_closed_lanes(self, gateway_warnings):
        """The message must send the operator to the switch, not to the format.

        A model whose typed lanes are all closed is not a provider missing the
        endpoint; saying so points at a field that is set.
        """
        raw = _raw(
            model={
                "providers": [
                    {"name": "jina-a", "enabled": False},
                    {"name": "chat-only"},
                ],
                "type": "embeddings",
            }
        )
        raw["providers"]["chat-only"] = {
            "api_key": "key-c",
            "base_url": "https://c.example.test",
            "type": "chat_completions",
        }

        GatewayConfig(raw)

        messages = [
            record.getMessage()
            for record in gateway_warnings
            if "has type=embeddings" in record.getMessage()
        ]
        assert messages == [
            "Model 'emb' has type=embeddings but every lane that serves "
            "embeddings is switched off; the model has no route"
        ]


class TestEligibilityComesFirst:
    """A lane the state removed is passed over, not served."""

    def test_a_spent_first_provider_is_passed_over(self):
        config = GatewayConfig(_raw())
        _spend(config, "jina-a")

        route = config.resolve_typed("embeddings", "emb")

        assert route.provider_name == "jina-b"
        assert route.format == "jina"

    def test_a_disabled_first_provider_is_passed_over(self):
        config = GatewayConfig(_raw())
        QUOTA_STATE.rate_limits.note("jina-a", None, _policy())
        QUOTA_STATE.rate_limits.note("jina-a", None, _policy())
        QUOTA_STATE.rate_limits.note("jina-a", None, _policy())

        route = config.resolve_typed("embeddings", "emb")

        assert route.provider_name == "jina-b"

    def test_nothing_left_is_not_ready_not_unknown(self):
        config = GatewayConfig(_raw())
        _spend(config, "jina-a")
        _spend(config, "jina-b", probe="p-typed-b")

        with pytest.raises(ProviderNotReady) as caught:
            config.resolve_typed("embeddings", "emb")

        assert caught.value.model == "emb"
        assert caught.value.exhausted is True
        assert caught.value.retry_after is not None

    def test_an_excluded_provider_is_not_chosen_again(self):
        config = GatewayConfig(_raw())

        route = config.resolve_typed(
            "embeddings", "emb", excluded=frozenset({"jina-a"})
        )

        assert route.provider_name == "jina-b"

    def test_an_unknown_model_is_still_a_key_error(self):
        config = GatewayConfig(_raw())

        with pytest.raises(KeyError):
            config.resolve_typed("embeddings", "nope")


def _policy():
    """The default continuous-429 policy: the third refusal disables."""
    from llm_rosetta_gateway.quota.rate_limit import RateLimitPolicy

    return RateLimitPolicy()


def _openai_raw(*, failover: bool, opt_out: bool = False) -> dict:
    """Two providers on the OpenAI embedding dialect, one response shape."""
    model: dict = {
        "providers": ["jina-a", "jina-b"],
        "type": "embeddings",
    }
    if failover:
        model["failover_on_quota"] = True
    if opt_out:
        model["failover_on_error"] = False
    raw = _raw(model=model)
    for name in ("jina-a", "jina-b"):
        raw["providers"][name]["embeddings_format"] = "openai"
    return raw


def _request() -> MagicMock:
    request = MagicMock()
    request.json.return_value = {"model": "emb", "input": "hi"}
    request.headers = {}
    request.app.metrics = None
    request.app.request_log = None
    request.app.transport = MagicMock()
    return request


def _embedding_ok() -> UpstreamResponse:
    body = {
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
        "model": "m",
        "usage": {"prompt_tokens": 1, "total_tokens": 1},
    }
    return UpstreamResponse(status_code=200, body=body, raw_content=b"{}")


def _rate_limited() -> UpstreamResponse:
    return UpstreamResponse(
        status_code=429,
        body={"error": {"message": "slow down"}},
        raw_content=b'{"error":{"message":"slow down"}}',
    )


class TestFailoverAfterARefusal:
    """A 429 tries the next provider, when the model opted in."""

    @pytest.mark.asyncio
    async def test_the_refused_provider_is_not_asked_twice(self):
        config = GatewayConfig(_openai_raw(failover=True))
        request = _request()
        request.app.transport.send = AsyncMock(
            side_effect=[_rate_limited(), _embedding_ok()]
        )

        response = await handle_embeddings(request, config)

        assert response.status_code == 200
        assert request.app.transport.send.call_count == 2
        urls = [call.args[1] for call in request.app.transport.send.call_args_list]
        assert urls[0].startswith("https://a.example.test")
        assert urls[1].startswith("https://b.example.test")

    @pytest.mark.asyncio
    async def test_no_candidate_left_is_a_503_not_a_404(self):
        config = GatewayConfig(_openai_raw(failover=False))
        _spend(config, "jina-a")
        _spend(config, "jina-b", probe="p-typed-b")
        request = _request()

        response = await handle_embeddings(request, config)

        assert response.status_code == 503
        # A spent allowance has a known end, so the client is told when to come
        # back rather than "unknown model".
        assert response.headers.get("Retry-After")

    @pytest.mark.asyncio
    async def test_an_opted_out_model_passes_the_refusal_through(self):
        config = GatewayConfig(_openai_raw(failover=False, opt_out=True))
        request = _request()
        refusal = _rate_limited()
        request.app.transport.send = AsyncMock(return_value=refusal)

        response = await handle_embeddings(request, config)

        assert response.status_code == 429
        # The one relay helper marks the answer and keeps the bytes; the old
        # per-site copy did not add the passthrough marker here.
        assert response.headers["x-rosetta-conversion"] == "passthrough"
        assert response.headers["Content-Type"] == "application/json"
        assert response.body == refusal.raw_content
        assert request.app.transport.send.call_count == 1

    @pytest.mark.asyncio
    async def test_a_non_json_refusal_is_not_relabelled_as_json(self):
        """An upstream error the transport could not parse keeps its own type."""
        config = GatewayConfig(_openai_raw(failover=False, opt_out=True))
        request = _request()
        refusal = UpstreamResponse(
            status_code=502, body=None, raw_content=b"<html>bad gateway</html>"
        )
        request.app.transport.send = AsyncMock(return_value=refusal)

        response = await handle_embeddings(request, config)

        assert response.status_code == 502
        assert response.body == refusal.raw_content
        assert response.headers["Content-Type"] == "text/plain; charset=utf-8"
        assert response.headers["x-rosetta-conversion"] == "passthrough"


class TestATransportFailureIsCounted:
    """A host that does not answer is evidence about the lane, as in chat.

    A typed route answers the failure itself -- there is no failover budget on
    this path -- but leaving it unrecorded kept the routing panel calling the
    lane available while every request against it paid the whole timeout.
    """

    @staticmethod
    def _dead() -> UpstreamConnectionError:
        return UpstreamConnectionError("connection refused")

    @pytest.mark.asyncio
    async def test_a_dead_host_sinks_its_lane_and_no_other(self):
        config = GatewayConfig(_openai_raw(failover=False))
        request = _request()
        request.app.transport.send = AsyncMock(side_effect=self._dead())

        response = await handle_embeddings(request, config)

        assert response.status_code == 502
        assert QUOTA_STATE.rate_limits.upstream_sunk("jina-a", "emb")
        assert not QUOTA_STATE.rate_limits.upstream_sunk("jina-b", "emb")

    @pytest.mark.asyncio
    async def test_a_served_request_clears_the_record(self):
        config = GatewayConfig(
            _raw(model={"providers": ["jina-a"], "type": "embeddings"})
        )
        request = _request()
        request.app.transport.send = AsyncMock(side_effect=self._dead())
        await handle_embeddings(request, config)
        assert QUOTA_STATE.rate_limits.upstream_sunk("jina-a", "emb")

        # The same lane answering is what disproves the record; a sibling's
        # success is not, which is why the clear is keyed by lane.
        served = _request()
        served.app.transport.send = AsyncMock(return_value=_embedding_ok())
        response = await handle_embeddings(served, config)

        assert response.status_code == 200
        assert not QUOTA_STATE.rate_limits.upstream_sunk("jina-a", "emb")


@pytest.mark.parametrize("already_open", [False, True])
async def test_typed_retries_account_to_the_provider_that_answered(already_open):
    from llm_rosetta_gateway.proxy.lifecycle import instrumented_handler

    raw = _openai_raw(failover=True)
    raw["server"] = {"circuit_breaker": {"enabled": True, "error_threshold": 1}}
    config = GatewayConfig(raw)
    first = config.circuit_breaker_registry.get_or_create("jina-a")
    request = _request()
    request.path = "/v1/embeddings"
    request.app.persistence = request.app.ops_ctx = request.app.profiler_state = None
    failure = UpstreamResponse(status_code=500, body=None, raw_content=b"unavailable")
    if already_open:
        first.record_failure()
    request.app.transport.send = AsyncMock(
        side_effect=[failure] if already_open else [_rate_limited(), failure]
    )
    response = await instrumented_handler(
        request,
        config,
        handle_embeddings,
        source_format="openai",
        model_type="embeddings",
    )
    assert response.status_code == 500
    urls = [call.args[1] for call in request.app.transport.send.call_args_list]
    assert len(urls) == (1 if already_open else 2)
    assert urls[-1].startswith("https://b.example.test")
    assert first.failure_count == int(already_open)
    assert config.circuit_breaker_registry.get_or_create("jina-b").failure_count == 1
