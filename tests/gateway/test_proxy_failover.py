"""Cross-provider failover when the serving provider cannot answer.

Two kinds of refusal qualify: an allowance that ran out (a 429 the quota probe
can explain, or a 402) and a transient upstream failure (5xx, 408, 529).  When
one leaves the provider with nothing to retry on, the request usually still has
somewhere to go — the model's other providers.  That is opt-in per model, spent
once per request, and recorded so a reader of the request log can see it
happened.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, cast

import pytest

from llm_rosetta.api import ErrorClassRule
from llm_rosetta.contracts.shim import ConnectionConfig, ProviderShim
from llm_rosetta.shims import register_shim, unregister_shim
from llm_rosetta_gateway._vendor.httpserver import JSONResponse
from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.proxy import (
    ProviderMetadataStore,
    handle_non_streaming,
    handle_streaming,
)
from llm_rosetta_gateway.proxy.errors import (
    RefusalAction,
    RefusalScope,
    connection_refusal_decision,
)
from llm_rosetta_gateway.transport._base import (
    UpstreamConnectionError,
    UpstreamResponse,
)
from llm_rosetta_gateway.transport.resolver import TransportResolver

_OK_BODY: dict[str, Any] = {
    "id": "resp-1",
    "object": "chat.completion",
    "choices": [{"message": {"role": "assistant", "content": "hi"}, "index": 0}],
}

_REQUEST: dict[str, Any] = {
    "model": "m",
    "messages": [{"role": "user", "content": "hello"}],
}

_RATE_LIMITED = b'{"error": {"message": "usage limit exceeded", "type": "rate_limit"}}'


@pytest.fixture(autouse=True)
def _clean_quota_state():
    """The quota state is process-wide: a 60 s block must not leak forward."""
    from llm_rosetta_gateway.quota.state import QUOTA_STATE

    QUOTA_STATE.clear()
    yield
    QUOTA_STATE.clear()


class _Probe:
    """A vendor probe whose only job here is to classify the refusal."""

    def inband(self, status_code: int, body: Any) -> Any:
        from llm_rosetta.contracts.quota import InBandSignal

        if status_code != 429:
            return None
        return InBandSignal(cooldown_seconds=60, reason="allowance spent")


class _BalanceProbe:
    """A probe that reads the 402 as a spent balance, which has no refill."""

    def inband(self, status_code: int, body: Any) -> Any:
        from llm_rosetta.contracts.quota import InBandSignal

        if status_code != 402:
            return None
        error = body.get("error") if isinstance(body, dict) else None
        if not isinstance(error, dict) or error.get("type") != (
            "insufficient_balance_error"
        ):
            return None
        return InBandSignal(
            cooldown_seconds=None, reason="balance exhausted", permanent=True
        )


class _Transport:
    """An upstream that answers with the scripted responses, in order."""

    def __init__(self, *responses: Any) -> None:
        self._responses = list(responses)
        self.calls: list[str] = []
        self.models: list[Any] = []
        self.credentials: list[str | None] = []

    async def send_streaming(
        self, provider_info: Any, url: str, body: Any, **kw: Any
    ) -> Any:  # pragma: no cover - the non-streaming path never asks
        raise AssertionError("this test never streams")

    async def close(self) -> None:
        """Nothing to close: no sockets are opened."""

    async def send(self, provider_info: Any, url: str, body: Any, **kw: Any) -> Any:
        # The real transport picks a key here, which is what makes the
        # credential the refusal belongs to known to the quota layer.
        provider_info.auth_headers()
        self.credentials.append(provider_info.active_key())
        self.calls.append(provider_info.base_url)
        self.models.append(body.get("model"))
        return self._responses.pop(0)


def _ok() -> UpstreamResponse:
    return UpstreamResponse(
        status_code=200, body=_OK_BODY, raw_content=json.dumps(_OK_BODY).encode()
    )


def _refused() -> UpstreamResponse:
    return UpstreamResponse(status_code=429, body=None, raw_content=_RATE_LIMITED)


def _payment_required() -> UpstreamResponse:
    """A 402 no probe can explain: DeepSeek's "Insufficient Balance"."""
    raw = (
        b'{"error": {"message": "Insufficient Balance (request_id: 82e2f84e)"'
        b', "type": "insufficient_balance_error", "param": null'
        b', "code": "invalid_request_error"}}'
    )
    return UpstreamResponse(status_code=402, body=None, raw_content=raw)


_OPENCODE_403 = (
    b'{"error": {"type": "permission_error", "message": "An active OpenCode Go '
    b'subscription is required to use OpenCode Go models."}}'
)
_UNKNOWN_403 = b'{"error": {"type": "permission_error", "message": "forbidden"}}'


def _forbidden(raw: bytes) -> UpstreamResponse:
    """A 403 whose body decides whether the account or the request is at fault."""
    return UpstreamResponse(status_code=403, body=None, raw_content=raw)


def _server_error() -> UpstreamResponse:
    """A plain 500: no quota signal, but a transient refusal."""
    raw = b'{"error": {"message": "internal error", "type": "server_error"}}'
    return UpstreamResponse(status_code=500, body=None, raw_content=raw)


def _unavailable() -> UpstreamResponse:
    """A 503: the provider is up but cannot serve right now."""
    raw = b'{"error": {"message": "Service unavailable", "type": "server_error"}}'
    return UpstreamResponse(status_code=503, body=None, raw_content=raw)


def _transient(status_code: int) -> UpstreamResponse:
    """Any transient status; the body is never read for the decision."""
    raw = b'{"error": {"message": "not now", "type": "server_error"}}'
    return UpstreamResponse(status_code=status_code, body=None, raw_content=raw)


def _config(
    *,
    providers: tuple[str, ...] = ("a", "b"),
    opt_in: bool = True,
    probe: bool = True,
    lanes: list[dict[str, Any]] | None = None,
) -> GatewayConfig:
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
            "models": {"m": {"providers": lanes or list(providers)}},
        }
    )
    if probe:
        for name in providers:
            pinfo = config.providers[name]
            pinfo.quota_probe = "p-failover"
            pinfo.quota_probe_impl = _Probe()
    # The config defaults failover on, so an opted-out test says so explicitly.
    config.model_failover = {"m": True} if opt_in else {}
    return config


def _run(
    config: GatewayConfig,
    transport: _Transport,
    resolver: Any | None = None,
    *,
    pin: str | None = None,
    client: str | None = None,
):
    selection = config.selection_context("m", "chat_completions", pinned_provider=pin)
    selection.with_client(client)
    route, pinfo = config.resolve(selection)
    body = dict(_REQUEST)
    # The route handler rewrites the model to the provider's upstream alias
    # before the proxy runs; a handler called directly must do the same.
    if route.upstream_model:
        body["model"] = route.upstream_model

    async def _go():
        return await handle_non_streaming(
            route,
            pinfo,
            body,
            selection=selection,
            transport=transport,
            resolver=resolver,
            metadata_store=ProviderMetadataStore(),
            config=config,
        )

    return asyncio.run(_go())


def _as_lane(pinfo: Any, key: str) -> None:
    """Serve *pinfo* from the lane *key* names, e.g. ``acme:pigeon``."""
    owner, _, transport = key.partition(":")
    pinfo.transport_owner = owner
    pinfo.transport = transport


def _stream_required_config() -> GatewayConfig:
    """Provider ``a`` refuses ``stream: false``; ``b`` answers either way."""
    config = _config()
    config.providers["a"].stream_required = True
    return config


class TestTheStreamRequiredBridge:
    def test_a_refusal_is_classified_and_failed_over(self):
        """A client asking for one body must not lose the failover.

        The bridge used to handle only 401, so a 429 on a stream-required
        provider went straight back to the client even when the model had
        another provider and had opted in.
        """
        config = _stream_required_config()
        transport = _StreamTransport(_stream_refused(), _ok())

        response, profile = _run(config, transport)

        assert response.status_code == 200
        assert transport.calls == ["https://a.test", "https://b.test"]
        assert profile["failover"]["from"] == "a"
        assert profile["failover"]["to"] == "b"

    def test_an_opted_out_model_keeps_the_refusal(self):
        config = _stream_required_config()
        config.model_failover = {}
        transport = _StreamTransport(_stream_refused())

        response, profile = _run(config, transport)

        assert response.status_code == 429
        assert transport.calls == ["https://a.test"]
        assert "failover" not in profile


class TestTheFailover:
    def test_a_refusal_on_one_provider_is_served_by_the_other(self):
        config = _config()
        transport = _Transport(_refused(), _ok())

        response, profile = _run(config, transport)

        assert response.status_code == 200
        assert transport.calls == ["https://a.test", "https://b.test"]
        assert profile["failover"]["from"] == "a"
        assert profile["failover"]["to"] == "b"
        assert profile["failover"]["reason"] == "allowance spent"

    def test_a_failed_over_request_runs_on_the_new_providers_lane(self):
        """The retry is carried by *b*'s transport, not the one *a* started on.

        The refused request arrived on the HTTP slot; *b* declares a process
        lane.  Reusing the original transport would dial ``b.test`` over HTTP
        and the lane would never see the request.
        """
        config = _config()
        _as_lane(config.providers["b"], "acme:pigeon")
        http = _Transport(_refused())
        lane = _Transport(_ok())
        resolver = TransportResolver(cast(Any, http), {"acme:pigeon": lane})

        response, profile = _run(config, http, resolver)

        assert response.status_code == 200
        assert http.calls == ["https://a.test"]
        assert lane.calls == ["https://b.test"]
        assert profile["failover"]["from"] == "a"
        assert profile["failover"]["to"] == "b"

    def test_an_opted_out_model_keeps_the_refusal(self):
        config = _config(opt_in=False)
        transport = _Transport(_refused(), _ok())

        response, profile = _run(config, transport)

        assert response.status_code == 429
        assert transport.calls == ["https://a.test"]
        assert "failover" not in profile

    def test_a_402_is_served_by_the_other_provider(self, gateway_warnings):
        """An unpaid account (`402`) is a refusal like a spent allowance.

        DeepSeek answers 402 ``Insufficient Balance`` and no quota probe can
        classify it; the status alone has to earn the failover.  The operator
        saw it returned to the client, which is also what a route with no
        second lane does — both halves are pinned here.
        """
        config = _config(probe=False, opt_in=True)
        transport = _Transport(_payment_required(), _ok())

        response, profile = _run(config, transport)

        assert response.status_code == 200
        assert transport.calls == ["https://a.test", "https://b.test"]
        assert profile["failover"]["reason"] == "upstream 402"
        # No probe explained it, so it is the credential's state, and the
        # provider's other lanes share that key.
        assert profile["failover"]["scope"] == "credential"
        assert not [r for r in gateway_warnings if "No other lane" in r.getMessage()]

    def test_a_credential_403_is_served_by_the_other_provider(self):
        """The body says the account cannot serve: demote it and re-resolve."""
        config = _config()
        transport = _Transport(_forbidden(_OPENCODE_403), _ok())

        response, profile = _run(config, transport)

        assert response.status_code == 200
        assert transport.calls == ["https://a.test", "https://b.test"]
        assert profile["failover"]["scope"] == "credential"
        assert "credential rule" in profile["failover"]["reason"]

    def test_a_shim_declared_request_rule_is_returned_unchanged(self):
        """The class decides: a request fault is not demoted, even when declared."""
        shim = ProviderShim(
            name="acme--chat_completions",
            format="chat_completions",
            error_class_rules=(
                ErrorClassRule(pattern="forbidden", error_class="request"),
            ),
        )
        register_shim(shim)
        try:
            config = GatewayConfig(
                {
                    "providers": {
                        "a": {
                            "type": "acme--chat_completions",
                            "api_key": "sk-a",
                            "base_url": "https://a.test",
                        },
                        "b": {
                            "type": "chat_completions",
                            "api_key": "sk-b",
                            "base_url": "https://b.test",
                        },
                    },
                    "models": {"m": {"providers": ["a", "b"]}},
                }
            )
            config.model_failover = {"m": True}
            transport = _Transport(_forbidden(_UNKNOWN_403), _ok())

            response, profile = _run(config, transport)

            assert response.status_code == 403
            assert transport.calls == ["https://a.test"]
            assert "failover" not in profile
        finally:
            unregister_shim("acme--chat_completions")

    def test_an_unknown_403_is_returned_byte_for_byte(self):
        """Never guess: an unmeasured body keeps today's passthrough."""
        config = _config()
        transport = _Transport(_forbidden(_UNKNOWN_403), _ok())

        response, profile = _run(config, transport)

        assert response.status_code == 403
        assert transport.calls == ["https://a.test"]
        assert "failover" not in profile
        assert b"forbidden" in (response.body or b"")

    def test_a_402_with_no_other_lane_says_why_it_was_returned(self, gateway_warnings):
        """The client gets the upstream's 402 verbatim; the log says why.

        A route with one lane has nowhere to go, and the refusal is the only
        answer the operator sees.  Without this line the console shows a 402
        and nothing about the lane that could have served it.
        """
        config = _config(providers=("a",), opt_in=True)
        transport = _Transport(_payment_required())

        response, profile = _run(config, transport)

        assert response.status_code == 402, "the client answer is not changed"
        assert "failover" not in profile
        messages = [r.getMessage() for r in gateway_warnings]
        assert any(
            "No other lane for model m" in message and "upstream 402" in message
            for message in messages
        ), messages

    def test_one_retry_budget(self):
        """Two providers tried, then the upstream's own refusal is reported."""
        config = _config()
        transport = _Transport(_refused(), _refused(), _ok())

        response, profile = _run(config, transport)

        assert response.status_code == 429
        assert transport.calls == ["https://a.test", "https://b.test"]
        # The second attempt happened, and the record says where it came from.
        assert profile["failover"]["to"] == "b"

    def test_a_single_provider_has_nowhere_to_go(self):
        config = _config(providers=("a",), opt_in=True)
        transport = _Transport(_refused())

        response, profile = _run(config, transport)

        assert response.status_code == 429
        assert transport.calls == ["https://a.test"]
        assert "failover" not in profile

    def test_a_lane_with_no_probe_still_fails_over(self):
        """A 429 needs no probe to be a rate limit.

        This used to be "no probe, no signal: do not guess".  The guess was
        wrong for the lane it mattered on: a provider with no quota probe
        answered 429, the request was answered with that refusal, and the next
        request went to the same lane as if nothing had happened.
        """
        config = _config(probe=False, opt_in=True)
        transport = _Transport(_refused(), _ok())

        response, profile = _run(config, transport)

        assert response.status_code == 200
        assert transport.calls == ["https://a.test", "https://b.test"]
        assert profile["failover"]["reason"] == "upstream answered 429"

    def test_a_transient_upstream_error_is_failed_over(self):
        """A 500 says the provider cannot answer; the other one is tried."""
        config = _config()
        transport = _Transport(_server_error(), _ok())

        response, profile = _run(config, transport)

        assert response.status_code == 200
        assert transport.calls == ["https://a.test", "https://b.test"]
        assert profile["failover"]["reason"] == "upstream 500"

    def test_a_503_is_failed_over(self):
        """The case that motivated this: DeepSeek started answering 503."""
        config = _config()
        transport = _Transport(_unavailable(), _ok())

        response, profile = _run(config, transport)

        assert response.status_code == 200
        assert transport.calls == ["https://a.test", "https://b.test"]
        assert profile["failover"]["reason"] == "upstream 503"

    @pytest.mark.parametrize(
        "status", (408, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529)
    )
    def test_every_transient_status_fails_over(self, status):
        """The set, end to end: narrowing it must red a test, not a log."""
        config = _config()
        transport = _Transport(_transient(status), _ok())

        response, profile = _run(config, transport)

        assert response.status_code == 200
        assert transport.calls == ["https://a.test", "https://b.test"]
        assert profile["failover"]["reason"] == f"upstream {status}"

    def test_a_disabled_provider_is_routed_away(self):
        """Three capacity refusals in the window take the provider out.

        Each refusal is still served by the failover; the point of the count
        is the next request, which should not try the provider at all.  The
        first refusal also sinks it, so this drives the count directly rather
        than through three requests whose order the sink decides.
        """
        from llm_rosetta_gateway.quota.service import (
            note_transient_refusal,
            provider_cooldown,
        )
        from llm_rosetta_gateway.quota.state import QUOTA_STATE

        config = _config()
        pinfo = config.providers["a"]
        for _ in range(3):
            note_transient_refusal(pinfo, 503)

        assert QUOTA_STATE.rate_limits.latest_disable("a") is not None
        cooldown = provider_cooldown("a", pinfo)
        assert cooldown is not None
        assert cooldown["reason"] == "repeated refusals"

        transport = _Transport(_ok())
        response, _ = _run(config, transport)

        assert response.status_code == 200
        assert transport.calls == ["https://b.test"]

    def test_an_opted_out_model_keeps_a_transient_error(self):
        """Failover is opt-in: without the flag the 503 is the answer."""
        config = _config(opt_in=False)
        transport = _Transport(_unavailable())

        response, profile = _run(config, transport)

        assert response.status_code == 503
        assert transport.calls == ["https://a.test"]
        assert "failover" not in profile


class _ErrorStream:
    """An upstream that refused before sending a single event."""

    def __init__(self, status_code: int, text: str) -> None:
        self.status_code = status_code
        self._text = text

    @property
    def is_error(self) -> bool:
        return True

    async def read_error(self) -> str:
        return self._text

    async def close(self) -> None:
        pass

    def __aiter__(self) -> Any:  # pragma: no cover - never iterated
        return self


class _EmptyStream:
    """An upstream that accepted the request; the test never drains it."""

    status_code = 200

    @property
    def is_error(self) -> bool:
        return False

    async def read_error(self) -> str:  # pragma: no cover - never an error
        return ""

    async def close(self) -> None:
        pass

    def __aiter__(self) -> Any:
        return self

    async def __anext__(self) -> Any:
        raise StopAsyncIteration


class _StreamTransport(_Transport):
    """A transport whose streaming calls answer from the same script."""

    async def send_streaming(
        self, provider_info: Any, url: str, body: Any, **kw: Any
    ) -> Any:
        provider_info.auth_headers()
        self.credentials.append(provider_info.active_key())
        self.calls.append(provider_info.base_url)
        self.models.append(body.get("model"))
        return self._responses.pop(0)


def _stream_refused() -> Any:
    return _ErrorStream(429, _RATE_LIMITED.decode())


def _run_stream(
    config: GatewayConfig,
    transport: _Transport,
    resolver: Any | None = None,
    *,
    pin: str | None = None,
    client: str | None = None,
):
    selection = config.selection_context("m", "chat_completions", pinned_provider=pin)
    selection.with_client(client)
    route, pinfo = config.resolve(selection)
    body = {**_REQUEST, "stream": True}
    # Same rewrite the route handler does; a lane's alias must reach the wire.
    if route.upstream_model:
        body["model"] = route.upstream_model

    async def _go():
        return await handle_streaming(
            route,
            pinfo,
            body,
            reported_model="m",
            selection=selection,
            transport=transport,
            resolver=resolver,
            metadata_store=ProviderMetadataStore(),
            config=config,
        )

    return asyncio.run(_go())


class TestTheStreamFailover:
    """Before the first event, the answer can still come from elsewhere."""

    def test_a_refusal_before_the_first_event_is_served_by_another(self):
        from llm_rosetta_gateway._vendor.httpserver import StreamingResponse

        config = _config()
        transport = _StreamTransport(_stream_refused(), _EmptyStream())

        response, profile = _run_stream(config, transport)

        assert isinstance(response, StreamingResponse)
        assert response.status_code == 200
        assert transport.calls == ["https://a.test", "https://b.test"]
        assert profile["failover"]["from"] == "a"
        assert profile["failover"]["to"] == "b"

    def test_a_failed_over_stream_runs_on_the_new_providers_lane(self):
        """The stream twin re-resolves the lane the same way."""
        config = _config()
        _as_lane(config.providers["b"], "acme:pigeon")
        http = _StreamTransport(_stream_refused())
        lane = _StreamTransport(_EmptyStream())
        resolver = TransportResolver(cast(Any, http), {"acme:pigeon": lane})

        response, profile = _run_stream(config, http, resolver)

        assert response.status_code == 200
        assert http.calls == ["https://a.test"]
        assert lane.calls == ["https://b.test"]
        assert profile["failover"]["to"] == "b"

    def test_a_transient_refusal_moves_to_the_sibling_lane(self):
        transport = _StreamTransport(_ErrorStream(500, "boom"), _EmptyStream())

        response, profile = _run_stream(_two_lane_config(), transport)

        assert response.status_code == 200
        assert transport.models == ["fast", "eco"]
        assert profile["failover"]["scope"] == "lane"
        assert profile["failover"]["to_lane"] == "eco"

    def test_an_opted_out_model_keeps_the_refusal(self):
        config = _config(opt_in=False)
        transport = _StreamTransport(_stream_refused(), _EmptyStream())

        response, profile = _run_stream(config, transport)

        assert response.status_code == 429
        assert transport.calls == ["https://a.test"]
        assert "failover" not in profile


class TestTheKeylessLane:
    """A keyless 429 has no key to demote, and still belongs to the quota class.

    The one-line change that makes it return a signal is what makes such a
    lane eligible for failover at all; without this test nothing keeps it.
    """

    def _keyless_config(self) -> GatewayConfig:
        config = _config(providers=("a", "b"), opt_in=True, probe=False)
        for name in ("a", "b"):
            pinfo = config.providers[name]
            pinfo.keyless = True
            pinfo.quota_probe = "p-keyless"
            pinfo.quota_probe_impl = _Probe()
        config.model_failover = {"m": True}
        return config

    def test_a_keyless_refusal_can_fail_over(self):
        config = self._keyless_config()
        transport = _Transport(_refused(), _ok())

        response, profile = _run(config, transport)

        assert response.status_code == 200
        assert transport.calls == ["https://a.test", "https://b.test"]
        # The keyless branch classifies before any probe is consulted.
        assert profile["failover"]["reason"] == "keyless lane rate limited"

    def test_the_refusal_is_counted_against_the_provider(self):
        """A keyless lane has no credential, so the provider itself is counted.

        This used to set a 60-second block for keyless lanes only; every other
        lane answered 429 and was retried as if nothing had happened.  The
        continuous-429 rule replaces that private case: one refusal sinks the
        provider, and only a run of them takes it out.
        """
        from llm_rosetta_gateway.quota.rate_limit import RateLimitPolicy
        from llm_rosetta_gateway.quota.service import (
            note_upstream_quota_error,
            note_upstream_rate_limit,
        )
        from llm_rosetta_gateway.quota.state import QUOTA_STATE

        config = self._keyless_config()
        pinfo = config.providers["a"]
        pinfo.quota_identity = "acct:keyless-test"

        assert note_upstream_quota_error(pinfo, 429, "{}") is not None
        assert QUOTA_STATE.provider_block("acct:keyless-test") is None

        assert note_upstream_rate_limit(pinfo, RateLimitPolicy()) == "sink"
        assert QUOTA_STATE.rate_limits.sunk("a") is True


class TestLocalSaturationAfterFailover:
    """A local B refusal must not erase A's actual attempt."""

    def _context(self, config: GatewayConfig, route: Any) -> Any:
        from llm_rosetta_gateway.proxy import lifecycle

        ctx = lifecycle.LifecycleContext(
            config=config,
            app=None,
            request_id="req-local-after-failover",
            entry_id="entry-local-after-failover",
            model_type="llm",
            body=dict(_REQUEST),
        )
        ctx.note_route(provider_name=route.provider_name)
        return ctx

    def test_json_preserves_started_after_real_a_refusal(self):
        from llm_rosetta_gateway.proxy import lifecycle
        from llm_rosetta_gateway.transport import LaneSaturatedError

        class _SaturatingTransport(_Transport):
            async def send(
                self, provider_info: Any, url: str, body: Any, **kw: Any
            ) -> Any:
                if provider_info.base_url == "https://b.test":
                    raise LaneSaturatedError(
                        "full", provider="b", upstream_attempt="not_started"
                    )
                return await super().send(provider_info, url, body, **kw)

        config = _config()
        selection = config.selection_context("m", "chat_completions")
        route, pinfo = config.resolve(selection)
        ctx = self._context(config, route)
        token = lifecycle._lifecycle_var.set(ctx)
        try:

            async def _go():
                return await handle_non_streaming(
                    route,
                    pinfo,
                    dict(_REQUEST),
                    selection=selection,
                    transport=_SaturatingTransport(_refused()),
                    metadata_store=ProviderMetadataStore(),
                    config=config,
                )

            with pytest.raises(LaneSaturatedError):
                asyncio.run(_go())
        finally:
            lifecycle._lifecycle_var.reset(token)
        assert ctx.upstream_attempt == "started"
        # The inner proxy deliberately does not own the outer local-capacity
        # response; instrumented_handler records that at the request boundary.
        assert ctx.local_capacity is False

    def test_stream_preserves_started_after_real_a_refusal(self):
        from llm_rosetta_gateway.proxy import lifecycle
        from llm_rosetta_gateway.transport import LaneSaturatedError

        class _SaturatingStreamTransport(_StreamTransport):
            async def send_streaming(
                self, provider_info: Any, url: str, body: Any, **kw: Any
            ) -> Any:
                if provider_info.base_url == "https://b.test":
                    raise LaneSaturatedError(
                        "full", provider="b", upstream_attempt="unknown"
                    )
                return await super().send_streaming(provider_info, url, body, **kw)

        config = _config()
        selection = config.selection_context("m", "chat_completions")
        route, pinfo = config.resolve(selection)
        ctx = self._context(config, route)
        token = lifecycle._lifecycle_var.set(ctx)
        try:

            async def _go():
                return await handle_streaming(
                    route,
                    pinfo,
                    {**_REQUEST, "stream": True},
                    reported_model="m",
                    selection=selection,
                    transport=_SaturatingStreamTransport(_stream_refused()),
                    metadata_store=ProviderMetadataStore(),
                    config=config,
                )

            with pytest.raises(LaneSaturatedError):
                asyncio.run(_go())
        finally:
            lifecycle._lifecycle_var.reset(token)
        assert ctx.upstream_attempt == "started"
        # The inner proxy deliberately does not own the outer local-capacity
        # response; instrumented_handler records that at the request boundary.
        assert ctx.local_capacity is False


class TestTheRequestLog:
    """The row must name the provider whose bytes the client received.

    The lifecycle records the first choice before the proxy runs; nothing but
    the failover itself updates it, so this is exactly the wiring that would
    rot silently.
    """

    def test_the_logged_provider_becomes_the_one_that_served(self):
        from llm_rosetta_gateway.proxy import lifecycle

        config = _config()
        selection = config.selection_context("m", "chat_completions")
        route, pinfo = config.resolve(selection)
        ctx = lifecycle.LifecycleContext(
            config=config,
            app=None,
            request_id="req-1",
            entry_id="entry-1",
            model_type="llm",
            body=dict(_REQUEST),
        )
        ctx.note_route(provider_name=route.provider_name)
        token = lifecycle._lifecycle_var.set(ctx)
        try:
            transport = _Transport(_refused(), _ok())

            async def _go():
                return await handle_non_streaming(
                    route,
                    pinfo,
                    dict(_REQUEST),
                    selection=selection,
                    transport=transport,
                    metadata_store=ProviderMetadataStore(),
                    config=config,
                )

            asyncio.run(_go())
        finally:
            lifecycle._lifecycle_var.reset(token)

        assert ctx.provider_name == "b"

    def _logged_lane(self, config: GatewayConfig, transport: _Transport):
        """Drive one request under a lifecycle context and return it."""
        from llm_rosetta_gateway.proxy import lifecycle

        selection = config.selection_context("m", "chat_completions")
        route, pinfo = config.resolve(selection)
        body = dict(_REQUEST)
        if route.upstream_model:
            body["model"] = route.upstream_model
        ctx = lifecycle.LifecycleContext(
            config=config,
            app=None,
            request_id="req-1",
            entry_id="entry-1",
            model_type="llm",
            body=dict(_REQUEST),
        )
        ctx.note_route(provider_name=route.provider_name)

        async def _go():
            await handle_non_streaming(
                route,
                pinfo,
                body,
                selection=selection,
                transport=transport,
                metadata_store=ProviderMetadataStore(),
                config=config,
            )

        token = lifecycle._lifecycle_var.set(ctx)
        try:
            asyncio.run(_go())
        finally:
            lifecycle._lifecycle_var.reset(token)
        return ctx

    def test_the_row_names_the_lane_that_answered(self):
        ctx = self._logged_lane(_two_lane_config(), _Transport(_server_error(), _ok()))

        assert (ctx.provider_name, ctx.upstream_model) == ("a", "eco")

    def test_a_second_hop_is_not_overwritten_by_the_first(self):
        """The outermost record runs last; it must not rewind the row."""
        ctx = self._logged_lane(
            _two_lane_config(),
            _Transport(_server_error(), _server_error(), _ok()),
        )

        assert (ctx.provider_name, ctx.upstream_model) == ("b", None)


class _PartialStream:
    """An upstream that starts answering, then dies."""

    status_code = 200

    def __init__(self, chunks: list[dict[str, Any]], exc: BaseException) -> None:
        self._chunks = list(chunks)
        self._exc = exc

    @property
    def is_error(self) -> bool:
        return False

    async def read_error(self) -> str:  # pragma: no cover - never an error status
        return ""

    async def close(self) -> None:
        pass

    async def __aenter__(self) -> Any:
        return self

    async def __aexit__(self, *exc: object) -> None:
        pass

    def __aiter__(self) -> Any:
        return self

    async def __anext__(self) -> Any:
        if self._chunks:
            return self._chunks.pop(0)
        raise self._exc


def _first_chunk() -> dict[str, Any]:
    return {
        "id": "c1",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}}],
    }


async def _drain(response: Any) -> str:
    """Read the SSE bytes a client would receive.

    The generator writes its terminal error events and then re-raises for the
    server layer, so the bytes a client got are collected either way.
    """
    out: list[str] = []
    try:
        async for chunk in response._generator:  # noqa: SLF001 - the only reader
            out.append(chunk if isinstance(chunk, str) else chunk.decode())
    except Exception:  # noqa: BLE001 - the terminal events are already collected
        pass
    return "".join(out)


class TestTheMidStreamHalf:
    """A failure after the first event must never move provider.

    Nothing can be taken back once bytes are on the wire, so this holds only
    because the failover is decided above the ``StreamingResponse``.  Moving
    that call into the generator later would duplicate output rather than
    change a status code, which is why it gets its own guard.
    """

    def test_a_failure_after_the_first_event_ends_the_stream(self):
        from llm_rosetta_gateway._vendor.httpserver import StreamingResponse

        config = _config(providers=("a", "b", "c"), opt_in=True)
        transport = _StreamTransport(
            _stream_refused(),
            _PartialStream([_first_chunk()], RuntimeError("connection reset")),
            _ok(),
        )

        response, profile = _run_stream(config, transport)
        assert isinstance(response, StreamingResponse)
        body = asyncio.run(_drain(response))

        # The refused provider failed over once; the mid-stream failure did
        # not fail over again, so the third provider was never contacted.
        assert transport.calls == ["https://a.test", "https://b.test"]
        assert profile["failover"]["to"] == "b"
        # The client got what B produced, then a terminal error event.
        assert "hi" in body
        assert "error" in body.lower()


class TestTheConfigFile:
    """The flag has to come from the file an operator edits.

    Every other test assigns ``config.model_failover`` by hand, which
    leaves the parsing path — the only one production uses — untested.
    """

    def test_a_model_entry_can_opt_in(self):
        config = GatewayConfig(
            {
                "providers": {
                    "a": {
                        "type": "chat_completions",
                        "api_key": "sk-a",
                        "base_url": "https://a.test",
                    }
                },
                "models": {"m": {"provider": "a", "failover_on_error": True}},
            }
        )

        assert config.model_failover == {"m": True}

    def test_the_old_quota_key_still_opts_in(self):
        """``failover_on_quota`` is the older spelling; existing configs keep working."""
        config = GatewayConfig(
            {
                "providers": {
                    "a": {
                        "type": "chat_completions",
                        "api_key": "sk-a",
                        "base_url": "https://a.test",
                    }
                },
                "models": {"m": {"provider": "a", "failover_on_quota": True}},
            }
        )

        assert config.model_failover == {"m": True}

    def test_an_explicit_false_opts_out(self):
        """A model turns failover off with either spelling of the key."""
        for key in ("failover_on_error", "failover_on_quota"):
            config = GatewayConfig(
                {
                    "providers": {
                        "a": {
                            "type": "chat_completions",
                            "api_key": "sk-a",
                            "base_url": "https://a.test",
                        }
                    },
                    "models": {"m": {"provider": "a", key: False}},
                }
            )
            assert config.model_failover == {}

    def test_the_default_is_on(self):
        config = GatewayConfig(
            {
                "providers": {
                    "a": {
                        "type": "chat_completions",
                        "api_key": "sk-a",
                        "base_url": "https://a.test",
                    }
                },
                "models": {"m": "a"},
            }
        )

        assert config.model_failover == {"m": True}

    def test_a_conflicting_pair_is_refused(self):
        """Naming both spellings with different values is an error, not a coin flip."""
        with pytest.raises(ValueError, match="failover_on_error=True"):
            GatewayConfig(
                {
                    "providers": {
                        "a": {
                            "type": "chat_completions",
                            "api_key": "sk-a",
                            "base_url": "https://a.test",
                        }
                    },
                    "models": {
                        "m": {
                            "provider": "a",
                            "failover_on_error": True,
                            "failover_on_quota": False,
                        }
                    },
                }
            )

    @pytest.mark.parametrize("bad", ("false", 0, 1, "true"))
    def test_a_non_boolean_is_refused(self, bad):
        """A quoted or numeric value must not silently enable or disable it."""
        with pytest.raises(ValueError, match="non-boolean"):
            GatewayConfig(
                {
                    "providers": {
                        "a": {
                            "type": "chat_completions",
                            "api_key": "sk-a",
                            "base_url": "https://a.test",
                        }
                    },
                    "models": {"m": {"provider": "a", "failover_on_error": bad}},
                }
            )


def _group_route(
    keys: str | None, channels=("one", "two"), *, shim="chat_completions", third=False
):
    return GatewayConfig(
        {
            "provider_groups": {
                "g": {
                    **({"api_key": keys} if keys is not None else {}),
                    "channels": {
                        name: {"type": shim, "base_url": f"https://{name}.test"}
                        for name in channels
                    },
                }
            },
            "providers": {
                "third": {
                    "type": "chat_completions",
                    "base_url": "https://third.test",
                    "api_key": "placeholder",
                }
            }
            if third
            else {},
            "models": {
                "m": {
                    "providers": [
                        *(f"g/{name}" for name in channels),
                        *(["third"] if third else []),
                    ]
                }
            },
        }
    )


class TestTheCredentialWalk:
    """A credential refusal excludes that account; the walk continues.

    Four accounts, two unpaid and two healthy: the request must reach a
    healthy one.  The walk is bounded by the route — every refusal adds its
    provider to the exclusion set and the resolver picks from what is left —
    not by a retry count.  The count is why the operator's request came back
    402 after two hops with two healthy lanes untouched.
    """

    def test_a_second_refusal_reaches_the_third_provider(self):
        """The retry budget used to end the request on the second refusal.

        The operator's route held four accounts: two unpaid (a reseller and
        the vendor), two healthy.  The walk stopped after the second 402 and
        returned it, although both healthy accounts were in the route.
        """
        config = _config(providers=("a", "b", "c"), opt_in=True)
        transport = _Transport(_refused(), _refused(), _ok())

        response, profile = _run(config, transport)

        assert response.status_code == 200
        assert transport.calls == [
            "https://a.test",
            "https://b.test",
            "https://c.test",
        ]
        assert profile["failover"]["to"] == "b"
        assert profile["failover"]["profile"]["failover"]["to"] == "c"

    def test_two_unpaid_accounts_do_not_end_a_four_lane_route(self):
        """The production shape: 402 twice, then a healthy lane must serve."""
        config = _config(providers=("a", "b", "c", "d"), probe=False, opt_in=True)
        transport = _Transport(_payment_required(), _payment_required(), _ok())

        response, profile = _run(config, transport)

        assert response.status_code == 200
        assert transport.calls == [
            "https://a.test",
            "https://b.test",
            "https://c.test",
        ]
        assert profile["failover"]["profile"]["failover"]["to"] == "c"

    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize("first, sibling", [("one", "two"), ("two", "one")])
    @pytest.mark.parametrize("credential_refusal", [True, False])
    def test_group_refusal_excludes_only_its_scope(
        self, first, sibling, credential_refusal, stream
    ):
        def channel(name):
            return {"type": "chat_completions", "base_url": f"https://{name}.test"}

        # Identical placeholder strings do not make independent scopes one.
        config = GatewayConfig(
            {
                "provider_groups": {
                    "g": {
                        "api_key": "placeholder",
                        "channels": {name: channel(name) for name in ("one", "two")},
                    }
                },
                "providers": {"third": {**channel("third"), "api_key": "placeholder"}},
                "models": {"m": {"providers": [f"g/{first}", f"g/{sibling}", "third"]}},
            }
        )
        refusal = _payment_required() if credential_refusal else _server_error()
        if stream:
            transport = _StreamTransport(
                _ErrorStream(refusal.status_code, refusal.error_text), _EmptyStream()
            )
            response, _ = _run_stream(config, transport)
        else:
            transport = _Transport(refusal, _ok())
            response, _ = _run(config, transport)

        assert response.status_code == 200
        next_provider = "third" if credential_refusal else sibling
        assert transport.calls == [
            f"https://{first}.test",
            f"https://{next_provider}.test",
        ]

    @pytest.mark.parametrize("stream", [False, True], ids=["json", "pre-event-sse"])
    @pytest.mark.parametrize("pinned", [False, True], ids=["unpinned", "hard-pin"])
    def test_project_denial_leaves_the_shared_key_usable(self, stream, pinned):
        config = _group_route("placeholder", ("alpha", "beta"))
        refusal = _forbidden(
            b'{"error":{"status":"PERMISSION_DENIED","details":['
            b'{"@type":"type.googleapis.com/google.rpc.ErrorInfo",'
            b'"reason":"USER_PROJECT_DENIED","metadata":{"consumer":"projects/alpha"}}]}}'
        )
        pin = "g/alpha" if pinned else None
        if stream:
            transport = _StreamTransport(
                _ErrorStream(403, refusal.error_text), _EmptyStream()
            )
            response, _ = _run_stream(config, transport, pin=pin)
        else:
            transport = _Transport(refusal, _ok())
            response, _ = _run(config, transport, pin=pin)
        assert response.status_code == (403 if pinned else 200)
        assert transport.calls == (
            ["https://alpha.test"]
            if pinned
            else ["https://alpha.test", "https://beta.test"]
        )
        assert transport.credentials == ["placeholder"] * len(transport.calls)

    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize("keyless", [False, True], ids=["ring", "keyless"])
    def test_group_only_tries_a_usable_sibling(self, stream, keyless):
        shim = ProviderShim(
            name="group-test--chat_completions",
            format="chat_completions",
            connection=ConnectionConfig(keyless=keyless),
        )
        register_shim(shim)
        try:
            config = _group_route(None if keyless else "spent,healthy", shim=shim.name)
            refusal = _refused() if keyless else _payment_required()
            if stream:
                transport = _StreamTransport(
                    _ErrorStream(refusal.status_code, refusal.error_text),
                    _EmptyStream(),
                )
                response, _ = _run_stream(config, transport)
            else:
                transport = _Transport(refusal, _ok())
                response, _ = _run(config, transport)
            assert response.status_code == 200
            assert transport.calls == ["https://one.test", "https://two.test"]
            assert transport.credentials == (
                [None, None] if keyless else ["spent", "healthy"]
            )
        finally:
            unregister_shim(shim.name)

    @pytest.mark.parametrize("stream", [False, True])
    def test_group_ring_does_not_widen_a_pin(self, stream):
        config = _group_route("spent,healthy", third=True)
        refusal = _payment_required()
        if stream:
            transport = _StreamTransport(_ErrorStream(402, refusal.error_text))
            response, _ = _run_stream(config, transport, pin="g/one")
        else:
            transport = _Transport(refusal)
            response, _ = _run(config, transport, pin="g/one")
        assert response.status_code == 402
        assert transport.calls == ["https://one.test"]

    @pytest.mark.parametrize(
        "client", [None, "same-client"], ids=["rotation", "affinity"]
    )
    def test_group_walk_stops_after_distinct_eligible_keys(self, client):
        config = _group_route("a,a,b,disabled", ("one", "two", "three"))
        config.providers["g/one"].key_ring.set_usable(lambda key: key != "disabled")
        transport = _Transport(_payment_required(), _payment_required())
        response, _ = _run(config, transport, client=client)
        assert response.status_code == 402
        assert transport.calls == ["https://one.test", "https://two.test"]
        assert set(transport.credentials) == {"a", "b"}
        # No process-wide demotion: another request can still use these keys.
        assert config.providers["g/one"].key_ring.any_usable()

    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize("third", [False, True], ids=["exhausted", "independent"])
    def test_alternative_removed_before_send_walks_remaining_route(self, stream, third):
        config = _group_route("spent,healthy", ("one", "two", "three"), third=third)
        refusal = _payment_required()

        prepared = []

        class RefreshAtSibling(_StreamTransport):
            def refresh(self, provider_info):
                prepared.append(provider_info.config_name)
                if provider_info.config_name == "g/two":
                    provider_info.key_ring.refresh("spent")

            async def send(self, provider_info, url, body, **kw):
                self.refresh(provider_info)
                return await super().send(provider_info, url, body, **kw)

            async def send_streaming(self, provider_info, url, body, **kw):
                self.refresh(provider_info)
                return await super().send_streaming(provider_info, url, body, **kw)

        transport = RefreshAtSibling(
            _ErrorStream(402, refusal.error_text) if stream else refusal,
            _EmptyStream() if stream else _ok(),
        )
        response, profile = (_run_stream if stream else _run)(config, transport)
        assert prepared == (
            ["g/one", "g/two", "third"] if third else ["g/one", "g/two"]
        )
        if third:
            assert response.status_code == 200
            assert transport.calls == ["https://one.test", "https://third.test"]
            assert transport.credentials == ["spent", "placeholder"]
            assert profile["failover"]["from"] == "g/one"
            assert profile["failover"]["to"] == "third"
            assert "failover" not in profile["failover"]["profile"]
        else:
            assert response.status_code == 402
            assert response.body == refusal.raw_content
            assert transport.calls == ["https://one.test"]
            assert "failover" not in profile

    def test_a_transport_that_did_not_select_a_key_cannot_exclude_the_ring(self):
        config = _group_route("one-key")
        # Seed a stale credential in the calling task, as a preflight could.
        config.providers["g/one"].auth_headers()

        class WithoutGatewayAuth(_Transport):
            async def send(self, provider_info, url, body, **kw):
                self.calls.append(provider_info.base_url)
                return _payment_required() if len(self.calls) == 1 else _ok()

        transport = WithoutGatewayAuth()
        response, _ = _run(config, transport)
        assert response.status_code == 200
        assert transport.calls == ["https://one.test", "https://two.test"]

    def test_every_account_refusing_still_reports_the_refusal(self):
        """The walk is bounded by the route: four lanes, four refusals, one answer."""
        config = _config(providers=("a", "b", "c", "d"), probe=False, opt_in=True)
        transport = _Transport(
            _payment_required(),
            _payment_required(),
            _payment_required(),
            _payment_required(),
        )

        response, profile = _run(config, transport)

        assert response.status_code == 402
        assert transport.calls == [
            "https://a.test",
            "https://b.test",
            "https://c.test",
            "https://d.test",
        ]


class TestTheBalancePark:
    """A 402 the probe reads as a spent balance is not tried again.

    The rate-limit ladder is the wrong clock for a prepaid account: it put
    the lane back every few minutes, and each revival cost the client a full
    request upload before the failover.  The park has no expiry, so the
    second request must not reach the lane at all.
    """

    def _config(self) -> GatewayConfig:
        config = _config(probe=True, opt_in=True)
        for name in ("a", "b"):
            config.providers[name].quota_probe_impl = _BalanceProbe()
        return config

    def test_the_second_request_does_not_reach_the_parked_lane(self):
        from llm_rosetta_gateway.quota.state import QUOTA_STATE

        config = self._config()
        first = _Transport(_payment_required(), _ok())

        response, profile = _run(config, first)

        assert response.status_code == 200
        assert first.calls == ["https://a.test", "https://b.test"]
        identity = config.providers["a"].quota_identity
        assert identity is not None
        block = QUOTA_STATE.provider_block(identity)
        assert block is not None
        assert block.permanent is True
        # The 429 ladder never counted it: a balance is not a rate limit.
        assert QUOTA_STATE.rate_limits.sunk("a") is False

        second = _Transport(_ok())
        response, profile = _run(config, second)

        assert response.status_code == 200
        assert second.calls == ["https://b.test"]
        assert "failover" not in profile, "nothing was refused this time"


def _two_lane_config() -> GatewayConfig:
    """One provider with two lanes, and a third provider that would outbid one.

    ``a/fast`` carries the weight that makes it the first pick; ``b`` outbids
    ``a/eco`` in any plain re-selection, so a test that sees ``eco`` served has
    proven the sibling was tried first, not that the weights happened to agree.
    """
    return _config(
        providers=("a", "b"),
        lanes=[
            {"name": "a", "upstream_model": "fast", "weight": 100},
            {"name": "a", "upstream_model": "eco"},
            {"name": "b", "weight": 9},
        ],
    )


class TestTheSiblingLane:
    """A content-level refusal is about one upstream model, not its key (#1430).

    The lane that answered leaves the route; the provider's other lanes stay
    in it, and they are tried before another provider — the same account, the
    same base URL, so the cheapest retry is also the most likely to work.
    """

    def test_a_5xx_is_retried_on_the_sibling_lane(self):
        transport = _Transport(_server_error(), _ok())

        response, profile = _run(_two_lane_config(), transport)

        assert response.status_code == 200
        # ``b`` outweighs ``eco``: only the sibling pin can have chosen it.
        assert transport.models == ["fast", "eco"]
        failover = profile["failover"]
        assert (failover["from"], failover["from_lane"]) == ("a", "fast")
        assert (failover["to"], failover["to_lane"]) == ("a", "eco")
        assert failover["scope"] == "lane"

    def test_a_429_takes_both_lanes_out_and_another_provider_serves(self):
        """A quota refusal is one credential's state: the sibling shares it."""
        transport = _Transport(_refused(), _ok())

        response, profile = _run(_two_lane_config(), transport)

        assert response.status_code == 200
        assert transport.models == ["fast", "m"]
        assert profile["failover"]["to"] == "b"
        assert profile["failover"]["scope"] == "credential"

    def test_both_lanes_refusing_reaches_another_provider(self):
        transport = _Transport(_server_error(), _server_error(), _ok())

        response, profile = _run(_two_lane_config(), transport)

        assert response.status_code == 200
        assert transport.models == ["fast", "eco", "m"]
        outer = profile["failover"]
        assert (outer["from_lane"], outer["to_lane"]) == ("fast", "eco")
        inner = outer["profile"]["failover"]
        assert (inner["from_lane"], inner["to"]) == ("eco", "b")

    def test_the_content_level_budget_stops_at_three_attempts(self):
        transport = _Transport(_server_error(), _server_error(), _server_error(), _ok())

        response, _profile = _run(_two_lane_config(), transport)

        assert response.status_code == 500
        assert transport.models == ["fast", "eco", "m"]

    def test_the_refused_lane_is_the_one_selection_chose_not_the_route_alias(self):
        """The lane key comes from the selection, not from the route.

        A model-level ``upstream_model`` alias is what a request is sent as, not
        which candidate was picked: a key read off the route would name a lane
        no candidate has, exclude nothing, and retry the lane that just
        refused.
        """
        config = GatewayConfig(
            {
                "providers": {
                    name: {
                        "type": "chat_completions",
                        "api_key": f"sk-{name}",
                        "base_url": f"https://{name}.test",
                    }
                    for name in ("a", "b")
                },
                "models": {
                    "m": {
                        "providers": [{"name": "a", "weight": 100}, {"name": "b"}],
                        "upstream_model": "alias",
                    }
                },
            }
        )
        config.model_failover = {"m": True}
        transport = _Transport(_server_error(), _ok())

        response, profile = _run(config, transport)

        assert response.status_code == 200
        # ``a`` was tried once: the lane key matched the candidate that
        # refused, so the retry moved to ``b`` instead of repeating ``a``.
        assert transport.calls == ["https://a.test", "https://b.test"]
        assert profile["failover"]["to"] == "b"

    def test_a_route_of_single_lane_providers_is_bounded(self):
        """Every provider has one lane, so each sibling step lands elsewhere.

        Counting kinds rather than steps let this shape walk the whole route:
        the first provider had no sibling, so ``lane_retried`` never became
        true and every refusal bought another hop.
        """
        config = _config(providers=("a", "b", "c", "d"))
        transport = _Transport(_server_error(), _server_error(), _server_error())

        response, profile = _run(config, transport)

        assert response.status_code == 500
        assert transport.calls == [
            "https://a.test",
            "https://b.test",
            "https://c.test",
        ]
        assert profile["failover"]["profile"]["failover"]["to"] == "c"

    def test_the_same_bound_holds_when_the_client_asked_for_a_stream(self):
        """One decision serves both transports, so the bound is shared."""
        config = _config(providers=("a", "b", "c", "d"))
        transport = _StreamTransport(
            _ErrorStream(500, "boom"),
            _ErrorStream(500, "boom"),
            _ErrorStream(500, "boom"),
        )

        response, _profile = _run_stream(config, transport)

        assert response.status_code == 500
        assert transport.calls == [
            "https://a.test",
            "https://b.test",
            "https://c.test",
        ]

    def test_a_provider_with_one_lane_falls_through_to_another(self):
        config = _config(
            providers=("a", "b"),
            lanes=[{"name": "a", "upstream_model": "fast"}, {"name": "b"}],
        )
        transport = _Transport(_server_error(), _ok())

        response, profile = _run(config, transport)

        assert response.status_code == 200
        assert transport.models == ["fast", "m"]
        # The refusal was lane-scoped; the provider simply had no sibling.
        assert profile["failover"]["scope"] == "lane"
        assert profile["failover"]["to"] == "b"


class TestTheRetryBody:
    """The second provider gets its own upstream model name."""

    def test_the_alias_of_the_serving_provider_is_used(self):
        config = GatewayConfig(
            {
                "providers": {
                    name: {
                        "type": "chat_completions",
                        "api_key": f"sk-{name}",
                        "base_url": f"https://{name}.test",
                    }
                    for name in ("a", "b")
                },
                "models": {
                    "m": {
                        "providers": [
                            {"name": "a", "upstream_model": "alias-a"},
                            {"name": "b", "upstream_model": "alias-b"},
                        ],
                        "failover_on_quota": True,
                    }
                },
            }
        )
        for name in ("a", "b"):
            pinfo = config.providers[name]
            pinfo.quota_probe = "p-alias"
            pinfo.quota_probe_impl = _Probe()
        transport = _Transport(_refused(), _ok())

        response, _profile = _run(config, transport)

        assert response.status_code == 200
        assert transport.models == ["alias-a", "alias-b"]


class TestTheRouteWiring:
    """Both handlers only learn to fail over if the route hands them the
    config.  Nothing else in the suite drives a request through
    ``_proxy_handler``, so dropping either argument would turn the feature off
    in production and leave every test green."""

    @staticmethod
    def _drive(monkeypatch: Any, stream: bool) -> dict[str, Any]:
        from unittest.mock import MagicMock

        import llm_rosetta_gateway.app as app_module
        from llm_rosetta_gateway.proxy import lifecycle
        from llm_rosetta_gateway._vendor.httpserver import StreamingResponse

        config = _config()
        captured: dict[str, Any] = {}
        body = {
            "model": "m",
            "stream": stream,
            "messages": [{"role": "user", "content": "hi"}],
        }

        async def _fake_stream_handler(*args: Any, **kwargs: Any) -> Any:
            captured.update(kwargs)
            return StreamingResponse(
                _empty_body(), content_type="text/event-stream"
            ), {}

        async def _fake_plain_handler(*args: Any, **kwargs: Any) -> Any:
            captured.update(kwargs)
            return JSONResponse({"ok": True}), {}

        monkeypatch.setattr(
            app_module.routes_llm, "handle_streaming", _fake_stream_handler
        )
        monkeypatch.setattr(
            app_module.routes_llm, "handle_non_streaming", _fake_plain_handler
        )

        ctx = lifecycle.LifecycleContext(
            config=config,
            app=None,
            request_id="req-wiring",
            entry_id="entry-wiring",
            model_type="llm",
            body=dict(body),
        )
        token = lifecycle._lifecycle_var.set(ctx)
        try:
            request = MagicMock()
            request.headers = {}
            request.json.return_value = dict(body)
            request.app.gateway_config = config
            request.app.metadata_store = MagicMock()
            request.app.metrics = None
            request.app.request_log = None
            request.app.persistence = None
            request.app.capture_state = None
            request.app.transport = MagicMock()

            asyncio.run(app_module._proxy_handler(request, "chat_completions"))
        finally:
            lifecycle._lifecycle_var.reset(token)
        return captured

    def test_the_streaming_handler_receives_the_config(self, monkeypatch):
        assert self._drive(monkeypatch, stream=True)["config"] is not None

    def test_the_plain_handler_receives_the_config(self, monkeypatch):
        assert self._drive(monkeypatch, stream=False)["config"] is not None


async def _empty_body() -> Any:
    """An SSE body that yields nothing."""
    return
    yield  # pragma: no cover - makes this an async generator


class _ExplodingTransport(_Transport):
    """Fails the second attempt the way an unexpected error would."""

    def __init__(self, *responses: Any) -> None:
        super().__init__(*responses)
        self._remaining = len(responses)

    async def send(self, provider_info: Any, url: str, body: Any, **kw: Any) -> Any:
        if self.calls:
            provider_info.auth_headers()
            self.calls.append(provider_info.base_url)
            raise RuntimeError("upstream exploded")
        return await super().send(provider_info, url, body, **kw)


class _ExplodingStreamTransport(_StreamTransport):
    """Fails the second streaming attempt the way an unexpected error would."""

    async def send_streaming(
        self, provider_info: Any, url: str, body: Any, **kw: Any
    ) -> Any:
        if self.calls:
            provider_info.auth_headers()
            self.calls.append(provider_info.base_url)
            raise RuntimeError("upstream exploded")
        return await super().send_streaming(provider_info, url, body, **kw)


class TestTheFailurePath:
    """A failure produced by the provider that ran belongs to it.

    The row used to keep the refused provider when the second attempt raised,
    so a 500 from B was attributed to A — the one place the "row names the
    server" invariant did not hold.
    """

    def test_a_raising_second_attempt_still_moves_the_log(self):
        from llm_rosetta_gateway.proxy import lifecycle

        config = _config()
        selection = config.selection_context("m", "chat_completions")
        route, pinfo = config.resolve(selection)
        ctx = lifecycle.LifecycleContext(
            config=config,
            app=None,
            request_id="req-raise",
            entry_id="entry-raise",
            model_type="llm",
            body=dict(_REQUEST),
        )
        ctx.note_route(provider_name=route.provider_name)
        token = lifecycle._lifecycle_var.set(ctx)
        transport = _ExplodingTransport(_refused())
        try:

            async def _go():
                return await handle_non_streaming(
                    route,
                    pinfo,
                    dict(_REQUEST),
                    selection=selection,
                    transport=transport,
                    metadata_store=ProviderMetadataStore(),
                    config=config,
                )

            try:
                asyncio.run(_go())
            except RuntimeError:
                pass
            else:  # pragma: no cover - the failure this test exists for
                raise AssertionError("the second attempt was expected to raise")
        finally:
            lifecycle._lifecycle_var.reset(token)

        assert transport.calls[-1] == "https://b.test"
        assert ctx.provider_name == "b"

    def test_a_raising_stream_attempt_still_moves_the_log(self):
        """The streaming twin: same failure, same obligation."""
        from llm_rosetta_gateway.proxy import lifecycle

        config = _config()
        selection = config.selection_context("m", "chat_completions")
        route, pinfo = config.resolve(selection)
        ctx = lifecycle.LifecycleContext(
            config=config,
            app=None,
            request_id="req-stream-raise",
            entry_id="entry-stream-raise",
            model_type="llm",
            body=dict(_REQUEST),
        )
        ctx.note_route(provider_name=route.provider_name)
        token = lifecycle._lifecycle_var.set(ctx)
        transport = _ExplodingStreamTransport(_stream_refused())
        try:

            async def _go():
                return await handle_streaming(
                    route,
                    pinfo,
                    {**_REQUEST, "stream": True},
                    reported_model="m",
                    selection=selection,
                    transport=transport,
                    metadata_store=ProviderMetadataStore(),
                    config=config,
                )

            try:
                asyncio.run(_go())
            except RuntimeError:
                pass
            else:  # pragma: no cover - the failure this test exists for
                raise AssertionError("the second attempt was expected to raise")
        finally:
            lifecycle._lifecycle_var.reset(token)

        assert transport.calls[-1] == "https://b.test"
        assert ctx.provider_name == "b"

    def test_a_bookkeeping_failure_does_not_replace_the_client_error(self):
        """The record is best-effort: the answer always wins.

        `record_failover` runs from a `finally` on the failure path, so an
        exception of its own would otherwise become the error the client sees.
        """
        from llm_rosetta_gateway.proxy import lifecycle

        config = _config()
        selection = config.selection_context("m", "chat_completions")
        route, pinfo = config.resolve(selection)
        ctx = lifecycle.LifecycleContext(
            config=config,
            app=None,
            request_id="req-bookkeeping",
            entry_id="entry-bookkeeping",
            model_type="llm",
            body=dict(_REQUEST),
        )

        def _boom(**kwargs: Any) -> None:
            raise ValueError("bookkeeping exploded")

        # An instance attribute shadows the method: only the failover's own
        # note is made to fail, not the selection that ran before it.  Cast
        # because the attribute's declared type is the bound method.
        cast(Any, ctx).note_route = _boom
        token = lifecycle._lifecycle_var.set(ctx)
        transport = _ExplodingTransport(_refused())
        try:

            async def _go():
                return await handle_non_streaming(
                    route,
                    pinfo,
                    dict(_REQUEST),
                    selection=selection,
                    transport=transport,
                    metadata_store=ProviderMetadataStore(),
                    config=config,
                )

            with pytest.raises(RuntimeError, match="upstream exploded"):
                asyncio.run(_go())
        finally:
            lifecycle._lifecycle_var.reset(token)

        assert transport.calls[-1] == "https://b.test"


class _ConnectionTransport(_Transport):
    """A transport whose first attempt cannot reach the host, then answers.

    A transport failure never becomes an upstream status — nothing was
    received — so it used to skip the refusal path entirely: no count, no
    state change, and a 502 while the routing panel still said "available".
    """

    def __init__(self, *responses: Any, fail_first: bool = True) -> None:
        super().__init__(*responses)
        self.fail_first = fail_first

    def _connect(self, provider_info: Any) -> None:
        if not self.fail_first:
            return
        self.fail_first = False
        from llm_rosetta_gateway.transport import UpstreamConnectionError

        raise UpstreamConnectionError(
            f"Request to {provider_info.base_url} timed out after 300.0s"
        )

    async def send(self, provider_info: Any, url: str, body: Any, **kw: Any) -> Any:
        provider_info.auth_headers()
        self.calls.append(provider_info.base_url)
        self.models.append(body.get("model"))
        self._connect(provider_info)
        return self._responses.pop(0)

    async def send_streaming(
        self, provider_info: Any, url: str, body: Any, **kw: Any
    ) -> Any:
        provider_info.auth_headers()
        self.calls.append(provider_info.base_url)
        self.models.append(body.get("model"))
        self._connect(provider_info)
        return self._responses.pop(0)


class TestATransportFailure:
    """A host that does not answer is a lane refusal, not a dead end."""

    def test_the_decision_names_the_lane_and_not_the_credential(self):
        """A connection is made from one candidate; its siblings use other hosts.

        The scope is what decides how far a mutation reaches, so it is pinned
        on its own: ``CREDENTIAL`` would let one dead host take a healthy
        sibling's own host out of rotation.
        """
        decision = connection_refusal_decision(
            _config().providers["a"],
            UpstreamConnectionError("connection refused"),
            rate_limit=None,
            lane="m",
        )

        assert decision.action is RefusalAction.FAILOVER
        assert decision.scope is RefusalScope.LANE

    def test_json_client_retries_a_stream_only_lane_first_read_failure(self):
        transport = _StreamTransport(_PartialStream([], ConnectionResetError()), _ok())
        response, profile = _run(_stream_required_config(), transport)
        assert response.status_code == 200
        assert transport.calls == ["https://a.test", "https://b.test"]
        assert profile["failover"]["to"] == "b"

    @pytest.mark.parametrize("opt_in, attempts", [(True, 3), (False, 1)])
    def test_buffered_failures_stop_at_the_content_budget(self, opt_in, attempts):
        from llm_rosetta_gateway.quota.state import QUOTA_STATE

        config = _config(providers=("a", "b", "c", "d"), opt_in=opt_in)
        for pinfo in config.providers.values():
            pinfo.stream_required = True
        transport = _StreamTransport(
            *[
                _PartialStream([_first_chunk()], ConnectionResetError("lost stream"))
                for _ in range(4)
            ]
        )
        response, _ = _run(config, transport)
        assert response.status_code == 502
        assert transport.calls == [f"https://{p}.test" for p in "abcd"[:attempts]]
        for p in "abcd"[:attempts]:
            record = QUOTA_STATE.rate_limits.upstream_record(p, "m")
            assert record is not None and record.refusals == 1

    @pytest.mark.parametrize("streaming", [False, True])
    def test_close_failure_does_not_hide_an_http_refusal(self, streaming):
        class FailedClose(_ErrorStream):
            async def close(self):
                raise ConnectionResetError("reset during close")

        config = _stream_required_config()
        config.model_failover = {}
        transport = _StreamTransport(FailedClose(503, "offline"))
        response, _ = (_run_stream if streaming else _run)(config, transport)
        assert response.status_code == 503
        assert transport.calls == ["https://a.test"]

    def test_json_client_retries_a_stream_only_lane_connect_failure(self):
        transport = _ConnectionTransport(_ok())
        response, profile = _run(_stream_required_config(), transport)
        assert response.status_code == 200
        assert transport.calls == ["https://a.test", "https://b.test"]
        assert profile["failover"]["to"] == "b"

    def test_a_host_that_cannot_be_reached_is_tried_elsewhere(self):
        config = _config()
        transport = _ConnectionTransport(_ok())

        response, profile = _run(config, transport)

        assert response.status_code == 200
        assert transport.calls == ["https://a.test", "https://b.test"]
        assert profile["failover"]["from"] == "a"
        assert profile["failover"]["to"] == "b"
        # The record says what happened, not "upstream 502".
        assert "transport" in profile["failover"]["reason"]

    def test_the_lane_is_counted_so_the_panel_stops_calling_it_available(self):
        from llm_rosetta_gateway.routing.eligibility import lane_eligibility

        config = _config()
        transport = _ConnectionTransport(_ok())

        _run(config, transport)

        answer = lane_eligibility(config.providers["a"], "a", lane="m")
        assert answer.sunk is True

    def test_an_opted_out_model_gets_the_502(self):
        config = _config(opt_in=False)
        transport = _ConnectionTransport(_ok())

        response, profile = _run(config, transport)

        assert response.status_code == 502
        assert transport.calls == ["https://a.test"]
        assert "failover" not in profile

    def test_a_stream_that_never_dials_is_served_by_another(self):
        config = _config()
        transport = _ConnectionTransport(_EmptyStream())

        response, profile = _run_stream(config, transport)

        assert response.status_code == 200
        assert transport.calls == ["https://a.test", "https://b.test"]
        assert profile["failover"]["to"] == "b"


def _breaker_config(*providers: str) -> GatewayConfig:
    return GatewayConfig(
        {
            "providers": {
                name: {
                    "type": "chat_completions",
                    "api_key": "test",
                    "base_url": f"https://{name}.test",
                }
                for name in providers
            },
            "models": {
                "m": {"strategy": "affinity_round_robin", "providers": list(providers)}
            },
            "server": {
                "circuit_breaker": {
                    "enabled": True,
                    "error_threshold": 1,
                    "cooldown_seconds": 60,
                }
            },
        }
    )


async def _affinity_request(config, transport, *, stream=False, pin=None):
    from types import SimpleNamespace
    from llm_rosetta_gateway._vendor.httpserver import Request
    from llm_rosetta_gateway.app.routes_llm import handle_chat_completion
    from llm_rosetta_gateway.middleware.auth import api_key_context_var
    from llm_rosetta_gateway.keystore import KeyContext

    headers = {"x-conversation-id": "session-1"}
    if pin:
        headers["x-rosetta-provider-pin"] = pin
    app = SimpleNamespace(
        gateway_config=config,
        metadata_store=ProviderMetadataStore(),
        transport=transport,
    )
    request = Request(
        "POST",
        "/v1/chat/completions",
        "",
        headers,
        json.dumps({**_REQUEST, "stream": stream}).encode(),
        ("127.0.0.1", 42),
        cast(Any, app),
    )
    token = api_key_context_var.set(
        KeyContext(label="test", key_hash="client-key", internal=bool(pin))
    )
    try:
        return await handle_chat_completion(request)
    finally:
        api_key_context_var.reset(token)


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
async def test_affinity_skips_the_provider_that_failed_on_the_previous_request(stream):
    config = _breaker_config("a", "b")
    transport = (
        _StreamTransport(
            _ErrorStream(500, "boom"),
            *[_PartialStream([_first_chunk()], StopAsyncIteration()) for _ in range(2)],
        )
        if stream
        else _Transport(_server_error(), _ok(), _ok())
    )
    for _ in range(2):
        response = await _affinity_request(config, transport, stream=stream)
        assert response.status_code == 200
        if stream:
            assert "[DONE]" in await _drain(response)
        assert config.circuit_breaker_registry.get_or_create("b").failure_count == 1
    assert transport.calls == ["https://b.test", "https://a.test", "https://a.test"]


async def test_open_retry_candidate_does_not_spend_a_retry():
    config = _breaker_config("a", "b", "c")
    config.circuit_breaker_registry.get_or_create("c").record_failure()
    transport = _Transport(_server_error(), _ok())
    response = await _affinity_request(config, transport)
    assert response.status_code == 200
    assert transport.calls == ["https://b.test", "https://a.test"]
    assert config.circuit_breaker_registry.get_or_create("c").failure_count == 1


@pytest.mark.parametrize("pin", [None, "b"])
async def test_no_eligible_alternative_keeps_breaker_response(pin):
    config = _breaker_config("a", "b")
    config.circuit_breaker_registry.get_or_create("b").record_failure()
    if not pin:
        config.circuit_breaker_registry.get_or_create("a").record_failure()
    transport = _Transport()
    response = await _affinity_request(config, transport, pin=pin)
    assert response.status_code == 503
    assert int(response.headers["Retry-After"]) > 0
    assert "Provider 'b'" in response.body.decode()
    assert transport.calls == []


async def test_failed_stream_counts_only_against_the_provider_that_started_it():
    config = _breaker_config("a", "b")
    transport = _StreamTransport(
        _ErrorStream(500, "unavailable"),
        _PartialStream([_first_chunk()], RuntimeError("lost stream")),
    )
    response = await _affinity_request(config, transport, stream=True)
    assert "hi" in await _drain(response)
    assert transport.calls == ["https://b.test", "https://a.test"]
    assert [
        config.circuit_breaker_registry.get_or_create(p).failure_count
        for p in ("b", "a")
    ] == [1, 1]


@pytest.mark.parametrize("pin", [None, "b"])
async def test_pre_event_reset_counts_one_attempt_and_respects_pin(pin):
    config = _breaker_config("a", "b")
    transport = _StreamTransport(
        _PartialStream([], ConnectionResetError("first read reset")),
        _PartialStream([_first_chunk()], StopAsyncIteration()),
    )
    response = await _affinity_request(config, transport, stream=True, pin=pin)
    if pin:
        assert response.status_code == 502
        assert transport.calls == ["https://b.test"]
    else:
        assert response.status_code == 200
        assert "hi" in await _drain(response)
        assert transport.calls == ["https://b.test", "https://a.test"]
    assert [
        config.circuit_breaker_registry.get_or_create(p).failure_count
        for p in ("b", "a")
    ] == [1, 0]


@pytest.mark.parametrize("pin", [None, "b"])
async def test_buffered_read_failure_is_a_single_failed_attempt(pin):
    from llm_rosetta_gateway.quota.state import QUOTA_STATE

    config = _breaker_config("a", "b")
    config.providers["b"].stream_required = True
    transport = _StreamTransport(
        _PartialStream([_first_chunk()], ConnectionResetError("upstream disconnected")),
        _ok(),
    )
    response = await _affinity_request(config, transport, pin=pin)
    assert response.status_code == (502 if pin else 200)
    assert transport.calls == (
        ["https://b.test"] if pin else ["https://b.test", "https://a.test"]
    )
    record = QUOTA_STATE.rate_limits.upstream_record("b", "m")
    assert record is not None and record.refusals == 1
    assert config.circuit_breaker_registry.get_or_create("b").failure_count == 1
    assert config.circuit_breaker_registry.get_or_create("a").failure_count == 0
