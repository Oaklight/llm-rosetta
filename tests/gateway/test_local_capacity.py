"""Local process-lane saturation is a 503, not an upstream failure.

A CLI/agent lane has finite process slots and a bounded queue.  When both are
full the request never reaches the vendor, so the gateway must answer 503 with
``Retry-After`` and a ``local_capacity`` reason, and must keep that refusal out
of the upstream quota/breaker/capacity accounting.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest

from llm_rosetta_gateway._vendor.httpserver import Response
from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.observability.metrics import MetricsCollector
from llm_rosetta_gateway.ops.base import OpsContext
from llm_rosetta_gateway.proxy.lifecycle import instrumented_handler
from llm_rosetta_gateway.transport import LaneSaturatedError


async def _noop_load_body(stream: bool) -> None:
    """Stand-in for the server's request-body loader on a fake request."""
    return None


def _request(app: Any, *, body: dict[str, Any] | None = None) -> Any:
    payload = json.dumps(body or {"model": "m", "messages": []}).encode()
    return SimpleNamespace(
        app=app,
        body=payload,
        json=lambda: json.loads(payload),
        headers={},
        path="/v1/messages",
        state=SimpleNamespace(),
        method="POST",
        _body_state=None,
        _body_source=None,
        _load_body=_noop_load_body,
    )


def _app(metrics: MetricsCollector | None = None) -> Any:
    return SimpleNamespace(
        metrics=metrics,
        persistence=None,
        profiler_state=None,
        ops_ctx=OpsContext(metrics=metrics),
        request_log=None,
    )


def _config(timeout: float = 30.0) -> GatewayConfig:
    config = GatewayConfig({"providers": {}, "models": {}})
    config.upstream_timeout = timeout
    return config


class TestTheSaturatedLaneAnswer:
    async def test_the_lifecycle_answers_503_with_retry_after(self):
        metrics = MetricsCollector()
        request = _request(_app(metrics))
        request.state.is_disconnected = lambda: False

        async def handler(request: Any, config: Any) -> Any:
            raise LaneSaturatedError(
                "local_capacity: claude cannot admit a local process slot",
                provider="claude-school",
                scope="provider",
                retry_after=3,
                limit=1,
                active=1,
                pending=0,
                upstream_attempt="not_started",
            )

        response = await instrumented_handler(
            request, _config(), handler, source_format="messages"
        )

        assert response.status_code == 503
        assert response.headers["Retry-After"] == "3"
        assert response.headers["x-rosetta-local-capacity"] == "local_capacity"
        assert isinstance(response, Response)
        body = json.loads(response.body)
        assert body["error"]["type"] == "api_error"
        assert "local_capacity" in body["error"]["message"]
        assert metrics.total_local_capacity_refusals == 1
        assert metrics.by_local_capacity_provider == {"claude-school": 1}
        # A local refusal never became an upstream request or error count.
        assert metrics.total_requests == 0
        assert metrics.total_errors == 0
        assert metrics.by_status_code == {}

    async def test_a_queued_timeout_keeps_its_reason(self):
        request = _request(_app())

        async def handler(request: Any, config: Any) -> Any:
            raise LaneSaturatedError(
                "local_capacity: timed out",
                provider="claude",
                retry_after=1,
                timed_out=True,
                upstream_attempt="not_started",
            )

        response = await instrumented_handler(
            request, _config(), handler, source_format="messages"
        )
        assert response.status_code == 503
        assert response.headers["Retry-After"] == "1"

    async def test_the_openai_envelope_carries_the_reason_code(self):
        request = _request(_app(), body={"model": "m", "messages": []})

        async def handler(request: Any, config: Any) -> Any:
            raise LaneSaturatedError(
                "full", provider="claude", retry_after=2, upstream_attempt="not_started"
            )

        response = await instrumented_handler(
            request,
            _config(),
            handler,
            source_format="chat_completions",
        )
        assert isinstance(response, Response)
        body = json.loads(response.body)
        assert response.status_code == 503
        assert body["error"]["code"] == "local_capacity"
        assert body["error"]["type"] == "api_error"
        assert response.headers["Retry-After"] == "2"
        assert response.headers["x-rosetta-local-capacity"] == "local_capacity"

    async def test_the_lane_sees_the_request_deadline_and_disconnect(self):
        seen: dict[str, Any] = {}

        async def handler(request: Any, config: Any) -> Any:
            from llm_rosetta_gateway.transport import current_lane_request_context

            ctx = current_lane_request_context()
            assert ctx is not None
            seen["deadline"] = ctx.deadline
            seen["disconnected"] = ctx.is_disconnected
            raise LaneSaturatedError(
                "stop", retry_after=1, upstream_attempt="not_started"
            )

        request = _request(_app())
        request.state.is_disconnected = lambda: True
        response = await instrumented_handler(
            request, _config(), handler, source_format="messages"
        )
        assert response.status_code == 503
        assert seen["deadline"] is not None
        assert seen["disconnected"]() is True


class TestCancellationIsNotAnUpstreamOutcome:
    async def test_a_cancelled_request_is_not_recorded_as_a_500(self):
        import asyncio

        metrics = MetricsCollector()
        request = _request(_app(metrics))

        async def handler(request: Any, config: Any) -> Any:
            raise asyncio.CancelledError()

        with pytest.raises(asyncio.CancelledError):
            await instrumented_handler(
                request, _config(), handler, source_format="messages"
            )
        assert metrics.total_requests == 1
        assert metrics.total_errors == 0
        assert metrics.by_status_code == {499: 1}


class TestLocalCapacityMetrics:
    def test_the_counter_is_separate_from_upstream_errors(self):
        metrics = MetricsCollector()
        metrics.record_local_capacity("claude-school")
        metrics.record_local_capacity("claude-school")
        metrics.record_local_capacity("claude-personal")
        snap = metrics.snapshot()
        assert snap["total_local_capacity_refusals"] == 3
        assert snap["by_local_capacity_provider"] == {
            "claude-school": 2,
            "claude-personal": 1,
        }
        assert snap["total_errors"] == 0
        assert snap["by_status_code"] == {}
        assert metrics.export_counters()["total_local_capacity_refusals"] == 3

        # A subsequent real request is counted normally; the local refusals
        # did not inflate or poison the upstream counters.
        metrics.record_request(
            model="m",
            source="messages",
            target="messages",
            provider_name="claude-school",
            status_code=200,
            duration_ms=1.0,
            is_stream=False,
        )
        assert metrics.total_requests == 1
        assert metrics.total_errors == 0
        assert metrics.by_status_code == {200: 1}
        assert metrics.total_local_capacity_refusals == 3

    def test_a_rebuild_clears_the_live_counter(self):
        from llm_rosetta_gateway.observability.metrics import _RebuildAccumulator

        metrics = MetricsCollector()
        metrics.record_local_capacity("claude")
        _RebuildAccumulator().apply(metrics)
        assert metrics.total_local_capacity_refusals == 0
        assert metrics.by_local_capacity_provider == {}


class TestLocalCapacityDoesNotPoisonOtherAccounting:
    async def test_a_typed_saturation_does_not_record_a_breaker_failure(self):
        """The lane refused before any upstream send: no breaker outcome."""
        from llm_rosetta_gateway.config import GatewayConfig
        from llm_rosetta_gateway.pipelines import typed
        from llm_rosetta_gateway.transport import LaneSaturatedError

        config = GatewayConfig(
            {
                "providers": {
                    "p": {
                        "type": "chat_completions",
                        "api_key": "k",
                        "base_url": "https://p.test",
                    }
                },
                "models": {"m": {"providers": ["p"], "type": "embeddings"}},
            }
        )
        config.upstream_timeout = 30
        breaker = config.circuit_breaker_registry.get_or_create("p")
        metrics = MetricsCollector()
        request = _request(_app(metrics))
        request.app.transport = SimpleNamespace(
            send=lambda *a, **k: (_ for _ in ()).throw(
                LaneSaturatedError(
                    "full", provider="p", retry_after=1, upstream_attempt="not_started"
                )
            )
        )
        request.app.ops_ctx = OpsContext(metrics=metrics)
        handler = typed.TypedHandler(
            model_type="embeddings",
            build_pipeline=lambda s, t: None,
            resolve=lambda config, model: None,
            configured_models=lambda config: [],
            response_usage=lambda fmt, body: {},
        )
        await instrumented_handler(
            request,
            config,
            lambda req, cfg: typed.handle_typed_request(req, cfg, handler),
            source_format="chat_completions",
            model_type="embeddings",
        )
        snap = breaker.get_snapshot()
        assert snap["failure_count"] == 0
        assert snap["state"] != "open"

    async def test_the_stream_gauge_is_released_for_local_capacity(self):
        from llm_rosetta_gateway.ops.proxy import OpsProxyRequest
        from llm_rosetta_gateway.ops.base import OpsContext

        metrics = MetricsCollector()
        metrics.active_streams = 1
        op = OpsProxyRequest(
            OpsContext(metrics=metrics),
            model="m",
            source_provider="messages",
            target_provider="messages",
            provider_name="p",
            is_stream=True,
            status_code=503,
            duration_ms=1.0,
            error_detail="local_capacity",
            profile={
                "request_outcome": "local_capacity",
                "upstream_attempt": "not_started",
                "local_capacity": {"provider": "p", "upstream_attempt": "not_started"},
            },
            count_metrics=False,
        )
        await op.execute()
        assert metrics.active_streams == 0
        assert metrics.total_requests == 0

    async def test_preflight_does_not_swallow_local_capacity(self):
        from llm_rosetta_gateway.proxy.preflight import _run_preflight
        from llm_rosetta_gateway.transport import LaneSaturatedError

        from llm_rosetta_gateway.transport import ProviderInfo
        from llm_rosetta_gateway.transport.provider_info import openai_auth

        class _Transport:
            async def send(self, *args: Any, **kwargs: Any) -> Any:
                raise LaneSaturatedError(
                    "full", provider="p", upstream_attempt="not_started"
                )

            async def send_streaming(self, *args: Any, **kwargs: Any) -> Any:
                raise AssertionError("not used")

            async def close(self) -> None:
                return None

        provider = ProviderInfo(
            name="messages",
            config_name="p",
            api_key="k",
            base_url="https://p.test",
            auth_header_fn=openai_auth,
            url_template="{base_url}/v1/messages",
        )
        with pytest.raises(LaneSaturatedError):
            await _run_preflight(_Transport(), provider, {}, "messages", "m")

    async def test_a_cancelled_request_is_logged_but_not_counted(self):
        import asyncio

        from llm_rosetta_gateway.ops.base import OpsContext

        metrics = MetricsCollector()
        request = _request(_app(metrics))
        request.app.ops_ctx = OpsContext(metrics=metrics)

        async def handler(request: Any, config: Any) -> Any:
            raise asyncio.CancelledError()

        with pytest.raises(asyncio.CancelledError):
            await instrumented_handler(
                request, _config(), handler, source_format="messages"
            )
        # Unknown attempt is conservative for quota, but is not an upstream error.
        assert metrics.total_requests == 1
        assert metrics.total_errors == 0


class TestLocalCapacitySurvivesRebuild:
    async def test_a_rebuilt_counter_keeps_local_capacity_out_of_requests(
        self, tmp_path
    ):
        from llm_rosetta_gateway.observability import (
            MetricsCollector,
            PersistenceManager,
        )
        from llm_rosetta_gateway.observability.request_log import RequestLogEntry

        pm = await PersistenceManager.create(str(tmp_path), backup=False)
        try:
            entry = RequestLogEntry.create(
                model="m",
                source_provider="messages",
                target_provider="messages",
                target_provider_name="claude-school",
                is_stream=True,
                status_code=503,
                duration_ms=1.0,
                profile={
                    "request_outcome": "local_capacity",
                    "upstream_attempt": "not_started",
                    "local_capacity": {
                        "provider": "claude-school",
                        "upstream_attempt": "not_started",
                    },
                },
            )
            await pm.insert_log_entries([entry.to_dict()])
            metrics = MetricsCollector()
            metrics.total_local_capacity_refusals = 1
            metrics.by_local_capacity_provider = {"claude-school": 1}
            metrics.merge_rebuild(
                {
                    "total_requests": 0,
                    "total_errors": 0,
                    "total_streams": 0,
                    "by_status_code": {},
                    "by_model": {},
                    "by_source_provider": {},
                    "by_target_provider": {},
                    "total_local_capacity_refusals": 1,
                    "by_local_capacity_provider": {"claude-school": 1},
                },
                metrics.export_counters(),
            )
            rows = [row async for row in pm.iter_log_rows_for_rebuild()]
            rebuilt = MetricsCollector()
            rebuilt.rebuild_counters(iter(rows))
            assert rebuilt.total_requests == 0
            assert rebuilt.total_errors == 0
            assert rebuilt.total_streams == 0
            assert rebuilt.total_local_capacity_refusals == 1
            assert rebuilt.by_local_capacity_provider == {"claude-school": 1}
        finally:
            await pm.close()


class TestRebuildAccounting:
    def test_local_capacity_rows_are_not_upstream_requests(self):
        from llm_rosetta_gateway.observability.metrics import _RebuildAccumulator

        acc = _RebuildAccumulator()
        acc.add(
            {
                "model": "m",
                "source_provider": "messages",
                "target_provider": "messages",
                "target_provider_name": "claude-school",
                "is_stream": True,
                "status_code": 503,
                "profile": '{"request_outcome": "local_capacity", "upstream_attempt": "not_started", "local_capacity": {"provider": "claude-school", "upstream_attempt": "not_started"}}',
            }
        )
        acc.add(
            {
                "model": "m",
                "source_provider": "messages",
                "target_provider": "messages",
                "is_stream": False,
                "status_code": 200,
                "profile": "{}",
            }
        )
        metrics = MetricsCollector()
        acc.apply(metrics)
        assert metrics.total_requests == 1
        assert metrics.total_errors == 0
        assert metrics.total_streams == 0
        assert metrics.total_local_capacity_refusals == 1
        assert metrics.by_local_capacity_provider == {"claude-school": 1}


class TestAttemptRebuildEquivalence:
    def test_started_local_refusal_rebuild_matches_live_accounting(self):
        from llm_rosetta_gateway.observability.metrics import (
            _RebuildAccumulator,
            request_accounting,
        )

        profile = {
            "request_outcome": "local_capacity",
            "upstream_attempt": "started",
            "local_capacity": {
                "provider": "b",
                "upstream_attempt": "not_started",
            },
        }
        assert request_accounting(profile, 503) == (True, False, False)
        acc = _RebuildAccumulator()
        acc.add(
            {
                "model": "m",
                "source_provider": "messages",
                "target_provider": "messages",
                "target_provider_name": "b",
                "is_stream": False,
                "status_code": 503,
                "profile": profile,
            }
        )
        rebuilt = MetricsCollector()
        acc.apply(rebuilt)
        assert rebuilt.total_requests == 1
        assert rebuilt.total_errors == 0
        assert rebuilt.total_local_capacity_refusals == 1
        assert rebuilt.by_local_capacity_provider == {"b": 1}


class TestGatewayAppDisconnect:
    @staticmethod
    def _eof(app: Any, method: str, path: str) -> Any:
        route = app._initial_route(method, path)
        assert route is not None
        return route.disconnect_on_eof

    def test_the_app_wide_flag_is_the_route_default(self):
        from llm_rosetta_gateway.app.http_app import GatewayApp

        app = GatewayApp(dispatch_disconnect_on_eof=True)
        app.route("/r", methods=["POST"])(lambda request: None)
        app.get("/g")(lambda request: None)

        assert self._eof(app, "POST", "/r") is True
        assert self._eof(app, "GET", "/g") is True

    def test_a_route_may_opt_out_of_the_app_wide_default(self):
        from llm_rosetta_gateway.app.http_app import GatewayApp

        app = GatewayApp(dispatch_disconnect_on_eof=True)
        app.route("/r", methods=["POST"], disconnect_on_eof=False)(lambda request: None)

        assert self._eof(app, "POST", "/r") is False

    def test_the_default_is_off_without_the_setting(self):
        from llm_rosetta_gateway.app.http_app import GatewayApp

        app = GatewayApp()
        app.route("/r", methods=["POST"])(lambda request: None)

        assert self._eof(app, "POST", "/r") is False

    async def test_dispatch_sets_the_predicate_on_the_request(self):
        from llm_rosetta_gateway.app.http_app import GatewayApp

        app = GatewayApp(dispatch_disconnect_on_eof=True)
        seen: dict[str, Any] = {}

        async def handler(request: Any) -> Any:
            seen["disconnected"] = request.state.is_disconnected
            return {"ok": True}

        app.route("/x", methods=["POST"])(handler)
        from llm_rosetta_gateway.app import http_app

        token = http_app._disconnect_var.set(lambda: True)
        try:
            request = _request(app)
            request.path = "/x"
            request.path_params = {}
            response = await app._dispatch(request)
        finally:
            http_app._disconnect_var.reset(token)
        assert response.status_code == 200
        assert seen["disconnected"]() is True


class TestRepeatedCancellation:
    async def test_a_second_cancel_during_the_log_write_keeps_the_row(self):
        """A client can cancel again while the cleanup writes.

        The first cancellation is already propagating.  The request row must
        still land, and the gauge must still pair with its increment.
        """
        import asyncio

        from llm_rosetta_gateway.ops.base import OpsContext
        from llm_rosetta_gateway.proxy import lifecycle

        metrics = MetricsCollector()
        metrics.active_streams = 1
        rows: list[Any] = []
        current: dict[str, Any] = {}

        class _SlowLog:
            cancelled = False

            async def add(self, entry: Any) -> None:
                rows.append(entry)
                if not type(self).cancelled:
                    type(self).cancelled = True
                    current["task"].cancel()
                await asyncio.sleep(0.02)

            async def update_profile(self, *args: Any, **kwargs: Any) -> None:
                return None

        request = _request(_app(metrics))
        request.app.ops_ctx = OpsContext(metrics=metrics, request_log=_SlowLog())

        async def handler(request: Any, config: Any) -> Any:
            ctx = lifecycle.current_lifecycle()
            assert ctx is not None
            ctx.note_route(is_stream=True)
            started.set()
            await asyncio.sleep(10)

        started = asyncio.Event()
        task = asyncio.create_task(
            instrumented_handler(request, _config(), handler, source_format="messages")
        )
        current["task"] = task
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert len(rows) == 1
        assert rows[0].status_code == 499
        assert metrics.active_streams == 0
        assert metrics.total_requests == 1
        assert metrics.total_errors == 0

    async def test_repeated_cancels_still_flush_the_dump_store(self):
        """A dump queued by the failing handler is written after the row."""
        import asyncio

        from llm_rosetta_gateway.ops.base import OpsContext
        from llm_rosetta_gateway.proxy import lifecycle

        metrics = MetricsCollector()
        rows: list[Any] = []
        dumps: list[Any] = []
        current: dict[str, Any] = {}

        class _Store:
            cancelled = False

            async def insert_dump_body(self, *args: Any, **kwargs: Any) -> None:
                dumps.append(("body", args, kwargs))

            async def insert_error_dump(self, *args: Any, **kwargs: Any) -> None:
                dumps.append(("dump", args, kwargs))

            async def add(self, entry: Any) -> None:
                rows.append(entry)
                if not type(self).cancelled:
                    type(self).cancelled = True
                    current["task"].cancel()
                await asyncio.sleep(0.02)

            async def update_profile(self, *args: Any, **kwargs: Any) -> None:
                return None

        request = _request(_app(metrics))
        store = _Store()
        request.app.persistence = store
        request.app.ops_ctx = OpsContext(
            metrics=metrics, request_log=store, persistence=store
        )

        async def handler(request: Any, config: Any) -> Any:
            ctx = lifecycle.current_lifecycle()
            assert ctx is not None
            assert ctx.dump_store is not None
            await ctx.dump_store.insert_error_dump({"id": "d1"})
            started.set()
            await asyncio.sleep(10)

        started = asyncio.Event()
        task = asyncio.create_task(
            instrumented_handler(request, _config(), handler, source_format="messages")
        )
        current["task"] = task
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert len(rows) == 1
        assert rows[0].status_code == 499
        assert [item[0] for item in dumps] == ["dump"]


class TestRequestAccountingClassification:
    def test_not_started_excludes_request_and_upstream_ledgers(self):
        from llm_rosetta_gateway.observability.metrics import request_accounting

        assert request_accounting(
            {"request_outcome": "local_capacity", "upstream_attempt": "not_started"},
            503,
        ) == (False, False, False)
        assert request_accounting(
            {"request_outcome": "abandoned", "upstream_attempt": "not_started"},
            499,
        ) == (False, False, False)

    def test_failed_not_started_is_request_error_without_upstream_attribution(self):
        from llm_rosetta_gateway.observability.metrics import request_accounting

        assert request_accounting(
            {"request_outcome": "failed", "upstream_attempt": "not_started"}, 500
        ) == (True, True, False)

    def test_started_and_unknown_conserve_request_but_not_provider_failure(self):
        from llm_rosetta_gateway.observability.metrics import request_accounting

        for attempt in ("started", "unknown"):
            assert request_accounting(
                {"request_outcome": "local_capacity", "upstream_attempt": attempt},
                503,
            ) == (True, False, False)
            assert request_accounting(
                {"request_outcome": "cancelled", "upstream_attempt": attempt},
                499,
            ) == (True, False, False)

    def test_missing_fields_keep_legacy_normal_classification(self):
        from llm_rosetta_gateway.observability.metrics import request_accounting

        assert request_accounting({}, 500) == (True, True, True)
        assert request_accounting({}, 200) == (True, False, True)

    def test_explicit_unknown_conserves_request_without_provider_attribution(self):
        from llm_rosetta_gateway.observability.metrics import request_accounting

        assert request_accounting({"upstream_attempt": "unknown"}, 500) == (
            True,
            True,
            False,
        )
        assert request_accounting({"upstream_attempt": "unknown"}, 200) == (
            True,
            False,
            False,
        )


class TestTypedAbandonmentAnswer:
    async def test_abandonment_returns_499_instead_of_cancelling_task(self):
        from llm_rosetta_gateway.transport import LaneAbandonedError

        metrics = MetricsCollector()
        request = _request(_app(metrics))

        async def handler(request: Any, config: Any) -> Any:
            raise LaneAbandonedError("client half-closed")

        response = await instrumented_handler(
            request, _config(), handler, source_format="messages"
        )

        assert isinstance(response, Response)
        assert response.status_code == 499
        assert response.headers["x-request-id"]
        assert metrics.total_requests == 1
        assert metrics.total_errors == 0


class TestDisconnectDefaults:
    def test_read_eof_is_opt_in_not_default(self):
        from llm_rosetta_gateway.config import GatewayConfig
        from llm_rosetta_gateway.config.settings import apply_server_settings

        config = GatewayConfig({"providers": {}, "models": {}})
        apply_server_settings(config, {})
        assert config.disconnect_on_eof is False

    def test_read_eof_can_be_enabled_explicitly(self):
        from llm_rosetta_gateway.config import GatewayConfig
        from llm_rosetta_gateway.config.settings import apply_server_settings

        config = GatewayConfig({"providers": {}, "models": {}})
        apply_server_settings(config, {"disconnect_on_eof": True})
        assert config.disconnect_on_eof is True


class TestCancellationCleanupBound:
    async def test_cleanup_deadline_does_not_cancel_writer(self, monkeypatch):
        import asyncio
        from llm_rosetta_gateway.ops.base import OpsContext
        from llm_rosetta_gateway.proxy import lifecycle

        monkeypatch.setattr(lifecycle, "_CANCEL_CLEANUP_TIMEOUT_S", 0.01)
        metrics = MetricsCollector()
        rows: list[Any] = []

        class _SlowLog:
            async def add(self, entry: Any) -> None:
                await asyncio.sleep(0.05)
                rows.append(entry)

            async def update_profile(self, *args: Any, **kwargs: Any) -> None:
                return None

        request = _request(_app(metrics))
        request.app.ops_ctx = OpsContext(metrics=metrics, request_log=_SlowLog())
        started = asyncio.Event()

        async def handler(request: Any, config: Any) -> Any:
            started.set()
            await asyncio.sleep(10)

        task = asyncio.create_task(
            lifecycle.instrumented_handler(
                request, _config(), handler, source_format="messages"
            )
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)

        # The bound lets shutdown proceed; it does not cancel the writer task.
        await asyncio.sleep(0.08)
        assert len(rows) == 1


class TestAttemptStateRegression:
    """Reproduce attempt-fact merging before changing its state model."""

    def test_started_is_not_downgraded_by_a_later_local_fact(self):
        from llm_rosetta_gateway.proxy.lifecycle import LifecycleContext

        for fact in ("not_started", "unknown"):
            ctx = LifecycleContext(
                config=_config(),
                app=SimpleNamespace(),
                request_id="r",
                entry_id="e",
                model_type="llm",
                body={},
            )
            ctx.upstream_attempt = "started"
            ctx.note_local_capacity(
                LaneSaturatedError("full", upstream_attempt=fact).as_profile()
            )
            assert ctx.upstream_attempt == "started", fact

    def test_tentative_transport_entry_does_not_erase_proven_not_started(self):
        from llm_rosetta_gateway.proxy.lifecycle import (
            LifecycleContext,
            _lifecycle_var,
            note_upstream_started,
        )

        ctx = LifecycleContext(
            config=_config(),
            app=SimpleNamespace(),
            request_id="r",
            entry_id="e",
            model_type="llm",
            body={},
        )
        token = _lifecycle_var.set(ctx)
        try:
            note_upstream_started()
            ctx.note_local_capacity(
                LaneSaturatedError("full", upstream_attempt="not_started").as_profile()
            )
            assert ctx.upstream_attempt == "not_started"
        finally:
            _lifecycle_var.reset(token)


class TestAttemptStateMatrix:
    def test_current_fact_merges_with_earlier_aggregate(self):
        from llm_rosetta_gateway.proxy.lifecycle import LifecycleContext

        expected = {
            ("none", "not_started"): "not_started",
            ("none", "unknown"): "unknown",
            ("none", "started"): "started",
            ("unknown", "not_started"): "unknown",
            ("unknown", "unknown"): "unknown",
            ("unknown", "started"): "started",
            ("started", "not_started"): "started",
            ("started", "unknown"): "started",
            ("started", "started"): "started",
        }
        for (prior, fact), final in expected.items():
            ctx = LifecycleContext(
                config=_config(),
                app=SimpleNamespace(),
                request_id="r",
                entry_id="e",
                model_type="llm",
                body={},
            )
            if prior != "none":
                ctx._prior_attempt = prior
                ctx.upstream_attempt = prior
            ctx.note_local_capacity(
                LaneSaturatedError("full", upstream_attempt=fact).as_profile()
            )
            assert ctx.upstream_attempt == final, (prior, fact)

    def test_unresolved_entry_is_conserved_before_another_attempt(self):
        from llm_rosetta_gateway.proxy.lifecycle import (
            LifecycleContext,
            _lifecycle_var,
            note_upstream_started,
        )

        ctx = LifecycleContext(
            config=_config(),
            app=SimpleNamespace(),
            request_id="r",
            entry_id="e",
            model_type="llm",
            body={},
        )
        token = _lifecycle_var.set(ctx)
        try:
            note_upstream_started()
            note_upstream_started()
            assert ctx.upstream_attempt == "unknown"
            ctx.finish_attempt(200, outcome=True)
            assert ctx.upstream_attempt == "started"
        finally:
            _lifecycle_var.reset(token)


class TestTentativeEntryFinalization:
    async def test_cancellation_after_entry_does_not_prove_started(self):
        metrics = MetricsCollector()
        rows: list[Any] = []

        class _Log:
            async def add(self, entry: Any) -> None:
                rows.append(entry)

            async def update_profile(self, *args: Any, **kwargs: Any) -> None:
                return None

        request = _request(_app(metrics))
        from llm_rosetta_gateway.ops.base import OpsContext

        request.app.ops_ctx = OpsContext(metrics=metrics, request_log=_Log())

        async def handler(request: Any, config: Any) -> Any:
            from llm_rosetta_gateway.proxy.lifecycle import note_upstream_started

            note_upstream_started()
            raise asyncio.CancelledError

        with pytest.raises(asyncio.CancelledError):
            await instrumented_handler(
                request, _config(), handler, source_format="messages"
            )
        # Entry alone is not an actual outcome.  Cancellation remains possible
        # work, but must not be promoted to proven started by final cleanup.
        assert metrics.total_requests == 1
        assert metrics.total_errors == 0
        assert request.state.log_entry_id
        assert len(rows) == 1
        assert rows[0].profile["upstream_attempt"] == "unknown"
        assert rows[0].profile["request_outcome"] == "cancelled"


class TestFailoverCapacityMetrics:
    async def test_real_attempt_then_local_refusal_conserves_one_request(self):
        from llm_rosetta_gateway.proxy.lifecycle import (
            finish_attempt,
            note_upstream_started,
        )

        metrics = MetricsCollector()
        request = _request(_app(metrics))
        request.state.is_disconnected = lambda: False

        async def handler(request: Any, config: Any) -> Any:
            # Model the settled real A attempt, then B's local admission.
            note_upstream_started()
            finish_attempt(429)
            note_upstream_started()
            raise LaneSaturatedError(
                "full", provider="b", upstream_attempt="not_started"
            )

        response = await instrumented_handler(
            request, _config(), handler, source_format="messages"
        )
        assert response.status_code == 503
        assert metrics.total_requests == 1
        assert metrics.total_errors == 0
        assert metrics.total_local_capacity_refusals == 1


class TestAttemptStateTransitions:
    async def test_early_failure_is_not_attributed_to_provider(self):
        from llm_rosetta_gateway.proxy.lifecycle import LifecycleContext

        config = _config()
        ctx = LifecycleContext(
            config=config,
            app=SimpleNamespace(),
            request_id="r",
            entry_id="e",
            model_type="llm",
            body={},
        )
        assert ctx.upstream_attempt == "unknown"
        ctx.request_outcome = "failed"
        assert ctx.upstream_attempt == "unknown"

    async def test_transport_outcome_marks_started_for_quota_conservation(self):
        from llm_rosetta_gateway.proxy.lifecycle import (
            LifecycleContext,
            _lifecycle_var,
            note_upstream_started,
        )

        ctx = LifecycleContext(
            config=_config(),
            app=SimpleNamespace(),
            request_id="r",
            entry_id="e",
            model_type="llm",
            body={},
        )
        token = _lifecycle_var.set(ctx)
        try:
            note_upstream_started()
            assert ctx.upstream_attempt == "unknown"
            ctx.finish_attempt(200, outcome=True)
            assert ctx.upstream_attempt == "started"
        finally:
            _lifecycle_var.reset(token)
