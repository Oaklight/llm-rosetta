"""Tests for the deferred startup manager.

Covers provider readiness states, routing skip logic, counter rebuild
merge, health endpoint integration, and token_command binary validation.
"""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from llm_rosetta_gateway.routing.eligibility import provider_eligibility
from llm_rosetta_gateway.maintenance.startup import DeferredStartup
from llm_rosetta_gateway.transport.provider_readiness import (
    ProviderInitState,
    ProviderNotReady,
)
from llm_rosetta_gateway.transport.provider_info import (
    TOKEN_PENDING_SENTINEL,
    ProviderInfo,
    openai_auth,
)
from llm_rosetta_gateway.observability.metrics import MetricsCollector
from llm_rosetta_gateway.routing import SelectionContext


async def _async_iter(items):
    """Convert a list to an async iterator for mocking iter_log_rows_for_rebuild."""
    for item in items:
        yield item


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_pinfo(
    name: str = "test",
    *,
    api_key: str = "sk-real",
    token_command: list[str] | None = None,
    token_refresh_interval: int = 3600,
) -> ProviderInfo:
    return ProviderInfo(
        name=name,
        api_key=api_key,
        base_url="https://example.com/v1",
        auth_header_fn=openai_auth,
        url_template="{base_url}/chat/completions",
        token_command=token_command,
        token_refresh_interval=token_refresh_interval,
    )


def _make_pending_pinfo(name: str = "test") -> ProviderInfo:
    """Provider with pending token (as if token_command deferred)."""
    return _make_pinfo(
        name, api_key=TOKEN_PENDING_SENTINEL, token_command=["echo", "x"]
    )


class _FakeApp:
    """Minimal app stub for DeferredStartup."""

    def __init__(self) -> None:
        self.metrics: MetricsCollector | None = None
        self.persistence: Any = None
        self.keystore: Any = None
        self.gateway_config: Any = None
        self._counter_rebuild_needed: bool = False
        self._token_refresh_tasks: list = []


class _FakeConfig:
    """Minimal GatewayConfig stub."""

    def __init__(self, providers: dict[str, ProviderInfo]) -> None:
        self.providers = providers
        self.models: dict = {}
        self.model_upstream_names: dict = {}


# ---------------------------------------------------------------------------
# ProviderInfo.ready
# ---------------------------------------------------------------------------


class TestProviderInfoReady:
    def test_ready_with_real_key(self):
        pinfo = _make_pinfo(api_key="sk-real")
        assert provider_eligibility(pinfo).eligible is True

    def test_not_ready_with_sentinel(self):
        pinfo = _make_pinfo(api_key=TOKEN_PENDING_SENTINEL)
        assert provider_eligibility(pinfo).eligible is False

    def test_ready_after_refresh(self):
        pinfo = _make_pinfo(api_key=TOKEN_PENDING_SENTINEL)
        assert provider_eligibility(pinfo).eligible is False
        pinfo.key_ring.refresh("sk-actual-key")
        assert provider_eligibility(pinfo).eligible is True

    def test_ready_with_multiple_keys(self):
        pinfo = _make_pinfo(api_key="key1,key2")
        assert provider_eligibility(pinfo).eligible is True

    def test_not_ready_sentinel_only_key(self):
        pinfo = _make_pinfo(api_key=TOKEN_PENDING_SENTINEL)
        assert len(pinfo.key_ring) == 1
        assert provider_eligibility(pinfo).eligible is False


# ---------------------------------------------------------------------------
# KeyRing.contains_only
# ---------------------------------------------------------------------------


class TestKeyRingContainsOnly:
    def test_single_match(self):
        from llm_rosetta_gateway.transport.provider_info import KeyRing

        kr = KeyRing(TOKEN_PENDING_SENTINEL)
        assert kr.contains_only(TOKEN_PENDING_SENTINEL) is True

    def test_single_no_match(self):
        from llm_rosetta_gateway.transport.provider_info import KeyRing

        kr = KeyRing("real-key")
        assert kr.contains_only(TOKEN_PENDING_SENTINEL) is False

    def test_multiple_keys(self):
        from llm_rosetta_gateway.transport.provider_info import KeyRing

        kr = KeyRing(f"{TOKEN_PENDING_SENTINEL},other")
        assert kr.contains_only(TOKEN_PENDING_SENTINEL) is False


# ---------------------------------------------------------------------------
# ProviderNotReady exception
# ---------------------------------------------------------------------------


class TestProviderNotReady:
    def test_pending_message(self):
        exc = ProviderNotReady("gpt-4o")
        assert "gpt-4o" in str(exc)
        assert "initializing" in str(exc)
        assert exc.failed is False

    def test_failed_message(self):
        exc = ProviderNotReady("gpt-4o", failed=True)
        assert "failed" in str(exc)
        assert exc.failed is True


# ---------------------------------------------------------------------------
# DeferredStartup — provider states
# ---------------------------------------------------------------------------


class TestDeferredStartupCredentialCompletion:
    def test_seeding_does_not_start_a_twin_refresher(self):
        """An admin completion during the startup retry window owns the loop.

        Without the live-name filter, seeding registers a second refresher
        over the same key ring; nothing in the existing assertions notices.
        """

        async def exercise():
            pinfo = _make_pending_pinfo("chatgpt")
            config = _FakeConfig({"chatgpt": pinfo})
            app = _FakeApp()
            startup = DeferredStartup(config, app)
            startup._provider_states["chatgpt"] = ProviderInitState.READY

            running = asyncio.create_task(asyncio.sleep(60))
            running.set_name("token-refresh-chatgpt")
            app._token_refresh_tasks = [running]

            started: list[dict[str, Any]] = []

            async def fake_start(providers):
                started.append(dict(providers))
                return []

            try:
                with patch(
                    "llm_rosetta_gateway.transport.token_refresh.start_token_refreshers",
                    new=fake_start,
                ):
                    await startup._seed_tokens()
                assert started == []
                assert app._token_refresh_tasks == [running]
            finally:
                running.cancel()
                await asyncio.gather(running, return_exceptions=True)

        asyncio.run(exercise())

    def test_admin_login_completion_restores_readiness_and_refresher(self):
        async def exercise():
            pinfo = _make_pending_pinfo("chatgpt")
            config = _FakeConfig({"chatgpt": pinfo})
            app = _FakeApp()
            startup = DeferredStartup(config, app)
            startup._provider_states["chatgpt"] = ProviderInitState.FAILED
            pinfo.token_status = {
                "enabled": False,
                "interactive_setup_required": True,
            }

            await startup.provider_credential_ready("chatgpt", pinfo)
            assert startup.provider_state("chatgpt") == ProviderInitState.READY
            status = pinfo.token_status or {}
            assert status["enabled"] is True
            assert "interactive_setup_required" not in status
            assert [task.get_name() for task in app._token_refresh_tasks] == [
                "token-refresh-chatgpt"
            ]

            # A second completion replaces the record, not the loop.  The live
            # task still renews, so "automatic refresh is off" would be a lie.
            first_task = app._token_refresh_tasks[0]
            await startup.provider_credential_ready("chatgpt", pinfo)
            assert (pinfo.token_status or {})["enabled"] is True
            assert app._token_refresh_tasks == [first_task]

            await startup.provider_credential_removed("chatgpt", pinfo)
            assert startup.provider_state("chatgpt") == ProviderInitState.FAILED
            removed_status = pinfo.token_status or {}
            assert removed_status["enabled"] is False
            assert removed_status["interactive_setup_required"] is True
            assert first_task.done() is True
            assert app._token_refresh_tasks == []

            await asyncio.gather(first_task, return_exceptions=True)

        asyncio.run(exercise())


class TestDeferredStartupStates:
    def test_no_token_command_providers_all_ready(self):
        config = _FakeConfig({"openai": _make_pinfo("openai")})
        app = _FakeApp()
        ds = DeferredStartup(config, app)
        assert ds.is_fully_ready() is True
        assert ds.provider_state("openai") == ProviderInitState.READY

    def test_pending_provider_tracked(self):
        config = _FakeConfig(
            {
                "alcf": _make_pending_pinfo("alcf"),
            }
        )
        app = _FakeApp()
        ds = DeferredStartup(config, app)
        assert ds.provider_state("alcf") == ProviderInitState.PENDING
        assert ds.is_fully_ready() is False

    def test_status_structure(self):
        config = _FakeConfig(
            {
                "alcf": _make_pending_pinfo("alcf"),
                "openai": _make_pinfo("openai"),
            }
        )
        app = _FakeApp()
        ds = DeferredStartup(config, app)
        status = ds.status()
        assert status["ready"] is False
        assert "alcf" in status["providers"]
        assert status["providers"]["alcf"] == "pending"
        assert "openai" not in status["providers"]


# ---------------------------------------------------------------------------
# DeferredStartup — token seeding
# ---------------------------------------------------------------------------


class TestTokenSeeding:
    @pytest.mark.asyncio
    async def test_good_seed_renews_before_another_accounts_retry(self, monkeypatch):
        from llm_rosetta_gateway.transport import token_refresh as refresh

        now = 100.0
        retrying, release_retry = asyncio.Event(), asyncio.Event()
        good, bad = _make_pending_pinfo("good"), _make_pending_pinfo("bad")
        renewed = asyncio.Event()
        good_mints = []
        bad_attempts = 0

        async def mint(ctx):
            good_mints.append(now)
            if len(good_mints) == 2:
                renewed.set()
            return "good"

        async def fail_then_block(argv, **kw):
            nonlocal bad_attempts
            bad_attempts += 1
            if bad_attempts == 1:
                raise RuntimeError("retry me")
            retrying.set()
            await release_retry.wait()
            return "recovered"

        good.auth_exchange = SimpleNamespace(
            credential=mint, next_refresh_at=lambda ctx: 140.0
        )
        scheduled, fire = asyncio.Event(), asyncio.Event()

        async def wait(event, delay):
            if len(good_mints) == 1:
                assert now + delay == 140
                scheduled.set()
                await fire.wait()
                return True
            await event.wait()
            return False

        monkeypatch.setattr(
            refresh, "time", SimpleNamespace(monotonic=lambda: now, time=lambda: now)
        )
        monkeypatch.setattr(refresh, "_wait_for_refresh", wait)
        monkeypatch.setattr(refresh, "run_token_command", fail_then_block)
        app = _FakeApp()
        ds = DeferredStartup(_FakeConfig({"good": good, "bad": bad}), app)
        ds._RETRY_DELAY = 0
        await ds.start()
        try:
            await asyncio.wait_for(retrying.wait(), 2)
            assert ds.provider_state("good") == ProviderInitState.READY
            assert [t.get_name() for t in app._token_refresh_tasks] == [
                "token-refresh-good"
            ]
            await asyncio.wait_for(scheduled.wait(), 2)
            now = 140
            fire.set()
            await asyncio.wait_for(renewed.wait(), 2)
            assert good_mints == [100, 140]
            assert not release_retry.is_set()
            owned = list(app._token_refresh_tasks)
            await ds.apply_config_reload(_FakeConfig({}))
            assert not app._token_refresh_tasks
            assert all(t.cancelled() for t in owned)
        finally:
            release_retry.set()
            await ds.shutdown()
            for task in app._token_refresh_tasks:
                task.cancel()
            await asyncio.gather(*app._token_refresh_tasks, return_exceptions=True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("old_fails", [False, True])
    async def test_reload_waits_for_thread_exchange_only_in_its_scope(self, old_fails):
        from llm_rosetta_gateway.transport import token_refresh as refresh

        loop = asyncio.get_running_loop()
        entered, unrelated = asyncio.Event(), asyncio.Event()
        release = threading.Event()
        calls = []

        def blocking_exchange():
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(10)
            if old_fails:
                raise RuntimeError("old exchange failed")
            return "old-result"

        async def old_mint(ctx):
            return await asyncio.to_thread(blocking_exchange)

        async def mint(ctx):
            calls.append(ctx.provider)
            if ctx.provider == "other":
                unrelated.set()
            return ctx.provider

        old = _make_pending_pinfo("owner")
        old.auth_exchange = SimpleNamespace(credential=old_mint)
        new = _make_pending_pinfo("owner")
        other = _make_pending_pinfo("other")
        other.auth_exchange = new.auth_exchange = SimpleNamespace(credential=mint)
        app = _FakeApp()
        ds = DeferredStartup(_FakeConfig({"owner": old}), app)
        # Reload cancels this old owner while its exchange is in a worker thread.
        app._token_refresh_tasks = [asyncio.create_task(refresh.force_refresh(old))]
        try:
            await asyncio.wait_for(entered.wait(), 2)
            await asyncio.wait_for(
                ds.apply_config_reload(_FakeConfig({"owner": new, "other": other})), 2
            )
            await asyncio.wait_for(unrelated.wait(), 2)
            assert calls == ["other"]
            assert new.credentials_pending and old.credentials_pending
            release.set()
            assert ds._seed_task is not None
            await asyncio.wait_for(ds._seed_task, 2)
            assert calls == ["other", "owner"]
            assert old.credentials_pending
            assert new.key_ring.next() == "owner"
        finally:
            release.set()
            await ds.shutdown()
            for task in app._token_refresh_tasks:
                task.cancel()
            await asyncio.gather(*app._token_refresh_tasks, return_exceptions=True)

    def test_seed_success(self):
        pinfo = _make_pending_pinfo("alcf")
        config = _FakeConfig({"alcf": pinfo})
        app = _FakeApp()
        ds = DeferredStartup(config, app)

        async def _run():
            with (
                patch(
                    "llm_rosetta_gateway.transport.token_refresh.run_token_command",
                    new_callable=AsyncMock,
                    return_value="real-token",
                ),
                patch(
                    "llm_rosetta_gateway.transport.token_refresh.start_token_refreshers",
                    new_callable=AsyncMock,
                    return_value=[],
                ),
            ):
                await ds._seed_tokens()

        asyncio.run(_run())

        assert ds.provider_state("alcf") == ProviderInitState.READY
        assert provider_eligibility(pinfo).eligible is True
        assert pinfo.key_ring.next() == "real-token"

    def test_seed_failure(self):
        pinfo = _make_pending_pinfo("alcf")
        config = _FakeConfig({"alcf": pinfo})
        app = _FakeApp()
        ds = DeferredStartup(config, app)

        async def _run():
            with (
                patch(
                    "llm_rosetta_gateway.transport.token_refresh.run_token_command",
                    new_callable=AsyncMock,
                    side_effect=RuntimeError("command failed"),
                ),
                patch(
                    "llm_rosetta_gateway.transport.token_refresh.start_token_refreshers",
                    new_callable=AsyncMock,
                    return_value=[],
                ),
            ):
                # Skip retry delay for test speed
                ds._RETRY_DELAY = 0
                await ds._seed_tokens()

        asyncio.run(_run())

        assert ds.provider_state("alcf") == ProviderInitState.FAILED
        assert provider_eligibility(pinfo).eligible is False

    def test_seed_parallel_mixed(self):
        """One provider succeeds, one fails — both tracked correctly."""
        p_ok = _make_pinfo(
            "ok-provider",
            api_key=TOKEN_PENDING_SENTINEL,
            token_command=["echo", "good"],
        )
        p_fail = _make_pinfo(
            "fail-provider",
            api_key=TOKEN_PENDING_SENTINEL,
            token_command=["echo", "bad"],
        )
        config = _FakeConfig({"ok-provider": p_ok, "fail-provider": p_fail})
        app = _FakeApp()
        ds = DeferredStartup(config, app)

        async def _mock_run_token(argv, *, env=None):
            if argv == ["echo", "good"]:
                return "good-token"
            raise RuntimeError("bad command")

        async def _run():
            with (
                patch(
                    "llm_rosetta_gateway.transport.token_refresh.run_token_command",
                    side_effect=_mock_run_token,
                ),
                patch(
                    "llm_rosetta_gateway.transport.token_refresh.start_token_refreshers",
                    new_callable=AsyncMock,
                    return_value=[],
                ),
            ):
                ds._RETRY_DELAY = 0
                await ds._seed_tokens()

        asyncio.run(_run())

        assert ds.provider_state("ok-provider") == ProviderInitState.READY
        assert ds.provider_state("fail-provider") == ProviderInitState.FAILED
        assert "token_seed" not in ds._pending_tasks


# ---------------------------------------------------------------------------
# MetricsCollector.merge_rebuild
# ---------------------------------------------------------------------------


class TestMergeRebuild:
    def test_basic_merge_no_delta(self):
        """Rebuild with no live traffic during the window."""
        m = MetricsCollector()
        pre = m.export_counters()

        baseline = {
            "total_requests": 100,
            "total_errors": 5,
            "total_streams": 20,
            "by_model": {"gpt-4o": 60, "claude": 40},
            "by_source_provider": {"openai_chat": 100},
            "by_target_provider": {"openai": 60, "anthropic": 40},
            "by_status_code": {"200": 95, "500": 5},
            "total_input_tokens": 1000,
            "total_output_tokens": 2000,
            "by_model_tokens": {
                "gpt-4o": {"input_tokens": 600, "output_tokens": 1200},
            },
            "by_provider_tokens": {
                "openai": {"input_tokens": 600, "output_tokens": 1200},
            },
        }

        m.merge_rebuild(baseline, pre)

        assert m.total_requests == 100
        assert m.total_errors == 5
        assert m.by_model["gpt-4o"] == 60
        assert m.by_status_code[200] == 95

    def test_merge_with_delta(self):
        """Live traffic arrives during rebuild — delta is preserved."""
        m = MetricsCollector()
        m.total_requests = 10
        m.total_errors = 1
        m.by_model = {"gpt-4o": 10}

        pre = m.export_counters()  # snapshot before rebuild

        # Simulate 5 requests arriving during rebuild
        m.total_requests = 15
        m.total_errors = 2
        m.by_model = {"gpt-4o": 13, "claude": 2}

        baseline = {
            "total_requests": 100,
            "total_errors": 5,
            "total_streams": 0,
            "by_model": {"gpt-4o": 60, "claude": 40},
            "by_source_provider": {},
            "by_target_provider": {},
            "by_status_code": {},
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "by_model_tokens": {},
            "by_provider_tokens": {},
        }

        m.merge_rebuild(baseline, pre)

        # baseline + delta: 100 + (15 - 10) = 105
        assert m.total_requests == 105
        # 5 + (2 - 1) = 6
        assert m.total_errors == 6
        # gpt-4o: 60 + (13 - 10) = 63
        assert m.by_model["gpt-4o"] == 63
        # claude: 40 + (2 - 0) = 42
        assert m.by_model["claude"] == 42

    def test_merge_preserves_active_streams(self):
        """active_streams is live state, not rebuilt."""
        m = MetricsCollector()
        m.active_streams = 3
        pre = m.export_counters()

        baseline = {"total_requests": 50, "total_errors": 0, "total_streams": 10}
        m.merge_rebuild(baseline, pre)

        assert m.active_streams == 3  # untouched

    def test_merge_new_model_during_rebuild(self):
        """Model appears in live traffic but not in baseline."""
        m = MetricsCollector()
        m.total_requests = 0
        m.by_model = {}
        pre = m.export_counters()

        # New model appears during rebuild
        m.total_requests = 3
        m.by_model = {"new-model": 3}

        baseline = {
            "total_requests": 100,
            "total_errors": 0,
            "total_streams": 0,
            "by_model": {"gpt-4o": 100},
            "by_source_provider": {},
            "by_target_provider": {},
            "by_status_code": {},
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "by_model_tokens": {},
            "by_provider_tokens": {},
        }

        m.merge_rebuild(baseline, pre)
        assert m.total_requests == 103
        assert m.by_model["gpt-4o"] == 100
        assert m.by_model["new-model"] == 3

    def test_merge_int_clamps_negative_delta(self):
        """Negative delta (shouldn't happen) is clamped to 0."""
        m = MetricsCollector()
        m.total_requests = 10
        pre = m.export_counters()

        # Somehow current < pre (shouldn't happen, but defensive)
        m.total_requests = 5

        baseline = {"total_requests": 100}
        m.merge_rebuild(baseline, pre)
        # max(0, 5 - 10) = 0, so result = 100 + 0
        assert m.total_requests == 100


# ---------------------------------------------------------------------------
# Token command binary validation
# ---------------------------------------------------------------------------


class TestTokenCommandValidation:
    def test_missing_binary_warns_but_succeeds(self):
        from llm_rosetta_gateway.config.providers import _resolve_token_command

        api_key, cmd, _ = _resolve_token_command(
            "test-provider",
            {
                "token_command": ["/nonexistent/binary-xyz", "--arg"],
                "base_url": "https://example.com",
            },
        )
        assert api_key == TOKEN_PENDING_SENTINEL
        assert cmd == ["/nonexistent/binary-xyz", "--arg"]

    def test_valid_binary_returns_sentinel(self):
        from llm_rosetta_gateway.config.providers import _resolve_token_command

        api_key, cmd, interval = _resolve_token_command(
            "test-provider",
            {
                "token_command": ["echo", "test"],
                "base_url": "https://example.com",
            },
        )
        assert api_key == TOKEN_PENDING_SENTINEL
        assert cmd == ["echo", "test"]

    def test_static_api_key_unchanged(self):
        from llm_rosetta_gateway.config.providers import _resolve_token_command

        api_key, cmd, interval = _resolve_token_command(
            "test-provider",
            {
                "api_key": "sk-static",
                "base_url": "https://example.com",
            },
        )
        assert api_key == "sk-static"
        assert cmd is None


# ---------------------------------------------------------------------------
# DeferredStartup — counter rebuild
# ---------------------------------------------------------------------------


class TestDeferredCounterRebuild:
    def test_rebuild_merges_correctly(self):
        """Background rebuild + live delta merged into live metrics."""
        metrics = MetricsCollector()
        metrics.total_requests = 10
        metrics.by_model = {"gpt-4o": 10}

        persistence = MagicMock()
        _rebuild_rows = [
            {
                "model": "gpt-4o",
                "source_provider": "openai_chat",
                "target_provider": "openai",
                "target_provider_name": "openai",
                "is_stream": False,
                "status_code": 200,
            }
        ] * 50
        persistence.iter_log_rows_for_rebuild = lambda: _async_iter(_rebuild_rows)
        persistence.save_progress = AsyncMock()

        config = _FakeConfig({})
        app = _FakeApp()
        app.metrics = metrics
        app.persistence = persistence
        app._counter_rebuild_needed = True

        ds = DeferredStartup(config, app)
        asyncio.run(ds._rebuild_counters())

        assert metrics.total_requests == 50
        assert "counter_rebuild" not in ds._pending_tasks
        persistence.save_progress.assert_called_once()

    def test_rebuild_failure_clears_pending(self):
        """Exception in executor still clears pending_tasks."""
        persistence = MagicMock()

        async def _raise_error():
            raise RuntimeError("DB error")
            yield  # noqa: RET503 — makes this an async generator

        persistence.iter_log_rows_for_rebuild = _raise_error

        config = _FakeConfig({})
        app = _FakeApp()
        app.metrics = MetricsCollector()
        app.persistence = persistence

        ds = DeferredStartup(config, app)
        ds._pending_tasks.add("counter_rebuild")
        asyncio.run(ds._rebuild_counters())

        assert "counter_rebuild" not in ds._pending_tasks


# ---------------------------------------------------------------------------
# DeferredStartup — backfills
# ---------------------------------------------------------------------------


class TestDeferredBackfills:
    def test_backfills_run_sequentially(self):
        """Every backfill is called, in sequence."""
        from llm_rosetta_gateway.routing import ModelRoute, ProviderEntry

        persistence = MagicMock()
        persistence.backfill_provider_names = AsyncMock(return_value=3)
        persistence.backfill_error_dump_log_ids = AsyncMock(return_value=1)
        persistence.backfill_total_tokens = AsyncMock(return_value=0)
        persistence.backfill_usage_buckets = AsyncMock(return_value=4)
        persistence.db_path = "/tmp/test.db"
        persistence.load_backfill_watermarks = AsyncMock(return_value=None)
        persistence.save_backfill_watermarks = AsyncMock()
        persistence.table_max_rowids = AsyncMock(
            return_value={"request_log": 0, "error_dumps": 0}
        )

        keystore = MagicMock()
        keystore.backfill_last_used = AsyncMock(return_value=2)
        keystore.label_bucket_map = AsyncMock(return_value={"wired": "b1"})

        config = _FakeConfig({})
        config.models = {
            "gpt-4o": ModelRoute(
                providers=[ProviderEntry(name="openai")], route_id="gpt-4o"
            ),
        }
        config.model_upstream_names = {}

        app = _FakeApp()
        app.persistence = persistence
        app.keystore = keystore

        ds = DeferredStartup(config, app)
        ds._pending_tasks.add("backfills")
        asyncio.run(ds._run_backfills())

        persistence.backfill_provider_names.assert_called_once()
        keystore.backfill_last_used.assert_called_once_with("/tmp/test.db")
        persistence.backfill_usage_buckets.assert_called_once_with({"wired": "b1"})
        persistence.backfill_error_dump_log_ids.assert_called_once()
        assert "backfills" not in ds._pending_tasks

    def test_backfills_failure_clears_pending(self):
        """A failing step still clears pending_tasks, and the rest still run.

        The flag is about the task finishing; the repair failing is a different
        question, answered by the step's own result (see
        ``tests/gateway/test_deferred_maintenance.py`` for the isolation in
        full).  This asserts both, because the first used to be all that was
        asked and it hid the second.
        """
        persistence = MagicMock()
        persistence.backfill_provider_names = AsyncMock(
            side_effect=RuntimeError("DB error")
        )
        persistence.backfill_total_tokens = AsyncMock(return_value=0)
        persistence.backfill_error_dump_log_ids = AsyncMock(return_value=0)
        persistence.db_path = "/tmp/test.db"
        persistence.load_backfill_watermarks = AsyncMock(return_value=None)
        persistence.save_backfill_watermarks = AsyncMock()
        persistence.table_max_rowids = AsyncMock(
            return_value={"request_log": 0, "error_dumps": 0}
        )

        config = _FakeConfig({})
        config.models = {}
        config.model_upstream_names = {}

        app = _FakeApp()
        app.persistence = persistence

        ds = DeferredStartup(config, app)
        ds._pending_tasks.add("backfills")
        asyncio.run(ds._run_backfills())

        assert "backfills" not in ds._pending_tasks
        persistence.backfill_total_tokens.assert_awaited_once()
        persistence.backfill_error_dump_log_ids.assert_awaited_once()
        assert ds.maintenance is not None
        assert [result.ok for result in ds.maintenance.results] == [False, True, True]


# ---------------------------------------------------------------------------
# Routing: resolve() skips unready providers
# ---------------------------------------------------------------------------


class TestResolveSkipsUnready:
    """Test the routing fallback logic in GatewayConfig.resolve()."""

    def _build_config(self, providers: dict[str, ProviderInfo]):
        """Build a minimal GatewayConfig with routing for 'test-model'."""
        from llm_rosetta_gateway.routing import ModelRoute, ProviderEntry

        # Use the first provider name as the single-provider model route
        first_name = next(iter(providers))
        config_dict = {
            "providers": {
                name: {"api_key": "x", "base_url": pinfo.base_url}
                for name, pinfo in providers.items()
            },
            "models": {"test-model": first_name},
            "server": {},
        }
        with patch(
            "llm_rosetta_gateway.config.providers._resolve_token_command",
            return_value=("sk-x", None, 3600),
        ):
            from llm_rosetta_gateway.config import GatewayConfig

            cfg = GatewayConfig(config_dict)

        # Override with our ProviderInfo objects and a multi-provider route
        cfg.providers = providers
        entries = [ProviderEntry(name=n) for n in providers]
        cfg.models = {
            "test-model": ModelRoute(providers=entries, route_id="test-model")
        }
        cfg.provider_types = {n: "openai_chat" for n in providers}
        return cfg

    def test_first_ready_provider_selected(self):
        """When first provider is unready, second is selected."""
        providers = {
            "unready": _make_pending_pinfo("unready"),
            "ready": _make_pinfo("ready"),
        }
        cfg = self._build_config(providers)
        route, pinfo = cfg.resolve(cfg.selection_context("test-model", "openai_chat"))
        assert route.provider_name == "ready"
        assert provider_eligibility(pinfo).eligible is True

    def test_all_unready_raises_pending(self):
        """All providers unready → ProviderNotReady with failed=False."""
        providers = {
            "a": _make_pending_pinfo("a"),
            "b": _make_pending_pinfo("b"),
        }
        cfg = self._build_config(providers)
        with pytest.raises(ProviderNotReady) as exc_info:
            cfg.resolve(cfg.selection_context("test-model", "openai_chat"))
        assert exc_info.value.failed is False

    def test_all_failed_raises_failed(self):
        """All providers failed → ProviderNotReady with failed=True."""
        providers = {
            "a": _make_pending_pinfo("a"),
            "b": _make_pending_pinfo("b"),
        }
        cfg = self._build_config(providers)

        ds = DeferredStartup(_FakeConfig(providers), _FakeApp())
        ds._provider_states["a"] = ProviderInitState.FAILED
        ds._provider_states["b"] = ProviderInitState.FAILED
        setattr(cfg, "_deferred_startup", ds)

        with pytest.raises(ProviderNotReady) as exc_info:
            cfg.resolve(cfg.selection_context("test-model", "openai_chat"))
        assert exc_info.value.failed is True

    def test_single_ready_provider_no_fallback_needed(self):
        """Single ready provider works without fallback."""
        providers = {"only": _make_pinfo("only")}
        cfg = self._build_config(providers)
        route, pinfo = cfg.resolve(cfg.selection_context("test-model", "openai_chat"))
        assert route.provider_name == "only"

    def test_every_provider_blocked_raises_the_block_not_pending(self):
        """The wiring: resolve() asks routing.unavailable and raises its answer."""
        from llm_rosetta_gateway.quota.state import QUOTA_STATE

        identity = "@deferred-block-route"
        QUOTA_STATE.block_provider(identity, 30, "usage limit")
        blocked = _make_pinfo("a")
        blocked.quota_identity = identity
        blocked.quota_provider_blocked = lambda: (
            QUOTA_STATE.provider_block(identity) is not None
        )
        cfg = self._build_config({"a": blocked})

        with pytest.raises(ProviderNotReady) as exc_info:
            cfg.resolve(cfg.selection_context("test-model", "openai_chat"))

        assert "quota block" in str(exc_info.value)
        assert exc_info.value.retry_after is not None

    def test_every_provider_spent_raises_exhausted_with_the_reset(self, monkeypatch):
        """A spent allowance is its own story, with the reset as Retry-After."""
        from datetime import datetime, timedelta, timezone

        from llm_rosetta_gateway.quota import service as quota_service

        reset = datetime.now(timezone.utc) + timedelta(minutes=10)
        monkeypatch.setattr(quota_service, "provider_spent", lambda pinfo: True)
        monkeypatch.setattr(
            quota_service, "provider_exhausted_until", lambda pinfo: reset
        )
        cfg = self._build_config({"a": _make_pinfo("a"), "b": _make_pinfo("b")})

        with pytest.raises(ProviderNotReady) as exc_info:
            cfg.resolve(cfg.selection_context("test-model", "openai_chat"))

        assert exc_info.value.exhausted is True
        assert exc_info.value.retry_after is not None
        assert exc_info.value.retry_after > 0


# ---------------------------------------------------------------------------
# _resolve_or_error
# ---------------------------------------------------------------------------


class TestResolveOrError:
    def test_returns_503_for_pending(self):
        from llm_rosetta_gateway._vendor.httpserver import Response
        from llm_rosetta_gateway.app import _resolve_or_error

        mock_config = MagicMock()
        mock_config.resolve.side_effect = ProviderNotReady("model-x")
        result = _resolve_or_error(
            mock_config, SelectionContext("model-x", "openai_chat"), "req-1"
        )

        assert isinstance(result, Response)
        assert result.status_code == 503
        assert result.headers.get("Retry-After") == "5"

    def test_returns_502_for_failed(self):
        from llm_rosetta_gateway._vendor.httpserver import Response
        from llm_rosetta_gateway.app import _resolve_or_error

        mock_config = MagicMock()
        mock_config.resolve.side_effect = ProviderNotReady("model-x", failed=True)
        result = _resolve_or_error(
            mock_config, SelectionContext("model-x", "openai_chat"), "req-1"
        )

        assert isinstance(result, Response)
        assert result.status_code == 502
        assert "Retry-After" not in result.headers

    def test_returns_404_for_unknown_model(self):
        from llm_rosetta_gateway._vendor.httpserver import Response
        from llm_rosetta_gateway.app import _resolve_or_error

        mock_config = MagicMock()
        mock_config.resolve.side_effect = KeyError("no-model")
        mock_config.models.keys.return_value = ["gpt-4o"]
        result = _resolve_or_error(
            mock_config, SelectionContext("no-model", "openai_chat"), "req-1"
        )

        assert isinstance(result, Response)
        assert result.status_code == 404


# ---------------------------------------------------------------------------
# DeferredStartup — lifecycle
# ---------------------------------------------------------------------------


class TestDeferredStartupLifecycle:
    def test_start_and_shutdown(self):
        """start() creates tasks, shutdown() cancels them."""
        config = _FakeConfig(
            {
                "alcf": _make_pending_pinfo("alcf"),
            }
        )
        app = _FakeApp()
        app.persistence = MagicMock()
        app.persistence.load_backfill_watermarks = AsyncMock(return_value=None)
        app.persistence.save_backfill_watermarks = AsyncMock()
        app.persistence.table_max_rowids = AsyncMock(return_value={})
        app.persistence.save_progress = AsyncMock()
        app._counter_rebuild_needed = True

        ds = DeferredStartup(config, app)

        async def _run():
            with (
                patch(
                    "llm_rosetta_gateway.transport.token_refresh.run_token_command",
                    new_callable=AsyncMock,
                    return_value="tok",
                ),
                patch(
                    "llm_rosetta_gateway.transport.token_refresh.start_token_refreshers",
                    new_callable=AsyncMock,
                    return_value=[],
                ),
            ):
                ds._RETRY_DELAY = 0
                await ds.start()
                assert len(ds._tasks) >= 2

                await asyncio.sleep(0.1)

            await ds.shutdown()
            assert all(t.done() or t.cancelled() for t in ds._tasks)

        asyncio.run(_run())


class _Exchange:
    """A shim-shipped credential exchange, with the two outcomes that matter."""

    kind = "oauth"
    consumes_key = False

    def __init__(self, *, token: str = "minted", interactive: bool = False) -> None:
        self.token = token
        self.interactive = interactive
        self.calls = 0

    def needs_interactive_setup(self, ctx: Any) -> bool:
        return self.interactive

    async def credential(self, ctx: Any) -> str:
        from llm_rosetta.contracts.auth import InteractiveSetupRequired

        self.calls += 1
        if self.interactive:
            raise InteractiveSetupRequired("sign in to the vendor first")
        return self.token

    def account_id(self, ctx: Any) -> str | None:
        return None


def _make_exchange_pinfo(name: str, exchange: _Exchange) -> ProviderInfo:
    return ProviderInfo(
        name=name,
        api_key=TOKEN_PENDING_SENTINEL,
        base_url="https://example.com/v1",
        auth_header_fn=openai_auth,
        url_template="{base_url}/chat/completions",
        auth_exchange=exchange,
    )


class TestExchangeSeeding:
    """A shim's ``auth.py`` is seeded by the same deferred pass."""

    def test_the_provider_is_tracked_and_seeded(self):
        exchange = _Exchange(token="access-token")
        pinfo = _make_exchange_pinfo("chatgpt", exchange)
        ds = DeferredStartup(_FakeConfig({"chatgpt": pinfo}), _FakeApp())

        assert ds.provider_state("chatgpt") == ProviderInitState.PENDING

        async def _run():
            with patch(
                "llm_rosetta_gateway.transport.token_refresh.start_token_refreshers",
                new_callable=AsyncMock,
                return_value=[],
            ):
                await ds._seed_tokens()

        asyncio.run(_run())

        assert ds.provider_state("chatgpt") == ProviderInitState.READY
        assert provider_eligibility(pinfo).eligible is True
        assert pinfo.key_ring.next() == "access-token"

    def test_a_sign_in_requirement_is_reported_and_not_retried(self):
        """Retrying in 30s cannot help; the operator has to act."""
        exchange = _Exchange(interactive=True)
        pinfo = _make_exchange_pinfo("chatgpt", exchange)
        ds = DeferredStartup(_FakeConfig({"chatgpt": pinfo}), _FakeApp())
        ds._RETRY_DELAY = 0

        async def _run():
            with patch(
                "llm_rosetta_gateway.transport.token_refresh.start_token_refreshers",
                new_callable=AsyncMock,
                return_value=[],
            ):
                await ds._seed_tokens()

        asyncio.run(_run())

        assert ds.provider_state("chatgpt") == ProviderInitState.FAILED
        status = pinfo.token_status or {}
        assert status["interactive_setup_required"] is True
        assert status["consecutive_failures"] == 0
        # The initial fetch plus no retry.
        assert exchange.calls == 1
        # Not registered as ready, so no refresh loop was started for it.
        assert ds.is_fully_ready() is False


class TestProviderNotReadyForAQuotaBlock:
    """A quota block is not startup: it has a known end, and says so."""

    def test_the_message_names_the_block_and_the_end(self):
        from datetime import datetime, timedelta, timezone

        now = datetime(2026, 10, 22, 12, 0, tzinfo=timezone.utc)
        exc = ProviderNotReady(
            "gpt-4o", blocked_until=now + timedelta(seconds=42), now=now
        )

        assert "quota block" in str(exc)
        assert "2026-10-22T12:00:42Z" in str(exc)
        assert "initializing" not in str(exc)
        assert exc.retry_after == 42
        assert exc.failed is False

    def test_startup_carries_no_retry_after_of_its_own(self):
        assert ProviderNotReady("gpt-4o").retry_after is None


class TestAQuotaBlockedRoute:
    def test_every_provider_blocked_reports_the_block_not_startup(self):
        """The client that just got a plan refusal is not told we are booting."""
        from llm_rosetta_gateway.routing.unavailable import blocked_until
        from llm_rosetta_gateway.quota.state import QUOTA_STATE
        from llm_rosetta_gateway.transport.provider_info import ProviderInfo

        pinfo = ProviderInfo(
            "p",
            api_key="k",
            base_url="https://example.test",
            auth_header_fn=lambda key: {},
            url_template="{base_url}/x",
        )
        identity = "@quota-block-route"
        pinfo.quota_identity = identity
        pinfo.quota_provider_blocked = lambda: (
            QUOTA_STATE.provider_block(identity) is not None
        )
        QUOTA_STATE.block_provider(identity, 30, "usage limit")

        assert blocked_until([pinfo]) is not None

        # An unblocked sibling means the route's unavailability is not (only)
        # a quota story, so the helper declines.
        other = ProviderInfo(
            "q",
            api_key="k",
            base_url="https://example.test",
            auth_header_fn=lambda key: {},
            url_template="{base_url}/x",
        )
        other.quota_provider_blocked = lambda: False
        assert blocked_until([pinfo, other]) is None
