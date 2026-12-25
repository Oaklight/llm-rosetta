"""ACP lane capacity: the in-memory snapshot and the surfaces that show it.

``AcpTransport.capacity_snapshot`` answers the optional lane-capacity
capability the admin panel reads, without starting a process or touching a
request.  Public ``/health`` carries only its aggregated counts, never a
provider name, command, path, session id or credential; the authenticated
admin capacity endpoint carries the per-provider snapshot.
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

from llm_rosetta_gateway.app import create_app
from llm_rosetta_gateway.app.factory import close_lane_transports
from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.transport.acp import AcpTransport

from .test_acp_transport import FAKE_AGENT, _log, _provider, _turn

PROVIDER = "antigravity"


def _lane(snapshot: dict[str, Any], provider: str = PROVIDER) -> dict[str, Any]:
    return snapshot["providers"][provider]


class TestTheCapacitySnapshot:
    """The snapshot reflects configured caps and live lane state."""

    async def test_before_start_it_reports_caps_and_spawns_nothing(
        self, monkeypatch, tmp_path
    ):
        transport = AcpTransport()
        provider = _provider(monkeypatch, tmp_path, "ok", processes=2)
        provider.acp_max_sessions = 4
        provider.acp_session_ttl = 60.0
        transport.register_provider(provider)

        snapshot = transport.capacity_snapshot()

        assert snapshot["global"] == {
            "providers": 1,
            "processes_limit": 2,
            "processes_active": 0,
            "sessions_limit": 4,
            "sessions_active": 0,
            "sessions_live": 0,
            "suspended": 0,
        }
        assert _lane(snapshot) == {
            "processes": {"limit": 2, "active": 0},
            "sessions": {
                "limit": 4,
                "active": 0,
                "live": 0,
                "ttl_seconds": 60.0,
            },
            "suspended": 0,
        }
        assert _log(tmp_path) == []

    def test_a_fresh_transport_reports_nothing(self):
        assert AcpTransport().capacity_snapshot() == {
            "global": {
                "providers": 0,
                "processes_limit": 0,
                "processes_active": 0,
                "sessions_limit": 0,
                "sessions_active": 0,
                "sessions_live": 0,
                "suspended": 0,
            },
            "providers": {},
        }

    async def test_active_processes_and_sessions_are_counted(
        self, monkeypatch, tmp_path
    ):
        transport = AcpTransport()
        base = _provider(monkeypatch, tmp_path, "ok", processes=2)
        try:
            await transport.send(
                base.with_acp_conversation("conv-a"), "", _turn("[User]\na")
            )
            await transport.send(
                base.with_acp_conversation("conv-b"), "", _turn("[User]\nb")
            )
            snapshot = transport.capacity_snapshot()
        finally:
            await transport.close()

        assert _lane(snapshot)["processes"] == {"limit": 2, "active": 2}
        assert _lane(snapshot)["sessions"]["active"] == 2
        assert _lane(snapshot)["sessions"]["live"] == 2
        assert snapshot["global"]["processes_active"] == 2
        assert snapshot["global"]["sessions_active"] == 2
        assert snapshot["global"]["sessions_live"] == 2

    async def test_an_idle_sweep_drops_sessions_but_keeps_the_process(
        self, monkeypatch, tmp_path
    ):
        transport = AcpTransport()
        provider = _provider(monkeypatch, tmp_path, "ok", conversation="conv-a")
        provider.acp_session_ttl = 0.0
        try:
            await transport.send(provider, "", _turn("[User]\none"))
            assert _lane(transport.capacity_snapshot())["sessions"]["active"] == 1
            await asyncio.sleep(0.01)
            assert await transport.sweep() == 1
            snapshot = transport.capacity_snapshot()
        finally:
            await transport.close()

        assert _lane(snapshot)["sessions"]["active"] == 0
        assert _lane(snapshot)["sessions"]["live"] == 0
        # The process stays pooled; only the idle session was given back.
        assert _lane(snapshot)["processes"] == {"limit": 1, "active": 1}

    async def test_close_clears_the_snapshot(self, monkeypatch, tmp_path):
        transport = AcpTransport()
        provider = _provider(monkeypatch, tmp_path, "ok", conversation="conv-a")
        await transport.send(provider, "", _turn("[User]\none"))
        await transport.close()

        assert transport.capacity_snapshot() == {
            "global": {
                "providers": 0,
                "processes_limit": 0,
                "processes_active": 0,
                "sessions_limit": 0,
                "sessions_active": 0,
                "sessions_live": 0,
                "suspended": 0,
            },
            "providers": {},
        }


async def _get(port: int, path: str) -> tuple[int, dict[str, Any]]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(
        f"GET {path} HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n".encode()
    )
    await writer.drain()
    writer.write_eof()
    data = await reader.read()
    writer.close()
    head, _, payload = data.partition(b"\r\n\r\n")
    status = int(head.decode().split("\r\n")[0].split()[1])
    return status, json.loads(payload or b"{}")


def _app_config(tmp_path: Any, script: Any, name: str = "secretlane") -> GatewayConfig:
    return GatewayConfig(
        {
            "providers": {
                name: {
                    "type": "acp",
                    "api_key": "k",
                    "base_url": "http://agy.local",
                    "transport": "acp",
                    "acp": {
                        "argv": [sys.executable, str(script)],
                        "processes": 2,
                        "max_sessions": 4,
                        "session_ttl": 60,
                    },
                }
            },
            "models": {"m": {"providers": [{"name": name}]}},
            "server": {"data_dir": str(tmp_path / "data"), "open_on_no_keys": True},
        }
    )


class TestThePublicAndAdminSurfaces:
    """``/health`` aggregates and never names a provider; admin shows detail."""

    async def test_health_and_admin_capacity_show_the_acp_lane(
        self, monkeypatch, tmp_path
    ):
        script = tmp_path / "fake_acp.py"
        script.write_text(FAKE_AGENT, encoding="utf-8")
        monkeypatch.setenv("FAKE_ACP_MODE", "ok")
        monkeypatch.setenv("FAKE_ACP_LOG", str(tmp_path / "agent.log"))
        config = _app_config(tmp_path, script)
        info = config.providers["secretlane"]
        app = await create_app(config)
        listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
        port = listener.sockets[0].getsockname()[1]
        try:
            status, health = await _get(port, "/health")
            assert status == 200
            assert health["acp_capacity"] == {
                "providers": 1,
                "processes": {"limit": 2, "active": 0},
                "sessions": {"limit": 4, "active": 0, "live": 0},
            }
            assert "ready" in health
            assert "requests_total" in health
            assert _log(tmp_path) == []

            app_any: Any = app
            acp = app_any.transports["acp"]
            await acp.send(
                info.with_acp_conversation("conv-a"), "", _turn("[User]\none")
            )

            status, health = await _get(port, "/health")
            assert status == 200
            assert health["acp_capacity"] == {
                "providers": 1,
                "processes": {"limit": 2, "active": 1},
                "sessions": {"limit": 4, "active": 1, "live": 1},
            }
            public = json.dumps(health)
            assert "secretlane" not in public
            assert str(script) not in public
            assert "conv-a" not in public
            assert "sess-" not in public

            status, capacity = await _get(port, "/admin/api/capacity")
            assert status == 200
            lane = capacity["lanes"]["acp"]
            assert lane["providers"]["secretlane"]["processes"] == {
                "limit": 2,
                "active": 1,
            }
            assert lane["providers"]["secretlane"]["sessions"] == {
                "limit": 4,
                "active": 1,
                "live": 1,
                "ttl_seconds": 60.0,
            }
            assert lane["global"]["providers"] == 1
        finally:
            listener.close()
            await listener.wait_closed()
            await close_lane_transports(app)
