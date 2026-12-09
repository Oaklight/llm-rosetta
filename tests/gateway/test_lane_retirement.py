"""A hot reload retires a dropped lane before it closes it.

A request that resolved a lane just before the swap may still be inside it,
and an agent transport's ``close`` ends subprocesses and sessions.  The
instance leaves the table at once but is closed only after a grace window;
shutdown closes it without waiting.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

from llm_rosetta_gateway.app.factory import (
    close_lane_transports,
    refresh_lane_transports,
)
from llm_rosetta_gateway.config import GatewayConfig


class _Lane:
    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


def _app(lanes: dict[str, Any]) -> Any:
    return SimpleNamespace(transports=dict(lanes), transport=None)


def _config() -> GatewayConfig:
    """No provider names the lane, so the reload drops it."""
    return GatewayConfig({"providers": {}})


def test_a_reload_retires_a_dropped_lane_then_closes_it_after_the_grace() -> None:
    lane = _Lane()

    async def run() -> None:
        app = _app({"acme:pigeon": lane})
        await refresh_lane_transports(app, _config(), grace=0)

        assert "acme:pigeon" not in app.transports, "the key leaves the table at once"
        assert lane.closed == 0, "the instance must outlive a request holding it"

        for _ in range(5):
            await asyncio.sleep(0)
        assert lane.closed == 1

    asyncio.run(run())


def test_shutdown_closes_a_retired_lane_without_waiting_for_its_grace() -> None:
    lane = _Lane()

    async def run() -> None:
        app = _app({"acme:pigeon": lane})
        await refresh_lane_transports(app, _config(), grace=3600)
        assert lane.closed == 0

        await close_lane_transports(app)

        assert lane.closed == 1
        assert getattr(app, "_retired_transports") == {}

    asyncio.run(run())


def test_a_retired_lane_is_closed_once_even_when_the_grace_also_fires() -> None:
    """Shutdown may race the close task; the instance is closed once."""
    lane = _Lane()

    async def run() -> None:
        app = _app({"acme:pigeon": lane})
        await refresh_lane_transports(app, _config(), grace=0)
        await close_lane_transports(app)

        for _ in range(5):
            await asyncio.sleep(0)
        assert lane.closed == 1

    asyncio.run(run())
