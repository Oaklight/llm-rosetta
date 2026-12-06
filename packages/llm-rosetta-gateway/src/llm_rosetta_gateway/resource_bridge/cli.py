"""``llm-rosetta-gateway resource-bridge``: run the Mansio resource transport.

The command owns the composition root: the Mansio client, the SQLite job
store, the handlers, and the bridge.  ``mansio-client`` is imported here and
nowhere else, so a gateway install without the optional dependency still
loads and can print the install hint instead of failing on import.

The token must be privileged.  A result names the requester, and the server
binds an ordinary ``USER`` token's ``metadata.requester`` to that same user;
the bridge answers other users, so it needs a supertoken.  The command does
not print the token, and a bind failure is reported once at startup.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import logging
import os
import signal
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from pkgutil import resolve_name
from typing import Any

from ..jobs import LANE_NETWORK, LANE_SQLITE, JobManager
from ..observability.persistence import PersistenceManager
from .backend import JobManagerBackend
from .bridge import BridgeConfig, BridgeConfigError, ResourceBridge
from .cursors import CursorStoreError, FileCursorStore

logger = logging.getLogger(__name__)

_DEFAULT_STATE_DIR = "~/.local/state/llm-rosetta/resource-bridge"
_DEFAULT_DATA_DIR = "~/.local/share/llm-rosetta/resource-bridge"


@dataclass(frozen=True, slots=True)
class _Settings:
    url: str
    user_id: str
    token: str
    channel: tuple[str, ...]
    dm_with: tuple[str, ...]
    session_id: str | None
    state_dir: Path
    data_dir: Path
    start_from: str
    poll_interval: float
    job_timeout: float
    republish_window: float
    max_attempts: int
    handlers: Mapping[str, Any]
    once: bool


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-rosetta-gateway resource-bridge",
        description=(
            "Consume Mansio resource.request envelopes, submit them to the "
            "gateway job manager, and publish the terminal resource.result."
        ),
    )
    parser.add_argument(
        "--url", default=os.getenv("MANSIO_URL"), help="Mansio base URL"
    )
    parser.add_argument(
        "--user-id",
        default=os.getenv("MANSIO_USER_ID"),
        help="This bridge's Mansio user id (the hub)",
    )
    parser.add_argument(
        "--token",
        default=os.getenv("MANSIO_TOKEN"),
        help="Privileged Mansio token (MANSIO_TOKEN); never echoed",
    )
    parser.add_argument(
        "--session-id",
        default=os.getenv("MANSIO_SESSION_ID"),
        help="Session used to read directed DMs addressed to this bridge",
    )
    parser.add_argument(
        "--channel",
        action="append",
        default=[],
        help="Channel to consume (repeatable)",
    )
    parser.add_argument(
        "--dm-with",
        action="append",
        default=[],
        help="Peer whose user-level (and, with --session-id, directed) DM to consume",
    )
    parser.add_argument(
        "--state-dir",
        default=os.getenv("MANSIO_RESOURCE_BRIDGE_STATE_DIR", _DEFAULT_STATE_DIR),
        help="Directory for the durable read position",
    )
    parser.add_argument(
        "--data-dir",
        default=os.getenv("MANSIO_RESOURCE_BRIDGE_DATA_DIR", _DEFAULT_DATA_DIR),
        help="Directory for the job-manager SQLite database",
    )
    parser.add_argument(
        "--start-from",
        choices=("newest", "oldest"),
        default="newest",
        help="First-run position: skip history (newest) or replay it (oldest)",
    )
    parser.add_argument("--poll-interval", type=float, default=1.0)
    parser.add_argument(
        "--job-timeout",
        type=float,
        default=3600.0,
        help="Seconds after submission before a live job is cancelled",
    )
    parser.add_argument(
        "--republish-window",
        type=float,
        default=3600.0,
        help="Seconds of finished jobs whose terminal is republished on restart",
    )
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument(
        "--handler",
        action="append",
        default=[],
        metavar="MODULE:ATTR",
        help=(
            "Import a mapping of job kind to async handler (repeatable). "
            "The default handlers fail every job with a clear error."
        ),
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run one read/sweep cycle and exit instead of serving",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


def _load_handlers(specs: Sequence[str]) -> dict[str, Any]:
    handlers: dict[str, Any] = {}

    async def _unconfigured(ctx: Any) -> Any:
        raise RuntimeError(
            "no resource handler is installed; pass --handler module:attribute"
        )

    for resource in ("tool", "board", "hpc"):
        handlers[f"resource.{resource}"] = _unconfigured

    for spec in specs:
        module_name, sep, attr = spec.partition(":")
        if not sep or not module_name or not attr:
            raise SystemExit(f"--handler must be MODULE:ATTR, got {spec!r}")
        try:
            loaded = resolve_name(spec)
        except (AttributeError, ImportError, ValueError) as exc:
            raise SystemExit(f"--handler {spec!r} could not be loaded: {exc}") from exc
        if not isinstance(loaded, Mapping):
            raise SystemExit(f"--handler {spec!r} did not resolve to a mapping")
        for kind, handler in loaded.items():
            handlers[str(kind)] = handler
    return handlers


def _settings(args: argparse.Namespace) -> _Settings:
    missing = [
        name
        for name, value in (
            ("--url", args.url),
            ("--user-id", args.user_id),
            ("--token", args.token),
        )
        if not value
    ]
    if missing:
        raise SystemExit(f"missing required setting(s): {', '.join(missing)}")
    if not args.channel and not args.dm_with:
        raise SystemExit("pass at least one --channel or --dm-with")
    return _Settings(
        url=args.url,
        user_id=args.user_id,
        token=args.token,
        channel=tuple(dict.fromkeys(args.channel)),
        dm_with=tuple(dict.fromkeys(args.dm_with)),
        session_id=args.session_id,
        state_dir=Path(args.state_dir).expanduser().resolve(),
        data_dir=Path(args.data_dir).expanduser().resolve(),
        start_from=args.start_from,
        poll_interval=args.poll_interval,
        job_timeout=args.job_timeout,
        republish_window=args.republish_window,
        max_attempts=args.max_attempts,
        handlers=_load_handlers(args.handler),
        once=args.once,
    )


def _build_client(settings: _Settings) -> Any:
    try:
        client_module = importlib.import_module("mansio_client")
    except ImportError as exc:
        raise SystemExit(
            "mansio-client is not installed; install it from the Mansio "
            "repository (pip install -e <mansio>/packages/mansio-client); "
            "it is not on PyPI yet"
        ) from exc
    return client_module.MansioClient(
        settings.url,
        settings.user_id,
        token=settings.token,
        session_id=settings.session_id,
        derive_session_id=False,
    )


async def _run(settings: _Settings) -> int:
    try:
        cursors = FileCursorStore(settings.state_dir)
    except CursorStoreError as exc:
        raise SystemExit(str(exc)) from exc
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    persistence = await PersistenceManager.create(str(settings.data_dir))
    manager = JobManager(
        persistence,
        handlers=dict(settings.handlers),
        owner=f"resource-bridge-{os.getpid()}",
        lanes={LANE_SQLITE: 1, LANE_NETWORK: 1},
    )
    client = _build_client(settings)
    config = BridgeConfig(
        hub_user=settings.user_id,
        channels=settings.channel,
        dm_with=settings.dm_with,
        session_id=settings.session_id,
        poll_interval=settings.poll_interval,
        job_timeout_seconds=settings.job_timeout,
        republish_window_seconds=settings.republish_window,
        max_attempts=settings.max_attempts,
        start_from=settings.start_from,
    )
    bridge = ResourceBridge(client, JobManagerBackend(manager), config, cursors=cursors)
    log = logging.getLogger("llm_rosetta_gateway.resource_bridge")
    log.info(
        "resource bridge: hub=%s channels=%s dm=%s state=%s data=%s",
        settings.user_id,
        ",".join(settings.channel) or "-",
        ",".join(settings.dm_with) or "-",
        settings.state_dir,
        settings.data_dir,
    )
    try:
        if settings.once:
            await manager.start()
            try:
                await bridge.run_once()
            finally:
                await manager.stop()
            return 0
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for signum in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(signum, stop.set)
            except (NotImplementedError, RuntimeError):  # pragma: no cover - Windows
                pass
        await bridge.run(stop)
        return 0
    finally:
        await persistence.close()


def main(argv: Sequence[str] | None = None) -> int:
    """Console entry point."""
    args = _parser().parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        settings = _settings(args)
        return asyncio.run(_run(settings))
    except BridgeConfigError as exc:
        print(f"resource bridge: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover - module entry
    raise SystemExit(main())
