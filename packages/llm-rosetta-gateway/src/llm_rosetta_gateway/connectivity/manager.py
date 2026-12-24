"""Runtime owner of the outbound connectivity exposure.

The gateway process starts, stops and restarts the configured provider through
one manager.  ``run_gateway`` owns the startup lifecycle; the admin panel drives
the same manager so a start, stop or config save takes effect without a
process restart.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from .models import ConnectivityConfig, Exposure
from .provider import create_provider
from .service import start_provider

logger = logging.getLogger("llm-rosetta-gateway")


class ConnectivityManager:
    """Track the active exposure and its provider across the process lifetime.

    Args:
        host: Gateway bind host.
        port: Gateway bound TCP port.
        scheme: Local listener scheme, ``http`` or ``https``.
        socket: Unix socket path, when the gateway listens on one.
        on_status: Progress callback forwarded to providers.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        scheme: str = "http",
        socket: str | None = None,
        on_status: Any = None,
    ) -> None:
        self._host = host
        self._port = port
        self._scheme = scheme
        self._socket = socket
        self._on_status = on_status or logger.info
        self._lock = threading.RLock()
        self._exposure: Exposure | None = None
        self._config: ConnectivityConfig | None = None
        self._provider_name = "none"
        self._state = "disabled"
        self._origin: str | None = None
        self._error: str | None = None

    def configure(
        self,
        *,
        host: str,
        port: int,
        scheme: str = "http",
        socket: str | None = None,
    ) -> None:
        """Record the address the gateway listener actually bound."""
        with self._lock:
            self._host = host
            self._port = port
            self._scheme = scheme
            self._socket = socket

    @property
    def socket(self) -> str | None:
        """The configured Unix socket path, if any."""
        return self._socket

    @property
    def port(self) -> int:
        """The TCP port the gateway listens on."""
        return self._port

    def status(self) -> dict[str, Any]:
        """Return the read-only exposure status."""
        with self._lock:
            self._refresh_liveness()
            return {
                "provider": self._provider_name,
                "status": self._state,
                "origin": self._origin,
                "error": self._error,
            }

    def start(self, config: ConnectivityConfig) -> dict[str, Any]:
        """Start *config*, replacing any current exposure.

        Args:
            config: The connectivity configuration to run.

        Returns:
            The status after starting.

        Raises:
            ValueError: If the provider options are invalid.
            ConnectivityError: If the provider cannot start.
        """
        with self._lock:
            self._stop_locked()
            if not config.enabled:
                self._config = None
                self._provider_name = "none"
                self._state = "disabled"
                self._origin = None
                self._error = None
                return self.status()
            self._config = config
            self._provider_name = str(config.provider).strip().lower() or "none"
            self._state = "starting"
            self._origin = None
            self._error = None
            try:
                provider = create_provider(config, on_status=self._on_status)
                if provider is None:  # pragma: no cover - enabled config has one
                    self._state = "failed"
                    self._error = "no connectivity provider selected"
                    return self.status()
                self._provider_name = provider.name
                exposure = start_provider(
                    provider,
                    config=config,
                    host=self._host,
                    port=self._port,
                    scheme=self._scheme,
                    on_status=self._on_status,
                )
            except Exception as exc:
                self._state = "failed"
                self._error = str(exc)
                self._origin = None
                raise
            self._exposure = exposure
            self._state = "active"
            self._origin = exposure.origin
            return self.status()

    def stop(self) -> dict[str, Any]:
        """Stop the active exposure and release its resources.  Idempotent."""
        with self._lock:
            self._stop_locked()
            self._error = None
            self._state = "stopped" if self._config is not None else "disabled"
            return self.status()

    def _stop_locked(self) -> None:
        exposure = self._exposure
        self._exposure = None
        self._origin = None
        if exposure is not None:
            try:
                exposure.stop()
            except Exception:  # noqa: BLE001 - stop must not fail the caller
                logger.warning("connectivity exposure stop failed", exc_info=True)

    def _refresh_liveness(self) -> None:
        exposure = self._exposure
        if exposure is None or exposure.alive():
            return
        self._exposure = None
        self._origin = None
        try:
            exposure.stop()
        except Exception:  # noqa: BLE001 - release must not fail the status read
            logger.warning("connectivity exposure cleanup failed", exc_info=True)
        self._state = "failed"
        self._error = exposure.exit_reason


__all__ = ["ConnectivityManager"]
