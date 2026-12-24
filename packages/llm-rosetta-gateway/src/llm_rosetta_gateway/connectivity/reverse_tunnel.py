"""Expose the gateway through an existing inbound (reverse) tunnel.

The deployment host already runs a tunnel that accepts external connections
and forwards them to a local ingress address (for example an existing
``frpc``, ``cloudflared``, ``ssh -R`` or NPS tunnel pointing at
``127.0.0.1:9000``).  This provider does not manage that tunnel: it listens on
the ingress address and relays each connection to the gateway's actual bound
TCP port.  ``public_origin`` supplies the external URL used for metadata and
OAuth.
"""

from __future__ import annotations

import contextlib
import select
import socket
import threading
from typing import Any, ClassVar
from urllib.parse import urlparse

from .errors import ConnectivityError
from .models import Exposure
from .provider import ConnectivityProvider, register_provider

_BUFFER_SIZE = 65536
_ACCEPT_TIMEOUT = 0.25
_CONNECT_TIMEOUT = 10.0


def _target_host(host: str) -> str:
    """Return the loopback target for a gateway bind *host*."""
    text = str(host or "").strip()
    if text in {"", "0.0.0.0", "::", "[::]", "localhost"}:
        return "127.0.0.1"
    if text.startswith("[") and text.endswith("]"):
        return text[1:-1]
    return text


def _normalise_origin(raw: Any) -> str:
    """Validate and normalise the public origin served by the tunnel."""
    text = str(raw or "").strip()
    if not text:
        raise ValueError("reverse_tunnel requires public_origin")
    parsed = urlparse(text)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            f"invalid public_origin: {raw!r}; expected http(s)://host[:port]"
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("public_origin must not include credentials")
    if not parsed.hostname:
        raise ValueError(
            f"invalid public_origin: {raw!r}; expected http(s)://host[:port]"
        )
    try:
        parsed.port
    except ValueError:
        raise ValueError(f"invalid public_origin port: {raw!r}") from None
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise ValueError(
            "public_origin must be an origin without path, query or fragment"
        )
    return f"{parsed.scheme.lower()}://{parsed.netloc}"


def _bind_listener(host: str, port: int) -> socket.socket:
    """Bind and listen on *host*:*port*, returning the listener socket."""
    infos = socket.getaddrinfo(
        host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE
    )
    last_error: OSError | None = None
    for family, _socktype, _proto, _canonname, sockaddr in infos:
        try:
            listener = socket.create_server(sockaddr, family=family, backlog=128)
        except OSError as exc:
            last_error = exc
            continue
        listener.settimeout(_ACCEPT_TIMEOUT)
        return listener
    if last_error is not None:
        raise last_error
    raise OSError(f"could not resolve reverse tunnel listen host {host!r}")


class _ReverseRelay:
    """Bidirectional TCP relay from the tunnel ingress to the gateway port."""

    def __init__(
        self,
        listener: socket.socket,
        target_host: str,
        target_port: int,
    ) -> None:
        self._listener = listener
        self._target = (target_host, target_port)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._sockets: set[socket.socket] = set()
        self._error: str | None = None
        self._thread = threading.Thread(
            target=self._accept_loop,
            name="reverse-tunnel-accept",
            daemon=True,
        )

    def start(self) -> None:
        """Start accepting connections."""
        self._thread.start()

    def is_alive(self) -> bool:
        """Whether the listener loop is still accepting connections."""
        return not self._stop.is_set() and self._error is None

    def stop(self) -> None:
        """Close the listener and every active connection.  Idempotent."""
        if self._stop.is_set():
            return
        self._stop.set()
        with contextlib.suppress(OSError):
            self._listener.close()
        with self._lock:
            sockets = list(self._sockets)
        for sock in sockets:
            self._close(sock)
        self._thread.join(timeout=1.0)

    def _track(self, sock: socket.socket) -> None:
        with self._lock:
            self._sockets.add(sock)

    def _untrack(self, sock: socket.socket) -> None:
        with self._lock:
            self._sockets.discard(sock)

    @staticmethod
    def _close(sock: socket.socket) -> None:
        with contextlib.suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)
        with contextlib.suppress(OSError):
            sock.close()

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                client, _address = self._listener.accept()
            except TimeoutError:
                continue
            except OSError as exc:
                if not self._stop.is_set():
                    self._error = str(exc)
                return
            self._track(client)
            threading.Thread(
                target=self._handle,
                args=(client,),
                name="reverse-tunnel-conn",
                daemon=True,
            ).start()

    def _handle(self, client: socket.socket) -> None:
        upstream: socket.socket | None = None
        try:
            upstream = socket.create_connection(self._target, timeout=_CONNECT_TIMEOUT)
            upstream.settimeout(None)
            self._track(upstream)
            self._pipe(client, upstream)
        except OSError:
            pass
        finally:
            for sock in (client, upstream):
                if sock is not None:
                    self._untrack(sock)
                    self._close(sock)

    def _pipe(self, client: socket.socket, upstream: socket.socket) -> None:
        readable = {client, upstream}
        while readable and not self._stop.is_set():
            try:
                ready, _, _ = select.select(list(readable), [], [], 0.25)
            except (OSError, ValueError):
                return
            for source in ready:
                destination = upstream if source is client else client
                try:
                    data = source.recv(_BUFFER_SIZE)
                except OSError:
                    data = b""
                if not data:
                    readable.discard(source)
                    with contextlib.suppress(OSError):
                        destination.shutdown(socket.SHUT_WR)
                    continue
                try:
                    destination.sendall(data)
                except OSError:
                    return


@register_provider
class ReverseTunnelProvider(ConnectivityProvider):
    """Relay an existing inbound tunnel's local ingress to the gateway port."""

    name = "reverse_tunnel"
    _ALLOWED_OPTIONS: ClassVar[frozenset[str]] = frozenset(
        {"listen_host", "listen_port", "public_origin"}
    )

    def __init__(
        self,
        options: dict[str, Any] | None = None,
        *,
        on_status: Any = None,
    ) -> None:
        super().__init__(options, on_status=on_status)
        self._listen_host = "127.0.0.1"
        self._listen_port = 0
        self._origin = ""
        self._ready = False

    def validate(self) -> None:
        """Validate the ingress address and public origin."""
        self.check_options(self._ALLOWED_OPTIONS)
        host = self.options.get("listen_host", "127.0.0.1")
        if (
            not isinstance(host, str)
            or not host.strip()
            or any(character.isspace() for character in host.strip())
        ):
            raise ValueError(
                "reverse_tunnel listen_host must be a host name or address"
            )
        self._listen_host = host.strip()
        port = self.options.get("listen_port")
        if port is None:
            raise ValueError("reverse_tunnel requires listen_port")
        if isinstance(port, bool) or not isinstance(port, int):
            raise ValueError("reverse_tunnel listen_port must be an integer")
        if not 1 <= port <= 65535:
            raise ValueError("reverse_tunnel listen_port must be between 1 and 65535")
        self._listen_port = port
        self._origin = _normalise_origin(self.options.get("public_origin"))
        self._ready = True

    @property
    def public_origin(self) -> str | None:
        """The configured public origin of the existing tunnel."""
        return self._origin or None

    def start(self, *, host: str, port: int, scheme: str = "http") -> Exposure:
        """Listen on the ingress address and relay to *host*:*port*.

        Args:
            host: Gateway bind host.
            port: Gateway bound TCP port.
            scheme: Local listener scheme; the relay is byte-transparent.

        Returns:
            An exposure whose ``origin`` is ``public_origin``.

        Raises:
            ValueError: If the ingress port equals the gateway port.
            ConnectivityError: If the ingress address cannot be bound.
        """
        del scheme
        if not self._ready:
            self.validate()
        if self._listen_port == port:
            raise ValueError(
                "reverse_tunnel listen_port must differ from the gateway port; "
                "bind the gateway directly with --port or pick another ingress port"
            )
        target_host = _target_host(host)
        try:
            listener = _bind_listener(self._listen_host, self._listen_port)
        except OSError as exc:
            raise ConnectivityError(
                f"could not bind reverse_tunnel listener on "
                f"{self._listen_host}:{self._listen_port}: {exc}"
            ) from exc
        relay = _ReverseRelay(listener, target_host, port)
        relay.start()
        stopped = False

        def stop() -> None:
            nonlocal stopped
            if stopped:
                return
            stopped = True
            relay.stop()

        self.status(f"reverse_tunnel ready at {self._origin} -> {target_host}:{port}")
        return Exposure(
            provider=self.name,
            origin=self._origin,
            stop=stop,
            is_alive=relay.is_alive,
            exit_reason="listener stopped unexpectedly",
        )


__all__ = ["ReverseTunnelProvider"]
