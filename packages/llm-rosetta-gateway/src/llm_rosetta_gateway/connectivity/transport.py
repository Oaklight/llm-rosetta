"""Outbound transport helpers for Cloudflare tunnel providers.

``cloudflared`` does not honour ``HTTP_PROXY`` / ``ALL_PROXY`` for its
connections to the Cloudflare edge, and its quick-tunnel provisioning call
uses an ``http.Transport`` without a proxy.  To route a tunnel through an
HTTP/SOCKS proxy or an SSH dynamic-forward jump host, the providers start
local TCP relays that dial the Cloudflare edge through the proxy, point
``cloudflared`` at them with ``--edge``, and provision quick tunnels through
the same proxy.
"""

from __future__ import annotations

import base64
import contextlib
import http.client
import json
import re
import select
import socket
import ssl
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import unquote, urlparse

from .errors import ConnectivityError

_EDGE_HOSTS = ("region1.v2.argotunnel.com", "region2.v2.argotunnel.com")
_EDGE_PORT = 7844
_EDGE_CONNECTIONS = 4
_QUICK_HOST = "api.trycloudflare.com"
_QUICK_PORT = 443
_QUICK_HOSTNAME_RE = re.compile(r"^[a-z0-9-]+\.trycloudflare\.com$", re.IGNORECASE)
_DEFAULT_PROXY_PORTS = {"http": 80, "https": 443, "socks5": 1080, "socks5h": 1080}


@dataclass(frozen=True)
class ProxyEndpoint:
    """A parsed outbound proxy endpoint."""

    scheme: str
    host: str
    port: int
    username: str | None = None
    password: str | None = None


def parse_proxy_endpoint(url: str) -> ProxyEndpoint:
    """Parse a normalised proxy URL into a :class:`ProxyEndpoint`.

    Args:
        url: Proxy URL with scheme ``http``, ``https``, ``socks5`` or
            ``socks5h``.

    Returns:
        The parsed endpoint.

    Raises:
        ValueError: If the scheme is unsupported or the host is missing.
    """
    parsed = urlparse(str(url).strip())
    scheme = parsed.scheme.lower()
    if scheme == "socks":
        scheme = "socks5h"
    if scheme not in _DEFAULT_PROXY_PORTS:
        raise ValueError(f"unsupported proxy scheme {parsed.scheme!r}")
    if not parsed.hostname:
        raise ValueError(f"proxy URL has no host: {url!r}")
    port = parsed.port
    if port is None:
        port = _DEFAULT_PROXY_PORTS[scheme]
    elif not 1 <= port <= 65535:
        raise ValueError(f"proxy URL has an invalid port: {url!r}")
    username = unquote(parsed.username) if parsed.username is not None else None
    password = unquote(parsed.password) if parsed.password is not None else None
    return ProxyEndpoint(
        scheme=scheme,
        host=parsed.hostname,
        port=port,
        username=username,
        password=password,
    )


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    """Read exactly *size* bytes from *sock* or raise ``OSError``."""
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise OSError("proxy closed the connection during handshake")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _http_authority(host: str, port: int) -> str:
    """Format ``host:port`` for a CONNECT request, bracketing IPv6."""
    if ":" in host and not host.startswith("["):
        return f"[{host}]:{port}"
    return f"{host}:{port}"


def _dial_http_proxy(
    endpoint: ProxyEndpoint, host: str, port: int, timeout: float
) -> socket.socket:
    """Open a TCP tunnel to *host*:*port* through an HTTP CONNECT proxy."""
    sock = socket.create_connection((endpoint.host, endpoint.port), timeout=timeout)
    try:
        if endpoint.scheme == "https":
            context = ssl.create_default_context()
            sock = context.wrap_socket(sock, server_hostname=endpoint.host)
        authority = _http_authority(host, port)
        lines = [f"CONNECT {authority} HTTP/1.1", f"Host: {authority}"]
        if endpoint.username is not None:
            credentials = f"{endpoint.username}:{endpoint.password or ''}"
            token = base64.b64encode(credentials.encode("utf-8")).decode("ascii")
            lines.append(f"Proxy-Authorization: Basic {token}")
        sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("utf-8"))
        response = _read_proxy_headers(sock)
        status_line = response.split(b"\r\n", 1)[0].decode("latin-1")
        parts = status_line.split(" ", 2)
        if len(parts) < 2 or not parts[1].isdigit() or not 200 <= int(parts[1]) < 300:
            raise OSError(f"proxy CONNECT failed: {status_line}")
        return sock
    except BaseException:
        with contextlib.suppress(OSError):
            sock.close()
        raise


def _read_proxy_headers(sock: socket.socket) -> bytes:
    """Read an HTTP proxy response head up to the blank line."""
    buffer = b""
    while b"\r\n\r\n" not in buffer:
        chunk = sock.recv(4096)
        if not chunk:
            raise OSError("proxy closed the connection during CONNECT")
        buffer += chunk
        if len(buffer) > 65536:
            raise OSError("proxy response head is too large")
    return buffer


def _socks5_authenticate(sock: socket.socket, endpoint: ProxyEndpoint) -> None:
    """Perform the SOCKS5 greeting and optional username/password auth."""
    methods = [0x00] if endpoint.username is None else [0x00, 0x02]
    sock.sendall(bytes([0x05, len(methods), *methods]))
    version, method = _recv_exact(sock, 2)
    if version != 0x05:
        raise OSError("invalid SOCKS5 greeting from proxy")
    if method == 0x00:
        return
    if method != 0x02 or endpoint.username is None:
        raise OSError("SOCKS5 proxy rejected the offered authentication methods")
    username = endpoint.username.encode("utf-8")
    password = (endpoint.password or "").encode("utf-8")
    if len(username) > 255 or len(password) > 255:
        raise OSError("SOCKS5 credentials are too long")
    sock.sendall(
        bytes([0x01, len(username)]) + username + bytes([len(password)]) + password
    )
    version, status = _recv_exact(sock, 2)
    if version != 0x01 or status != 0x00:
        raise OSError("SOCKS5 proxy authentication failed")


def _socks5_connect(sock: socket.socket, host: str, port: int) -> None:
    """Send the SOCKS5 CONNECT command and consume the reply."""
    host_bytes = host.encode("idna")
    if len(host_bytes) > 255:
        raise OSError("SOCKS5 destination host name is too long")
    request = bytes([0x05, 0x01, 0x00, 0x03, len(host_bytes)]) + host_bytes
    sock.sendall(request + port.to_bytes(2, "big"))
    head = _recv_exact(sock, 4)
    if head[0] != 0x05 or head[1] != 0x00:
        raise OSError(f"SOCKS5 CONNECT failed with code {head[1]}")
    address_type = head[3]
    if address_type == 0x01:
        _recv_exact(sock, 6)
    elif address_type == 0x03:
        length = _recv_exact(sock, 1)[0]
        _recv_exact(sock, length + 2)
    elif address_type == 0x04:
        _recv_exact(sock, 18)
    else:
        raise OSError(f"SOCKS5 reply has unknown address type {address_type}")


def _dial_socks5_proxy(
    endpoint: ProxyEndpoint, host: str, port: int, timeout: float
) -> socket.socket:
    """Open a TCP tunnel to *host*:*port* through a SOCKS5 proxy.

    The destination is always sent as a host name so the proxy resolves it;
    this matches ``socks5h`` and works when local DNS cannot reach the edge.
    """
    sock = socket.create_connection((endpoint.host, endpoint.port), timeout=timeout)
    try:
        _socks5_authenticate(sock, endpoint)
        _socks5_connect(sock, host, port)
        return sock
    except BaseException:
        with contextlib.suppress(OSError):
            sock.close()
        raise


@dataclass
class TunnelTransport:
    """An optional outbound transport (proxy or SSH jump) for a tunnel."""

    dialer: ProxyEndpoint | None = None
    stop_extra: Callable[[], None] = field(default_factory=lambda: lambda: None)
    alive_extra: Callable[[], bool] | None = None

    @property
    def active(self) -> bool:
        """Return whether traffic must be routed through a proxy."""
        return self.dialer is not None

    def dial(self, host: str, port: int, timeout: float = 15.0) -> socket.socket:
        """Open a TCP connection to *host*:*port* through the transport."""
        if self.dialer is None:
            raise ConnectivityError("no outbound transport is configured")
        if self.dialer.scheme in {"http", "https"}:
            return _dial_http_proxy(self.dialer, host, port, timeout)
        return _dial_socks5_proxy(self.dialer, host, port, timeout)

    def is_alive(self) -> bool:
        """Return whether any backing process is still running."""
        return self.alive_extra() if self.alive_extra is not None else True

    def stop(self) -> None:
        """Stop any backing process."""
        self.stop_extra()


class EdgeRelay:
    """Local TCP listeners that forward cloudflared edge traffic via a proxy.

    ``cloudflared --edge 127.0.0.1:<port>`` connects to a listener, which
    opens the matching Cloudflare edge connection through the configured
    :class:`TunnelTransport`.
    """

    def __init__(
        self,
        transport: TunnelTransport,
        *,
        targets: tuple[str, ...] = _EDGE_HOSTS,
        connections: int = _EDGE_CONNECTIONS,
    ) -> None:
        self._transport = transport
        self._targets = targets
        self._connections = connections
        self._listeners: list[socket.socket] = []
        self._accept_threads: list[threading.Thread] = []
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._sockets: set[socket.socket] = set()
        self.edge_addresses: list[str] = []

    def start(self) -> list[str]:
        """Bind loopback listeners and return their ``host:port`` strings."""
        try:
            for index in range(self._connections):
                listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind(("127.0.0.1", 0))
                listener.listen(16)
                listener.settimeout(0.5)
                port = int(listener.getsockname()[1])
                target = self._targets[index % len(self._targets)]
                self._listeners.append(listener)
                self.edge_addresses.append(f"127.0.0.1:{port}")
                thread = threading.Thread(
                    target=self._accept_loop,
                    args=(listener, target),
                    daemon=True,
                )
                thread.start()
                self._accept_threads.append(thread)
        except BaseException:
            self.stop()
            raise
        return list(self.edge_addresses)

    def _accept_loop(self, listener: socket.socket, target: str) -> None:
        while not self._stop.is_set():
            try:
                client, _ = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            threading.Thread(
                target=self._handle, args=(client, target), daemon=True
            ).start()

    def _track(self, *sockets: socket.socket) -> None:
        with self._lock:
            self._sockets.update(sockets)

    def _untrack(self, *sockets: socket.socket | None) -> None:
        with self._lock:
            for sock in sockets:
                if sock is not None:
                    self._sockets.discard(sock)

    def _handle(self, client: socket.socket, target: str) -> None:
        upstream: socket.socket | None = None
        try:
            upstream = self._transport.dial(target, _EDGE_PORT)
            self._track(client, upstream)
            self._relay(client, upstream)
        except (OSError, ValueError, ConnectivityError):
            pass
        finally:
            self._untrack(client, upstream)
            for sock in (client, upstream):
                if sock is not None:
                    with contextlib.suppress(OSError):
                        sock.close()

    def _relay(self, client: socket.socket, upstream: socket.socket) -> None:
        while not self._stop.is_set():
            readable, _, _ = select.select([client, upstream], [], [], 0.5)
            for source in readable:
                data = source.recv(65536)
                if not data:
                    return
                (upstream if source is client else client).sendall(data)

    def stop(self) -> None:
        """Stop listeners and close active relay connections."""
        self._stop.set()
        for listener in self._listeners:
            with contextlib.suppress(OSError):
                listener.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                listener.close()
        self._listeners.clear()
        for thread in self._accept_threads:
            thread.join(timeout=1.0)
        self._accept_threads.clear()
        with self._lock:
            sockets = list(self._sockets)
            self._sockets.clear()
        for sock in sockets:
            with contextlib.suppress(OSError):
                sock.close()


class _DialedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS connection whose TCP leg is opened by a :class:`TunnelTransport`."""

    def __init__(
        self, transport: TunnelTransport, host: str, port: int, timeout: float
    ) -> None:
        self._ssl_context = ssl.create_default_context()
        super().__init__(
            host,
            port,
            timeout=timeout,
            context=self._ssl_context,
        )
        self._transport = transport

    def connect(self) -> None:
        raw = self._transport.dial(self.host, self.port, self.timeout or 15.0)
        try:
            self.sock = self._ssl_context.wrap_socket(raw, server_hostname=self.host)
        except BaseException:
            raw.close()
            raise


def _parse_quick_response(status: int, body: bytes) -> tuple[str, str]:
    """Decode a quick-tunnel provisioning response into ``(token, origin)``."""
    if status == 429 or b"rate limit" in body.lower():
        raise ConnectivityError("cloudflare_quick provisioning failed: 429 rate limit")
    if not 200 <= status < 300:
        detail = body[:200].decode("utf-8", "replace")
        raise ConnectivityError(
            f"cloudflare_quick provisioning failed with HTTP {status}: {detail}"
        )
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConnectivityError(
            f"cloudflare_quick provisioning returned invalid JSON: {exc}"
        ) from exc
    if not isinstance(payload, dict) or not payload.get("success"):
        raise ConnectivityError(
            f"cloudflare_quick provisioning was rejected: {payload!r}"
        )
    result = payload.get("result")
    if not isinstance(result, dict):
        raise ConnectivityError("cloudflare_quick provisioning result is missing")
    tunnel_id = str(result.get("id") or "").strip()
    hostname = str(result.get("hostname") or "").strip().lower()
    account_tag = str(result.get("account_tag") or "").strip()
    secret = result.get("secret")
    if not tunnel_id or not account_tag or not isinstance(secret, str) or not secret:
        raise ConnectivityError(
            "cloudflare_quick provisioning result lacks tunnel credentials"
        )
    if not _QUICK_HOSTNAME_RE.fullmatch(hostname):
        raise ConnectivityError(
            f"cloudflare_quick provisioning returned invalid hostname: {hostname!r}"
        )
    token_payload = {"a": account_tag, "s": secret, "t": tunnel_id}
    token = base64.b64encode(
        json.dumps(token_payload, separators=(",", ":")).encode("utf-8")
    ).decode("ascii")
    return token, f"https://{hostname}"


def provision_quick_tunnel(
    transport: TunnelTransport, timeout: float
) -> tuple[str, str]:
    """Provision a quick tunnel through *transport*.

    Args:
        transport: Active outbound transport.
        timeout: Request timeout in seconds.

    Returns:
        ``(token, origin)`` where *token* can be passed to
        ``cloudflared tunnel run`` and *origin* is the public HTTPS URL.

    Raises:
        ConnectivityError: If provisioning fails or returns invalid data.
    """
    connection = _DialedHTTPSConnection(transport, _QUICK_HOST, _QUICK_PORT, timeout)
    try:
        connection.request(
            "POST",
            "/tunnel",
            body=b"",
            headers={
                "Content-Type": "application/json",
                "User-Agent": "llm-rosetta-gateway",
            },
        )
        response = connection.getresponse()
        body = response.read(1 << 20)
        status = response.status
    except (OSError, http.client.HTTPException, ssl.SSLError) as exc:
        raise ConnectivityError(
            f"cloudflare_quick provisioning request failed: {exc}"
        ) from exc
    finally:
        connection.close()
    return _parse_quick_response(status, body)
