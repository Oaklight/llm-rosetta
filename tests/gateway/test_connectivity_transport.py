"""Tests for outbound proxy/SOCKS transport helpers."""

from __future__ import annotations

import base64
import json
import socket
import threading
from typing import Any

import pytest

from llm_rosetta_gateway.connectivity import transport as transport_mod
from llm_rosetta_gateway.connectivity.errors import ConnectivityError
from llm_rosetta_gateway.connectivity.transport import (
    EdgeRelay,
    TunnelTransport,
    _parse_quick_response,
    parse_proxy_endpoint,
    provision_quick_tunnel,
)


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    data = b""
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise OSError("closed")
        data += chunk
    return data


def _relay(left: socket.socket, right: socket.socket) -> None:
    import select

    while True:
        readable, _, _ = select.select([left, right], [], [], 5)
        if not readable:
            return
        for source in readable:
            data = source.recv(65536)
            if not data:
                return
            (right if source is left else left).sendall(data)


class _EchoServer:
    def __init__(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.sock.settimeout(0.2)
        self.port = int(self.sock.getsockname()[1])
        self._stop = threading.Event()
        threading.Thread(target=self._accept_loop, daemon=True).start()

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self.sock.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            threading.Thread(target=self._echo, args=(conn,), daemon=True).start()

    @staticmethod
    def _echo(conn: socket.socket) -> None:
        try:
            while True:
                data = conn.recv(4096)
                if not data:
                    return
                conn.sendall(data)
        except OSError:
            return
        finally:
            conn.close()

    def close(self) -> None:
        self._stop.set()
        self.sock.close()


class _HttpProxyServer:
    def __init__(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(4)
        self.port = int(self.sock.getsockname()[1])
        self.requests: list[str] = []
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        try:
            conn, _ = self.sock.accept()
        except OSError:
            return
        try:
            head = b""
            while b"\r\n\r\n" not in head:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                head += chunk
            text = head.split(b"\r\n\r\n", 1)[0].decode("latin-1")
            self.requests.append(text)
            lines = text.split("\r\n")
            method, target, _ = lines[0].split(" ", 2)
            if method != "CONNECT":
                conn.sendall(b"HTTP/1.1 405 Method Not Allowed\r\n\r\n")
                return
            host, port = target.rsplit(":", 1)
            upstream = socket.create_connection((host, int(port)), timeout=3)
            conn.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            _relay(conn, upstream)
        except OSError:
            return
        finally:
            conn.close()

    def close(self) -> None:
        self.sock.close()


class _Socks5Server:
    def __init__(self, username: str | None = None, password: str | None = None):
        self.username = username
        self.password = password
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(4)
        self.port = int(self.sock.getsockname()[1])
        self.targets: list[tuple[str, int]] = []
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        try:
            conn, _ = self.sock.accept()
        except OSError:
            return
        try:
            version, count = _recv_exact(conn, 2)
            assert version == 5
            methods = _recv_exact(conn, count)
            if self.username is not None:
                assert 2 in methods
                conn.sendall(b"\x05\x02")
                _recv_exact(conn, 1)
                user = _recv_exact(conn, _recv_exact(conn, 1)[0]).decode()
                password = _recv_exact(conn, _recv_exact(conn, 1)[0]).decode()
                if (user, password) != (self.username, self.password):
                    conn.sendall(b"\x01\x01")
                    return
                conn.sendall(b"\x01\x00")
            else:
                conn.sendall(b"\x05\x00")
            head = _recv_exact(conn, 4)
            assert head[:2] == b"\x05\x01"
            if head[3] == 3:
                host = _recv_exact(conn, _recv_exact(conn, 1)[0]).decode()
            else:
                host = socket.inet_ntoa(_recv_exact(conn, 4))
            port = int.from_bytes(_recv_exact(conn, 2), "big")
            self.targets.append((host, port))
            upstream = socket.create_connection((host, port), timeout=3)
            conn.sendall(b"\x05\x00\x00\x01\x7f\x00\x00\x01\x00\x00")
            _relay(conn, upstream)
        except OSError:
            return
        finally:
            conn.close()

    def close(self) -> None:
        self.sock.close()


def test_parse_proxy_endpoint_defaults_and_credentials():
    endpoint = parse_proxy_endpoint("socks://user:p%40ss@127.0.0.1")
    assert endpoint.scheme == "socks5h"
    assert endpoint.port == 1080
    assert endpoint.username == "user"
    assert endpoint.password == "p@ss"
    assert parse_proxy_endpoint("http://proxy.example.com:3128").port == 3128
    assert parse_proxy_endpoint("https://proxy.example.com").port == 443
    with pytest.raises(ValueError, match="unsupported proxy scheme"):
        parse_proxy_endpoint("ftp://proxy.example.com:21")


def test_http_connect_dialer_tunnels_bytes():
    echo = _EchoServer()
    proxy = _HttpProxyServer()
    try:
        endpoint = parse_proxy_endpoint(f"http://user:secret@127.0.0.1:{proxy.port}")
        transport = TunnelTransport(dialer=endpoint)
        sock = transport.dial("127.0.0.1", echo.port, timeout=3)
        try:
            sock.sendall(b"ping")
            assert sock.recv(4) == b"ping"
        finally:
            sock.close()
        request = proxy.requests[0]
        assert request.startswith(f"CONNECT 127.0.0.1:{echo.port} HTTP/1.1")
        assert "Proxy-Authorization: Basic " in request
    finally:
        proxy.close()
        echo.close()


def test_socks5_dialer_tunnels_bytes_with_auth():
    echo = _EchoServer()
    socks = _Socks5Server("user", "secret")
    try:
        endpoint = parse_proxy_endpoint(f"socks5h://user:secret@127.0.0.1:{socks.port}")
        sock = TunnelTransport(dialer=endpoint).dial("127.0.0.1", echo.port, 3)
        try:
            sock.sendall(b"pong")
            assert sock.recv(4) == b"pong"
        finally:
            sock.close()
        assert socks.targets == [("127.0.0.1", echo.port)]
    finally:
        socks.close()
        echo.close()


class _StubTransport:
    def __init__(self, echo_port: int) -> None:
        self.echo_port = echo_port
        self.calls: list[tuple[str, int]] = []

    def dial(self, host: str, port: int, timeout: float = 15.0) -> socket.socket:
        self.calls.append((host, port))
        return socket.create_connection(("127.0.0.1", self.echo_port), timeout=timeout)


def test_edge_relay_forwards_and_stops():
    echo = _EchoServer()
    stub = _StubTransport(echo.port)
    relay = EdgeRelay(stub, connections=4)  # ty: ignore[invalid-argument-type]
    try:
        addresses = relay.start()
        assert len(addresses) == 4
        for address in addresses:
            host, port = address.rsplit(":", 1)
            with socket.create_connection((host, int(port)), timeout=3) as sock:
                sock.sendall(b"edge")
                assert sock.recv(4) == b"edge"
        assert [call[0] for call in stub.calls] == [
            "region1.v2.argotunnel.com",
            "region2.v2.argotunnel.com",
            "region1.v2.argotunnel.com",
            "region2.v2.argotunnel.com",
        ]
        assert all(call[1] == 7844 for call in stub.calls)
    finally:
        relay.stop()
        echo.close()
    for address in relay.edge_addresses:
        host, port = address.rsplit(":", 1)
        with pytest.raises(OSError):
            socket.create_connection((host, int(port)), timeout=0.3).close()


def test_parse_quick_response_builds_token_and_origin():
    body = json.dumps(
        {
            "success": True,
            "result": {
                "id": "tunnel-id",
                "hostname": "happy-cloud.trycloudflare.com",
                "account_tag": "account",
                "secret": "c2VjcmV0",
            },
        }
    ).encode()
    token, origin = _parse_quick_response(200, body)
    assert origin == "https://happy-cloud.trycloudflare.com"
    assert json.loads(base64.b64decode(token)) == {
        "a": "account",
        "s": "c2VjcmV0",
        "t": "tunnel-id",
    }


@pytest.mark.parametrize(
    ("status", "body", "match"),
    [
        (429, b"", "429 rate limit"),
        (500, b"boom", "HTTP 500"),
        (200, b"not json", "invalid JSON"),
        (200, b'{"success": false}', "rejected"),
        (
            200,
            json.dumps(
                {
                    "success": True,
                    "result": {
                        "id": "x",
                        "hostname": "evil.example.com",
                        "account_tag": "a",
                        "secret": "s",
                    },
                }
            ).encode(),
            "invalid hostname",
        ),
        (
            200,
            json.dumps(
                {
                    "success": True,
                    "result": {
                        "id": "x",
                        "hostname": "ok.trycloudflare.com",
                        "account_tag": "a",
                    },
                }
            ).encode(),
            "lacks tunnel credentials",
        ),
    ],
)
def test_parse_quick_response_errors(status: int, body: bytes, match: str):
    with pytest.raises(ConnectivityError, match=match):
        _parse_quick_response(status, body)


def test_provision_quick_tunnel_posts_through_transport(monkeypatch):
    seen: dict[str, Any] = {}
    body = json.dumps(
        {
            "success": True,
            "result": {
                "id": "tid",
                "hostname": "ok.trycloudflare.com",
                "account_tag": "acct",
                "secret": "c2VjcmV0",
            },
        }
    ).encode()

    class _Response:
        status = 200

        def read(self, limit: int) -> bytes:
            seen["limit"] = limit
            return body

    class _Connection:
        def __init__(self, transport, host, port, timeout):
            seen["host"] = host
            seen["port"] = port
            seen["timeout"] = timeout
            seen["closed"] = False

        def request(self, method, path, body=None, headers=None):
            seen["request"] = (method, path, body, headers)

        def getresponse(self):
            return _Response()

        def close(self):
            seen["closed"] = True

    monkeypatch.setattr(transport_mod, "_DialedHTTPSConnection", _Connection)
    transport = TunnelTransport(dialer=parse_proxy_endpoint("http://127.0.0.1:3128"))
    token, origin = provision_quick_tunnel(transport, 12.0)
    assert origin == "https://ok.trycloudflare.com"
    assert token
    assert seen["host"] == "api.trycloudflare.com"
    assert seen["port"] == 443
    assert seen["timeout"] == 12.0
    assert seen["request"][0] == "POST"
    assert seen["request"][1] == "/tunnel"
    assert seen["request"][3]["Content-Type"] == "application/json"
    assert seen["closed"] is True
