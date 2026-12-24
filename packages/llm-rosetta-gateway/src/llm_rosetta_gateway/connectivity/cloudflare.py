"""Cloudflare Tunnel providers.

Two providers share the same ``cloudflared`` executable:

``cloudflare_quick``
    Starts a temporary ``trycloudflare.com`` tunnel and parses its URL from
    the process output.  The public URL changes every start.

``cloudflare_auth``
    Runs a named tunnel from a tunnel token.  The public hostname is fixed
    (its route is configured in the Cloudflare dashboard), so the origin is
    known before the local listener binds and can feed OAuth audience and
    protected-resource metadata.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import queue
import re
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import urlparse

from .binary import resolve_cloudflared, resolve_ssh
from .errors import ConnectivityError
from .lease import TunnelLease
from .models import Exposure
from .provider import ConnectivityProvider, register_provider
from .transport import (
    EdgeRelay,
    TunnelTransport,
    parse_proxy_endpoint,
    provision_quick_tunnel,
)

_QUICK_URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com", re.IGNORECASE)
_REGISTERED_RE = re.compile(r"Registered tunnel connection", re.IGNORECASE)
_RATE_LIMIT_RE = re.compile(r"\b429\b|rate limit", re.IGNORECASE)

DEFAULT_QUICK_TIMEOUT = 30.0
DEFAULT_AUTH_TIMEOUT = 25.0
DEFAULT_SSH_PORT = 22
DEFAULT_SSH_TIMEOUT = 15.0

_PROCESS_STOP_TIMEOUT = 5.0


def _normalise_proxy_url(raw: Any) -> str:
    """Validate and normalise a proxy URL accepted by cloudflared."""
    text = str(raw or "").strip()
    if not text or any(character.isspace() for character in text):
        raise ValueError(f"invalid proxy URL: {raw!r}")
    parsed = urlparse(text)
    scheme = parsed.scheme.lower()
    if scheme == "socks":
        if "://" not in text:
            raise ValueError(f"proxy URL has no host: {raw!r}")
        scheme = "socks5h"
        text = f"socks5h://{text.split('://', 1)[1]}"
    if scheme not in {"http", "https", "socks5", "socks5h"}:
        raise ValueError(
            f"unsupported proxy scheme {parsed.scheme!r}; "
            "use http://, https://, socks5:// or socks5h://"
        )
    if not parsed.hostname:
        raise ValueError(f"proxy URL has no host: {raw!r}")
    parse_proxy_endpoint(text)
    return text


def _normalise_ssh_jump(raw: Any) -> str:
    """Validate an ``[user@]host`` SSH destination."""
    text = str(raw or "").strip()
    if not text:
        raise ValueError("ssh_jump requires a destination such as user@host")
    if text.startswith("-") or any(character.isspace() for character in text):
        raise ValueError(f"invalid ssh_jump destination: {raw!r}")
    return text


def _positive_port(value: Any, default: int, option: str) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{option} must be an integer")
    if not 1 <= value <= 65535:
        raise ValueError(f"{option} must be between 1 and 65535")
    return value


def _positive_float(value: Any, default: float, option: str) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{option} must be a number")
    if not float(value) > 0:
        raise ValueError(f"{option} must be greater than zero")
    return float(value)


def _free_local_port() -> int:
    """Pick an unused loopback port for an SSH dynamic forward."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _stream_tail(stream: Any, limit: int = 240) -> str:
    """Read the last non-empty line from an exited process stream."""
    if stream is None:
        return ""
    try:
        if hasattr(stream, "read"):
            text = str(stream.read() or "")
        else:
            text = "\n".join(str(line) for line in stream)
    except Exception:
        return ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1][-limit:] if lines else ""


def _wait_for_socks(
    process: Any,
    port: int,
    timeout: float,
    provider_name: str,
) -> None:
    """Wait until the SSH client's local SOCKS5 listener accepts connections."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        code = process.poll()
        if code is not None:
            detail = _stream_tail(getattr(process, "stderr", None))
            suffix = f": {detail}" if detail else ""
            raise ConnectivityError(
                f"{provider_name} ssh jump exited ({code}) before opening "
                f"the SOCKS proxy{suffix}"
            )
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise ConnectivityError(
        f"{provider_name} ssh jump timed out after {timeout:g}s waiting "
        f"for SOCKS proxy on 127.0.0.1:{port}"
    )


def _positive_timeout(value: Any, default: float) -> float:
    if value is None:
        return float(default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"cloudflare timeout must be a number, got {value!r}")
    if not float(value) > 0:
        raise ValueError("cloudflare timeout must be greater than zero")
    return float(value)


def _resolve_token(options: dict[str, Any]) -> str:
    token = options.get("token")
    token_file = options.get("token_file")
    has_token = token not in (None, "")
    has_file = token_file not in (None, "")
    if has_token and has_file:
        raise ValueError("specify only one of 'token' and 'token_file'")
    if has_file:
        path = Path(str(token_file)).expanduser()
        try:
            token = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise FileNotFoundError(
                f"could not read cloudflare tunnel token file {path}: {exc}"
            ) from exc
    token = str(token or "").strip()
    if not token:
        raise ValueError(
            "cloudflare_auth requires a tunnel token (--cf-token or --cf-token-file)"
        )
    return token


def _normalise_hostname(raw: Any) -> str:
    host = str(raw or "").strip()
    host = re.sub(r"^https?://", "", host, flags=re.IGNORECASE).rstrip("/")
    host = host.lower()
    if not host:
        raise ValueError("cloudflare_auth requires a hostname (--cf-hostname)")
    labels = host.split(".")
    if len(host) > 253 or any(
        not label
        or len(label) > 63
        or label.startswith("-")
        or label.endswith("-")
        or re.fullmatch(r"[a-z0-9-]+", label) is None
        for label in labels
    ):
        raise ValueError(f"invalid cloudflare hostname: {raw!r}")
    return host


def extract_tunnel_id(token: str) -> str:
    """Return the tunnel id embedded in a Cloudflare tunnel token.

    The token is base64-encoded JSON carrying ``t`` (or ``TunnelID``).  An
    undecodable token yields ``""``; the hostname lease key still protects the
    fixed target in that case.

    Args:
        token: Tunnel token.

    Returns:
        The tunnel id, or ``""``.
    """
    raw = str(token or "").strip()
    if not raw:
        return ""
    padded = raw + "=" * (-len(raw) % 4)
    for decoder in (base64.b64decode, base64.urlsafe_b64decode):
        try:
            payload = json.loads(decoder(padded).decode("utf-8"))
        except Exception:
            continue
        if isinstance(payload, dict):
            value = payload.get("t") or payload.get("TunnelID") or ""
            return str(value).strip()
    return ""


def _target_host(host: str) -> str:
    """Return the loopback target for a bind *host*."""
    text = str(host or "").strip()
    if text in {"", "0.0.0.0", "::", "[::]", "localhost"}:
        return "127.0.0.1"
    if text.startswith("[") and text.endswith("]"):
        return text[1:-1]
    return text


def _format_host_port(host: str, port: int) -> str:
    """Format *host* and *port* for an HTTP URL, bracketing IPv6 literals."""
    if ":" in host and not host.startswith("["):
        return f"[{host}]:{port}"
    return f"{host}:{port}"


def _spawn_process(
    argv: list[str], *, env: dict[str, str] | None = None
) -> subprocess.Popen[str]:
    """Start a tunnel child process in its own process group."""
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "bufsize": 1,
    }
    if env is not None:
        kwargs["env"] = env
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(argv, **kwargs)  # noqa: S603 - argv built internally


def _terminate_process(process: Any) -> None:
    """Terminate *process* and its process group, ignoring races."""
    if process is None:
        return
    if process.poll() is not None:
        return
    pid = getattr(process, "pid", None)
    try:
        if os.name != "nt" and isinstance(pid, int) and pid > 0:
            try:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                process.terminate()
        else:
            process.terminate()
    except OSError:
        pass
    try:
        process.wait(timeout=_PROCESS_STOP_TIMEOUT)
        return
    except subprocess.TimeoutExpired:
        pass
    except OSError:
        return
    try:
        if os.name != "nt" and isinstance(pid, int) and pid > 0:
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                process.kill()
        else:
            process.kill()
    except OSError:
        pass
    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
        process.wait(timeout=1.0)


def _pump_stream(
    stream: Any,
    lines: queue.Queue[str | None],
    stop: threading.Event,
) -> None:
    """Drain *stream*, queueing lines until *stop* is set, then signal EOF."""
    try:
        for raw in stream:
            if not stop.is_set():
                lines.put(str(raw))
    except Exception:  # pragma: no cover - stream closed by teardown
        pass
    finally:
        lines.put(None)


def _scan_chunk(chunk: str, pattern: re.Pattern[str]) -> tuple[str | None, str]:
    """Return ``(match, last_line)`` for one output chunk."""
    last_line = ""
    for candidate in chunk.splitlines() or [chunk]:
        text = candidate.strip()
        if text:
            last_line = text[-240:]
        match = pattern.search(text)
        if match:
            return match.group(0).rstrip("/"), last_line
    return None, last_line


def _await_match(
    process: Any,
    pattern: re.Pattern[str],
    timeout: float,
    provider_name: str,
    lines: queue.Queue[str | None],
    total: int,
) -> str:
    """Consume queued output until *pattern* matches or *process* fails."""
    deadline = time.monotonic() + timeout
    last_line = ""
    finished = 0
    while time.monotonic() < deadline:
        remaining = deadline - time.monotonic()
        if finished >= total:
            if process.poll() is not None:
                break
            time.sleep(min(remaining, 0.05))
            continue
        try:
            item = lines.get(timeout=min(remaining, 0.1))
        except queue.Empty:
            if process.poll() is not None and lines.empty():
                break
            continue
        if item is None:
            finished += 1
            continue
        match, last_line = _scan_chunk(item, pattern)
        if match:
            return match

    code = process.poll()
    detail = f": {last_line}" if last_line else ""
    if code is not None:
        raise ConnectivityError(
            f"{provider_name} exited ({code}) before becoming reachable{detail}"
        )
    raise ConnectivityError(f"{provider_name} timed out after {timeout:g}s{detail}")


def _wait_for_match(
    process: Any,
    pattern: re.Pattern[str],
    timeout: float,
    provider_name: str,
) -> str:
    """Wait until one output line matches *pattern*.

    Both stdout and stderr are read on daemon threads so a chatty process
    cannot block on a full pipe while the other stream carries the signal.

    Args:
        process: Running tunnel process.
        pattern: Pattern whose match is returned.
        timeout: Seconds to wait.
        provider_name: Name used in error messages.

    Returns:
        The matched text without trailing slashes.

    Raises:
        ConnectivityError: If the process exits or the timeout expires.
    """
    streams = [
        stream
        for stream in (
            getattr(process, "stdout", None),
            getattr(process, "stderr", None),
        )
        if stream is not None
    ]
    lines: queue.Queue[str | None] = queue.Queue()
    stop = threading.Event()
    for stream in streams:
        threading.Thread(
            target=_pump_stream, args=(stream, lines, stop), daemon=True
        ).start()
    try:
        return _await_match(
            process, pattern, timeout, provider_name, lines, len(streams)
        )
    finally:
        # Keep the pump threads draining the pipes (so the child cannot block
        # on a full pipe) but stop queueing output once the startup result is
        # known.
        stop.set()


class _CloudflareBase(ConnectivityProvider):
    """Shared option validation, binary lookup and process lifecycle."""

    _COMMON_OPTIONS: ClassVar[frozenset[str]] = frozenset(
        {
            "binary",
            "timeout",
            "proxy",
            "ssh_jump",
            "ssh_port",
            "ssh_key",
            "ssh_timeout",
        }
    )
    _ALLOWED_OPTIONS: ClassVar[frozenset[str]] = frozenset()
    _DEFAULT_TIMEOUT: ClassVar[float] = DEFAULT_QUICK_TIMEOUT

    def __init__(
        self,
        options: dict[str, Any] | None = None,
        *,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(options, on_status=on_status)
        self._binary = ""
        self._timeout = self._DEFAULT_TIMEOUT
        self._proxy_url: str | None = None
        self._ssh_jump: str | None = None
        self._ssh_port = DEFAULT_SSH_PORT
        self._ssh_key: str | None = None
        self._ssh_timeout = DEFAULT_SSH_TIMEOUT
        self._ssh_binary = ""
        self._ready = False

    def validate(self) -> None:
        """Validate options and resolve the executables."""
        self.check_options(self._ALLOWED_OPTIONS)
        self._validate_specifics()
        self._validate_transport()
        self._timeout = _positive_timeout(
            self.options.get("timeout"), self._DEFAULT_TIMEOUT
        )
        binary = self.options.get("binary")
        if binary is not None and not isinstance(binary, str):
            raise ValueError("cloudflare 'binary' option must be a string")
        self._binary = resolve_cloudflared(binary)
        self._ready = True

    def _validate_transport(self) -> None:
        """Validate proxy / SSH jump options and resolve ``ssh``."""
        proxy = self.options.get("proxy")
        jump = self.options.get("ssh_jump")
        if proxy not in (None, "") and jump not in (None, ""):
            raise ValueError("specify only one of 'proxy' and 'ssh_jump'")
        self._proxy_url = (
            _normalise_proxy_url(proxy) if proxy not in (None, "") else None
        )
        self._ssh_jump = _normalise_ssh_jump(jump) if jump not in (None, "") else None
        self._ssh_port = _positive_port(
            self.options.get("ssh_port"), DEFAULT_SSH_PORT, "ssh_port"
        )
        self._ssh_timeout = _positive_float(
            self.options.get("ssh_timeout"), DEFAULT_SSH_TIMEOUT, "ssh_timeout"
        )
        ssh_key = self.options.get("ssh_key")
        if ssh_key is not None and not isinstance(ssh_key, str):
            raise ValueError("cloudflare 'ssh_key' option must be a string")
        if self._ssh_jump is None:
            if ssh_key not in (None, ""):
                raise ValueError("'ssh_key' requires 'ssh_jump'")
            if self.options.get("ssh_port") is not None:
                raise ValueError("'ssh_port' requires 'ssh_jump'")
            if self.options.get("ssh_timeout") is not None:
                raise ValueError("'ssh_timeout' requires 'ssh_jump'")
            self._ssh_key = None
            self._ssh_binary = ""
            return
        if ssh_key not in (None, ""):
            key_path = Path(str(ssh_key)).expanduser()
            if not key_path.is_file():
                raise FileNotFoundError(
                    f"ssh key not found: {key_path}; set --cf-ssh-key / ssh_key"
                )
            self._ssh_key = str(key_path)
        else:
            self._ssh_key = None
        self._ssh_binary = resolve_ssh()

    def _validate_specifics(self) -> None:
        """Validate provider-specific options; overridden by subclasses."""

    def _ensure_validated(self) -> None:
        if not self._ready:
            self.validate()

    def _prepare_transport(self) -> TunnelTransport:
        """Start the configured proxy or SSH SOCKS jump transport."""
        if self._proxy_url is not None:
            return TunnelTransport(dialer=parse_proxy_endpoint(self._proxy_url))
        if self._ssh_jump is None:
            return TunnelTransport()
        socks_port = _free_local_port()
        argv = [
            self._ssh_binary,
            "-N",
            "-T",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "BatchMode=yes",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "ConnectTimeout=10",
            "-p",
            str(self._ssh_port),
            "-D",
            f"127.0.0.1:{socks_port}",
        ]
        if self._ssh_key is not None:
            argv.extend(["-i", self._ssh_key])
        argv.append(self._ssh_jump)
        try:
            ssh_process = _spawn_process(argv)
        except OSError as exc:
            raise ConnectivityError(
                f"could not start ssh jump ({self._ssh_binary}): {exc}"
            ) from exc
        try:
            _wait_for_socks(ssh_process, socks_port, self._ssh_timeout, self.name)
        except BaseException:
            _terminate_process(ssh_process)
            raise
        self.status(
            f"ssh jump {self._ssh_jump} ready on socks5h://127.0.0.1:{socks_port}"
        )
        return TunnelTransport(
            dialer=parse_proxy_endpoint(f"socks5h://127.0.0.1:{socks_port}"),
            stop_extra=lambda: _terminate_process(ssh_process),
            alive_extra=lambda: ssh_process.poll() is None,
        )

    def _start_edge_relay(
        self, transport: TunnelTransport
    ) -> tuple[EdgeRelay | None, list[str]]:
        """Start local edge relays for *transport* and return cloudflared flags."""
        if not transport.active:
            return None, []
        relay = EdgeRelay(transport)
        try:
            addresses = relay.start()
        except OSError as exc:
            raise ConnectivityError(f"could not start local edge relay: {exc}") from exc
        edge_args: list[str] = ["--no-prechecks"]
        for address in addresses:
            edge_args.extend(["--edge", address])
        return relay, edge_args

    def _exposure(
        self,
        process: Any,
        origin: str,
        transport: TunnelTransport,
        relay: EdgeRelay | None,
    ) -> Exposure:
        """Build the exposure lifecycle for a started tunnel process."""
        stopped = False

        def stop() -> None:
            nonlocal stopped
            if stopped:
                return
            stopped = True
            try:
                _terminate_process(process)
            finally:
                try:
                    if relay is not None:
                        relay.stop()
                finally:
                    transport.stop()

        def alive() -> bool:
            if process.poll() is not None:
                return False
            return transport.is_alive()

        self.status(f"{self.name} tunnel ready at {origin}")
        return Exposure(
            provider=self.name,
            origin=origin,
            stop=stop,
            is_alive=alive,
        )

    def _start_cloudflared(
        self,
        build_args: Callable[[str], list[str]],
        pattern: re.Pattern[str],
        *,
        env: dict[str, str] | None = None,
        force_http2: bool = False,
    ) -> tuple[Any, str]:
        """Spawn ``cloudflared`` with the auto -> http2 protocol fallback.

        When a proxy or SSH jump transport is active, HTTP/2 is forced and
        the caller routes edge traffic through local relays: QUIC uses UDP
        and cannot traverse the transport.
        """
        self._ensure_validated()
        last_error: ConnectivityError | None = None
        protocols = ("http2",) if force_http2 else ("auto", "http2")
        for protocol in protocols:
            argv = [self._binary, *build_args(protocol)]
            try:
                process = (
                    _spawn_process(argv, env=env)
                    if env is not None
                    else _spawn_process(argv)
                )
            except OSError as exc:
                raise ConnectivityError(
                    f"could not start cloudflared ({self._binary}): {exc}"
                ) from exc
            try:
                matched = _wait_for_match(process, pattern, self._timeout, self.name)
            except ConnectivityError as exc:
                _terminate_process(process)
                last_error = exc
                if _RATE_LIMIT_RE.search(str(exc)):
                    raise
                continue
            except BaseException:
                _terminate_process(process)
                raise
            return process, matched
        raise last_error or ConnectivityError(f"{self.name} failed to start")


@register_provider
class CloudflareQuickProvider(_CloudflareBase):
    """Temporary ``trycloudflare.com`` tunnel via ``cloudflared tunnel --url``."""

    name = "cloudflare_quick"
    _ALLOWED_OPTIONS = _CloudflareBase._COMMON_OPTIONS
    _DEFAULT_TIMEOUT = DEFAULT_QUICK_TIMEOUT

    def _validate_specifics(self) -> None:
        return

    def start(self, *, host: str, port: int, scheme: str = "http") -> Exposure:
        """Start a quick tunnel pointing at the local listener.

        Args:
            host: Local bind host.
            port: Actual bound TCP port.
            scheme: Local listener scheme, ``http`` or ``https``.

        Returns:
            An exposure whose ``origin`` is the assigned
            ``https://*.trycloudflare.com`` URL.
        """
        self._ensure_validated()
        target_address = _format_host_port(_target_host(host), port)
        target_url = f"{scheme}://{target_address}"
        tls_args = ["--no-tls-verify"] if scheme == "https" else []
        transport = self._prepare_transport()
        relay: EdgeRelay | None = None
        try:
            if transport.active:
                relay, edge_args = self._start_edge_relay(transport)
                token, origin = provision_quick_tunnel(transport, self._timeout)
                process = self._start_quick_with_token(
                    target_url, edge_args, tls_args, token
                )
            else:
                process, origin = self._start_cloudflared(
                    self._quick_args(target_url, [], tls_args), _QUICK_URL_RE
                )
        except BaseException:
            if relay is not None:
                relay.stop()
            transport.stop()
            raise
        return self._exposure(process, origin, transport, relay)

    @staticmethod
    def _quick_args(
        target_url: str, edge_args: list[str], tls_args: list[str]
    ) -> Callable[[str], list[str]]:
        """Return the argument builder for a ``cloudflared`` quick tunnel."""

        def build_args(protocol: str) -> list[str]:
            return [
                "tunnel",
                "--url",
                target_url,
                "--protocol",
                protocol,
                "--no-autoupdate",
                *tls_args,
                *edge_args,
            ]

        return build_args

    def _start_quick_with_token(
        self,
        target_url: str,
        edge_args: list[str],
        tls_args: list[str],
        token: str,
    ) -> Any:
        """Run a provisioned quick tunnel via ``tunnel run --token``."""

        def build_args(protocol: str) -> list[str]:
            return [
                "tunnel",
                "--protocol",
                protocol,
                "--no-autoupdate",
                *tls_args,
                *edge_args,
                "run",
                "--url",
                target_url,
            ]

        child_env = dict(os.environ)
        child_env["TUNNEL_TOKEN"] = token
        process, _ = self._start_cloudflared(
            build_args,
            _REGISTERED_RE,
            env=child_env,
            force_http2=True,
        )
        return process


@register_provider
class CloudflareAuthProvider(_CloudflareBase):
    """Named tunnel via ``cloudflared tunnel run --token``."""

    name = "cloudflare_auth"
    fallback_provider = "cloudflare_quick"
    fallback_option_names = _CloudflareBase._COMMON_OPTIONS
    _ALLOWED_OPTIONS = _CloudflareBase._COMMON_OPTIONS | frozenset(
        {"token", "token_file", "hostname", "coord_dir"}
    )
    _DEFAULT_TIMEOUT = DEFAULT_AUTH_TIMEOUT

    def __init__(
        self,
        options: dict[str, Any] | None = None,
        *,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(options, on_status=on_status)
        self._token = ""
        self._hostname = ""
        self._coord_dir: Path | None = None

    def _validate_specifics(self) -> None:
        self._token = _resolve_token(self.options)
        self._hostname = _normalise_hostname(self.options.get("hostname"))
        coord_dir = self.options.get("coord_dir")
        if coord_dir is not None and not isinstance(coord_dir, str):
            raise ValueError("cloudflare 'coord_dir' option must be a string")
        self._coord_dir = Path(coord_dir).expanduser() if coord_dir else None

    @property
    def public_origin(self) -> str | None:
        """The fixed origin from ``https://<hostname>``."""
        return f"https://{self._hostname}" if self._hostname else None

    def start(self, *, host: str, port: int, scheme: str = "http") -> Exposure:
        """Run the named tunnel and hold its local lease.

        Args:
            host: Local bind host (unused; ``cloudflared`` connects out).
            port: Local listener port.
            scheme: Local listener scheme.  The named tunnel's public hostname
                route points at ``http://127.0.0.1:<port>`` in Cloudflare, so
                only ``http`` is supported here.

        Returns:
            An exposure whose ``origin`` is ``https://<hostname>``.
        """
        del host
        if scheme != "http":
            raise ValueError(
                "cloudflare_auth expects an http local origin; the named tunnel "
                "route targets http://127.0.0.1:<port>"
            )
        self._ensure_validated()
        tunnel_id = extract_tunnel_id(self._token)
        keys = [f"cf_auth:host:{self._hostname}"]
        if tunnel_id:
            keys.append(f"cf_auth:tunnel:{tunnel_id.lower()}")
        lease = TunnelLease.acquire(
            keys=keys,
            owner={
                "provider": self.name,
                "display_target": self._hostname,
                "pid": os.getpid(),
                "port": port,
            },
            directory=self._coord_dir,
        )

        transport: TunnelTransport | None = None
        relay: EdgeRelay | None = None
        try:
            transport = self._prepare_transport()
            relay, edge_args = self._start_edge_relay(transport)
            child_env = dict(os.environ)
            child_env["TUNNEL_TOKEN"] = self._token
            process, _ = self._start_cloudflared(
                self._auth_args(edge_args),
                _REGISTERED_RE,
                env=child_env,
                force_http2=transport.active,
            )
        except BaseException:
            if relay is not None:
                relay.stop()
            if transport is not None:
                transport.stop()
            lease.release()
            raise
        lease.update_child(int(getattr(process, "pid", 0) or 0))
        stopped = False
        origin = f"https://{self._hostname}"
        active_transport = transport
        active_relay = relay

        def stop() -> None:
            nonlocal stopped
            if stopped:
                return
            stopped = True
            try:
                _terminate_process(process)
            finally:
                try:
                    if active_relay is not None:
                        active_relay.stop()
                finally:
                    try:
                        active_transport.stop()
                    finally:
                        lease.release()

        def alive() -> bool:
            if process.poll() is not None:
                return False
            return active_transport.is_alive()

        self.status(f"cloudflare_auth tunnel ready at {origin}")
        return Exposure(
            provider=self.name,
            origin=origin,
            stop=stop,
            is_alive=alive,
        )

    @staticmethod
    def _auth_args(edge_args: list[str]) -> Callable[[str], list[str]]:
        """Return the argument builder for ``cloudflared tunnel run``."""

        def build_args(protocol: str) -> list[str]:
            return [
                "tunnel",
                "--protocol",
                protocol,
                "--no-autoupdate",
                *edge_args,
                "run",
            ]

        return build_args


__all__ = [
    "CloudflareAuthProvider",
    "CloudflareQuickProvider",
    "extract_tunnel_id",
]
