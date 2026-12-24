"""Tests for outbound connectivity exposures (tunnel providers)."""

from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import socket
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from llm_rosetta_gateway.connectivity import (
    ConnectivityConfig,
    ConnectivityConflictError,
    ConnectivityError,
    ConnectivityProvider,
    Exposure,
    TunnelLease,
    available_providers,
    cloudflare,
    connectivity_public_url,
    create_provider,
    lease,
    merge_cli_connectivity,
    parse_connectivity_section,
    parse_reverse_listen,
    register_provider,
    start_provider,
    unregister_provider,
)


# Built at runtime so no literal strong password sits in the test source.
def _strong_password() -> str:
    return "".join(map(chr, (65, 97, 49, 33))) + "x" * 8


STRONG_PASSWORD = _strong_password()


@pytest.fixture(autouse=True)
def _never_signal_real_process_groups(monkeypatch):
    """FakeProcess pids can collide with live CI processes; never kill them."""

    def _missing_group(pid):
        raise ProcessLookupError(pid)

    monkeypatch.setattr(cloudflare.os, "getpgid", _missing_group)
    monkeypatch.setattr(cloudflare.os, "killpg", lambda pid, sig: None)


class _Stream:
    def __init__(self, lines: list[str]) -> None:
        self._lines = list(lines)

    def __iter__(self):
        return iter(self._lines)


class FakeProcess:
    """A minimal Popen stand-in for cloudflared tests."""

    def __init__(
        self,
        lines: list[str] | None = None,
        *,
        exit_code: int | None = None,
        pid: int = 4242,
        stderr_lines: list[str] | None = None,
    ) -> None:
        self.stdout = _Stream(lines or [])
        self.stderr = _Stream(stderr_lines or [])
        self._exit_code = exit_code
        self.pid = pid
        self.terminated = False
        self.killed = False
        self.wait_calls: list[float | None] = []

    def poll(self) -> int | None:
        return self._exit_code

    def terminate(self) -> None:
        self.terminated = True
        self._exit_code = -15

    def kill(self) -> None:
        self.killed = True
        self._exit_code = -9

    def wait(self, timeout: float | None = None) -> int | None:
        self.wait_calls.append(timeout)
        return self._exit_code


def _binary(tmp_path: Path) -> str:
    path = tmp_path / "cloudflared"
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    return str(path)


def _token(tunnel_id: str = "tunnel-123") -> str:
    return base64.b64encode(json.dumps({"t": tunnel_id}).encode()).decode()


def _ns(**overrides: Any) -> argparse.Namespace:
    values = {
        "connectivity": None,
        "connectivity_fallback": None,
        "cf_token": None,
        "cf_token_file": None,
        "cf_hostname": None,
        "cloudflared_bin": None,
        "cf_timeout": None,
        "cf_proxy": None,
        "cf_ssh_jump": None,
        "cf_ssh_port": None,
        "cf_ssh_key": None,
        "cf_ssh_timeout": None,
        "reverse_listen": None,
        "public_origin": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _provider(config: ConnectivityConfig, **kwargs: Any) -> ConnectivityProvider:
    provider = create_provider(config, **kwargs)
    assert provider is not None
    return provider


class TestProviderRegistry:
    """The registry is the extension point for future providers."""

    def test_builtin_providers_are_registered(self):
        providers = available_providers()
        assert "none" in providers
        assert "cloudflare_quick" in providers
        assert "cloudflare_auth" in providers

    def test_create_provider_returns_none_when_disabled(self):
        assert create_provider(None) is None
        assert create_provider(ConnectivityConfig(provider="none")) is None

    def test_unknown_provider_lists_supported(self):
        with pytest.raises(ValueError, match="supported"):
            create_provider(ConnectivityConfig(provider="does-not-exist"))

    def test_custom_provider_can_register_and_start(self, tmp_path):
        class DummyProvider(ConnectivityProvider):
            name = "dummy_test"

            def validate(self) -> None:
                self.check_options(frozenset({"origin"}))

            def start(self, *, host: str, port: int, scheme: str = "http") -> Exposure:
                self.status(f"exposing {host}:{port}")
                return Exposure(self.name, str(self.options["origin"]), lambda: None)

        register_provider(DummyProvider)
        try:
            seen: list[str] = []
            provider = _provider(
                ConnectivityConfig("dummy_test", {"origin": "https://dummy.test"}),
                on_status=seen.append,
            )
            assert provider is not None
            exposure = start_provider(
                provider,
                config=ConnectivityConfig(
                    "dummy_test", {"origin": "https://dummy.test"}
                ),
                host="127.0.0.1",
                port=8000,
            )
            assert exposure.origin == "https://dummy.test"
            assert seen == ["exposing 127.0.0.1:8000"]
        finally:
            unregister_provider("dummy_test")
            assert "dummy_test" not in available_providers()

    def test_provider_rejects_unknown_options(self):
        with pytest.raises(ValueError, match="unknown option"):
            create_provider(ConnectivityConfig("cloudflare_quick", {"bogus": True}))


class TestConnectivitySettings:
    """Configuration section parsing and CLI merge."""

    def test_absent_section_is_disabled(self):
        assert parse_connectivity_section(None) is None
        assert parse_connectivity_section({}) is None
        assert parse_connectivity_section({"provider": "none"}) is None

    def test_section_is_parsed(self):
        config = parse_connectivity_section(
            {
                "provider": "cloudflare_auth",
                "fallback": True,
                "options": {"hostname": "llm.example.com"},
            }
        )
        assert config == ConnectivityConfig(
            provider="cloudflare_auth",
            options={"hostname": "llm.example.com"},
            fallback=True,
        )

    @pytest.mark.parametrize(
        ("section", "match"),
        [
            ([], "must be a mapping"),
            ({"pardner": "x"}, "unknown key"),
            ({"provider": 3}, "must be a string"),
            ({"fallback": "yes"}, "must be a boolean"),
            ({"options": []}, "must be a mapping"),
        ],
    )
    def test_invalid_section_is_rejected(self, section, match):
        with pytest.raises(ValueError, match=match):
            parse_connectivity_section(section)

    def test_cli_overrides_config_section(self):
        raw = {
            "connectivity": {
                "provider": "cloudflare_auth",
                "fallback": False,
                "options": {
                    "token_file": "/from/file",
                    "hostname": "old.example.com",
                },
            }
        }
        parsed = _ns(
            cf_token="cli-token",
            cf_hostname="new.example.com",
            cf_timeout=12.5,
            cloudflared_bin="/usr/bin/cloudflared",
            connectivity_fallback=True,
        )
        merge_cli_connectivity(raw, parsed)
        assert parse_connectivity_section(raw["connectivity"]) == ConnectivityConfig(
            provider="cloudflare_auth",
            options={
                "token": "cli-token",
                "hostname": "new.example.com",
                "timeout": 12.5,
                "binary": "/usr/bin/cloudflared",
            },
            fallback=True,
        )

    def test_explicit_none_overrides_config_section(self):
        raw = {"connectivity": {"provider": "cloudflare_quick"}}
        merge_cli_connectivity(raw, _ns(connectivity="none"))
        assert parse_connectivity_section(raw["connectivity"]) is None

    def test_no_flags_leaves_section_untouched(self):
        raw = {"connectivity": {"provider": "cloudflare_quick"}}
        merge_cli_connectivity(raw, _ns())
        assert raw == {"connectivity": {"provider": "cloudflare_quick"}}

    def test_both_token_and_token_file_are_rejected(self):
        with pytest.raises(ValueError, match="only one"):
            merge_cli_connectivity({}, _ns(cf_token="a", cf_token_file="b"))

    def test_reverse_listen_flags_map_to_options(self):
        raw = {}
        merge_cli_connectivity(
            raw,
            _ns(
                connectivity="reverse_tunnel",
                reverse_listen="127.0.0.1:9000",
                public_origin="https://llm.example.com",
            ),
        )
        assert parse_connectivity_section(raw["connectivity"]) == ConnectivityConfig(
            provider="reverse_tunnel",
            options={
                "listen_host": "127.0.0.1",
                "listen_port": 9000,
                "public_origin": "https://llm.example.com",
            },
            fallback=False,
        )

    def test_static_public_url_uses_provider_origin(self, tmp_path):
        config = ConnectivityConfig(
            "cloudflare_auth",
            {
                "binary": _binary(tmp_path),
                "token": _token(),
                "hostname": "llm.example.com",
            },
        )
        assert connectivity_public_url(config, "/v1") == "https://llm.example.com/v1"
        assert (
            connectivity_public_url(config, "/admin") == "https://llm.example.com/admin"
        )

    def test_quick_has_no_static_public_url(self, tmp_path):
        config = ConnectivityConfig("cloudflare_quick", {"binary": _binary(tmp_path)})
        assert connectivity_public_url(config, "/v1") is None


class TestCloudflareQuick:
    """cloudflare_quick spawns cloudflared tunnel --url."""

    def _config(self, tmp_path, **extra):
        options = {"binary": _binary(tmp_path), "timeout": 1.0}
        options.update(extra)
        return ConnectivityConfig("cloudflare_quick", options)

    def test_start_parses_origin_and_builds_command(self, tmp_path, monkeypatch):
        commands: list[list[str]] = []

        def fake_spawn(argv):
            commands.append(argv)
            return FakeProcess(
                ["INF starting", "https://abc-def.trycloudflare.com"],
                exit_code=None,
            )

        monkeypatch.setattr(cloudflare, "_spawn_process", fake_spawn)
        provider = _provider(self._config(tmp_path))
        exposure = provider.start(host="0.0.0.0", port=8123)

        assert exposure.provider == "cloudflare_quick"
        assert exposure.origin == "https://abc-def.trycloudflare.com"
        assert exposure.as_dict() == {
            "provider": "cloudflare_quick",
            "origin": "https://abc-def.trycloudflare.com",
        }
        assert commands == [
            [
                _binary(tmp_path),
                "tunnel",
                "--url",
                "http://127.0.0.1:8123",
                "--protocol",
                "auto",
                "--no-autoupdate",
            ]
        ]

    def test_stop_terminates_process_once(self, tmp_path, monkeypatch):
        process = FakeProcess(["https://q.trycloudflare.com"], exit_code=None)
        monkeypatch.setattr(cloudflare, "_spawn_process", lambda argv: process)
        provider = _provider(self._config(tmp_path))
        exposure = provider.start(host="127.0.0.1", port=9000)
        exposure.stop()
        exposure.stop()
        assert process.terminated is True

    def test_protocol_fallbacks_to_http2(self, tmp_path, monkeypatch):
        protocols: list[str] = []

        def fake_spawn(argv):
            protocol = argv[argv.index("--protocol") + 1]
            protocols.append(protocol)
            if protocol == "auto":
                return FakeProcess(["auto failed"], exit_code=1)
            return FakeProcess(["https://ok.trycloudflare.com"], exit_code=None)

        monkeypatch.setattr(cloudflare, "_spawn_process", fake_spawn)
        provider = _provider(self._config(tmp_path))
        exposure = provider.start(host="127.0.0.1", port=9000)
        assert exposure.origin == "https://ok.trycloudflare.com"
        assert protocols == ["auto", "http2"]

    def test_rate_limit_does_not_retry(self, tmp_path, monkeypatch):
        calls: list[list[str]] = []

        def fake_spawn(argv):
            calls.append(argv)
            return FakeProcess(["HTTP 429 rate limit"], exit_code=1)

        monkeypatch.setattr(cloudflare, "_spawn_process", fake_spawn)
        provider = _provider(self._config(tmp_path))
        with pytest.raises(ConnectivityError, match="exited"):
            provider.start(host="127.0.0.1", port=9000)
        assert len(calls) == 1

    def test_timeout_reports_error_and_terminates(self, tmp_path, monkeypatch):
        processes: list[FakeProcess] = []

        def fake_spawn(argv):
            process = FakeProcess([], exit_code=None)
            processes.append(process)
            return process

        monkeypatch.setattr(cloudflare, "_spawn_process", fake_spawn)
        provider = _provider(self._config(tmp_path, timeout=0.05))
        with pytest.raises(ConnectivityError, match="timed out"):
            provider.start(host="127.0.0.1", port=9000)
        assert len(processes) == 2
        assert all(process.terminated for process in processes)

    def test_ipv6_target_is_bracketed_in_url(self, tmp_path, monkeypatch):
        commands: list[list[str]] = []

        def fake_spawn(argv):
            commands.append(argv)
            return FakeProcess(["https://v6.trycloudflare.com"], exit_code=None)

        monkeypatch.setattr(cloudflare, "_spawn_process", fake_spawn)
        provider = _provider(self._config(tmp_path))
        exposure = provider.start(host="::1", port=8123)
        url = commands[0][commands[0].index("--url") + 1]
        assert url == "http://[::1]:8123"
        exposure.stop()

    def test_pump_stream_discards_output_after_stop(self):
        lines: queue.Queue = queue.Queue()
        stop = threading.Event()
        stop.set()
        cloudflare._pump_stream(iter(["a\n", "b\n"]), lines, stop)
        assert lines.get_nowait() is None
        assert lines.empty()

    def test_spawn_failure_is_wrapped(self, tmp_path, monkeypatch):
        def failing_spawn(argv):
            raise OSError("exec format error")

        monkeypatch.setattr(cloudflare, "_spawn_process", failing_spawn)
        provider = _provider(self._config(tmp_path))
        with pytest.raises(ConnectivityError, match="could not start cloudflared"):
            provider.start(host="127.0.0.1", port=9000)


class TestCloudflareJump:
    """Cloudflare through an existing proxy or an SSH SOCKS jump host."""

    def _config(self, tmp_path, **extra):
        options = {"binary": _binary(tmp_path), "timeout": 1.0}
        options.update(extra)
        return ConnectivityConfig("cloudflare_quick", options)

    def test_proxy_option_routes_through_edge_relay(self, tmp_path, monkeypatch):
        seen: dict[str, Any] = {}
        provisioned: dict[str, Any] = {}

        def fake_spawn(argv, *, env=None):
            seen["argv"] = argv
            seen["env"] = env
            return FakeProcess(["Registered tunnel connection"], exit_code=None)

        def fake_provision(transport, timeout):
            provisioned["transport"] = transport
            provisioned["timeout"] = timeout
            return "provisioned-token", "https://proxy.trycloudflare.com"

        monkeypatch.setattr(cloudflare, "_spawn_process", fake_spawn)
        monkeypatch.setattr(cloudflare, "provision_quick_tunnel", fake_provision)
        provider = _provider(self._config(tmp_path, proxy="socks5h://127.0.0.1:1080"))
        exposure = provider.start(host="127.0.0.1", port=9000)

        assert exposure.origin == "https://proxy.trycloudflare.com"
        assert provisioned["transport"].active is True
        assert provisioned["timeout"] == 1.0
        argv = seen["argv"]
        assert argv[argv.index("--protocol") + 1] == "http2"
        assert argv.count("--edge") == 4
        assert "--no-prechecks" in argv
        assert argv[argv.index("run") + 1 :] == ["--url", "http://127.0.0.1:9000"]
        env = seen["env"]
        assert env is not None
        assert env["TUNNEL_TOKEN"] == "provisioned-token"
        assert "HTTPS_PROXY" not in env
        edge_ports = [
            int(argv[index + 1].rsplit(":", 1)[1])
            for index, item in enumerate(argv)
            if item == "--edge"
        ]
        exposure.stop()
        assert seen["argv"] is argv
        for port in edge_ports:
            with pytest.raises(OSError):
                socket.create_connection(("127.0.0.1", port), timeout=0.3).close()

    def test_direct_quick_construction_with_proxy(self, tmp_path, monkeypatch):
        seen: dict[str, Any] = {}

        def fake_spawn(argv, *, env=None):
            seen["argv"] = argv
            seen["env"] = env
            return FakeProcess(["Registered tunnel connection"], exit_code=None)

        monkeypatch.setattr(cloudflare, "_spawn_process", fake_spawn)
        monkeypatch.setattr(
            cloudflare,
            "provision_quick_tunnel",
            lambda transport, timeout: (
                "direct-token",
                "https://direct.trycloudflare.com",
            ),
        )
        provider = cloudflare.CloudflareQuickProvider(
            {"binary": _binary(tmp_path), "proxy": "http://127.0.0.1:3128"}
        )
        exposure = provider.start(host="127.0.0.1", port=9000)
        assert exposure.origin == "https://direct.trycloudflare.com"
        assert seen["env"]["TUNNEL_TOKEN"] == "direct-token"
        argv = seen["argv"]
        assert argv[argv.index("--protocol") + 1] == "http2"
        assert "--edge" in argv
        exposure.stop()

    def test_socks_scheme_is_normalised(self):
        assert (
            cloudflare._normalise_proxy_url("socks://127.0.0.1:1080")
            == "socks5h://127.0.0.1:1080"
        )

    def test_invalid_proxy_values_are_rejected(self):
        with pytest.raises(ValueError, match="no host"):
            cloudflare._normalise_proxy_url("socks:127.0.0.1:1080")
        with pytest.raises(ValueError, match="invalid port"):
            cloudflare._normalise_proxy_url("http://127.0.0.1:0")

    def test_ssh_jump_spawns_ssh_socks_and_cloudflared(self, tmp_path, monkeypatch):
        key = tmp_path / "id_ed25519"
        key.write_text("key", encoding="utf-8")
        ssh_calls: list[list[str]] = []
        cloud_calls: list[tuple[list[str], dict[str, str] | None]] = []
        ssh_process = FakeProcess([], exit_code=None, pid=1111)
        cloud_process = FakeProcess(
            ["Registered tunnel connection"], exit_code=None, pid=2222
        )

        def fake_spawn(argv, *, env=None):
            if argv[0] == "/usr/bin/ssh":
                ssh_calls.append(argv)
                return ssh_process
            cloud_calls.append((argv, env))
            return cloud_process

        waited: dict[str, Any] = {}

        def fake_wait_socks(process, port, timeout, provider_name):
            waited.update(
                process=process,
                port=port,
                timeout=timeout,
                provider_name=provider_name,
            )

        monkeypatch.setattr(cloudflare, "resolve_ssh", lambda: "/usr/bin/ssh")
        monkeypatch.setattr(cloudflare, "_wait_for_socks", fake_wait_socks)
        monkeypatch.setattr(cloudflare, "_spawn_process", fake_spawn)
        monkeypatch.setattr(
            cloudflare,
            "provision_quick_tunnel",
            lambda transport, timeout: (
                "jump-token",
                "https://jump.trycloudflare.com",
            ),
        )
        provider = _provider(
            self._config(
                tmp_path,
                ssh_jump="user@jump.example.com",
                ssh_port=2222,
                ssh_key=str(key),
                ssh_timeout=5.0,
            )
        )
        exposure = provider.start(host="127.0.0.1", port=9000)

        assert exposure.origin == "https://jump.trycloudflare.com"
        assert len(ssh_calls) == 1
        socks_port = waited["port"]
        assert ssh_calls[0] == [
            "/usr/bin/ssh",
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
            "2222",
            "-D",
            f"127.0.0.1:{socks_port}",
            "-i",
            str(key),
            "user@jump.example.com",
        ]
        assert waited["process"] is ssh_process
        assert waited["timeout"] == 5.0
        assert waited["provider_name"] == "cloudflare_quick"
        argv, env = cloud_calls[0]
        assert argv[argv.index("--protocol") + 1] == "http2"
        assert argv.count("--edge") == 4
        assert argv[argv.index("run") + 1 :] == ["--url", "http://127.0.0.1:9000"]
        assert env is not None
        assert env["TUNNEL_TOKEN"] == "jump-token"
        assert "HTTPS_PROXY" not in env

        exposure.stop()
        assert cloud_process.terminated is True
        assert ssh_process.terminated is True

    def test_wait_for_socks_succeeds_when_port_accepts(self):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        try:
            cloudflare._wait_for_socks(
                FakeProcess([], exit_code=None), port, 1.0, "test"
            )
        finally:
            listener.close()

    def test_wait_for_socks_reports_ssh_exit(self):
        process = FakeProcess(
            [],
            exit_code=1,
            stderr_lines=["Permission denied (publickey)."],
        )
        with pytest.raises(ConnectivityError, match="Permission denied"):
            cloudflare._wait_for_socks(process, 65000, 1.0, "cloudflare_quick")

    def test_ssh_jump_failure_stops_ssh_process(self, tmp_path, monkeypatch):
        ssh_process = FakeProcess([], exit_code=None, pid=1111)

        def fake_spawn(argv, *, env=None):
            return ssh_process

        def failing_wait(*args, **kwargs):
            raise ConnectivityError("ssh jump failed")

        monkeypatch.setattr(cloudflare, "resolve_ssh", lambda: "/usr/bin/ssh")
        monkeypatch.setattr(cloudflare, "_wait_for_socks", failing_wait)
        monkeypatch.setattr(cloudflare, "_spawn_process", fake_spawn)
        provider = _provider(self._config(tmp_path, ssh_jump="user@jump.example.com"))
        with pytest.raises(ConnectivityError, match="ssh jump failed"):
            provider.start(host="127.0.0.1", port=9000)
        assert ssh_process.terminated is True

    def test_proxy_and_ssh_jump_are_mutually_exclusive(self, tmp_path):
        with pytest.raises(ValueError, match="only one"):
            create_provider(
                self._config(
                    tmp_path,
                    proxy="socks5h://127.0.0.1:1080",
                    ssh_jump="user@jump.example.com",
                )
            )

    @pytest.mark.parametrize(
        ("extra", "match"),
        [
            ({"proxy": "ftp://127.0.0.1:21"}, "unsupported proxy scheme"),
            ({"ssh_jump": "-oProxyCommand=evil"}, "invalid ssh_jump"),
            ({"ssh_key": "/tmp/key"}, "requires 'ssh_jump'"),
            (
                {"ssh_jump": "user@jump", "ssh_port": 70000},
                "between 1 and 65535",
            ),
            (
                {"ssh_jump": "user@jump", "ssh_timeout": 0},
                "greater than zero",
            ),
        ],
    )
    def test_invalid_transport_options_are_rejected(
        self, tmp_path, monkeypatch, extra, match
    ):
        monkeypatch.setattr(cloudflare, "resolve_ssh", lambda: "/usr/bin/ssh")
        with pytest.raises(ValueError, match=match):
            create_provider(self._config(tmp_path, **extra))

    def test_missing_ssh_key_file_is_rejected(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cloudflare, "resolve_ssh", lambda: "/usr/bin/ssh")
        with pytest.raises(FileNotFoundError, match="ssh key not found"):
            create_provider(
                self._config(
                    tmp_path,
                    ssh_jump="user@jump",
                    ssh_key=str(tmp_path / "missing-key"),
                )
            )

    def test_auth_fallback_preserves_transport_options(self):
        assert {
            "proxy",
            "ssh_jump",
            "ssh_port",
            "ssh_key",
            "ssh_timeout",
        } <= cloudflare.CloudflareAuthProvider.fallback_option_names


class TestCloudflareAuth:
    """cloudflare_auth runs a named tunnel from a token."""

    def _config(self, tmp_path, **extra):
        options = {
            "binary": _binary(tmp_path),
            "token": _token(),
            "hostname": "tools.example.com",
            "timeout": 1.0,
            "coord_dir": str(tmp_path / "leases"),
        }
        options.update(extra)
        return ConnectivityConfig("cloudflare_auth", options)

    def test_extract_tunnel_id(self):
        assert cloudflare.extract_tunnel_id(_token("abc-123")) == "abc-123"
        assert cloudflare.extract_tunnel_id("not-base64!!!") == ""

    def test_token_file_is_read(self, tmp_path):
        token_file = tmp_path / "token"
        token_file.write_text(_token("from-file") + "\n", encoding="utf-8")
        provider = _provider(
            self._config(tmp_path, token=None, token_file=str(token_file))
        )
        assert provider.public_origin == "https://tools.example.com"

    def test_missing_token_and_hostname_are_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="requires a tunnel token"):
            create_provider(self._config(tmp_path, token=""))
        with pytest.raises(ValueError, match="requires a hostname"):
            create_provider(self._config(tmp_path, hostname=""))

    @pytest.mark.parametrize(
        "hostname",
        [
            "evil.com?x=1",
            "user@evil.com",
            "a..b.example.com",
            "-bad.example.com",
            "bad_host.example.com",
        ],
    )
    def test_invalid_hostnames_are_rejected(self, tmp_path, hostname):
        with pytest.raises(ValueError, match="invalid cloudflare hostname"):
            create_provider(self._config(tmp_path, hostname=hostname))

    def test_both_token_and_token_file_are_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="only one"):
            create_provider(self._config(tmp_path, token_file=str(tmp_path / "token")))

    def test_start_registers_tunnel_and_holds_lease(self, tmp_path, monkeypatch):
        commands: list[tuple[list[str], dict[str, str] | None]] = []
        process = FakeProcess(
            ["Registered tunnel connection"], exit_code=None, pid=5555
        )

        def fake_spawn(argv, *, env=None):
            commands.append((argv, env))
            return process

        monkeypatch.setattr(cloudflare, "_spawn_process", fake_spawn)
        config = self._config(tmp_path)
        provider = _provider(config)
        assert provider.public_origin == "https://tools.example.com"
        exposure = provider.start(host="127.0.0.1", port=9000)

        assert exposure.provider == "cloudflare_auth"
        assert exposure.origin == "https://tools.example.com"
        token = config.options["token"]
        argv, env = commands[0]
        assert argv == [
            _binary(tmp_path),
            "tunnel",
            "--protocol",
            "auto",
            "--no-autoupdate",
            "run",
        ]
        assert token not in argv
        assert env is not None
        assert env["TUNNEL_TOKEN"] == token
        lease_dir = Path(config.options["coord_dir"])
        lease_files = list(lease_dir.glob("*.json"))
        assert len(lease_files) == 2
        records = [json.loads(path.read_text(encoding="utf-8")) for path in lease_files]
        assert {item["resource_key"] for item in records} == {
            "cf_auth:host:tools.example.com",
            "cf_auth:tunnel:tunnel-123",
        }
        assert all(item["owner_pid"] == os.getpid() for item in records)
        assert all(item["child_pid"] == 5555 for item in records)

        exposure.stop()
        assert process.terminated is True
        assert list(lease_dir.glob("*.json")) == []

    def test_live_lease_conflict_blocks_start(self, tmp_path, monkeypatch):
        config = self._config(tmp_path)
        holder = TunnelLease.acquire(
            keys=["cf_auth:host:tools.example.com"],
            owner={"provider": "cloudflare_auth", "pid": os.getpid()},
            directory=config.options["coord_dir"],
        )
        spawned: list[Any] = []
        monkeypatch.setattr(
            cloudflare,
            "_spawn_process",
            lambda argv: spawned.append(argv) or FakeProcess(),
        )
        try:
            provider = _provider(config)
            with pytest.raises(ConnectivityConflictError, match="already held"):
                provider.start(host="127.0.0.1", port=9000)
            assert spawned == []
        finally:
            holder.release()

    def test_fallback_to_quick_when_configured(self, tmp_path, monkeypatch):
        base = self._config(tmp_path)
        holder = TunnelLease.acquire(
            keys=["cf_auth:host:tools.example.com"],
            owner={"provider": "cloudflare_auth", "pid": os.getpid()},
            directory=base.options["coord_dir"],
        )
        commands: list[list[str]] = []

        def fake_spawn(argv):
            commands.append(argv)
            return FakeProcess(["https://fallback.trycloudflare.com"], exit_code=None)

        monkeypatch.setattr(cloudflare, "_spawn_process", fake_spawn)
        config = ConnectivityConfig(
            provider="cloudflare_auth",
            options=base.options,
            fallback=True,
        )
        statuses: list[str] = []
        provider = _provider(config, on_status=statuses.append)
        try:
            exposure = start_provider(
                provider,
                config=config,
                host="127.0.0.1",
                port=9000,
            )
            assert exposure.provider == "cloudflare_quick"
            assert exposure.origin == "https://fallback.trycloudflare.com"
            assert commands[0][1:3] == ["tunnel", "--url"]
            assert any("falling back" in message for message in statuses)
        finally:
            holder.release()

    def test_auth_with_proxy_releases_lease(self, tmp_path, monkeypatch):
        process = FakeProcess(["Registered tunnel connection"], exit_code=None)
        seen: dict[str, Any] = {}

        def fake_spawn(argv, *, env=None):
            seen["argv"] = argv
            seen["env"] = env
            return process

        monkeypatch.setattr(cloudflare, "_spawn_process", fake_spawn)
        config = self._config(tmp_path, proxy="http://127.0.0.1:3128")
        provider = _provider(config)
        exposure = provider.start(host="127.0.0.1", port=9000)
        assert seen["env"]["TUNNEL_TOKEN"] == config.options["token"]
        assert "HTTPS_PROXY" not in seen["env"]
        argv = seen["argv"]
        assert argv[argv.index("--protocol") + 1] == "http2"
        assert argv.count("--edge") == 4
        assert "--no-prechecks" in argv
        lease_dir = Path(config.options["coord_dir"])
        assert len(list(lease_dir.glob("*.json"))) == 2
        exposure.stop()
        assert process.terminated is True
        assert list(lease_dir.glob("*.json")) == []


class TestReverseTunnel:
    """reverse_tunnel relays an existing inbound tunnel to the gateway."""

    def _config(self, listen_port: int, **extra):
        options = {
            "listen_host": "127.0.0.1",
            "listen_port": listen_port,
            "public_origin": "https://tools.example.com",
        }
        options.update(extra)
        return ConnectivityConfig("reverse_tunnel", options)

    @staticmethod
    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            return int(probe.getsockname()[1])

    @staticmethod
    def _echo_server():
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 0))
        server.listen(5)
        port = int(server.getsockname()[1])
        stopped = threading.Event()

        def handle(conn: socket.socket) -> None:
            with conn:
                while True:
                    data = conn.recv(4096)
                    if not data:
                        return
                    conn.sendall(data)

        def loop() -> None:
            server.settimeout(0.2)
            while not stopped.is_set():
                try:
                    conn, _ = server.accept()
                except TimeoutError:
                    continue
                except OSError:
                    return
                threading.Thread(target=handle, args=(conn,), daemon=True).start()

        threading.Thread(target=loop, daemon=True).start()
        return port, server, stopped

    def test_validation(self):
        with pytest.raises(ValueError, match="requires listen_port"):
            create_provider(
                ConnectivityConfig(
                    "reverse_tunnel", {"public_origin": "https://tools.example.com"}
                )
            )
        with pytest.raises(ValueError, match="requires public_origin"):
            create_provider(ConnectivityConfig("reverse_tunnel", {"listen_port": 9000}))
        with pytest.raises(ValueError, match="without path"):
            create_provider(
                ConnectivityConfig(
                    "reverse_tunnel",
                    {"listen_port": 9000, "public_origin": "https://x.test/base"},
                )
            )
        with pytest.raises(ValueError, match="integer"):
            create_provider(
                ConnectivityConfig(
                    "reverse_tunnel",
                    {
                        "listen_port": "9000",
                        "public_origin": "https://x.test",
                    },
                )
            )

    def test_origin_rejects_credentials_and_invalid_port(self):
        for origin in ("https://user:pass@x.test", "https://x.test:99999"):
            with pytest.raises(ValueError):
                create_provider(
                    ConnectivityConfig(
                        "reverse_tunnel",
                        {"listen_port": 9000, "public_origin": origin},
                    )
                )

    def test_public_origin_is_static(self):
        config = self._config(9000)
        provider = _provider(config)
        assert provider.public_origin == "https://tools.example.com"
        assert connectivity_public_url(config) == "https://tools.example.com/v1"

    def test_relays_traffic_and_stops(self):
        echo_port, echo_server, echo_stopped = self._echo_server()
        listen_port = self._free_port()
        provider = _provider(self._config(listen_port))
        exposure = provider.start(host="0.0.0.0", port=echo_port)
        try:
            assert exposure.provider == "reverse_tunnel"
            assert exposure.origin == "https://tools.example.com"
            assert exposure.alive() is True
            with socket.create_connection(
                ("127.0.0.1", listen_port), timeout=2
            ) as conn:
                conn.sendall(b"hello through tunnel")
                assert conn.recv(4096) == b"hello through tunnel"
        finally:
            exposure.stop()
            exposure.stop()
            echo_stopped.set()
            echo_server.close()
        assert exposure.alive() is False
        with pytest.raises(OSError):
            socket.create_connection(("127.0.0.1", listen_port), timeout=0.5)

    def test_listen_port_must_differ_from_gateway_port(self):
        provider = _provider(self._config(9000))
        with pytest.raises(ValueError, match="must differ"):
            provider.start(host="127.0.0.1", port=9000)

    def test_bind_conflict_is_reported(self):
        occupied = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        occupied.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        port = int(occupied.getsockname()[1])
        try:
            provider = _provider(self._config(port))
            with pytest.raises(ConnectivityError, match="could not bind"):
                provider.start(host="127.0.0.1", port=self._free_port())
        finally:
            occupied.close()

    def test_parse_reverse_listen_handles_ipv6_and_rejects_bad_values(self):
        assert parse_reverse_listen("127.0.0.1:9000") == ("127.0.0.1", 9000)
        assert parse_reverse_listen("[::1]:9000") == ("::1", 9000)
        for value in ("", "9000", "127.0.0.1:0", "127.0.0.1:70000", ":9000"):
            with pytest.raises(ValueError):
                parse_reverse_listen(value)


class TestTunnelLease:
    """Lease files protect fixed tunnels from concurrent owners."""

    def test_stale_lease_is_reclaimed(self, tmp_path, monkeypatch):
        directory = tmp_path / "leases"
        holder = TunnelLease.acquire(
            keys=["cf_auth:host:example.com"],
            owner={"provider": "cloudflare_auth", "pid": os.getpid()},
            directory=directory,
        )
        record_path = next(directory.glob("*.json"))
        old_token = json.loads(record_path.read_text(encoding="utf-8"))["token"]
        monkeypatch.setattr(lease, "_pid_is_alive", lambda pid: False)

        replacement = TunnelLease.acquire(
            keys=["cf_auth:host:example.com"],
            owner={"provider": "cloudflare_auth", "pid": os.getpid()},
            directory=directory,
        )
        new_token = json.loads(record_path.read_text(encoding="utf-8"))["token"]
        assert new_token != old_token
        assert replacement.keys == ("cf_auth:host:example.com",)

        replacement.release()
        assert list(directory.glob("*.json")) == []
        holder.release()

    def test_empty_keys_is_a_noop(self, tmp_path):
        lease = TunnelLease.acquire(keys=[], directory=tmp_path)
        assert lease.keys == ()
        lease.release()

    def test_concurrent_acquire_grants_one_owner(self, tmp_path):
        barrier = threading.Barrier(2)
        results: list[tuple[str, TunnelLease | None]] = []
        guard = threading.Lock()

        def worker() -> None:
            barrier.wait()
            try:
                lease = TunnelLease.acquire(
                    keys=["cf_auth:host:race.example.com"],
                    owner={"provider": "cloudflare_auth", "pid": os.getpid()},
                    directory=tmp_path,
                )
            except ConnectivityConflictError:
                with guard:
                    results.append(("conflict", None))
            else:
                with guard:
                    results.append(("ok", lease))

        threads = [threading.Thread(target=worker) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
        assert sorted(kind for kind, _ in results) == ["conflict", "ok"]
        for kind, lease_obj in results:
            if kind == "ok" and lease_obj is not None:
                lease_obj.release()

    def test_live_owner_conflicts(self, tmp_path):
        first = TunnelLease.acquire(
            keys=["cf_auth:host:example.com"],
            owner={"provider": "cloudflare_auth", "pid": os.getpid()},
            directory=tmp_path,
        )
        try:
            with pytest.raises(ConnectivityConflictError, match="already held"):
                TunnelLease.acquire(
                    keys=["cf_auth:host:example.com"],
                    owner={"provider": "cloudflare_auth", "pid": os.getpid()},
                    directory=tmp_path,
                )
        finally:
            first.release()


class TestGatewayConnectivity:
    """Gateway wiring: config parsing, validation and lifecycle."""

    @staticmethod
    def _config(**overrides: Any):
        from llm_rosetta_gateway.config import GatewayConfig

        raw: dict[str, Any] = {
            "providers": {},
            "models": {},
            "server": {
                "admin_password": STRONG_PASSWORD,
                "open_on_no_keys": False,
            },
        }
        raw.update(overrides)
        return GatewayConfig(raw)

    def test_config_section_parses_into_gateway_config(self):
        config = self._config(
            connectivity={"provider": "cloudflare_quick", "options": {}}
        )
        assert config.connectivity is not None
        assert config.connectivity.provider == "cloudflare_quick"

    def test_absent_section_leaves_connectivity_disabled(self):
        assert self._config().connectivity is None

    def test_exposure_is_allowed_with_strong_password(self, tmp_path):
        from llm_rosetta_gateway.app.factory import _connectivity_refusal

        config = self._config(
            connectivity={
                "provider": "cloudflare_quick",
                "options": {"binary": _binary(tmp_path)},
            }
        )

        class _App:
            auth_state = None

        assert _connectivity_refusal(config, _App(), None, 8765) is None

    def test_socket_listener_is_rejected(self, tmp_path):
        from llm_rosetta_gateway.app.factory import _connectivity_refusal

        config = self._config(
            connectivity={
                "provider": "cloudflare_quick",
                "options": {"binary": _binary(tmp_path)},
            }
        )
        refusal = _connectivity_refusal(config, object(), "/tmp/x.sock", 8765)
        assert refusal is not None and "Unix domain socket" in refusal

    def test_port_zero_is_rejected(self, tmp_path):
        from llm_rosetta_gateway.app.factory import _connectivity_refusal

        config = self._config(
            connectivity={
                "provider": "cloudflare_quick",
                "options": {"binary": _binary(tmp_path)},
            }
        )
        refusal = _connectivity_refusal(config, object(), None, 0)
        assert refusal is not None and "fixed TCP port" in refusal

    @pytest.mark.parametrize(
        "password",
        [None, "", "secret", "Ab1!short", "str0ng-passw0rd!", "STR0NG-PASSW0RD!"],
    )
    def test_requires_strong_admin_password(self, tmp_path, password):
        from llm_rosetta_gateway.app.factory import _connectivity_refusal

        config = self._config(
            server={"open_on_no_keys": False, "admin_password": password},
            connectivity={
                "provider": "cloudflare_quick",
                "options": {"binary": _binary(tmp_path)},
            },
        )
        refusal = _connectivity_refusal(config, object(), None, 8765)
        assert refusal is not None and "strong" in refusal

    def test_requires_api_authentication_when_open_on_no_keys(self, tmp_path):
        from llm_rosetta_gateway.app.factory import _connectivity_refusal

        class _App:
            class auth_state:
                @staticmethod
                def _has_keys():
                    return False

        config = self._config(
            server={
                "admin_password": STRONG_PASSWORD,
                "open_on_no_keys": True,
            },
            connectivity={
                "provider": "cloudflare_quick",
                "options": {"binary": _binary(tmp_path)},
            },
        )
        refusal = _connectivity_refusal(config, _App(), None, 8765)
        assert refusal is not None and "API authentication" in refusal


class TestConnectivityCLI:
    """The serve parser accepts the exposure flags."""

    def test_parser_accepts_exposure_flags(self):
        from llm_rosetta_gateway.cli import _serve_parser

        args = _serve_parser().parse_args(
            [
                "--connectivity",
                "cloudflare_auth",
                "--cf-token-file",
                "token.txt",
                "--cf-hostname",
                "llm.example.com",
                "--cloudflared-bin",
                "/usr/bin/cloudflared",
                "--cf-timeout",
                "12.5",
                "--connectivity-fallback",
            ]
        )
        assert args.connectivity == "cloudflare_auth"
        assert args.cf_token_file == "token.txt"
        assert args.cf_hostname == "llm.example.com"
        assert args.cloudflared_bin == "/usr/bin/cloudflared"
        assert args.cf_timeout == 12.5
        assert args.connectivity_fallback is True

    def test_parser_accepts_jump_flags(self):
        from llm_rosetta_gateway.cli import _serve_parser

        args = _serve_parser().parse_args(
            [
                "--connectivity",
                "cloudflare_quick",
                "--cf-ssh-jump",
                "user@jump.example.com",
                "--cf-ssh-port",
                "2222",
                "--cf-ssh-key",
                "/tmp/key",
                "--cf-ssh-timeout",
                "5.5",
            ]
        )
        assert args.cf_ssh_jump == "user@jump.example.com"
        assert args.cf_ssh_port == 2222
        assert args.cf_ssh_key == "/tmp/key"
        assert args.cf_ssh_timeout == 5.5


def test_run_gateway_starts_and_stops_exposure(monkeypatch):
    import asyncio

    from llm_rosetta_gateway.app import factory

    events: list[tuple[Any, ...]] = []

    class _LifecycleProvider(ConnectivityProvider):
        name = "test_lifecycle"

        def validate(self) -> None:
            return

        def start(self, *, host: str, port: int, scheme: str = "http") -> Exposure:
            events.append(("start", host, port, scheme))
            return Exposure(
                self.name, "https://llm.example.com", lambda: events.append(("stop",))
            )

    class _Deferred:
        def __init__(self, config: Any, app: Any) -> None:
            pass

        async def start(self) -> None:
            return

        async def shutdown(self) -> None:
            return

    monkeypatch.setattr(
        "llm_rosetta_gateway.maintenance.startup.DeferredStartup", _Deferred
    )
    register_provider(_LifecycleProvider)

    class _Config:
        def __init__(self) -> None:
            self.providers: dict[str, Any] = {}
            self.provider_validation_result = None
            self.connectivity: Any = ConnectivityConfig("test_lifecycle")
            self.admin_password: str | None = STRONG_PASSWORD
            self.open_on_no_keys = False

    class _App:
        def __init__(self) -> None:
            self.gateway_config = _Config()
            self.auth_state = None
            self.transport = None
            self.metadata_store = None

        async def _serve(self, host, port, *, socket=None, ssl_context=None):
            events.append(("serve", host, port))

    try:
        asyncio.run(
            factory.run_gateway(_App(), "127.0.0.1", 8765)  # ty: ignore[invalid-argument-type]
        )
    finally:
        unregister_provider("test_lifecycle")

    assert events == [
        ("start", "127.0.0.1", 8765, "http"),
        ("serve", "127.0.0.1", 8765),
        ("stop",),
    ]


class TestPasswordPolicy:
    """Strong-password admission policy for exposure."""

    def test_strong_passwords_pass(self):
        from llm_rosetta_gateway.connectivity import password_strength_error

        assert password_strength_error(STRONG_PASSWORD) is None
        assert password_strength_error(STRONG_PASSWORD) is None

    @pytest.mark.parametrize(
        ("password", "word"),
        [
            (None, "admin_password"),
            ("", "admin_password"),
            ("Short1!", "12 characters"),
            ("alllowercase1!", "uppercase"),
            ("ALLUPPERCASE1!", "lowercase"),
            ("NoDigitsHere!!", "digit"),
            ("NoSymbolsHere12", "symbol"),
        ],
    )
    def test_weak_passwords_are_refused(self, password, word):
        from llm_rosetta_gateway.connectivity import password_strength_error

        error = password_strength_error(password)
        assert error is not None
        assert word in error


class TestConnectivityManager:
    """The runtime manager drives start, stop and failure status."""

    def test_start_stop_and_failure_states(self):
        from llm_rosetta_gateway.connectivity import ConnectivityManager

        events: list[tuple[Any, ...]] = []

        class _Provider(ConnectivityProvider):
            name = "test_manager"

            def validate(self) -> None:
                return

            def start(self, *, host: str, port: int, scheme: str = "http") -> Exposure:
                events.append(("start", host, port, scheme))
                return Exposure(
                    self.name,
                    "https://mgr.example.com",
                    lambda: events.append(("stop",)),
                )

        register_provider(_Provider)
        try:
            manager = ConnectivityManager("127.0.0.1", 8765, scheme="https")
            assert manager.status()["status"] == "disabled"
            status = manager.start(ConnectivityConfig("test_manager"))
            assert status == {
                "provider": "test_manager",
                "status": "active",
                "origin": "https://mgr.example.com",
                "error": None,
            }
            stopped = manager.stop()
            assert stopped["status"] == "stopped"
            assert stopped["origin"] is None
            assert events == [
                ("start", "127.0.0.1", 8765, "https"),
                ("stop",),
            ]
        finally:
            unregister_provider("test_manager")

    def test_failed_start_reports_failed_state(self):
        from llm_rosetta_gateway.connectivity import ConnectivityManager

        manager = ConnectivityManager("127.0.0.1", 8765)
        with pytest.raises(ValueError, match="unknown connectivity provider"):
            manager.start(ConnectivityConfig("does-not-exist"))
        status = manager.status()
        assert status["status"] == "failed"
        assert status["origin"] is None
        assert "unknown connectivity provider" in status["error"]

    def test_dead_exposure_is_stopped_on_status_read(self):
        from llm_rosetta_gateway.connectivity import ConnectivityManager

        events: list[str] = []

        class _DeadProvider(ConnectivityProvider):
            name = "test_dead_manager"

            def validate(self) -> None:
                return

            def start(self, *, host: str, port: int, scheme: str = "http") -> Exposure:
                return Exposure(
                    self.name,
                    "https://dead.example.com",
                    lambda: events.append("stop"),
                    is_alive=lambda: False,
                    exit_reason="process exited",
                )

        register_provider(_DeadProvider)
        try:
            manager = ConnectivityManager("127.0.0.1", 8765)
            manager.start(ConnectivityConfig("test_dead_manager"))
            status = manager.status()
            assert status["status"] == "failed"
            assert status["origin"] is None
            assert status["error"] == "process exited"
            assert events == ["stop"]
        finally:
            unregister_provider("test_dead_manager")


class TestCloudflaredInstallCLI:
    """The connectivity verb and the serve auto-install flag."""

    def test_connectivity_main_prints_json(self, monkeypatch, capsys):
        import llm_rosetta_gateway.connectivity as connectivity_pkg
        from llm_rosetta_gateway.cli import connectivity_main

        calls: list[dict[str, Any]] = []

        def fake_install(**kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            return {
                "status": "current",
                "path": "/tools/bin/cloudflared",
                "version": "2026.12.2",
                "previous_version": "2026.12.2",
                "sha256": "a" * 64,
                "size": 10,
            }

        monkeypatch.setattr(connectivity_pkg, "install_cloudflared", fake_install)
        code = connectivity_main(["install-cloudflared", "--json"])
        assert code == 0
        assert json.loads(capsys.readouterr().out)["status"] == "current"
        assert calls == [{"proxy": None, "force": False}]

    def test_connectivity_main_reports_errors(self, monkeypatch, capsys):
        import llm_rosetta_gateway.connectivity as connectivity_pkg
        from llm_rosetta_gateway.cli import connectivity_main

        def broken(**kwargs: Any) -> dict[str, Any]:
            raise ValueError("no cloudflared release is available for this platform")

        monkeypatch.setattr(connectivity_pkg, "install_cloudflared", broken)
        assert connectivity_main(["install-cloudflared"]) == 1
        assert "no cloudflared release" in capsys.readouterr().err

    def test_serve_parser_accepts_auto_install_flag(self):
        from llm_rosetta_gateway.cli import _serve_parser

        args = _serve_parser().parse_args(["--connectivity", "cloudflare_quick"])
        assert args.cf_auto_install is False
        args = _serve_parser().parse_args(["--cf-auto-install"])
        assert args.cf_auto_install is True

    def test_auto_install_only_for_a_missing_cloudflare_binary(self, monkeypatch):
        import llm_rosetta_gateway.connectivity as connectivity_pkg
        from llm_rosetta_gateway.connectivity import binary
        from llm_rosetta_gateway.cli import _auto_install_cloudflared

        calls: list[dict[str, Any]] = []

        def missing(configured: Any = None) -> str:
            raise FileNotFoundError("cloudflared not found")

        def fake_install(**kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            return {
                "status": "installed",
                "path": "/tools/bin/cloudflared",
                "version": "2026.12.2",
                "previous_version": None,
                "sha256": "a" * 64,
                "size": 10,
            }

        monkeypatch.setattr(binary, "resolve_cloudflared", missing)
        monkeypatch.setattr(connectivity_pkg, "install_cloudflared", fake_install)

        quick = SimpleNamespace(
            connectivity=ConnectivityConfig("cloudflare_quick"),
            proxy="http://proxy.test:3128",
        )
        _auto_install_cloudflared(quick)
        assert calls == [{"proxy": "http://proxy.test:3128"}]

        calls.clear()
        reverse = SimpleNamespace(
            connectivity=ConnectivityConfig("reverse_tunnel"),
            proxy=None,
        )
        _auto_install_cloudflared(reverse)
        assert calls == []

        monkeypatch.setattr(binary, "resolve_cloudflared", lambda configured=None: "/x")
        _auto_install_cloudflared(quick)
        assert calls == []
