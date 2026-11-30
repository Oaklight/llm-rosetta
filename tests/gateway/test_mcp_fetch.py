"""Fetching ``tools/list`` from a client-supplied MCP URL (#1862).

The gateway connects to an address a client chose, so the fetch is held to the
operator's policy: public addresses only, the connection pinned to the address
that was checked, no redirect, no proxy, and a credential that appears nowhere
but the request it authorizes.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import pytest

from llm_rosetta_gateway.transport.mcp_fetch import (
    FetchPolicy,
    TOO_LARGE,
    FetchRefused,
    call_tool,
    check_url,
    fetch_tools,
    is_public_address,
    parse_address,
)

TOKEN = "fake-bearer-for-the-fetch-test"


class _Resolver:
    """A resolver that answers from a table and counts its lookups."""

    def __init__(self, mapping: dict[str, list[str]]) -> None:
        self.mapping = mapping
        self.calls: list[str] = []

    async def __call__(self, host: str, port: int) -> list[str]:
        self.calls.append(host)
        if host not in self.mapping:
            raise OSError("no such host")
        return list(self.mapping[host])


def _resolver(mapping: dict[str, list[str]]) -> _Resolver:
    return _Resolver(mapping)


# ---------------------------------------------------------------- addresses


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "10.1.2.3",
        "172.16.0.9",
        "192.168.1.1",
        "169.254.169.254",
        "100.64.0.1",
        "0.0.0.0",
        "224.0.0.1",
        "::1",
        "fe80::1",
        "fc00::1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
        "::ffff:169.254.169.254",
        "64:ff9b::7f00:1",
        "fe80::1%eth0",
    ],
)
def test_a_non_public_address_is_not_public(address: str) -> None:
    assert not is_public_address(parse_address(address))


@pytest.mark.parametrize("address", ["8.8.8.8", "1.1.1.1", "2606:4700:4700::1111"])
def test_a_public_address_is_public(address: str) -> None:
    assert is_public_address(parse_address(address))


# ---------------------------------------------------------------- the check


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "host,resolved",
    [
        # Every spelling of 127.0.0.1 reaches the same check, on the result.
        ("2130706433", ["127.0.0.1"]),
        ("0x7f000001", ["127.0.0.1"]),
        ("0177.0.0.1", ["127.0.0.1"]),
        ("127.1", ["127.0.0.1"]),
        ("localhost", ["127.0.0.1", "::1"]),
        ("metadata.internal", ["169.254.169.254"]),
        ("mapped.example", ["::ffff:127.0.0.1"]),
        ("zone.example", ["fe80::1%eth0"]),
        # One public and one private record: the whole fetch is refused.
        ("mixed.example", ["93.184.216.34", "10.0.0.5"]),
        ("mixed6.example", ["2606:4700:4700::1111", "::1"]),
    ],
)
async def test_a_host_that_resolves_to_a_non_public_address_is_refused(
    host: str, resolved: list[str]
) -> None:
    with pytest.raises(FetchRefused) as info:
        await check_url(
            f"https://{host}/mcp", FetchPolicy(), resolver=_resolver({host: resolved})
        )
    assert host in str(info.value)


@pytest.mark.asyncio
async def test_a_zone_id_in_the_url_is_refused_before_resolving() -> None:
    resolver = _resolver({})
    with pytest.raises(FetchRefused):
        await check_url(
            "https://[fe80::1%25eth0]/mcp", FetchPolicy(), resolver=resolver
        )
    assert resolver.calls == []


@pytest.mark.asyncio
async def test_the_real_resolver_refuses_the_numeric_spellings() -> None:
    """No injected resolver: the system's own reading of ``0x7f000001``."""
    for host in ("localhost", "127.1", "0x7f000001", "2130706433", "0177.0.0.1"):
        with pytest.raises(FetchRefused):
            await check_url(f"https://{host}/mcp", FetchPolicy())


@pytest.mark.asyncio
async def test_a_public_host_is_checked_once_and_its_addresses_returned() -> None:
    resolver = _resolver({"mcp.example": ["93.184.216.34", "2606:4700:4700::1111"]})
    target = await check_url(
        "https://mcp.example/mcp", FetchPolicy(), resolver=resolver
    )
    assert target.addresses == ("93.184.216.34", "2606:4700:4700::1111")
    assert resolver.calls == ["mcp.example"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "ftp://mcp.example/mcp",
        "https:///mcp",
        "https://user:pw@mcp.example/mcp",
        "https://mcp.example:notaport/mcp",
        "mcp.example/mcp",
    ],
)
async def test_a_malformed_url_is_refused(url: str) -> None:
    with pytest.raises(FetchRefused):
        await check_url(
            url, FetchPolicy(), resolver=_resolver({"mcp.example": ["8.8.8.8"]})
        )


@pytest.mark.asyncio
async def test_plain_http_to_a_public_host_is_refused() -> None:
    with pytest.raises(FetchRefused, match="https"):
        await check_url(
            "http://mcp.example/mcp",
            FetchPolicy(),
            resolver=_resolver({"mcp.example": ["8.8.8.8"]}),
        )


@pytest.mark.asyncio
async def test_a_dns_lookup_that_hangs_is_bounded() -> None:
    async def hang(host: str, port: int) -> list[str]:
        await asyncio.sleep(30)
        return ["8.8.8.8"]

    with pytest.raises(FetchRefused, match="timed out"):
        await check_url(
            "https://mcp.example/mcp", FetchPolicy(dns_timeout=0.05), resolver=hang
        )


# ---------------------------------------------------------------- allowlist


class TestAllowlist:
    def test_parse(self) -> None:
        policy = FetchPolicy.from_config(
            {"fetch": {"allow_hosts": ["MCP.Internal.", "10.0.0.0/8", "fd00::/8"]}}
        )
        assert policy.allow_names == frozenset({"mcp.internal"})
        assert len(policy.allow_networks) == 2

    @pytest.mark.parametrize(
        "raw",
        [
            {"fetch": {"allow_hosts": "a"}},
            {"fetch": {"allow_hosts": [1]}},
            {"fetch": {"allow_hosts": ["http://x"]}},
            {"fetch": {"allow_hosts": [""]}},
            {"fetch": {"other": 1}},
            {"other": 1},
            [],
        ],
    )
    def test_a_malformed_section_fails_the_load(self, raw: Any) -> None:
        with pytest.raises(ValueError):
            FetchPolicy.from_config(raw)

    def test_the_default_is_empty(self) -> None:
        for raw in (None, {}, {"fetch": {}}):
            policy = FetchPolicy.from_config(raw)
            assert not policy.allow_names and not policy.allow_networks

    @pytest.mark.asyncio
    async def test_a_listed_name_may_resolve_inside(self) -> None:
        policy = FetchPolicy.from_config({"fetch": {"allow_hosts": ["mcp.internal"]}})
        target = await check_url(
            "http://mcp.internal/mcp",
            policy,
            resolver=_resolver({"mcp.internal": ["10.0.0.7"]}),
        )
        assert target.addresses == ("10.0.0.7",)

    @pytest.mark.asyncio
    async def test_a_listed_network_allows_only_addresses_inside_it(self) -> None:
        policy = FetchPolicy.from_config({"fetch": {"allow_hosts": ["10.0.0.0/8"]}})
        resolver = _resolver(
            {
                "a.example": ["10.1.1.1"],
                "b.example": ["192.168.0.1"],
                "c.example": ["10.1.1.1", "192.168.0.1"],
            }
        )
        await check_url("https://a.example/mcp", policy, resolver=resolver)
        for host in ("b.example", "c.example"):
            with pytest.raises(FetchRefused):
                await check_url(f"https://{host}/mcp", policy, resolver=resolver)

    @pytest.mark.asyncio
    async def test_an_unlisted_name_stays_refused_beside_a_listed_one(self) -> None:
        policy = FetchPolicy.from_config({"fetch": {"allow_hosts": ["mcp.internal"]}})
        with pytest.raises(FetchRefused):
            await check_url(
                "https://other.internal/mcp",
                policy,
                resolver=_resolver({"other.internal": ["10.0.0.7"]}),
            )


# ---------------------------------------------------------------- a real server


class _Server:
    """A loopback MCP server speaking just enough JSON-RPC to list tools."""

    def __init__(self, mode: str = "ok", ttl_ms: int | None = None) -> None:
        self.mode = mode
        self.ttl_ms = ttl_ms
        self.requests: list[dict[str, str]] = []
        self.calls: list[dict[str, Any]] = []
        self.port = 0
        self._server: asyncio.AbstractServer | None = None

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            lines = head.decode().split("\r\n")
            headers = {
                k.lower(): v.strip()
                for k, v in (line.split(":", 1) for line in lines[1:] if ":" in line)
            }
            body = await reader.readexactly(int(headers.get("content-length", "0")))
            self.requests.append(headers)
            if self.mode == "redirect":
                writer.write(
                    b"HTTP/1.1 302 Found\r\nLocation: http://169.254.169.254/secret-path\r\n"
                    b"Content-Length: 0\r\n\r\n"
                )
            elif self.mode == "echo":
                text = json.dumps({"you_sent": headers}).encode()
                writer.write(
                    b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: %d\r\n\r\n"
                    % len(text)
                    + text
                )
            else:
                writer.write(self._answer(json.loads(body) if body else {}))
            await writer.drain()
        finally:
            writer.close()

    def _answer(self, message: dict[str, Any]) -> bytes:
        method = message.get("method")
        if "id" not in message:
            return b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n\r\n"
        if method == "initialize":
            result: dict[str, Any] = {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fake", "version": "1"},
            }
            reply: dict[str, Any] = {
                "jsonrpc": "2.0",
                "id": message["id"],
                "result": result,
            }
        elif method == "tools/list":
            result = {"tools": [{"name": "ask", "inputSchema": {"type": "object"}}]}
            if self.ttl_ms is not None:
                result["ttlMs"] = self.ttl_ms
            if self.mode == "big":
                result["tools"][0]["description"] = "x" * 5000
            reply = {"jsonrpc": "2.0", "id": message["id"], "result": result}
        elif method == "tools/call":
            params = message.get("params") or {}
            self.calls.append(
                {"name": params.get("name"), "arguments": params.get("arguments")}
            )
            result = {
                "content": [
                    {"type": "text", "text": f"called {params.get('name')}"},
                    {"type": "image", "data": "AAAA", "mimeType": "image/png"},
                ],
                "isError": self.mode == "toolerror",
            }
            reply = {"jsonrpc": "2.0", "id": message["id"], "result": result}
        else:
            reply = {
                "jsonrpc": "2.0",
                "id": message["id"],
                "error": {"code": -32601, "message": "no"},
            }
        payload = json.dumps(reply).encode()
        return (
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n"
            % len(payload)
            + payload
        )

    async def __aenter__(self) -> _Server:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc: object) -> None:
        assert self._server is not None
        self._server.close()
        await self._server.wait_closed()


@pytest.fixture
def local_policy() -> FetchPolicy:
    """The operator trusts the test host name and the loopback network."""
    return FetchPolicy.from_config(
        {"fetch": {"allow_hosts": ["mcp.test", "127.0.0.0/8"]}}
    )


@pytest.fixture(autouse=True)
def _no_proxy_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)


class TestFetch:
    async def test_the_connection_goes_to_the_address_that_was_checked(
        self, local_policy: FetchPolicy
    ) -> None:
        """``mcp.test`` resolves nowhere but the checked address: only a pin connects."""
        resolver = _resolver({"mcp.test": ["127.0.0.1"]})
        async with _Server() as server:
            listing = await fetch_tools(
                f"http://mcp.test:{server.port}/mcp",
                policy=local_policy,
                resolver=resolver,
            )
        assert [t.name for t in listing.tools] == ["ask"]
        assert resolver.calls == ["mcp.test"]
        assert all(r["host"] == f"mcp.test:{server.port}" for r in server.requests)

    async def test_the_next_address_is_tried_when_the_first_does_not_connect(
        self, local_policy: FetchPolicy
    ) -> None:
        async with _Server() as server:
            listing = await fetch_tools(
                f"http://mcp.test:{server.port}/mcp",
                policy=local_policy,
                # 127.0.0.2 has no listener on this port
                resolver=_resolver({"mcp.test": ["127.0.0.2", "127.0.0.1"]}),
            )
        assert [t.name for t in listing.tools] == ["ask"]

    async def test_it_fails_closed_when_no_address_connects(
        self, local_policy: FetchPolicy
    ) -> None:
        with pytest.raises(FetchRefused, match="could not connect") as info:
            await fetch_tools(
                "http://mcp.test:9/mcp",
                policy=local_policy,
                resolver=_resolver({"mcp.test": ["127.0.0.2", "127.0.0.3"]}),
            )
        assert "2 of 2" in str(info.value)
        assert "proxy" not in str(info.value)

    async def test_a_mandatory_egress_proxy_is_named_as_the_cause(
        self, local_policy: FetchPolicy, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy.corp.example:3128")
        with pytest.raises(FetchRefused, match="egress proxy") as info:
            await fetch_tools(
                "http://mcp.test:9/mcp",
                policy=local_policy,
                resolver=_resolver({"mcp.test": ["127.0.0.2"]}),
            )
        assert "proxy.corp.example" not in str(info.value)

    async def test_a_configured_proxy_is_not_used(
        self, local_policy: FetchPolicy, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
        monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:9")
        async with _Server() as server:
            listing = await fetch_tools(
                f"http://mcp.test:{server.port}/mcp",
                policy=local_policy,
                resolver=_resolver({"mcp.test": ["127.0.0.1"]}),
            )
        assert len(listing.tools) == 1

    async def test_a_redirect_is_refused_and_not_followed(
        self, local_policy: FetchPolicy
    ) -> None:
        async with _Server("redirect") as server:
            with pytest.raises(FetchRefused, match="redirect") as info:
                await fetch_tools(
                    f"http://mcp.test:{server.port}/mcp",
                    policy=local_policy,
                    resolver=_resolver({"mcp.test": ["127.0.0.1"]}),
                )
        assert "mcp.test" in str(info.value)
        assert "169.254" not in str(info.value)

    async def test_a_response_over_the_size_limit_is_refused(
        self, local_policy: FetchPolicy
    ) -> None:
        small = FetchPolicy(
            allow_names=local_policy.allow_names,
            allow_networks=local_policy.allow_networks,
            max_response_size=1000,
        )
        async with _Server("big") as server:
            with pytest.raises(FetchRefused) as info:
                await fetch_tools(
                    f"http://mcp.test:{server.port}/mcp",
                    policy=small,
                    resolver=_resolver({"mcp.test": ["127.0.0.1"]}),
                )
        assert info.value.category == TOO_LARGE

    @pytest.mark.parametrize(
        "ttl_ms,expected",
        [(None, 60.0), (5000, 5.0), (0, 0.0), (86_400_000, 300.0), (-5, 0.0)],
    )
    async def test_the_reuse_time_follows_the_hint_up_to_a_hard_bound(
        self, local_policy: FetchPolicy, ttl_ms: int | None, expected: float
    ) -> None:
        async with _Server(ttl_ms=ttl_ms) as server:
            listing = await fetch_tools(
                f"http://mcp.test:{server.port}/mcp",
                policy=local_policy,
                resolver=_resolver({"mcp.test": ["127.0.0.1"]}),
            )
        assert listing.ttl_s == expected


class TestCallTool:
    URL = "http://mcp.test:{port}/mcp"

    async def _call(self, server: _Server, policy: FetchPolicy, **kw: Any):
        return await call_tool(
            self.URL.format(port=server.port),
            kw.pop("name", "ask"),
            kw.pop("arguments", {"q": "x"}),
            policy=policy,
            resolver=_resolver({"mcp.test": ["127.0.0.1"]}),
            **kw,
        )

    async def test_the_call_reaches_the_server_on_the_checked_address(
        self, local_policy: FetchPolicy
    ) -> None:
        async with _Server() as server:
            result = await self._call(server, local_policy)
        assert [c["name"] for c in server.calls] == ["ask"]
        assert server.calls[0]["arguments"] == {"q": "x"}
        assert result.is_error is False
        assert result.content[0] == {"type": "text", "text": "called ask"}
        assert result.content[1]["type"] == "image"

    async def test_a_tool_level_error_is_a_result_not_a_refusal(
        self, local_policy: FetchPolicy
    ) -> None:
        async with _Server("toolerror") as server:
            result = await self._call(server, local_policy)
        assert result.is_error is True and result.content

    async def test_every_call_is_checked_against_the_policy(self) -> None:
        async with _Server() as server:
            with pytest.raises(FetchRefused) as info:
                await call_tool(
                    f"https://mcp.test:{server.port}/mcp",
                    "ask",
                    {},
                    policy=FetchPolicy(),
                    resolver=_resolver({"mcp.test": ["127.0.0.1"]}),
                )
        assert info.value.category == "blocked address"
        assert server.calls == [] and server.requests == []

    async def test_a_redirect_is_refused_and_the_credential_stays_out_of_the_error(
        self, local_policy: FetchPolicy
    ) -> None:
        async with _Server("redirect") as server:
            with pytest.raises(FetchRefused, match="redirect") as info:
                await call_tool(
                    self.URL.format(port=server.port),
                    "ask",
                    {"secret-argument": 1},
                    headers={"Authorization": f"Bearer {TOKEN}"},
                    policy=local_policy,
                    resolver=_resolver({"mcp.test": ["127.0.0.1"]}),
                )
        assert TOKEN not in str(info.value) and "secret-argument" not in str(info.value)

    async def test_nothing_connecting_is_a_refusal_with_a_category(
        self, local_policy: FetchPolicy
    ) -> None:
        with pytest.raises(FetchRefused, match="could not connect"):
            await call_tool(
                "http://mcp.test:9/mcp",
                "ask",
                {},
                policy=local_policy,
                resolver=_resolver({"mcp.test": ["127.0.0.2"]}),
            )

    async def test_the_credential_reaches_only_the_call(
        self, local_policy: FetchPolicy
    ) -> None:
        async with _Server() as server:
            await self._call(
                server, local_policy, headers={"Authorization": f"Bearer {TOKEN}"}
            )
        assert {r.get("authorization") for r in server.requests} == {f"Bearer {TOKEN}"}


class TestTheCredential:
    URL = "http://mcp.test:{port}/mcp"

    async def test_it_reaches_the_server_it_authorizes(
        self, local_policy: FetchPolicy
    ) -> None:
        async with _Server() as server:
            await fetch_tools(
                self.URL.format(port=server.port),
                headers={"Authorization": f"Bearer {TOKEN}"},
                policy=local_policy,
                resolver=_resolver({"mcp.test": ["127.0.0.1"]}),
            )
        assert {r.get("authorization") for r in server.requests} == {f"Bearer {TOKEN}"}

    @pytest.mark.parametrize("mode", ["redirect", "echo"])
    async def test_it_is_in_no_error_and_no_log(
        self,
        local_policy: FetchPolicy,
        caplog: pytest.LogCaptureFixture,
        mode: str,
    ) -> None:
        async with _Server(mode) as server:
            with caplog.at_level(logging.DEBUG):
                with pytest.raises(FetchRefused) as info:
                    await fetch_tools(
                        self.URL.format(port=server.port),
                        headers={"Authorization": f"Bearer {TOKEN}"},
                        policy=local_policy,
                        resolver=_resolver({"mcp.test": ["127.0.0.1"]}),
                    )
        assert TOKEN not in str(info.value) and TOKEN not in repr(info.value)
        assert TOKEN not in caplog.text

    async def test_it_is_not_in_the_error_when_nothing_connects(
        self, local_policy: FetchPolicy, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.DEBUG):
            with pytest.raises(FetchRefused) as info:
                await fetch_tools(
                    "http://mcp.test:9/mcp",
                    headers={"Authorization": f"Bearer {TOKEN}"},
                    policy=local_policy,
                    resolver=_resolver({"mcp.test": ["127.0.0.2"]}),
                )
        assert TOKEN not in str(info.value) and TOKEN not in caplog.text

    async def test_it_is_not_sent_to_a_refused_address(self) -> None:
        async with _Server() as server:
            with pytest.raises(FetchRefused):
                await fetch_tools(
                    f"https://mcp.test:{server.port}/mcp",
                    headers={"Authorization": f"Bearer {TOKEN}"},
                    policy=FetchPolicy(),
                    resolver=_resolver({"mcp.test": ["127.0.0.1"]}),
                )
        assert server.requests == []


# ---------------------------------------------------------------- the config key


def _raw(**top: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "providers": {
            "test": {
                "api_key": "sk-test",
                "base_url": "https://api.example.com",
                "type": "openai--chat_completions",
            }
        },
        "models": {"gpt-test": "test"},
        "server": {},
    }
    raw.update(top)
    return raw


class TestTheConfigKey:
    def test_it_is_read_from_the_gateway_top_level(self) -> None:
        from llm_rosetta_gateway.config import GatewayConfig

        cfg = GatewayConfig(
            _raw(mcp={"fetch": {"allow_hosts": ["mcp.internal", "10.0.0.0/8"]}})
        )
        assert cfg.mcp_fetch_policy.allow_names == frozenset({"mcp.internal"})
        assert len(cfg.mcp_fetch_policy.allow_networks) == 1

    def test_it_defaults_to_nothing_allowed(self) -> None:
        from llm_rosetta_gateway.config import GatewayConfig

        policy = GatewayConfig(_raw()).mcp_fetch_policy
        assert not policy.allow_names and not policy.allow_networks

    def test_a_malformed_section_fails_the_load(self) -> None:
        from llm_rosetta_gateway.config import GatewayConfig

        with pytest.raises(ValueError, match="mcp"):
            GatewayConfig(_raw(mcp={"fetch": {"allow_hosts": "10.0.0.0/8"}}))

    def test_a_provider_entry_cannot_set_it(self) -> None:
        """Only the top-level key is read; a provider's own copy is ignored."""
        from llm_rosetta_gateway.config import GatewayConfig

        raw = _raw()
        raw["providers"]["test"]["mcp"] = {"fetch": {"allow_hosts": ["10.0.0.0/8"]}}
        policy = GatewayConfig(raw).mcp_fetch_policy
        assert not policy.allow_networks


class TestTheExecConfigKey:
    def test_it_defaults_to_the_documented_bounds(self) -> None:
        from llm_rosetta_gateway.config import GatewayConfig

        policy = GatewayConfig(_raw()).mcp_exec_policy
        assert (policy.max_steps, policy.max_calls, policy.concurrency) == (8, 16, 4)
        assert (
            policy.result_bytes == 64 * 1024 and policy.total_result_bytes == 256 * 1024
        )
        assert policy.call_time_s == 30.0 and policy.total_time_s == 120.0

    def test_it_is_read_from_the_gateway_top_level(self) -> None:
        from llm_rosetta_gateway.config import GatewayConfig

        cfg = GatewayConfig(
            _raw(mcp={"exec": {"max_steps": 3, "total_time_s": 10, "max_calls": 5}})
        )
        assert cfg.mcp_exec_policy.max_steps == 3
        assert cfg.mcp_exec_policy.total_time_s == 10.0
        assert cfg.mcp_exec_policy.max_calls == 5
        # fetch and exec sit in one section and do not disturb each other
        assert not cfg.mcp_fetch_policy.allow_names

    @pytest.mark.parametrize(
        "section",
        [
            {"exec": []},
            {"exec": {"nope": 1}},
            {"exec": {"max_steps": 0}},
            {"exec": {"max_steps": -1}},
            {"exec": {"max_calls": "many"}},
            {"exec": {"max_steps": True}},
        ],
    )
    def test_a_malformed_section_fails_the_load(self, section: Any) -> None:
        from llm_rosetta_gateway.config import GatewayConfig

        with pytest.raises(ValueError, match="mcp"):
            GatewayConfig(_raw(mcp=section))

    def test_a_provider_entry_cannot_set_it(self) -> None:
        from llm_rosetta_gateway.config import GatewayConfig

        raw = _raw()
        raw["providers"]["test"]["mcp"] = {"exec": {"max_steps": 99}}
        assert GatewayConfig(raw).mcp_exec_policy.max_steps == 8
