"""Fetching ``tools/list`` from an MCP server a client named.

A request can declare an MCP server by URL.  The gateway then connects to an
address the client chose, which is a request forgery primitive: ``http://169.254.169.254/``
or ``https://localhost:6379`` would make the gateway read its own network.
This module is the one door for such a fetch, and it refuses what the policy
does not allow.

Decision (#1862, record 7271795156): the gateway fetches only from public
addresses, because the URL is the client's and a fetch from the gateway's own
network is a request forgery.  The same policy governs every call the gateway
makes to a client-named MCP server, including the executor's.  The rules:

* **Public addresses only.**  The host is resolved once, and every address it
  resolves to must be public (:func:`is_public_address`): not loopback,
  private, link-local, carrier-grade NAT, reserved, multicast or unspecified,
  after an IPv4-mapped or NAT64 address is read as the IPv4 address inside it.
  A name with one public and one private record is refused as a whole.  Every
  spelling of an address (decimal, hex, octal, a zone id) goes through the same
  resolution and the same check, because the check is on the result, never on
  the text.
* **The connection goes to the address that was checked.**  The checked
  address is handed to the HTTP client as ``resolve_to``, so the client does
  not resolve the name a second time: a DNS answer that changes between the
  check and the connect (rebinding) has no effect.  Host, SNI and certificate
  verification still use the URL's name.  A name with several public addresses
  is tried in order, each pinned; the fetch fails closed when none connects.
* **No redirect is followed.**  A ``3xx`` is refused and reported with the
  host and the status only.
* **An operator allowlist, nothing else.**  ``mcp.fetch.allow_hosts`` names
  hosts or networks exempt from the public-address rule.  It is read from the
  gateway config only, never from a request, a provider entry or a tool
  declaration.
* **No proxy.**  A pinned address cannot go through a proxy (the proxy
  resolves the name), so a client-supplied URL is fetched directly and never
  through ``HTTP_PROXY``.  A deployment whose only route out is a mandatory
  egress proxy therefore fails closed for these URLs; the failure names that
  cause.
* **Bounded.**  The DNS lookup, the connection, the whole fetch, the response
  size and the number of pages each have a limit.

A credential is passed in ``headers`` and used for this fetch only.  Nothing
here logs it, puts it in an error, or keeps it; an error carries the host and
a reason, never the URL's path or query, a header, or a response body.
"""

from __future__ import annotations

import asyncio
import ipaddress
import os
import socket
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from .url import parse_origin

#: Upper bound on how long a fetched listing may be reused, whatever the
#: server's hint says.  The caller applies it; it is stated here so the policy
#: has one home.
MAX_LISTING_TTL_S = 300.0
#: The reuse time for a listing whose server gave no hint.
DEFAULT_LISTING_TTL_S = 60.0

_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_PROXY_VARIABLES = (
    "HTTPS_PROXY",
    "https_proxy",
    "HTTP_PROXY",
    "http_proxy",
    "ALL_PROXY",
    "all_proxy",
)

Address = ipaddress.IPv4Address | ipaddress.IPv6Address
Resolver = Callable[[str, int], Awaitable[list[str]]]


#: Why a fetch was refused, in four words a caller can show a client.
BLOCKED_ADDRESS = "blocked address"
FETCH_FAILED = "fetch failed"
TIMEOUT = "timeout"
#: A tool call's answer past the response cap.  The model reads it, so it can
#: ask for less; a listing refusal reports it as ``fetch failed`` instead
#: (a declaration's refusal has the four categories of #1862 only).
TOO_LARGE = "the server's answer exceeded the size limit"


class FetchRefused(Exception):
    """The fetch was not made, or not allowed to finish.

    The message names the host and the reason.  It never holds the URL's path
    or query, a header, or anything a server sent.  ``category`` is one of
    :data:`BLOCKED_ADDRESS`, :data:`FETCH_FAILED`, :data:`TIMEOUT` and
    :data:`TOO_LARGE`.
    """

    def __init__(self, message: str, category: str = FETCH_FAILED) -> None:
        super().__init__(message)
        self.category = category


def _unwrap(address: Address) -> Address:
    """The IPv4 address inside an IPv4-mapped or NAT64 IPv6 address."""
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped is not None:
            return address.ipv4_mapped
        if address in _NAT64:
            return ipaddress.IPv4Address(int(address) & 0xFFFFFFFF)
    return address


def parse_address(text: str) -> Address:
    """Read one resolved address, dropping an IPv6 zone id.

    Raises:
        ValueError: If ``text`` is not an IP address.
    """
    return ipaddress.ip_address(text.split("%", 1)[0])


def is_public_address(address: Address) -> bool:
    """Whether ``address`` is one a client-supplied URL may be fetched from."""
    inner = _unwrap(address)
    return inner.is_global and not inner.is_multicast and not inner.is_unspecified


@dataclass(frozen=True)
class FetchPolicy:
    """What a client-supplied MCP URL may reach, and the limits of the fetch.

    ``allow_names`` and ``allow_networks`` come from the operator's
    ``mcp.fetch.allow_hosts``.  A name entry exempts that host name from the
    public-address rule (its addresses are still resolved and pinned); a
    network entry exempts every address inside it.  Everything else must be a
    public address.
    """

    allow_names: frozenset[str] = frozenset()
    allow_networks: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = ()
    dns_timeout: float = 3.0
    connect_timeout: float = 5.0
    total_timeout: float = 15.0
    max_response_size: int = 1024 * 1024
    max_pages: int = 5
    max_tools: int = 500

    @classmethod
    def from_config(cls, raw: Any) -> FetchPolicy:
        """Parse the top-level ``mcp`` section.

        Args:
            raw: The ``mcp`` object, or ``None`` when the key is absent.

        Raises:
            ValueError: If the section is malformed.
        """
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            raise ValueError(f"config: mcp must be an object, got {raw!r}")
        # ``exec`` is read by ``ExecPolicy.from_config``, not here.
        unknown = set(raw) - {"fetch", "exec"}
        if unknown:
            raise ValueError(
                f"config: mcp has unknown key(s): {', '.join(sorted(unknown))}"
            )
        fetch = raw.get("fetch")
        if fetch is None:
            return cls()
        if not isinstance(fetch, dict):
            raise ValueError(f"config: mcp.fetch must be an object, got {fetch!r}")
        unknown = set(fetch) - {"allow_hosts"}
        if unknown:
            raise ValueError(
                f"config: mcp.fetch has unknown key(s): {', '.join(sorted(unknown))}"
            )
        entries = fetch.get("allow_hosts", [])
        if not isinstance(entries, list) or not all(
            isinstance(e, str) for e in entries
        ):
            raise ValueError("config: mcp.fetch.allow_hosts must be a list of strings")
        names: set[str] = set()
        networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
        for entry in entries:
            text = entry.strip().lower().rstrip(".")
            if not text or any(c in text for c in " \t@?#") or "://" in text:
                raise ValueError(
                    f"config: mcp.fetch.allow_hosts entry {entry!r} is not a host "
                    "name or a network"
                )
            try:
                networks.append(ipaddress.ip_network(text, strict=False))
            except ValueError:
                names.add(text)
        return cls(
            allow_names=frozenset(names),
            allow_networks=tuple(networks),
        )

    def allows_name(self, host: str) -> bool:
        return host.lower().rstrip(".") in self.allow_names

    def allows_address(self, address: Address) -> bool:
        inner = _unwrap(address)
        return any(
            inner.version == net.version and inner in net for net in self.allow_networks
        )


async def system_resolver(host: str, port: int) -> list[str]:
    """Resolve ``host`` with the system resolver, every address family."""
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    seen: list[str] = []
    for info in infos:
        address = str(info[4][0])
        if address not in seen:
            seen.append(address)
    return seen


@dataclass(frozen=True)
class Target:
    """A URL that passed the policy: the addresses to try, in order."""

    host: str
    port: int
    addresses: tuple[str, ...]


async def check_url(
    url: str, policy: FetchPolicy, *, resolver: Resolver | None = None
) -> Target:
    """Resolve ``url``'s host once and apply the policy to what it resolves to.

    Raises:
        FetchRefused: If the URL or any address it resolves to is not allowed.
    """
    try:
        parts = urlsplit(url)
    except ValueError:
        raise FetchRefused("the MCP URL is malformed") from None
    try:
        # Read the port here, before any other rule: a URL whose port is not
        # a number is malformed whatever else it carries, and that is the
        # category the client has always been shown.
        parts.port
    except ValueError:
        raise FetchRefused("the MCP URL is malformed") from None
    host = (parts.hostname or "").strip()
    if parts.scheme not in ("https", "http") or not host:
        raise FetchRefused("the MCP URL must be an absolute http(s) URL")
    if parts.username is not None or parts.password is not None:
        raise FetchRefused(
            f"the MCP URL for {host!r} carries credentials in the URL",
            BLOCKED_ADDRESS,
        )
    if "%" in host:
        raise FetchRefused(
            f"the MCP host {host!r} has a zone id, which is never public",
            BLOCKED_ADDRESS,
        )
    origin = parse_origin(parts)
    if origin is None:
        raise FetchRefused("the MCP URL is malformed") from None
    port = origin.port
    lookup = resolver or system_resolver
    try:
        resolved = await asyncio.wait_for(lookup(host, port), policy.dns_timeout)
    except asyncio.TimeoutError:
        raise FetchRefused(f"resolving {host!r} timed out", TIMEOUT) from None
    except OSError:
        raise FetchRefused(f"{host!r} did not resolve") from None
    if not resolved:
        raise FetchRefused(f"{host!r} did not resolve")
    named = policy.allows_name(host)
    addresses: list[Address] = []
    for text in resolved:
        try:
            addresses.append(parse_address(text))
        except ValueError:
            raise FetchRefused(
                f"{host!r} resolved to a value that is not an address"
            ) from None
    for address in addresses:
        if not (named or policy.allows_address(address) or is_public_address(address)):
            raise FetchRefused(
                f"{host!r} resolves to a non-public address; "
                "mcp.fetch.allow_hosts can name hosts or networks the operator trusts",
                BLOCKED_ADDRESS,
            )
    if parts.scheme == "http" and not (
        named or all(policy.allows_address(a) for a in addresses)
    ):
        raise FetchRefused(f"{host!r} must be fetched over https", BLOCKED_ADDRESS)
    return Target(host=host, port=port, addresses=tuple(resolved))


@dataclass(frozen=True)
class FetchedListing:
    """The tools a server listed, and how long the server says to keep them."""

    tools: list[Any]
    ttl_s: float


def _proxy_configured() -> bool:
    return any(os.environ.get(name) for name in _PROXY_VARIABLES)


async def fetch_tools(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    policy: FetchPolicy,
    resolver: Resolver | None = None,
) -> FetchedListing:
    """List the tools of the MCP server at ``url``.

    Args:
        url: The client-supplied endpoint.
        headers: Request headers, with any credential.  Used for this fetch
            only.
        policy: The operator's policy and limits.
        resolver: Replaces the system resolver (tests).

    Returns:
        The tools in server order, and the reuse time the server asked for,
        bounded by :data:`MAX_LISTING_TTL_S`.

    Raises:
        FetchRefused: The URL is not allowed, nothing connected, a redirect
            was answered, or the server did not answer as MCP.  The message
            never holds the credential.
    """

    async def operation(client: Any) -> FetchedListing:
        return await _list_all(client, policy)

    return await _run_pinned(
        url, headers, policy, resolver, operation, "tools/list", policy.total_timeout
    )


@dataclass(frozen=True)
class CalledTool:
    """What an MCP server answered to ``tools/call``.

    ``is_error`` is the server's own flag for a tool that ran and failed; that
    is a result, not a refusal, and the model should see it.  ``content`` is the
    server's content blocks as dicts, and ``structured`` its structured result.
    """

    content: list[dict[str, Any]]
    structured: Any
    is_error: bool


async def call_tool(
    url: str,
    name: str,
    arguments: Mapping[str, Any] | None,
    *,
    headers: Mapping[str, str] | None = None,
    policy: FetchPolicy,
    timeout: float | None = None,
    resolver: Resolver | None = None,
) -> CalledTool:
    """Call one tool of the MCP server at ``url``.

    The same rules as :func:`fetch_tools` apply to every call: the host is
    resolved and checked for this call, the connection goes to the checked
    address, no redirect is followed, no proxy is used, the response is capped.
    A credential in ``headers`` is used for this call only.

    Args:
        url: The client-supplied endpoint.
        name: The tool to call.
        arguments: The call's arguments.
        headers: Request headers, with any credential.
        policy: The operator's policy and limits.
        timeout: How long this call may take, at most ``policy.total_timeout``.
        resolver: Replaces the system resolver (tests).

    Returns:
        The server's answer.  A tool the server reports as failed is returned
        with ``is_error`` set, not raised.

    Raises:
        FetchRefused: The URL is not allowed, nothing connected, a redirect
            was answered, or the server did not answer as MCP.  The message
            holds the host and a category, never the credential, the
            arguments or anything the server sent.
    """
    limit = min(timeout, policy.total_timeout) if timeout else policy.total_timeout

    async def operation(client: Any) -> CalledTool:
        result = await client.call_tool(name, dict(arguments or {}), timeout=limit)
        return CalledTool(
            content=[block.to_dict() for block in result.content],
            structured=result.structured_content,
            is_error=bool(result.is_error),
        )

    return await _run_pinned(
        url, headers, policy, resolver, operation, "tools/call", limit
    )


async def _run_pinned(
    url: str,
    headers: Mapping[str, str] | None,
    policy: FetchPolicy,
    resolver: Resolver | None,
    operation: Callable[[Any], Awaitable[Any]],
    what: str,
    limit: float,
) -> Any:
    """Run ``operation`` against the server, on an address that was checked.

    Each address of the host is tried in order, each pinned; the first that
    answers wins, and the operation is not repeated on one that did.  A
    refusal carries the host and a category and nothing the server sent.
    """
    from .._vendor import mcp

    target = await check_url(url, policy, resolver=resolver)
    failures = 0
    timeouts = 0
    for address in target.addresses:
        client = mcp.MCPClient(
            url,
            headers=dict(headers or {}),
            timeout=limit,
            io_timeout=policy.connect_timeout,
            max_response_size=policy.max_response_size,
            max_pagination_rounds=policy.max_pages,
            follow_redirects=False,
            resolve_to=address,
            proxy=None,
        )
        redirects = _watch_redirects(client)
        try:
            result = await asyncio.wait_for(operation(client), limit)
        except (mcp.MCPTimeoutError, asyncio.TimeoutError):
            failures += 1
            timeouts += 1
        except mcp.MCPTransportError:
            if redirects:
                raise _redirect_refusal(target.host) from None
            failures += 1
        except mcp.MCPResponseTooLargeError:
            raise FetchRefused(
                f"the MCP server {target.host!r} answered with more than "
                f"{policy.max_response_size} bytes",
                TOO_LARGE,
            ) from None
        except mcp.MCPError:
            if redirects:
                raise _redirect_refusal(target.host) from None
            raise FetchRefused(
                f"the MCP server {target.host!r} did not answer {what} as MCP"
            ) from None
        else:
            if redirects:
                raise _redirect_refusal(target.host)
            return result
        finally:
            await _close(client)
    cause = ""
    if _proxy_configured():
        cause = (
            "; this gateway has an egress proxy configured, and a client-supplied "
            "MCP URL is fetched without a proxy (the connection is pinned to the "
            "checked address), so a deployment that can only reach the network "
            "through a proxy cannot fetch it"
        )
    raise FetchRefused(
        f"could not connect to the MCP server {target.host!r} "
        f"({failures} of {len(target.addresses)} address(es) tried){cause}",
        TIMEOUT if timeouts == failures else FETCH_FAILED,
    )


def _redirect_refusal(host: str) -> FetchRefused:
    return FetchRefused(
        f"the MCP server {host!r} answered with a redirect, which is not followed"
    )


def _watch_redirects(client: Any) -> list[int]:
    """Record every ``3xx`` status the client's HTTP layer receives.

    The MCP client reports a redirect it did not follow as a generic protocol
    error, so the status is read where it arrives.  This reaches into the
    vendored client; when its shape changes the fetch fails closed instead of
    losing the check.
    """
    seen: list[int] = []
    try:
        inner = client._transport._client
        original = inner.request
    except AttributeError:
        raise FetchRefused(
            "the MCP client cannot report redirects, so the fetch is not made"
        ) from None

    async def request(*args: Any, **kwargs: Any) -> Any:
        response = await original(*args, **kwargs)
        status = getattr(response, "status_code", 0)
        if isinstance(status, int) and 300 <= status < 400:
            seen.append(status)
        return response

    inner.request = request
    return seen


async def _close(client: Any) -> None:
    try:
        await client.close()
    except Exception:  # noqa: BLE001 - closing must not mask the result
        pass


async def _list_all(client: Any, policy: FetchPolicy) -> FetchedListing:
    tools: list[Any] = []
    ttl_ms: int | None = None
    cursor: str | None = None
    for _ in range(policy.max_pages):
        page = await client.list_tools_page(cursor)
        tools.extend(page.tools)
        hint = page.cache_hint.ttl_ms
        if hint is not None:
            ttl_ms = hint if ttl_ms is None else min(ttl_ms, hint)
        if len(tools) > policy.max_tools:
            raise FetchRefused(
                "the MCP server listed more tools than the policy allows"
            )
        cursor = page.next_cursor
        if not cursor:
            break
    ttl = DEFAULT_LISTING_TTL_S if ttl_ms is None else max(ttl_ms, 0) / 1000.0
    return FetchedListing(tools=tools, ttl_s=min(ttl, MAX_LISTING_TTL_S))
