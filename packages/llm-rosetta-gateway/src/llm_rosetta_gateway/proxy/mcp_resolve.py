"""Resolving what an MCP server declaration lists, before the request is written.

A client declares a remote MCP server; the gateway always needs to know its
tools (to convert ``tool_choice``, ``allowed_tools`` and history between
formats, and to name the tools for an upstream that cannot run MCP).  So
resolution runs for a native target too, not only for one that needs the
expansion (#1862, decision record 7271795156).  The list
comes from the first source that has it:

1. a listing the client carried back in its history (OpenAI's ``mcp_list_tools``);
2. the gateway cache;
3. a live ``tools/list`` under the public-address policy
   (:mod:`..transport.mcp_fetch`), with a short budget.

A declaration that stays unresolved refuses the request.  The refusal is one
error type with one message shape: the server's name and a category (blocked
address, fetch failed, timeout, no URL), never the URL's path or query, a
header or a credential.

Caching: only a listing fetched with no credential and from a URL with no query
is kept, under ``(scheme, host, port, path)``.  A request that carries a
credential, or a query that may hold one, is never cached across requests, and
no credential or digest of one is part of any key.  The reuse time follows the
server's hint, bounded by the fetch module.
"""

from __future__ import annotations

import dataclasses
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping
from typing import Any
from urllib.parse import urlsplit

from llm_rosetta.api import ConversionError, listed_tool

from ..transport.mcp_fetch import (
    FETCH_FAILED,
    FetchedListing,
    FetchPolicy,
    TOO_LARGE,
    FetchRefused,
    fetch_tools,
)
from ..transport.url import parse_origin

#: The whole fetch of one server may take this long when a request waits on it.
REQUEST_FETCH_BUDGET_S = 5.0
#: Entries the cache keeps; the oldest goes first.
CACHE_ENTRIES = 256

#: The categories a refusal can name.
NO_URL = "no URL"

Fetcher = Callable[..., Awaitable[FetchedListing]]


def refusal(server: str, cause: str) -> ConversionError:
    """The one error a declaration that cannot be resolved raises.

    The message holds the server's name and the category, and nothing else.
    """
    return ConversionError(
        f"MCP server {server!r} was refused: {cause}", phase="mcp_resolution"
    )


class McpListingCache:
    """A small time-bounded cache of fetched listings."""

    def __init__(
        self,
        max_entries: int = CACHE_ENTRIES,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max = max_entries
        self._clock = clock
        self._entries: OrderedDict[
            tuple[str, str, int, str], tuple[float, list[dict[str, Any]]]
        ] = OrderedDict()

    @staticmethod
    def key_for(url: str) -> tuple[str, str, int, str] | None:
        """The cache key of ``url``, or ``None`` when it must not be cached.

        A URL with a query is not cached: the query can carry a credential.
        A malformed URL, or one without an origin, is not cached either.
        """
        try:
            parts = urlsplit(url)
        except ValueError:
            return None
        if parts.query:
            return None
        origin = parse_origin(parts)
        if origin is None:
            return None
        return (origin.scheme, origin.host, origin.port, parts.path)

    def get(self, key: tuple[str, str, int, str]) -> list[dict[str, Any]] | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        expires, tools = entry
        if self._clock() >= expires:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        return tools

    def put(
        self,
        key: tuple[str, str, int, str],
        tools: list[dict[str, Any]],
        ttl_s: float,
    ) -> None:
        if ttl_s <= 0:
            return
        self._entries[key] = (self._clock() + ttl_s, tools)
        self._entries.move_to_end(key)
        while len(self._entries) > self._max:
            self._entries.popitem(last=False)

    def __len__(self) -> int:
        return len(self._entries)


_default_cache = McpListingCache()


def _carried_listing(ir_request: Mapping[str, Any], server: str) -> list[dict] | None:
    """The newest listing of ``server`` in the history, when it listed fine."""
    found: list[dict] | None = None
    for message in ir_request.get("messages") or ():
        for part in message.get("content") or ():
            if (
                isinstance(part, dict)
                and part.get("type") == "mcp_listing"
                and part.get("server") == server
                and not part.get("error")
            ):
                found = list(part.get("tools") or [])
    return found


def credential_headers(auth: Mapping[str, Any]) -> dict[str, str]:
    """The request headers a declaration's credentials amount to.

    The only place besides the writers that a credential is revealed, and only
    to put it on the fetch request.
    """
    headers: dict[str, str] = {}
    if "token" in auth:
        headers["Authorization"] = f"Bearer {auth['token'].reveal()}"
    for name, value in (auth.get("headers") or {}).items():
        headers[name] = value.reveal()
    return headers


async def resolve_mcp_groups(
    ir_request: Mapping[str, Any],
    *,
    policy: FetchPolicy,
    carries_non_url_origins: bool,
    cache: McpListingCache | None = None,
    fetch: Fetcher | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Resolve the tools of every MCP server the request declares.

    Args:
        ir_request: The request read into the IR.
        policy: The operator's fetch policy.
        carries_non_url_origins: Whether the target takes a ``connector_id`` or
            a ``tunnel_id`` declaration (an OpenAI-family target).  Such a
            declaration has no URL to fetch; for a target that takes it the
            server stays unresolved and is passed through, for any other it is
            refused.
        cache: The listing cache (the process default when ``None``).
        fetch: The fetcher (tests replace it); ``fetch_tools`` by default.

    Returns:
        The listing of every resolved server, by group name.

    Raises:
        ConversionError: A server could not be resolved, or its declaration
            cannot go to this target.  See :func:`refusal`.
    """
    cache = cache if cache is not None else _default_cache
    fetch = fetch or fetch_tools
    listings: dict[str, list[dict[str, Any]]] = {}
    for name, group in (ir_request.get("tool_groups") or {}).items():
        source = group.get("source")
        if source is None:
            continue
        origin = source["origin"]
        if origin["kind"] != "url":
            if not carries_non_url_origins:
                raise refusal(name, NO_URL)
            carried = _carried_listing(ir_request, name)
            if carried is not None:
                listings[name] = carried
            continue
        listings[name] = await _resolve_url(
            ir_request, name, source, origin["value"], policy, cache, fetch
        )
    return listings


async def _resolve_url(
    ir_request: Mapping[str, Any],
    name: str,
    source: Mapping[str, Any],
    url: str,
    policy: FetchPolicy,
    cache: McpListingCache,
    fetch: Fetcher,
) -> list[dict[str, Any]]:
    carried = _carried_listing(ir_request, name)
    if carried is not None:
        return carried
    auth = source.get("auth") or {}
    key = None if auth else McpListingCache.key_for(url)
    if key is not None:
        cached = cache.get(key)
        if cached is not None:
            return cached
    budget = dataclasses.replace(
        policy, total_timeout=min(policy.total_timeout, REQUEST_FETCH_BUDGET_S)
    )
    try:
        fetched = await fetch(url, headers=credential_headers(auth), policy=budget)
    except FetchRefused as exc:
        category = FETCH_FAILED if exc.category == TOO_LARGE else exc.category
        raise refusal(name, category) from None
    except Exception:  # noqa: BLE001 - a fetch must not take the request down with it
        raise refusal(name, FETCH_FAILED) from None
    tools: list[dict[str, Any]] = []
    for tool in fetched.tools:
        listed = listed_tool(tool.to_dict())
        if listed is not None:
            tools.append(dict(listed))
    if key is not None:
        cache.put(key, tools, fetched.ttl_s)
    return tools
