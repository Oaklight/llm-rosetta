"""HTTP/SSE transport implementation.

Implements the :class:`~transport._base.UpstreamTransport` protocol for
HTTP REST + SSE streaming, backed by the vendored ``httpclient`` and ``sse``
modules.

The transport layer is URL-agnostic — callers construct the upstream URL
and inject any provider-specific body modifications (e.g. stream flags)
before calling :meth:`send` or :meth:`send_streaming`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Mapping
from typing import Any, cast

from llm_rosetta.contracts.transport import TransportProvider

from llm_rosetta_gateway._vendor.httpclient import (
    HttpClientError,
    HttpTimeoutError,
    Response as HttpResponse,
    StreamingResponse as HttpStreamingResponse,
    TooManyRedirects,
)
from llm_rosetta_gateway._vendor.sse import AsyncEventSource

from .._base import (
    UpstreamConnectionError,
    UpstreamResponse,
    UpstreamStream,
    UpstreamTimeoutError,
)
from ..provider_info import ProviderInfo
from .client_pool import HttpClientPool

logger = logging.getLogger("llm-rosetta-gateway")


# ---------------------------------------------------------------------------
# Streaming response wrapper
# ---------------------------------------------------------------------------


class HttpUpstreamStream(UpstreamStream):
    """Streaming response backed by HTTP/SSE.

    Wraps a :class:`~httpclient.StreamingResponse` and uses the vendored
    :class:`~sse.AsyncEventSource` to parse SSE events into JSON chunks.
    """

    def __init__(self, resp: HttpStreamingResponse) -> None:
        self.status_code = resp.status_code
        self._resp = resp

    async def read_error(self) -> str:
        """Read the error body as a string."""
        raw = await self._resp.aread()
        return raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw

    async def __aiter__(self) -> AsyncIterator[dict[str, Any]]:  # type: ignore[override]
        """Yield parsed JSON chunks from the upstream SSE stream.

        Uses the vendored W3C-compliant SSE parser.  Detects OpenAI's
        ``[DONE]`` marker and stops iteration.
        """
        async for event in AsyncEventSource(self._resp.aiter_lines()):
            if event.data == "[DONE]":
                break
            try:
                yield json.loads(event.data)
            except json.JSONDecodeError:
                logger.warning("Skipping malformed SSE data: %s", event.data[:200])

    async def close(self) -> None:
        """Close the underlying HTTP streaming response."""
        await self._resp.aclose()


# ---------------------------------------------------------------------------
# HttpTransport
# ---------------------------------------------------------------------------


#: Headers whose value is a comma list of tokens that two sources may each
#: contribute to (``anthropic-beta``: a shim's static betas and the one a
#: written MCP body needs).  Measured against api.anthropic.com (2026-12-01):
#: a comma list, a list with spaces and repeated lines are all accepted, and an
#: unknown token is a 400, so only tokens the gateway chose are ever sent.
COMBINED_HEADERS = ("anthropic-beta",)


def _lookup(headers: Mapping[str, str], name: str) -> str:
    """A header's value by case-insensitive name; empty when absent."""
    for key, value in headers.items():
        if key.lower() == name:
            return value
    return ""


def combine_header_tokens(*values: str) -> str:
    """The comma-joined union of the tokens of *values*, first occurrence first."""
    seen: list[str] = []
    for value in values:
        for token in value.split(","):
            token = token.strip()
            if token and token not in seen:
                seen.append(token)
    return ",".join(seen)


class HttpTransport:
    """Upstream transport implementation for HTTP REST + SSE streaming.

    Implements the :class:`~transport._base.UpstreamTransport` protocol.
    """

    def __init__(self, *, timeout: float = 300.0) -> None:
        self._pool = HttpClientPool(timeout=timeout)

    def _build_headers(
        self,
        provider_info: ProviderInfo,
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        # Request-scoped headers forwarded from the client (x-request-id, hop
        # count, the client's User-Agent).
        if extra_headers:
            headers.update(extra_headers)
        # Shim-declared static fingerprint headers win over the forwarded
        # client ones: a lane that validates its client shape cannot be
        # handed curl's User-Agent.  Auth comes after, so a static map can
        # never shadow the credential.
        headers.update(provider_info.extra_headers)
        # A header whose value is a comma list of tokens takes the union of the
        # provider's static value and the tokens the request asked for.
        for name in COMBINED_HEADERS:
            merged = combine_header_tokens(
                _lookup(provider_info.extra_headers, name),
                _lookup(extra_headers or {}, name),
            )
            if merged:
                for key in [k for k in headers if k.lower() == name]:
                    del headers[key]
                headers[name] = merged
        headers.update(provider_info.auth_headers())
        headers.update(provider_info.session_headers())
        # Per-request identifier header, when the shim declares one.
        headers.update(provider_info.request_headers())
        # A client-supplied session id is forwarded verbatim, as before: it is
        # conversation identity, not a fingerprint the shim owns.
        session_header = provider_info.session_header
        if extra_headers and session_header and session_header in extra_headers:
            headers[session_header] = extra_headers[session_header]
        return headers

    async def send(
        self,
        provider_info: TransportProvider,
        url: str,
        body: dict[str, Any],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> UpstreamResponse:
        """Send a non-streaming request and return the full response."""
        provider_info = cast(ProviderInfo, provider_info)
        headers = self._build_headers(provider_info, extra_headers)
        client = self._pool.get(provider_info.proxy_url)
        try:
            kwargs: dict[str, Any] = {}
            if provider_info.timeout is not None:
                kwargs["timeout"] = provider_info.timeout
            resp = await client.post(url, json=body, headers=headers, **kwargs)
        except TooManyRedirects:
            raise UpstreamConnectionError(
                f"Upstream {url} returned a redirect (blocked for security)"
            )
        except HttpTimeoutError as exc:
            raise UpstreamTimeoutError(str(exc)) from exc
        except HttpClientError as exc:
            raise UpstreamConnectionError(str(exc)) from exc

        assert isinstance(resp, HttpResponse)
        return UpstreamResponse(
            status_code=resp.status_code,
            body=resp.json() if resp.status_code < 400 else None,
            raw_content=resp.content,
        )

    async def send_streaming(
        self,
        provider_info: TransportProvider,
        url: str,
        body: dict[str, Any],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> HttpUpstreamStream:
        """Send a streaming request and return an async chunk iterator."""
        provider_info = cast(ProviderInfo, provider_info)
        headers = self._build_headers(provider_info, extra_headers)
        client = self._pool.get(provider_info.proxy_url)
        try:
            kwargs: dict[str, Any] = {}
            if provider_info.timeout is not None:
                kwargs["timeout"] = provider_info.timeout
            resp = await client.post(
                url, json=body, headers=headers, stream=True, **kwargs
            )
        except TooManyRedirects:
            raise UpstreamConnectionError(
                f"Upstream {url} returned a redirect (blocked for security)"
            )
        except HttpTimeoutError as exc:
            raise UpstreamTimeoutError(str(exc)) from exc
        except HttpClientError as exc:
            raise UpstreamConnectionError(str(exc)) from exc

        assert isinstance(resp, HttpStreamingResponse)
        return HttpUpstreamStream(resp)

    async def close(self) -> None:
        """Close all pooled HTTP clients."""
        await self._pool.close_all()
