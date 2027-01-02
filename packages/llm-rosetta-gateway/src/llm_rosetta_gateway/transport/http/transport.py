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
import zlib
from collections.abc import AsyncIterator, Mapping
from typing import Any, cast

from llm_rosetta.contracts.transport import TransportProvider

from llm_rosetta_gateway._vendor import httpclient
from llm_rosetta_gateway._vendor.httpclient import (
    HttpClientError,
    HttpTimeoutError,
    Response as HttpResponse,
    StreamingResponse as HttpStreamingResponse,
    TooManyRedirects,
)
from llm_rosetta_gateway._vendor.sse import AsyncEventSource

from .._base import (
    ReadableBody,
    UpstreamConnectionError,
    UpstreamResponse,
    UpstreamStream,
    UpstreamTimeoutError,
)
from ..defaults import DEFAULT_UPSTREAM_TIMEOUT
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
        self.retry_after = resp.headers.get("retry-after")
        self.content_type = (
            (resp.headers.get("content-type") or "").split(";", 1)[0].lower()
        )

    async def read_error(self) -> str:
        """Read the error body as a string."""
        try:
            raw = await self._resp.aread()
        except HttpTimeoutError as exc:
            raise UpstreamTimeoutError(str(exc)) from exc
        except (HttpClientError, zlib.error) as exc:
            raise UpstreamConnectionError(str(exc)) from exc
        return raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw

    async def read_json_body(self) -> Any:
        """Read a JSON answer sent instead of the requested event stream."""
        try:
            return json.loads(await self.read_error())
        except ValueError:
            return None

    async def __aiter__(self) -> AsyncIterator[dict[str, Any]]:  # type: ignore[override]
        """Yield parsed JSON chunks from the upstream SSE stream.

        Uses the vendored W3C-compliant SSE parser.  Detects OpenAI's
        ``[DONE]`` marker and stops iteration.
        """
        try:
            async for event in AsyncEventSource(self._resp.aiter_lines()):
                if event.data == "[DONE]":
                    break
                try:
                    yield json.loads(event.data)
                except json.JSONDecodeError:
                    logger.warning("Skipping malformed SSE data: %s", event.data[:200])
        except HttpTimeoutError as exc:
            raise UpstreamTimeoutError(str(exc)) from exc
        except (HttpClientError, zlib.error) as exc:
            raise UpstreamConnectionError(str(exc)) from exc

    async def close(self) -> None:
        """Close the underlying HTTP streaming response."""
        await self._resp.aclose()


class HttpRawStream:
    """A binary streaming upstream answer, read in chunks.

    Unlike :class:`HttpUpstreamStream` this is not SSE: a batch result or
    file-content download has no event framing, so the chunks are whatever
    bytes the upstream wrote, in order, with no attempt to parse them.
    """

    def __init__(self, resp: HttpStreamingResponse) -> None:
        self.status_code = resp.status_code
        # Lower-cased: a relay hands these on by name, and HTTP header names
        # are case-insensitive (the vendored client preserves the wire case).
        self.headers: dict[str, str] = {
            key.lower(): value for key, value in resp.headers.items()
        }
        self._resp = resp

    @property
    def is_error(self) -> bool:
        return self.status_code >= 400

    def aiter_bytes(self, chunk_size: int = 65536) -> AsyncIterator[bytes]:
        """Yield the body in order, without buffering it whole."""
        return self._resp.aiter_bytes(chunk_size)

    async def read_error(self) -> bytes:
        """Read the whole body — only valid once, and only on an error status."""
        return await self._resp.aread()

    async def close(self) -> None:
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


def encode_json_body(body: Any) -> bytes | None:
    """Serialize a request body to the bytes the HTTP client would put on the wire.

    The HTTP client dumps a ``json=`` body with ``ensure_ascii=False``, which
    the C encoder runs about 1.7x slower than ``ensure_ascii=True`` (measured
    on a 0.8 MB body, CPython 3.12).  A body with no non-ASCII text is the same
    bytes either way, so dump it escaped and keep that result when the output
    holds no ``\\u`` escape; any ``\\u`` (a non-ASCII character, a control
    character, or a literal backslash-u in a string) takes the exact dump the
    client would have made.

    Args:
        body: The converted request body.

    Returns:
        The payload, or ``None`` when *body* does not serialize (NaN, a type
        JSON lacks); the caller then hands the body to the client, which
        raises its own error as before.
    """
    try:
        text = json.dumps(body, ensure_ascii=True, allow_nan=False)
        if "\\u" in text:
            text = json.dumps(body, ensure_ascii=False, allow_nan=False)
        return text.encode("utf-8")
    except (TypeError, ValueError):
        return None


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

    def __init__(self, *, timeout: float = DEFAULT_UPSTREAM_TIMEOUT) -> None:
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
            payload = encode_json_body(body)
            if payload is None:
                resp = await client.post(url, json=body, headers=headers, **kwargs)
            else:
                resp = await client.post(url, data=payload, headers=headers, **kwargs)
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
            retry_after=resp.headers.get("retry-after"),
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
            payload = encode_json_body(body)
            if payload is None:
                resp = await client.post(
                    url, json=body, headers=headers, stream=True, **kwargs
                )
            else:
                resp = await client.post(
                    url, data=payload, headers=headers, stream=True, **kwargs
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

    async def count_tokens(
        self,
        provider_info: TransportProvider,
        url: str,
        body: dict[str, Any],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> UpstreamResponse:
        """Count a Messages body through the upstream's counting endpoint.

        The HTTP lane has no local tokenizer: the request is the same POST the
        ordinary send path makes, and the vendor's count is the answer.
        """
        return await self.send(provider_info, url, body, extra_headers=extra_headers)

    async def list_models(
        self,
        provider_info: TransportProvider,
        path: str,
        *,
        timeout: float = 10.0,
    ) -> UpstreamResponse:
        """Read a provider's models listing over its HTTP connection.

        Args:
            provider_info: The lane's resolved provider config.
            path: The listing path, or an absolute URL.
            timeout: Seconds before the read is abandoned.

        Returns:
            The upstream answer.  A non-2xx status keeps its raw body and
            leaves ``body`` empty for the same reason :meth:`send` does.

        Raises:
            UpstreamConnectionError: The listing host could not be reached.
            UpstreamTimeoutError: The listing read timed out.
        """
        from .model_limits import models_url

        provider_info = cast(ProviderInfo, provider_info)
        url = models_url(provider_info, path)
        headers = self._build_headers(provider_info)
        # A listing is dialled the way the proxy dials an upstream: redirects
        # are refused, so a 302 cannot move the read (and its credential) to
        # another host.  ``max_redirects=0`` matches ``HttpClientPool``.
        client = httpclient.AsyncClient(
            timeout=timeout,
            proxy=provider_info.proxy_url,
            max_redirects=0,
        )
        try:
            resp = await client.get(url, headers=headers)
        except TooManyRedirects:
            raise UpstreamConnectionError(
                f"Upstream {url} returned a redirect (blocked for security)"
            )
        except HttpTimeoutError as exc:
            raise UpstreamTimeoutError(str(exc)) from exc
        except HttpClientError as exc:
            raise UpstreamConnectionError(str(exc)) from exc
        finally:
            await client.aclose()

        if not isinstance(resp, HttpResponse):
            raise UpstreamConnectionError(
                f"Upstream {url} answered the model listing with a stream"
            )
        body: dict[str, Any] | None = None
        if resp.status_code < 400:
            try:
                parsed = resp.json()
            except (TypeError, ValueError):
                # A 2xx that is not JSON is still the upstream's answer; the
                # caller reads ``raw_content`` and reports it.
                parsed = None
            if isinstance(parsed, dict):
                body = parsed
        return UpstreamResponse(
            status_code=resp.status_code,
            body=body,
            raw_content=resp.content,
        )

    async def send_raw(
        self,
        provider_info: ProviderInfo,
        method: str,
        url: str,
        *,
        data: bytes | ReadableBody | None = None,
        content_type: str | None = None,
        extra_headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> UpstreamResponse:
        """Relay one request byte-for-byte: no JSON encoding on the way out.

        For the batch relay (#1509): the gateway does not
        reinterpret a batch request body, so it must not re-serialize it
        either — a client's exact JSON (field order, number formatting) and a
        multipart upload's exact bytes both go upstream unchanged.  Not part
        of :class:`~llm_rosetta.contracts.transport.UpstreamTransport`: a
        batch surface is HTTP-only (no ACP lane speaks it), so this stays a
        concrete ``HttpTransport`` method rather than a protocol addition
        every other transport would have to grow.

        Args:
            provider_info: The resolved upstream.
            method: HTTP method, as the client's own request named it.
            url: Full upstream URL.
            data: Raw request body, or ``None`` for a bodyless request (GET,
                a cancel POST with no body).  A seekable binary stream (a
                spooled upload, #1931) is sent without being read whole;
                the HTTP client takes its length from the stream and can
                rewind it for a retried request.
            content_type: ``Content-Type`` for *data* (e.g. the client's own
                ``multipart/form-data; boundary=...``).  Omitted for a
                bodyless request, where no Content-Type should be sent.
            extra_headers: Request-scoped headers (forwarded client headers).
            params: Query parameters to append to *url*.

        Returns:
            The upstream's answer, unparsed beyond a best-effort JSON decode
            for logging — ``raw_content`` is what callers relay to the client.
        """
        headers = self._build_headers(provider_info, extra_headers)
        if content_type is not None:
            headers["Content-Type"] = content_type
        elif data is None:
            headers.pop("Content-Type", None)
        client = self._pool.get(provider_info.proxy_url)
        try:
            kwargs: dict[str, Any] = {}
            if provider_info.timeout is not None:
                kwargs["timeout"] = provider_info.timeout
            resp = await client.request(
                method, url, data=data, headers=headers, params=params, **kwargs
            )
        except TooManyRedirects:
            raise UpstreamConnectionError(
                f"Upstream {url} returned a redirect (blocked for security)"
            )
        except HttpTimeoutError as exc:
            raise UpstreamTimeoutError(str(exc)) from exc
        except HttpClientError as exc:
            raise UpstreamConnectionError(str(exc)) from exc

        assert isinstance(resp, HttpResponse)
        body = None
        if "json" in _lookup(resp.headers, "content-type").lower():
            try:
                body = resp.json()
            except ValueError:
                body = None
        return UpstreamResponse(
            status_code=resp.status_code,
            body=body,
            raw_content=resp.content,
        )

    async def send_raw_streaming(
        self,
        provider_info: ProviderInfo,
        method: str,
        url: str,
        *,
        data: bytes | None = None,
        content_type: str | None = None,
        extra_headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> HttpRawStream:
        """Like :meth:`send_raw`, reading the upstream's answer as it arrives.

        For a batch result/content download: the upstream body is read in
        bounded chunks (``aiter_bytes``) and never buffered whole, so a large
        result file does not grow the gateway's memory with its size.  The
        upload direction is handled by the batch route, which spools the
        request body and hands :meth:`send_raw` a seekable stream (#1931).
        """
        headers = self._build_headers(provider_info, extra_headers)
        if content_type is not None:
            headers["Content-Type"] = content_type
        elif data is None:
            headers.pop("Content-Type", None)
        client = self._pool.get(provider_info.proxy_url)
        try:
            kwargs: dict[str, Any] = {}
            if provider_info.timeout is not None:
                kwargs["timeout"] = provider_info.timeout
            resp = await client.request(
                method,
                url,
                data=data,
                headers=headers,
                params=params,
                stream=True,
                **kwargs,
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
        return HttpRawStream(resp)

    async def close(self) -> None:
        """Close all pooled HTTP clients."""
        await self._pool.close_all()
