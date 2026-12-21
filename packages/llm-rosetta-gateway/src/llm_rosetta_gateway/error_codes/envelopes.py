"""The client-facing error envelope of every dialect, and its wording.

Two envelopes answer the same question — the JSON error body and the in-band
terminal event of a stream — and a client that asks with ``stream: true`` must
not get a different verdict from the one that asks without.  The verdict has
three cells, and each dialect spells them in its own words:

===========  ========================  ===================  ===============
status       meaning                   OpenAI               Anthropic
===========  ========================  ===================  ===============
< 500        the client's request      ``invalid_request_  ``invalid_request_
             was wrong                 error``              error``
500–501      the gateway broke         ``server_error``     ``api_error``
>= 502       the upstream produced     ``api_error``        ``api_error``
             what the gateway could
             not carry
===========  ========================  ===================  ===============

Anthropic has no ``server_error`` at all — every 5xx is ``api_error``, "an
unexpected error has occurred internal to Anthropic's systems" — which is why
the gateway's own fault and the upstream's read the same there.

This module owns both halves: :class:`TerminalClass` is the shared table, and
:func:`format_error_response` builds the body every middleware, route and
proxy error path returns.  What a failure *means for routing* is
:mod:`error_codes.classes`' question; this one is only how it is reported.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_rosetta_gateway._vendor.httpserver import JSONResponse, Response

from llm_rosetta.api import FORMAT_SPECS

# ---------------------------------------------------------------------------
# The terminal class: one verdict, spelled for every dialect
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TerminalClass:
    """One status cell, worded for every dialect that has a word for it.

    Attributes:
        kind: ``"client"``, ``"gateway"`` or ``"upstream"``.
        openai_type: OpenAI's ``error.type`` (Responses uses the same word for
            its in-band ``error.code``).
        anthropic_type: Anthropic's ``error.type``.
        google_status: Google's ``error.status``.
    """

    kind: str
    openai_type: str
    anthropic_type: str
    google_status: str


#: The request was fine; the client has something to fix.
CLIENT = TerminalClass(
    "client", "invalid_request_error", "invalid_request_error", "INVALID_ARGUMENT"
)
#: The gateway itself failed.
GATEWAY = TerminalClass("gateway", "server_error", "api_error", "INTERNAL")
#: The upstream produced something the gateway could not turn into a reply.
UPSTREAM = TerminalClass("upstream", "api_error", "api_error", "UNAVAILABLE")


def classify_status(status_code: int) -> TerminalClass:
    """Return the cell *status_code* belongs to.

    The name is about *wording*, not routing: a 500 is the gateway's fault to
    report here and still a transient status for the route
    (:mod:`error_codes.classes`).

    Args:
        status_code: The HTTP status the failure would have carried.

    Returns:
        The :class:`TerminalClass` both envelopes must agree on.
    """
    if status_code < 500:
        return CLIENT
    if status_code < 502:
        return GATEWAY
    return UPSTREAM


# ---------------------------------------------------------------------------
# Path / provider → API format (single mapping table)
# ---------------------------------------------------------------------------


def _route_prefix(route_path: str) -> str:
    """Strip a router converter tail (``<path:model_path>``) from a route."""
    return route_path.split("/<", 1)[0]


_GOOGLE_VERSION_PREFIX = "/v1beta/"
_MESSAGES_ALIASES = {
    "/v1/messages": "/messages",
    "/v1/messages/count_tokens": "/messages/count_tokens",
}


def client_route_paths(path: str) -> tuple[str, ...]:
    """The client paths one inference route is registered under.

    Messages and its counting endpoint also accept the unversioned path.
    A path under ``/v1beta/`` gets an identical ``/v1/`` twin. Other paths
    are returned unchanged.

    Args:
        path: A route path as declared by the catalog or a registration site.

    Returns:
        The declared path first, then its alias.
    """
    if path in _MESSAGES_ALIASES:
        return (path, _MESSAGES_ALIASES[path])
    if path.startswith(_GOOGLE_VERSION_PREFIX):
        return (path, "/v1/" + path[len(_GOOGLE_VERSION_PREFIX) :])
    return (path,)


def _route_prefixes(route_path: str) -> tuple[tuple[str, bool], ...]:
    """The client prefixes one catalog route matches, and whether a tail is needed.

    The ``/v1/`` twin of ``/v1beta/models/<path:model_path>`` is
    ``/v1/models/<path:model_path>``: it needs a further segment, because
    ``/v1/models`` itself is the OpenAI listing, not a Gemini call.
    """
    prefix = _route_prefix(route_path)
    if not prefix.startswith(_GOOGLE_VERSION_PREFIX):
        return ((prefix, False),)
    twin = "/v1/" + prefix[len(_GOOGLE_VERSION_PREFIX) :]
    return ((prefix, False), (twin, True))


#: Client path prefix → error-envelope family, derived from the catalog's chat
#: routes and each route's ``/v1/`` twin.  Longest prefix first, so
#: ``/v1beta/models`` is tested before any shorter prefix that also matches; a
#: path matching nothing is OpenAI-shaped (see :func:`detect_api_format`).
_PATH_FORMAT_TABLE: list[tuple[str, str, bool]] = sorted(
    {
        (prefix, spec.wire_family, needs_tail)
        for spec in FORMAT_SPECS
        if spec.model_type == "llm" and spec.route_path
        for prefix, needs_tail in _route_prefixes(spec.route_path)
    },
    key=lambda entry: (-len(entry[0]), entry[0]),
)

_PROVIDER_FORMAT_MAP: dict[str, str] = {
    spec.format: spec.wire_family for spec in FORMAT_SPECS if spec.model_type == "llm"
}


def detect_api_format(path: str) -> str:
    """Detect API format from a request path prefix.

    Returns:
        One of ``"openai"``, ``"anthropic"``, or ``"google"``.
        Defaults to ``"openai"`` for unrecognised paths.
    """
    if path in _MESSAGES_ALIASES.values():
        return "anthropic"
    for prefix, fmt, needs_tail in _PATH_FORMAT_TABLE:
        if not path.startswith(prefix):
            continue
        if needs_tail and not path.startswith(prefix + "/"):
            continue
        return fmt
    return "openai"


def detect_api_format_from_provider(source_provider: str) -> str:
    """Detect API format from a :data:`ProviderType` string.

    Returns:
        One of ``"openai"``, ``"anthropic"``, or ``"google"``.
        Defaults to ``"openai"`` for unknown provider types.
    """
    return _PROVIDER_FORMAT_MAP.get(source_provider, "openai")


# ---------------------------------------------------------------------------
# CORS headers for a client-facing error response
# ---------------------------------------------------------------------------

_CORS_HEADERS: dict[str, str] = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "*",
    "Access-Control-Allow-Headers": "*",
}


def apply_cors_headers(response: Response) -> None:
    """Attach wildcard CORS headers to *response* (mutates in place)."""
    for key, value in _CORS_HEADERS.items():
        response.headers[key] = value


# ---------------------------------------------------------------------------
# Error envelope builders
# ---------------------------------------------------------------------------


def _build_openai_error(
    message: str,
    error_type: str,
    error_code: str | None,
) -> dict:
    """Build an OpenAI-style error body."""
    return {
        "error": {
            "message": message,
            "type": error_type,
            "code": error_code,
        }
    }


def _build_anthropic_error(
    message: str,
    error_type: str,
) -> dict:
    """Build an Anthropic-style error body."""
    return {
        "type": "error",
        "error": {"type": error_type, "message": message},
    }


def _build_google_error(
    message: str,
    status_code: int,
    google_status: str,
) -> dict:
    """Build a Google-style error body."""
    return {
        "error": {
            "code": status_code,
            "message": message,
            "status": google_status,
        }
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def format_error_response(
    api_format: str,
    status_code: int,
    message: str,
    *,
    error_type: str = "invalid_request_error",
    error_code: str | None = None,
    google_status: str = "INVALID_ARGUMENT",
    extra_headers: dict[str, str] | None = None,
    cors: bool = False,
) -> Response:
    """Build a format-aware JSON error response.

    Args:
        api_format: One of ``"openai"``, ``"anthropic"``, or ``"google"``.
        status_code: HTTP status code for the response.
        message: Human-readable error message.
        error_type: Error type string for OpenAI ``error.type`` and
            Anthropic ``error.type`` fields.
        error_code: OpenAI-specific ``error.code`` field.  Ignored by
            Anthropic and Google formats.
        google_status: Google-specific ``error.status`` field (e.g.
            ``"INVALID_ARGUMENT"``, ``"UNAUTHENTICATED"``).  Ignored by
            OpenAI and Anthropic formats.
        extra_headers: Additional headers to set on the response (e.g.
            ``Retry-After``, ``X-RateLimit-*``).
        cors: When *True*, attach wildcard CORS headers.

    Returns:
        A :class:`JSONResponse` with the appropriate error envelope.
    """
    if api_format == "anthropic":
        body = _build_anthropic_error(message, error_type)
    elif api_format == "google":
        body = _build_google_error(message, status_code, google_status)
    else:
        body = _build_openai_error(message, error_type, error_code)

    resp = JSONResponse(body, status_code=status_code)

    if extra_headers:
        for key, value in extra_headers.items():
            resp.headers[key] = value

    if cors:
        apply_cors_headers(resp)

    return resp


__all__ = [
    "CLIENT",
    "GATEWAY",
    "UPSTREAM",
    "TerminalClass",
    "apply_cors_headers",
    "classify_status",
    "detect_api_format",
    "detect_api_format_from_provider",
    "format_error_response",
]
