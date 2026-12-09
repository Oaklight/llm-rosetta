"""One reading of a URL's origin: scheme, host and port.

An origin is spelled ``scheme://host:port`` with the scheme's default port
filled in, so a trailing slash, a path, a query, a host's case and an explicit
default port do not change it.  The cache key of a provider listing, the face
check that compares two endpoints, and the MCP fetch policy all read a URL
this way; before this module each carried its own copy and the copies differed
on a malformed URL (#2019).
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import SplitResult, urlsplit

#: The port a URL scheme implies when it names none.
DEFAULT_PORTS: dict[str, int] = {"http": 80, "https": 443}


@dataclass(frozen=True)
class Origin:
    """A URL's origin: its scheme, lowercased host and effective port."""

    scheme: str
    host: str
    port: int

    def __str__(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"{self.scheme}://{host}:{self.port}"


def _origin_from(parts: SplitResult, port: int | None) -> Origin | None:
    """The origin *parts* names at *port*, or ``None`` when it has none."""
    hostname = parts.hostname
    if not parts.scheme or not hostname:
        return None
    scheme = parts.scheme.lower()
    if not port:
        port = DEFAULT_PORTS.get(scheme)
    if port is None:
        return None
    return Origin(scheme=scheme, host=hostname.lower(), port=port)


def parse_origin(url: str | SplitResult) -> Origin | None:
    """Read *url*'s origin, or ``None`` when it has none.

    Accepts the URL's text or an already-split URL.  A malformed URL — one
    whose port is not a number, or whose text ``urlsplit`` cannot parse — has
    no origin, and neither has one without a scheme or host.  A scheme with no
    default port and no explicit port has none either.

    Args:
        url: The URL text, or the result of :func:`urllib.parse.urlsplit`.

    Returns:
        The origin, or ``None``.
    """
    try:
        parts = urlsplit(url) if isinstance(url, str) else url
        port = parts.port
    except ValueError:
        return None
    return _origin_from(parts, port)


def require_origin(url: str | SplitResult) -> Origin | None:
    """Read *url*'s origin for a caller that validates configuration.

    Like :func:`parse_origin`, except that a port which is not a number raises
    ``ValueError`` instead of reading as "no origin".  A config parser uses
    this to reject an endpoint whose URL can never be dialled; a cache key or
    a face check uses :func:`parse_origin` and keeps working.

    Args:
        url: The URL text, or the result of :func:`urllib.parse.urlsplit`.

    Returns:
        The origin, or ``None`` when the URL has no origin (but a valid port
        or no port).

    Raises:
        ValueError: The URL names a port that is not a number.
    """
    try:
        parts = urlsplit(url) if isinstance(url, str) else url
    except ValueError:
        return None
    return _origin_from(parts, parts.port)


def origin_of(url: str | SplitResult) -> str:
    """The origin of *url* as ``scheme://host:port``, or *url* itself.

    A malformed URL is returned unchanged instead of raising, so a caller that
    only wants a cache key or a comparison never has to guard the parse.

    Args:
        url: The URL text, or the result of :func:`urllib.parse.urlsplit`.

    Returns:
        ``scheme://host:port``, or the input's text when it has no origin.
    """
    origin = parse_origin(url)
    if origin is not None:
        return str(origin)
    return url.geturl() if isinstance(url, SplitResult) else str(url)
