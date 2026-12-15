"""The one table of credential schemes: build, accept, redact, show.

The format catalog's ``auth`` field names a credential scheme (``openai``,
``anthropic``, ``google``).  What that name means on the wire used to be
restated in six places: the upstream header builders, the gateway's inbound
key extraction, the API Keys page samples, the log sanitizer and the
Google-client sniffers that keep the two shapes of ``/v1/models`` apart.

This module is the one home for those facts.  A scheme records the headers it
sends upstream, the inbound headers (and query parameter) the gateway accepts
in gateway mode, the header names to redact, and the header a client sample
shows.  Every consumer reads the table at call time, so registering a scheme
reaches all of them without a second edit.

The catalog still owns the vocabulary: its ``auth`` field is the key used
here, and there is no separate spelling to keep in step.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

#: The scheme an undeclared or unknown auth key falls back to: a bearer token.
#: The catalog leaves ``auth`` unset on formats with no credential of their
#: own, and an unknown provider type has always used Bearer auth.
DEFAULT_SCHEME = "openai"

#: A proxy credential's header name.  It is not a vendor scheme; it is redacted
#: alongside every scheme's own header.
PROXY_AUTH_HEADER = "proxy-authorization"

#: The placeholder a value template uses for the credential.
_KEY_SLOT = "{key}"


@dataclass(frozen=True, slots=True)
class CredentialScheme:
    """How one credential scheme travels on the wire.

    Attributes:
        key: The catalog auth key (``openai``, ``anthropic``, ``google``).
        outbound: ``(header name, value template)`` pairs sent upstream, in
            order.  ``{key}`` marks where the credential goes; a template
            without it is a constant header the scheme requires.
        inbound_headers: ``(header name, kind)`` pairs the gateway accepts in
            gateway mode, in order.  ``kind`` is ``"bearer"`` (the value is
            ``Bearer <key>``) or ``"raw"`` (the value is the key itself).
        inbound_query: The query-parameter name that also carries the
            credential, if the scheme accepts one.
        redact: The header names the sanitizer redacts for this scheme.
        example: The ``(name, value template)`` the API Keys page shows.  It
            mirrors how a client presents the key the way the gateway reads
            it.
    """

    key: str
    outbound: tuple[tuple[str, str], ...]
    inbound_headers: tuple[tuple[str, str], ...] = ()
    inbound_query: str | None = None
    redact: tuple[str, ...] = ()
    example: tuple[str, str] = ("", "")


#: Every scheme, keyed by the catalog's ``auth`` vocabulary.  Read it through
#: the functions below rather than importing the dict, so a scheme registered
#: later is seen by every consumer.
_SCHEMES: dict[str, CredentialScheme] = {
    "openai": CredentialScheme(
        key="openai",
        outbound=(("Authorization", "Bearer {key}"),),
        inbound_headers=(("authorization", "bearer"),),
        redact=("authorization",),
        example=("Authorization", "Bearer {key}"),
    ),
    "anthropic": CredentialScheme(
        key="anthropic",
        # The version header is part of the credential exchange, not the
        # request body, so it lives with the key.
        outbound=(("x-api-key", "{key}"), ("anthropic-version", "2023-06-01")),
        inbound_headers=(("x-api-key", "raw"),),
        redact=("x-api-key",),
        example=("x-api-key", "{key}"),
    ),
    "google": CredentialScheme(
        key="google",
        outbound=(("x-goog-api-key", "{key}"),),
        inbound_headers=(("x-goog-api-key", "raw"),),
        inbound_query="key",
        redact=("x-goog-api-key",),
        example=("x-goog-api-key", "{key}"),
    ),
}


def register_scheme(scheme: CredentialScheme) -> None:
    """Add *scheme* to the table, replacing one of the same key.

    Consumers read the table at call time, so a scheme registered here is
    immediately visible to all of them.

    Args:
        scheme: The scheme to install.
    """
    _SCHEMES[scheme.key] = scheme


def unregister_scheme(key: str) -> None:
    """Remove the scheme named *key*, if there is one.

    Args:
        key: The catalog auth key of the scheme to remove.
    """
    _SCHEMES.pop(key, None)


def schemes() -> Mapping[str, CredentialScheme]:
    """Return a read-only view of the table, keyed by auth key."""
    return MappingProxyType(_SCHEMES)


def scheme_for(auth: str | None) -> CredentialScheme:
    """Return the scheme for *auth*, falling back to the Bearer default.

    Args:
        auth: A catalog auth key, or ``None`` for a format that declares none.

    Returns:
        The matching scheme; the Bearer scheme for an unknown key.
    """
    if auth is not None:
        scheme = _SCHEMES.get(auth)
        if scheme is not None:
            return scheme
    return _SCHEMES[DEFAULT_SCHEME]


def auth_headers(auth: str | None, api_key: str) -> dict[str, str]:
    """Build the upstream headers for *auth* from *api_key*.

    Args:
        auth: A catalog auth key, or ``None`` for the default scheme.
        api_key: The credential to place in every template.

    Returns:
        The headers to send upstream, in the scheme's declared order.
    """
    return {
        name: template.replace(_KEY_SLOT, api_key)
        for name, template in scheme_for(auth).outbound
    }


def auth_header_fn(auth: str | None) -> Callable[[str], dict[str, str]]:
    """Return the upstream header builder for *auth*.

    The returned callable reads the table when it is called, so a scheme
    registered after this function returns is used.

    Args:
        auth: A catalog auth key, or ``None`` for the default scheme.

    Returns:
        A callable taking one API key and returning its headers.
    """

    def build(api_key: str) -> dict[str, str]:
        return auth_headers(auth, api_key)

    return build


def _bearer_value(value: str) -> str | None:
    """The key in a ``Bearer <key>`` header value, or ``None``."""
    return value[7:] if value.startswith("Bearer ") else None


def extract_credential(
    auth: str | None,
    headers: Mapping[str, str],
    query_params: Mapping[str, list[str]],
) -> str | None:
    """Read a gateway API key from a request the way *auth* presents it.

    A ``Bearer`` token is always accepted as a fallback, because a gateway
    client may use one ``Authorization`` header regardless of the format it
    speaks.  The scheme's own headers (and query parameter) are tried first,
    in the order the table declares.

    Args:
        auth: The request's detected auth key.
        headers: The request headers, keyed lowercase.
        query_params: The parsed query string, each name mapped to its values.

    Returns:
        The key, or ``None`` when the request carries none.
    """
    scheme = scheme_for(auth)
    bearer = _bearer_value(headers.get("authorization", ""))
    for name, kind in scheme.inbound_headers:
        value = headers.get(name)
        if not value:
            continue
        if kind == "bearer":
            return _bearer_value(value)
        return value
    if scheme.inbound_query:
        values = query_params.get(scheme.inbound_query)
        if values:
            return values[0]
    return bearer


def has_credential_header(auth: str | None, headers: Mapping[str, str]) -> bool:
    """Whether *headers* carries one of *auth*'s inbound credential headers.

    Only headers count: a scheme's query-parameter form is not used to tell
    clients apart.  This is the Google-client sniff the shared routes rely on.

    Args:
        auth: A catalog auth key.
        headers: The request headers, keyed lowercase.

    Returns:
        ``True`` when any inbound header of the scheme is present and non-empty.
    """
    return any(
        bool(headers.get(name)) for name, _kind in scheme_for(auth).inbound_headers
    )


def client_example(auth: str | None) -> dict[str, str]:
    """The header an API Keys page sample shows for *auth*.

    Args:
        auth: A catalog auth key, or ``None`` for the default scheme.

    Returns:
        ``{"name": <header name>, "value": <value template>}``.
    """
    name, value = scheme_for(auth).example
    return {"name": name, "value": value}


def redaction_header_names() -> frozenset[str]:
    """Every header name the sanitizer redacts, scheme headers included."""
    names = {PROXY_AUTH_HEADER}
    for scheme in _SCHEMES.values():
        names.update(scheme.redact)
    return frozenset(names)


def credential_fingerprint(key: str) -> str:
    """Return a stable, non-secret identity for a credential.

    The digest is truncated because it is only an identity: 64 bits is far
    more than enough to keep a key ring apart, and a short value is safe to
    put in an admin payload.

    Args:
        key: The raw API key or access token.

    Returns:
        The first 16 hex characters of the key's SHA-256 digest.
    """
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


__all__ = [
    "CredentialScheme",
    "DEFAULT_SCHEME",
    "PROXY_AUTH_HEADER",
    "auth_header_fn",
    "auth_headers",
    "client_example",
    "credential_fingerprint",
    "extract_credential",
    "has_credential_header",
    "redaction_header_names",
    "register_scheme",
    "scheme_for",
    "schemes",
    "unregister_scheme",
]
