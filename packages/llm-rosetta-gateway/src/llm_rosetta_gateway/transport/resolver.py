"""Resolve a provider's lane to the transport instance that carries it.

One app owns one HTTP transport (``app.transport``) and a table of non-HTTP
lane transports (``app.transports``, keyed by ``ProviderInfo.transport_key``).
Every request path asks this resolver instead of reading the table itself, so
a lane can never silently fall back to HTTP: a missing lane is an explicit
refusal naming the provider and the transport.

The resolver reads the app's attributes when it is built.  Request paths build
one per request, which keeps an embedder's or a test's replacement of
``app.transport`` visible and follows a hot reload that replaced
``app.transports``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ._base import UpstreamTransport


class MissingLaneTransport(LookupError):
    """A provider names a non-HTTP lane the app has no transport for.

    Attributes:
        provider_name: The configured provider that named the lane.
        transport_key: The key that was absent from ``app.transports``.
    """

    def __init__(self, provider_name: str, transport_key: str) -> None:
        self.provider_name = provider_name
        self.transport_key = transport_key
        super().__init__(
            f"Provider '{provider_name}' declares transport '{transport_key}', "
            "but this gateway has no such lane transport"
        )


class TransportResolver:
    """Resolve provider lanes from one app's transport table.

    Args:
        http: The app's HTTP transport.
        lanes: The non-HTTP transports, keyed by ``ProviderInfo.transport_key``.
    """

    def __init__(
        self,
        http: UpstreamTransport,
        lanes: Mapping[str, UpstreamTransport],
    ) -> None:
        self._http = http
        self._lanes = lanes

    def for_key(
        self, transport_key: str, *, provider_name: str = ""
    ) -> UpstreamTransport:
        """Return the transport a lane key names.

        Args:
            transport_key: ``"http"`` or a key from ``app.transports``.
            provider_name: The provider, for the refusal's message.

        Returns:
            The transport that serves the key.

        Raises:
            MissingLaneTransport: The key is not the HTTP slot and the app has
                no such lane.
        """
        if transport_key == "http":
            return self._http
        transport = self._lanes.get(transport_key)
        if transport is None:
            raise MissingLaneTransport(provider_name, transport_key)
        return transport

    def for_provider(self, provider_info: Any) -> UpstreamTransport:
        """Return the transport that serves *provider_info*'s lane.

        Args:
            provider_info: The resolved provider.  Its ``transport_key`` is
                read when present, so an extension-owned transport keeps its
                own instance.

        Returns:
            The lane's transport.

        Raises:
            MissingLaneTransport: The provider names a lane the app has no
                transport for.
        """
        key = getattr(
            provider_info,
            "transport_key",
            getattr(provider_info, "transport", "http"),
        )
        # ``name`` is the shim name (``chat_completions``); the operator's own
        # spelling is ``config_name``.  The refusal has to name the entry they
        # wrote, or two providers on one shim are indistinguishable.
        provider_name = getattr(provider_info, "config_name", None) or getattr(
            provider_info, "name", ""
        )
        return self.for_key(str(key), provider_name=str(provider_name))


def resolver_for_app(app: Any) -> TransportResolver:
    """Build the resolver over an app's current transport attributes.

    Args:
        app: The serving app.  ``transport`` is the HTTP slot and
            ``transports`` the non-HTTP table; both are read now, so a
            replacement made before this call is honoured.

    Returns:
        A resolver over the app's current table.
    """
    http = getattr(app, "transport", None)
    if http is None:
        raise RuntimeError("the app has no HTTP transport")
    lanes = getattr(app, "transports", None) or {}
    return TransportResolver(http, lanes)


__all__ = [
    "MissingLaneTransport",
    "TransportResolver",
    "resolver_for_app",
]
