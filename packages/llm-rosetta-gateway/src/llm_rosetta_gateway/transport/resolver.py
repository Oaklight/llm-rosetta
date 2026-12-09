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


def provider_lane_key(provider_info: Any) -> str:
    """The key of *provider_info*'s lane in ``app.transports``.

    ``transport_key`` is the resolved spelling (``<owner>:<transport>``).  A
    duck-typed provider — a test stand-in, an embedder's object — may carry
    only ``transport``; a provider that names neither is the HTTP lane.  This
    is the one place the rule lives: the resolver, the routes and the admin
    panel all compare against its answer.

    Args:
        provider_info: A resolved provider, or a stand-in with the same fields.

    Returns:
        The lane key.
    """
    return str(
        getattr(
            provider_info,
            "transport_key",
            getattr(provider_info, "transport", "http"),
        )
    )


def provider_transport_name(provider_info: Any) -> str:
    """The transport *name* *provider_info* declares, without its owner.

    This answers the name question (``"acp"``, ``"http"``), not the lane
    question :func:`provider_lane_key` answers: an extension-owned lane's name
    is ``"acp"`` while its key is ``"acme:acp"``.  Use it where the code means
    "which protocol", and the lane key where it means "which lane instance".

    A duck-typed provider — a test stand-in, an embedder's object — may carry
    only ``transport``; a provider that names neither is HTTP.  An explicitly
    empty (or ``None``) name stays empty, so a caller that used ``or "http"``
    keeps its old answer.

    Args:
        provider_info: A resolved provider, or a stand-in with the same fields.

    Returns:
        The transport name.
    """
    return str(getattr(provider_info, "transport", "http") or "")


def lane_missing_message(provider_name: str, transport_key: str) -> str:
    """The one sentence a boundary reports for a lane it does not hold.

    The chat routes, the failover paths, the typed pipelines and the admin
    panel each used to assemble this text themselves, so the remedy grew
    apart from the diagnosis.  One builder keeps them identical.

    Args:
        provider_name: The configured provider, as the operator wrote it.
        transport_key: The lane key that has no transport.

    Returns:
        The user-facing sentence, remedy included.
    """
    return (
        f"Provider '{provider_name}' declares transport '{transport_key}', "
        "but this gateway has no such lane transport. Install or enable the "
        "extension that provides it, then reload the gateway configuration."
    )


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
        http: The app's HTTP transport.  ``None`` when the app has none (a
            stand-in built by a test or an embedder); asking for the HTTP lane
            then raises, while a lane lookup still works.
        lanes: The non-HTTP transports, keyed by ``ProviderInfo.transport_key``.
    """

    def __init__(
        self,
        http: UpstreamTransport | None,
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
            RuntimeError: The HTTP slot is the key and the app has none.
        """
        if transport_key == "http":
            if self._http is None:
                raise RuntimeError("the app has no HTTP transport")
            return self._http
        transport = self._lanes.get(transport_key)
        if transport is None:
            raise MissingLaneTransport(provider_name, transport_key)
        return transport

    def for_provider(self, provider_info: Any) -> UpstreamTransport:
        """Return the transport that serves *provider_info*'s lane.

        Args:
            provider_info: The resolved provider.  :func:`lane_key` names its
                lane, so an extension-owned transport keeps its own instance.

        Returns:
            The lane's transport.

        Raises:
            MissingLaneTransport: The provider names a lane the app has no
                transport for.
            RuntimeError: The provider is on the HTTP lane and the app has no
                HTTP transport.
        """
        # ``name`` is the shim name (``chat_completions``); the operator's own
        # spelling is ``config_name``.  The refusal has to name the entry they
        # wrote, or two providers on one shim are indistinguishable.
        provider_name = getattr(provider_info, "config_name", None) or getattr(
            provider_info, "name", ""
        )
        return self.for_key(
            provider_lane_key(provider_info), provider_name=str(provider_name)
        )


def resolver_for_app(app: Any) -> TransportResolver:
    """Build the resolver over an app's current transport attributes.

    Args:
        app: The serving app.  ``transport`` is the HTTP slot and
            ``transports`` the non-HTTP table; both are read now, so a
            replacement made before this call is honoured.  An app with no
            HTTP slot still resolves lanes; only an HTTP lookup fails.

    Returns:
        A resolver over the app's current table.
    """
    return TransportResolver(
        getattr(app, "transport", None),
        getattr(app, "transports", None) or {},
    )


__all__ = [
    "MissingLaneTransport",
    "TransportResolver",
    "lane_missing_message",
    "provider_lane_key",
    "provider_transport_name",
    "resolver_for_app",
]
