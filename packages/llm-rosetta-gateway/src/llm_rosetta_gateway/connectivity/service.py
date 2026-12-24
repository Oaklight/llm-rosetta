"""Provider lifecycle helpers shared by the gateway and embedders."""

from __future__ import annotations

from .models import ConnectivityConfig, Exposure
from .provider import ConnectivityProvider, StatusCallback, create_provider


def public_origin(
    config: ConnectivityConfig | None,
    *,
    on_status: StatusCallback | None = None,
) -> str | None:
    """Return the origin a provider knows before binding, if any.

    Args:
        config: Connectivity configuration, or ``None``.
        on_status: Progress callback for provider validation.

    Returns:
        ``https://host`` for a fixed-tunnel provider, or ``None`` for a
        dynamic provider such as ``cloudflare_quick``.
    """
    provider = create_provider(config, on_status=on_status)
    return None if provider is None else provider.public_origin


def public_url(
    config: ConnectivityConfig | None,
    path: str,
    *,
    on_status: StatusCallback | None = None,
) -> str | None:
    """Return the full public URL for *path* when the origin is static.

    Args:
        config: Connectivity configuration, or ``None``.
        path: Listener path, for example ``"/mcp"``.
        on_status: Progress callback for provider validation.

    Returns:
        ``<origin><path>`` when the provider has a static origin, else
        ``None``.
    """
    origin = public_origin(config, on_status=on_status)
    if origin is None:
        return None
    normalized = "/" + str(path or "").lstrip("/")
    return origin.rstrip("/") + normalized


def start_provider(
    provider: ConnectivityProvider,
    *,
    config: ConnectivityConfig,
    host: str,
    port: int,
    scheme: str = "http",
    on_status: StatusCallback | None = None,
) -> Exposure:
    """Start *provider*, applying the configured conflict fallback once.

    Args:
        provider: Provider returned by :func:`create_provider`.
        config: The configuration that selected *provider*.
        host: Bound host.
        port: Actual bound TCP port.
        scheme: Local listener scheme, ``http`` or ``https``.
        on_status: Progress callback, used if a fallback provider is built.

    Returns:
        The active exposure.

    Raises:
        ConnectivityError: If the provider (and fallback) cannot start.
    """
    from .errors import ConnectivityConflictError

    try:
        return provider.start(host=host, port=port, scheme=scheme)
    except ConnectivityConflictError:
        fallback_name = provider.fallback_provider
        if not config.fallback or not fallback_name:
            raise
        options = {
            key: value
            for key, value in config.options.items()
            if key in provider.fallback_option_names
        }
        fallback = create_provider(
            ConnectivityConfig(
                provider=fallback_name,
                options=options,
                fallback=False,
            ),
            on_status=on_status,
        )
        if fallback is None:  # pragma: no cover - fallback names are non-none
            raise
        provider.status(f"{provider.name} unavailable; falling back to {fallback.name}")
        return fallback.start(host=host, port=port, scheme=scheme)


__all__ = ["public_origin", "public_url", "start_provider"]
