"""Provider base class and registry for connectivity exposures.

A provider owns one way of making a loopback HTTP listener reachable from
outside the host (Cloudflare tunnel, Tailscale Funnel, and so on).  The
gateway only depends on :class:`ConnectivityProvider` and the registry, so a
new provider registers itself once and gets CLI/config validation, lifecycle
management and fallback handling for free.

To add a provider, subclass :class:`ConnectivityProvider`, set ``name`` and
decorate the class with :func:`register_provider`, then import the module from
:mod:`llm_rosetta_gateway.connectivity`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from typing import Any, ClassVar

from .models import ConnectivityConfig, Exposure

StatusCallback = Callable[[str], None]


class ConnectivityProvider(ABC):
    """Base class for one connectivity provider.

    Args:
        options: Provider-specific options.  Each provider validates the
            keys it accepts in :meth:`validate`.
        on_status: Optional callback for human-readable progress messages.
    """

    name: ClassVar[str] = ""
    #: Provider tried for ``ConnectivityConfig.fallback`` after a conflict.
    fallback_provider: ClassVar[str | None] = None
    #: Option keys preserved when falling back to ``fallback_provider``.
    fallback_option_names: ClassVar[frozenset[str]] = frozenset()

    def __init__(
        self,
        options: Mapping[str, Any] | None = None,
        *,
        on_status: StatusCallback | None = None,
    ) -> None:
        self.options = dict(options or {})
        self._on_status = on_status or (lambda message: None)

    @property
    def public_origin(self) -> str | None:
        """Origin known before the listener binds, if the provider has one."""
        return None

    def status(self, message: str) -> None:
        """Report one progress message to the configured callback."""
        self._on_status(message)

    def check_options(self, allowed: frozenset[str]) -> None:
        """Reject option keys this provider does not understand.

        Raises:
            ValueError: If an unknown key is present.
        """
        unknown = sorted(set(self.options) - allowed)
        if unknown:
            names = ", ".join(repr(key) for key in unknown)
            known = ", ".join(sorted(allowed)) or "(none)"
            raise ValueError(
                f"unknown option(s) for connectivity provider {self.name!r}: "
                f"{names}; accepted: {known}"
            )

    @abstractmethod
    def validate(self) -> None:
        """Validate options and prepare resources needed before binding.

        Raises:
            ValueError: If options are incomplete or malformed.
            FileNotFoundError: If a configured executable or secret file is
                missing.
        """

    @abstractmethod
    def start(self, *, host: str, port: int, scheme: str = "http") -> Exposure:
        """Expose the listener bound to *host*:*port*.

        Args:
            host: Address the gateway bound (may be ``0.0.0.0``).
            port: Actual bound TCP port.
            scheme: Clear-text scheme the local listener speaks, ``http`` or
                ``https``.

        Returns:
            The active exposure.

        Raises:
            ConnectivityConflictError: If a fixed target is owned elsewhere.
            ConnectivityError: If the provider fails to start.
        """


#: Registered providers, keyed by their public name.
_PROVIDERS: dict[str, type[ConnectivityProvider]] = {}


def register_provider(
    provider_cls: type[ConnectivityProvider],
) -> type[ConnectivityProvider]:
    """Register a provider class under its ``name``.

    Args:
        provider_cls: Concrete :class:`ConnectivityProvider` subclass.

    Returns:
        The class, so this works as a decorator.

    Raises:
        ValueError: If the class has no usable name or reuses ``"none"``.
    """
    name = str(getattr(provider_cls, "name", "") or "").strip().lower()
    if not name:
        raise ValueError("connectivity provider must define a non-empty name")
    if name == "none":
        raise ValueError("'none' is reserved and cannot be a provider name")
    provider_cls.name = name
    _PROVIDERS[name] = provider_cls
    return provider_cls


def unregister_provider(name: str) -> None:
    """Remove a provider registration, if present."""
    _PROVIDERS.pop(str(name).strip().lower(), None)


def available_providers() -> tuple[str, ...]:
    """Return ``"none"`` followed by every registered provider name."""
    return ("none", *sorted(_PROVIDERS))


def create_provider(
    config: ConnectivityConfig | None,
    *,
    on_status: StatusCallback | None = None,
) -> ConnectivityProvider | None:
    """Build and validate the provider selected by *config*.

    Args:
        config: Connectivity configuration, or ``None``.
        on_status: Progress callback forwarded to the provider.

    Returns:
        ``None`` when exposure is disabled, else a validated provider.

    Raises:
        ValueError: If the provider name is unknown or its options are
            invalid.
    """
    if config is None or not config.enabled:
        return None
    name = str(config.provider).strip().lower()
    provider_cls = _PROVIDERS.get(name)
    if provider_cls is None:
        raise ValueError(
            f"unknown connectivity provider {name!r}; supported: "
            f"{', '.join(available_providers())}"
        )
    provider = provider_cls(config.options, on_status=on_status)
    provider.validate()
    return provider


__all__ = [
    "ConnectivityProvider",
    "StatusCallback",
    "available_providers",
    "create_provider",
    "register_provider",
    "unregister_provider",
]
