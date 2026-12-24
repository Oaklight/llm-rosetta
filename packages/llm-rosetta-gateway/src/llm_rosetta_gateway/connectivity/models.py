"""Provider-neutral connectivity exposure models."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Exposure:
    """One active public exposure of the local listener.

    Attributes:
        provider: Provider name that created the exposure.
        origin: Public origin clients use, without a trailing slash.
        stop: Idempotent callback that tears the provider down and releases
            any resources it holds.
        is_alive: Optional liveness probe for a provider-owned child process.
            ``None`` means the exposure is considered alive until stopped.
        exit_reason: Phrase appended to the provider name when ``is_alive``
            reports an unexpected exit.
    """

    provider: str
    origin: str
    stop: Callable[[], None]
    is_alive: Callable[[], bool] | None = None
    exit_reason: str = "process exited"

    def alive(self) -> bool:
        """Whether the exposure still believes its tunnel is running."""
        if self.is_alive is None:
            return True
        try:
            return bool(self.is_alive())
        except Exception:  # pragma: no cover - defensive probe
            return False

    def close(self) -> None:
        """Stop the exposure; equivalent to :attr:`stop`."""
        self.stop()

    def as_dict(self) -> dict[str, Any]:
        """Return the public record of this exposure."""
        return {"provider": self.provider, "origin": self.origin}


@dataclass(frozen=True)
class ConnectivityConfig:
    """Provider selection and provider-specific options.

    ``options`` is deliberately an opaque mapping: each provider validates
    the keys it owns, so a new provider can be added without changing the
    gateway or CLI plumbing.

    Attributes:
        provider: Provider name, or ``"none"`` to disable exposure.
        options: Provider-specific options.
        fallback: When true, a provider conflict may fall back to its
            declared ``fallback_provider``.
    """

    provider: str = "none"
    options: Mapping[str, Any] = field(default_factory=dict)
    fallback: bool = False

    @property
    def enabled(self) -> bool:
        """Whether an exposure is requested."""
        return (
            bool(str(self.provider or "").strip())
            and str(self.provider).strip().lower() != "none"
        )


__all__ = ["ConnectivityConfig", "Exposure"]
