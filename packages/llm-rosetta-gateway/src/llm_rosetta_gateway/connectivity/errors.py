"""Exceptions raised by connectivity exposures."""

from __future__ import annotations


class ConnectivityError(RuntimeError):
    """A provider could not start or keep an exposure alive."""


class ConnectivityConflictError(ConnectivityError):
    """A fixed tunnel is already owned by another live process."""


__all__ = ["ConnectivityConflictError", "ConnectivityError"]
