"""Transport between Mansio ``resource.*`` envelopes and the job manager.

Importing this package does not import ``mansio-client``.  The CLI does that
lazily, so the gateway keeps working when the optional dependency is absent.
"""

from __future__ import annotations

from .backend import JobBackend, JobLike, JobManagerBackend
from .bridge import BridgeConfig, BridgeConfigError, ResourceBridge, dedupe_key
from .cursors import (
    CursorStore,
    CursorStoreError,
    FileCursorStore,
    MemoryCursorStore,
)
from .envelope import EnvelopeError, RequestEnvelope, parse_request

__all__ = [
    "BridgeConfig",
    "BridgeConfigError",
    "CursorStore",
    "CursorStoreError",
    "EnvelopeError",
    "FileCursorStore",
    "JobBackend",
    "JobLike",
    "JobManagerBackend",
    "MemoryCursorStore",
    "RequestEnvelope",
    "ResourceBridge",
    "dedupe_key",
    "parse_request",
]
