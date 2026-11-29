"""Errors a writer raises when its wire cannot express the IR it was given.

A conversion is not an isomorphism: a dialect may have no form for a field,
a part or a terminal state.  Most of those losses are reported as warnings —
the item is dropped and the rest of the turn still goes out.  A *terminal
state* is different: a response that ended because the upstream failed
cannot be written as a normal turn without telling the client the request
succeeded.  Those raise, and the error carries the payload a caller needs to
log, dump and map it instead of parsing a message string.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ...ir.primitives.finish_reason import FAILURE_REASONS


class UnrepresentableFinishReason(ValueError):
    """A terminal turn this dialect has no way to express.

    Chat Completions, for instance, has no finish reason for a generation
    that ended in an error or was cancelled.  The alternatives to raising are
    equally wrong: ``stop`` hides a failed request, ``end_turn`` says the model
    finished, and inventing a reason would put a word on the wire the vendor
    never sends.

    The payload rides as attributes so a gateway can dump it and choose a
    status code without ``json.loads`` on a string.

    Attributes:
        reason: The IR finish reason, e.g. ``"error"`` or ``"cancelled"``.
        response_id: The response the reason belongs to.
        provider_metadata: Upstream metadata recorded with the reason.
    """

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        response_id: str = "",
        provider_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Build the error from its message and the reason it is about."""
        self.reason = reason
        self.response_id = response_id
        self.provider_metadata = dict(provider_metadata or {})
        super().__init__(message)


def unrepresentable_finish_reason(
    dialect: str,
    reason: str,
    *,
    response_id: str = "",
    provider_metadata: Mapping[str, Any] | None = None,
) -> UnrepresentableFinishReason:
    """Build the error a writer raises for a reason its wire cannot carry.

    Shared by every dialect so the refusal is worded and shaped the same way
    wherever it comes from, and a caller can match on ``cannot represent``
    without knowing which writer refused.

    Args:
        dialect: The target dialect, e.g. ``"Chat Completions"``.
        reason: The IR finish reason that has no wire form there.
        response_id: The response the reason belongs to.
        provider_metadata: Upstream metadata recorded with the reason.

    Returns:
        The error, ready to raise.
    """
    return UnrepresentableFinishReason(
        f"{dialect} cannot represent a response ending with {reason!r} "
        f"(response_id={response_id!r})",
        reason=reason,
        response_id=response_id,
        provider_metadata=provider_metadata,
    )


def require_representable_finish_reason(
    dialect: str,
    reason: str,
    *,
    response_id: str = "",
    provider_metadata: Mapping[str, Any] | None = None,
) -> None:
    """Raise when *reason* is a terminal failure the dialect cannot express.

    Every writer that has no wire form for a failed or cancelled turn uses
    this instead of keeping its own copy of the check.

    Args:
        dialect: The target dialect, e.g. ``"Chat Completions"``.
        reason: The IR finish reason to write.
        response_id: The response the reason belongs to.
        provider_metadata: Upstream metadata recorded with the reason.

    Raises:
        UnrepresentableFinishReason: For ``error`` and ``cancelled``.
    """
    if reason in FAILURE_REASONS:
        raise unrepresentable_finish_reason(
            dialect,
            reason,
            response_id=response_id,
            provider_metadata=provider_metadata,
        )


class ConversionError(Exception):
    """Raised when a conversion phase fails.

    Attributes:
        phase: Which pipeline phase failed (``"source_to_ir"``,
            ``"ir_to_target"``, ``"permission_check"``, ``"response_to_ir"``,
            ``"ir_to_source"``).
        reason: The terminal reason that could not be expressed, when the
            failure is one (``"error"`` / ``"cancelled"``); else ``""``.
        response_id: The upstream response the failure belongs to, when the
            converter named one.
        provider_metadata: Metadata the converter carried with the failure.
    """

    def __init__(
        self,
        message: str,
        phase: str,
        *,
        reason: str = "",
        response_id: str = "",
        provider_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.phase = phase
        self.reason = reason
        self.response_id = response_id
        self.provider_metadata = dict(provider_metadata or {})
        super().__init__(message)
