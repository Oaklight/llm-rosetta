"""Audited provider credential lifecycle changes.

An install, removal, browser sign-in or refresh changes which account the
gateway can use.  The event names the provider and the action; neither the
credential record nor any token, digest or callback URL reaches the log.
"""

from __future__ import annotations

from typing import Any, ClassVar

from llm_rosetta_gateway.observability.ops_log import (
    EVENT_CREDENTIAL_CHANGE,
    SEVERITY_INFO,
    SOURCE_AUTH,
)

from .base import OpsBase, OpsContext


class OpsCredentialChange(OpsBase):
    """Record a credential lifecycle action for one provider."""

    event_type: ClassVar[str] = EVENT_CREDENTIAL_CHANGE
    severity: ClassVar[str] = SEVERITY_INFO
    source: ClassVar[str] = SOURCE_AUTH

    __slots__ = ("_provider", "_action")

    def __init__(self, ctx: OpsContext, *, provider: str, action: str) -> None:
        super().__init__(ctx)
        self._provider = provider
        self._action = action

    async def _run(self) -> None:
        return None

    def _message(self, result: Any) -> str:
        return f"Credential {self._action} for provider {self._provider}"

    def _details(self, result: Any) -> dict[str, Any]:
        return {"provider": self._provider, "action": self._action}
