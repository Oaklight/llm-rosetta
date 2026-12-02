"""Audited control-plane changes to content capture and profiling.

Enabling capture exposes request bodies, so the toggle needs a row even
though it changes no config file.  These operations record the action and the
request budget or row count — never a captured body or a profile result.
"""

from __future__ import annotations

from typing import Any, ClassVar

from llm_rosetta_gateway.observability.ops_log import (
    EVENT_CAPTURE_CHANGE,
    EVENT_PROFILING_CHANGE,
    SEVERITY_INFO,
    SOURCE_ADMIN,
)

from .base import OpsBase, OpsContext


class _DiagnosticsChange(OpsBase):
    """Shared shape for a capture or profiling toggle."""

    severity: ClassVar[str] = SEVERITY_INFO
    source: ClassVar[str] = SOURCE_ADMIN

    __slots__ = ("_action", "_extra")

    def __init__(self, ctx: OpsContext, *, action: str, **extra: Any) -> None:
        super().__init__(ctx)
        self._action = action
        self._extra = extra

    async def _run(self) -> None:
        return None

    def _message(self, result: Any) -> str:
        return f"{self._label()} {self._action.replace('_', ' ')}"

    def _label(self) -> str:
        raise NotImplementedError

    def _details(self, result: Any) -> dict[str, Any]:
        return {"action": self._action, **self._extra}


class OpsCaptureChange(_DiagnosticsChange):
    """Record a capture toggle or a clear of captured results."""

    event_type: ClassVar[str] = EVENT_CAPTURE_CHANGE

    def _label(self) -> str:
        return "Content capture"


class OpsProfilingChange(_DiagnosticsChange):
    """Record a profiling toggle or a clear of profiling results."""

    event_type: ClassVar[str] = EVENT_PROFILING_CHANGE

    def _label(self) -> str:
        return "Profiling"
