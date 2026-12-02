"""Audited admin control of background jobs."""

from __future__ import annotations

from typing import Any, ClassVar

from llm_rosetta_gateway.observability.ops_log import (
    EVENT_JOB_ACTION,
    SEVERITY_INFO,
    SOURCE_ADMIN,
)

from .base import OpsBase, OpsContext


class OpsJobAction(OpsBase):
    """Record a cancel or retry an operator asked a job to perform."""

    event_type: ClassVar[str] = EVENT_JOB_ACTION
    severity: ClassVar[str] = SEVERITY_INFO
    source: ClassVar[str] = SOURCE_ADMIN

    __slots__ = ("_job_id", "_action")

    def __init__(self, ctx: OpsContext, *, job_id: str, action: str) -> None:
        super().__init__(ctx)
        self._job_id = job_id
        self._action = action

    async def _run(self) -> None:
        return None

    def _message(self, result: Any) -> str:
        return f"Job {self._job_id} {self._action}"

    def _details(self, result: Any) -> dict[str, Any]:
        return {"job_id": self._job_id, "action": self._action}
