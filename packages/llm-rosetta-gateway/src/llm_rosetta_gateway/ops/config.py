"""Audited config edits: which field paths changed, never the values written.

The admin routes all save through one helper, so the audit belongs there too:
a route cannot forget to record its edit.  The diff is deliberately shallow —
top-level sections, named providers and models, and their direct key paths.
It can say "``providers.a.base_url`` changed" and "``models.m`` was removed";
it cannot say which key inside ``providers.a.credential`` changed, and it does
not follow list items or compare file order.  That is the point: the deeper a
document gets, the likelier it holds a secret, and a field path is all an
audit trail needs.
"""

from __future__ import annotations

from typing import Any, ClassVar

from llm_rosetta_gateway.observability.ops_log import (
    EVENT_CONFIG_CHANGE,
    SEVERITY_INFO,
    SOURCE_CONFIG,
)

from ..config.audit import (
    change_message,
    change_details,
    describe_config_change as describe_config_change,
)
from .base import OpsBase, OpsContext


class OpsConfigChange(OpsBase):
    """Record one admin config save: the entity, action and changed field paths."""

    event_type: ClassVar[str] = EVENT_CONFIG_CHANGE
    severity: ClassVar[str] = SEVERITY_INFO
    source: ClassVar[str] = SOURCE_CONFIG

    __slots__ = ("_entity", "_action", "_changed_fields")

    def __init__(
        self,
        ctx: OpsContext,
        *,
        entity: str,
        action: str,
        changed_fields: list[str],
    ) -> None:
        super().__init__(ctx)
        self._entity = entity
        self._action = action
        self._changed_fields = changed_fields

    async def _run(self) -> None:
        return None

    def _message(self, result: Any) -> str:
        return change_message(self._entity, self._action, self._changed_fields)

    def _details(self, result: Any) -> dict[str, Any]:
        return change_details(self._entity, self._action, self._changed_fields)
