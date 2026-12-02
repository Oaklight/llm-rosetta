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

import json
from typing import Any, ClassVar

from llm_rosetta_gateway.observability.ops_log import (
    EVENT_CONFIG_CHANGE,
    SEVERITY_INFO,
    SOURCE_CONFIG,
)

from .base import OpsBase, OpsContext

#: Path depth: ``<section>.<name>.<field>``; deeper values stay collapsed.
_MAX_DEPTH = 3

#: Sections whose children are named entities, not settings.
_NAMED_SECTIONS = {"providers": "provider", "models": "model", "shims": "shim"}


def _same(a: Any, b: Any) -> bool:
    """Compare without keeping either side: values never reach the audit row."""
    if type(a) is not type(b):
        return False
    try:
        return json.dumps(a, sort_keys=True, default=str) == json.dumps(
            b, sort_keys=True, default=str
        )
    except (TypeError, ValueError):
        return a == b


def _diff(
    before: Any, after: Any, prefix: str = "", depth: int = 0
) -> list[tuple[str, str]]:
    """Return ``(dotted path, change kind)`` pairs, capped at :data:`_MAX_DEPTH`."""
    if _same(before, after):
        return []
    if (
        not isinstance(before, dict)
        or not isinstance(after, dict)
        or depth >= _MAX_DEPTH
    ):
        return [(prefix, "changed")]

    found: list[tuple[str, str]] = []
    for key in sorted(before.keys() | after.keys()):
        path = f"{prefix}.{key}" if prefix else str(key)
        if key not in before:
            found.append((path, "added"))
        elif key not in after:
            found.append((path, "removed"))
        else:
            found.extend(_diff(before[key], after[key], path, depth + 1))
    return found


def describe_config_change(before: Any, after: Any) -> tuple[str, str, list[str]]:
    """Summarize a saved config edit as ``entity``, ``action`` and field paths.

    Args:
        before: The raw config document before the edit.
        after: The raw config document after the edit.

    Returns:
        The entity the edit touched, the action it performed, and the changed
        field paths.  A no-op returns ``("config", "saved", [])``.
    """
    diff = _diff(before, after)
    if not diff:
        return "config", "saved", []

    sections = {path.split(".", 1)[0] for path, _ in diff}
    section = next(iter(sections)) if len(sections) == 1 else "config"
    entity = _NAMED_SECTIONS.get(section, section)

    kinds = {kind for _, kind in diff}
    entity_level = all(path.count(".") == 1 for path, _ in diff)
    if entity_level and kinds == {"added"}:
        action = "added"
    elif entity_level and kinds == {"removed"}:
        action = "removed"
    else:
        action = "updated"
    return entity, action, [path for path, _ in diff]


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
        fields = ", ".join(self._changed_fields) or "no field changes"
        return f"Config {self._entity} {self._action}: {fields}"

    def _details(self, result: Any) -> dict[str, Any]:
        return {
            "entity": self._entity,
            "action": self._action,
            "changed_fields": list(self._changed_fields),
        }
