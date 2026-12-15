"""Value-free config change descriptions and the offline audit writer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..observability.ops_log import (
    EVENT_CONFIG_CHANGE,
    SEVERITY_INFO,
    SOURCE_CONFIG,
    OpsLogEntry,
)
from ..observability.persistence.ops_log import append_offline_entry
from .edit import ConfigEditError
from .io import _substitute_env_vars
from .migrate.layout import offline_gateway_data
from .settings import resolve_data_dir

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


def change_message(entity: str, action: str, fields: list[str]) -> str:
    """Format a saved config edit without including field values."""
    return f"Config {entity} {action}: {', '.join(fields) or 'no field changes'}"


def change_details(entity: str, action: str, fields: list[str]) -> dict[str, Any]:
    """Return the same structured fields for online and offline edits."""
    return {"entity": entity, "action": action, "changed_fields": list(fields)}


class ConfigAuditError(ConfigEditError):
    """The config write succeeded but the audit insert did not."""


def _audit_data_dir(path: str, after: dict[str, Any], override: str | None) -> Path:
    # serve applies CLI overrides *after* expanding the config, then anchors
    # relative paths at the config, not the process working directory.
    if override:
        return Path(resolve_data_dir(override, path))
    server = after.get("server", {})
    if not isinstance(server, dict):
        raise ValueError("server must be an object")
    configured = server.get("data_dir")
    if configured is not None and not isinstance(configured, str):
        raise ValueError("server.data_dir must be a string")
    return Path(
        resolve_data_dir(_substitute_env_vars(configured) if configured else None, path)
    )


def record_save(
    path: str,
    before: dict[str, Any] | None,
    after: dict[str, Any],
    *,
    data_dir: str | None = None,
) -> None:
    """Append one value-free row for a completed CLI edit."""
    if before is None:
        entity, action, fields = "config", "repaired", []
        message = "Config document repaired"
    else:
        entity, action, fields = describe_config_change(before, after)
        if not fields:
            return
        message = change_message(entity, action, fields)

    entry = OpsLogEntry.create(
        event_type=EVENT_CONFIG_CHANGE,
        severity=SEVERITY_INFO,
        source=SOURCE_CONFIG,
        message=message,
        details=change_details(entity, action, fields),
    )
    try:
        with offline_gateway_data(_audit_data_dir(path, after, data_dir)) as directory:
            append_offline_entry(str(directory), entry.to_dict())
    except Exception as exc:
        raise ConfigAuditError(
            "Config was saved, but its audit row could not be written."
        ) from exc
