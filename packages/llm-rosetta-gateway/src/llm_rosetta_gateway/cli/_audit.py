"""Persist changes made outside a running gateway."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config.audit import record_save
from ..config.edit import CommitResult, ConfigDraft, ConfigEditError
from ..config.io import _parse_config_raw
from ..config.migrate.layout import offline_gateway_data
from ..observability.ops_log import (
    EVENT_KEY_CREATE,
    EVENT_KEY_DELETE,
    EVENT_KEY_ROTATE,
    SEVERITY_INFO,
    SOURCE_KEYS,
    OpsLogEntry,
)
from ..observability.persistence.ops_log import append_offline_entry


class KeyAuditError(Exception):
    """The key store changed but the audit insert did not."""


def snapshot(path: str) -> dict[str, Any] | None:
    """Read the pre-edit file without migration, substitution or write-back."""
    try:
        document = _parse_config_raw(path)
        return document if isinstance(document, dict) else None
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        # A replacement may intentionally repair an unreadable document.
        return None


def audit_editor_save(
    path: str, before: dict[str, Any] | None, data_dir: str | None = None
) -> None:
    """Require a readable after-document before recording an editor save."""
    try:
        after = _parse_config_raw(path)
    except (OSError, ValueError) as exc:
        raise ConfigEditError(
            "Edited config is not a readable, valid JSONC object."
        ) from exc
    if not isinstance(after, dict):
        raise ConfigEditError("Edited config must be a valid JSONC object.")
    record_save(path, before, after, data_dir=data_dir)


def commit_draft(draft: ConfigDraft) -> CommitResult:
    """Record successful draft commits from both machine and interactive CLIs."""
    before = snapshot(draft.path)
    result = draft.commit()
    if result.changed:
        record_save(draft.path, before, draft.data)
    return result


def _key_log_payload(
    event_type: str, key_id: str, label: str | None
) -> tuple[str, dict[str, Any]]:
    """Return the admin ops row's message and value-free details."""
    if event_type == EVENT_KEY_CREATE:
        return (
            f"API key created: {label or '(no label)'}",
            {"key_id": key_id, "label": label or ""},
        )
    if event_type in (EVENT_KEY_DELETE, EVENT_KEY_ROTATE):
        action = "deleted" if event_type == EVENT_KEY_DELETE else "rotated"
        return (
            f"API key {action}: {label or key_id}",
            {"key_id": key_id, "label": label},
        )
    raise ValueError(f"not a key mutation event: {event_type!r}")


def record_key_change(
    data_dir: str,
    *,
    event_type: str,
    key_id: str,
    label: str | None,
    completed: str,
) -> None:
    """Append one value-free key mutation row from an offline CLI command."""
    message, details = _key_log_payload(event_type, key_id, label)
    entry = OpsLogEntry.create(
        event_type=event_type,
        severity=SEVERITY_INFO,
        source=SOURCE_KEYS,
        message=message,
        details=details,
    )
    try:
        with offline_gateway_data(Path(data_dir)) as directory:
            append_offline_entry(str(directory), entry.to_dict())
    except Exception as exc:
        raise KeyAuditError(
            f"{completed}, but its audit row could not be written."
        ) from exc
