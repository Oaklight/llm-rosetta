"""Persist a config change made outside a running gateway."""

from __future__ import annotations

from typing import Any

from ..config.audit import record_save
from ..config.edit import CommitResult, ConfigDraft, ConfigEditError
from ..config.io import _parse_config_raw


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
