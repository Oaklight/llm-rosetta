"""Persist a config change made outside a running gateway."""

from __future__ import annotations

from typing import Any

from ..config.audit import record_save
from ..config.edit import CommitResult, ConfigDraft
from ..config.io import _parse_config_raw


def snapshot(path: str) -> dict[str, Any]:
    """Read the pre-edit file without migration, substitution or write-back."""
    try:
        return _parse_config_raw(path)
    except (FileNotFoundError, ValueError):
        # A replacement may intentionally repair an unreadable document.
        return {}


def commit_draft(draft: ConfigDraft) -> CommitResult:
    """Record successful draft commits from both machine and interactive CLIs."""
    before = snapshot(draft.path)
    result = draft.commit()
    if result.changed:
        record_save(draft.path, before, draft.data)
    return result
