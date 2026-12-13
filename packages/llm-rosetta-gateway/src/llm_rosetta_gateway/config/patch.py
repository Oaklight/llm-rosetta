"""Patch helpers for machine-readable config updates.

A patch is a JSON object whose top-level keys name config sections
(providers, models, server, admin, debug, typed *_providers, extensions,
provider_groups, ...).  For object-typed sections the patch is a key-level
merge: only the keys present in the patch are touched, replacing existing
ones whole; absent keys are left alone and nothing is deleted implicitly.
For scalar-top sections (server.*, ...) the same rule applies at the
section level — the patch's value for that section replaces/extends the
section key-by-key.

An explicit ``null`` value for an entry deletes that key from the section,
which is the only way to remove something via a patch.
"""

from __future__ import annotations

from typing import Any

#: A sentinel for "this key was not there", so a stored ``None`` stays distinct.
_MISSING = object()


def _merge_entries(existing: dict[str, Any], incoming: dict[str, Any]) -> list[str]:
    """Merge one section key by key; return the keys it wrote or removed."""
    touched: list[str] = []
    for key, entry in incoming.items():
        if entry is None:
            if existing.pop(key, _MISSING) is not _MISSING:
                touched.append(key)
        elif existing.get(key) != entry:
            existing[key] = entry
            touched.append(key)
    return touched


def _apply_section(
    document: dict[str, Any], section: str, value: Any
) -> list[str] | None:
    """Apply one top-level patch entry; return what changed, or ``None``."""
    if value is None:
        if section not in document:
            return None
        del document[section]
        return ["<deleted section>"]
    existing = document.get(section)
    if isinstance(value, dict) and isinstance(existing, dict):
        touched = _merge_entries(existing, value)
        return sorted(touched) or None
    if existing == value:
        return None
    document[section] = value
    return ["<replaced>"]


def apply_patch(
    document: dict[str, Any], patch: dict[str, Any]
) -> dict[str, list[str]]:
    """Merge *patch* into *document* in place, return changed keys.

    Returns a map section -> list of entry keys that were written or
    removed.  Top-level sections that were not dicts are replaced whole
    and reported similarly.
    """
    if not isinstance(patch, dict):
        raise ValueError("patch must be a JSON object")
    changed: dict[str, list[str]] = {}
    for section, value in patch.items():
        touched = _apply_section(document, section, value)
        if touched:
            changed[section] = touched
    return changed
