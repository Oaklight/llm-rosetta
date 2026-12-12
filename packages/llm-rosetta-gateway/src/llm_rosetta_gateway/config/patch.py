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
        if value is None:
            if section in document:
                del document[section]
                changed[section] = ["<deleted section>"]
            continue
        existing = document.get(section)
        if isinstance(value, dict) and isinstance(existing, dict):
            touched: list[str] = []
            for key, entry in value.items():
                if entry is None:
                    if key in existing:
                        del existing[key]
                        touched.append(key)
                else:
                    if existing.get(key) != entry:
                        existing[key] = entry
                        touched.append(key)
            if touched:
                changed[section] = sorted(touched)
        else:
            if existing != value:
                document[section] = value
                changed[section] = ["<replaced>"]
    return changed
