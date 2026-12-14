"""The IR data model's compatibility level (#74)."""

from __future__ import annotations

#: The IR data model's compatibility level.  It rises when a change to the IR
#: types means an IR value written at the old level cannot be read at the new
#: one; an added optional field does not raise it.  Re-exported from
#: :mod:`llm_rosetta.ir.model` and :mod:`llm_rosetta.contracts`.
#:
#: Two checks enforce the rise.  ``scripts/dev/public_api_diff.py`` (the
#: ``public-api-diff`` job) fails a breaking finding in
#: ``llm_rosetta.ir.model`` — a removed or retyped name — unless this level is
#: above the latest release's.  ``tests/test_ir_version.py`` compares every
#: class's field annotations and every alias against a snapshot keyed by this
#: level, because the diff cannot see annotations; it fails until the change
#: is written down, and its message says whether a rise is needed.
IR_VERSION = 1

__all__ = ["IR_VERSION"]
