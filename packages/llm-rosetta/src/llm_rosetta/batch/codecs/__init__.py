"""Dialect id to the module that reads and writes it.

One name per :data:`~llm_rosetta.formats.batch.DIALECTS` entry.  A dialect
with no module here cannot be reached, which is only ever ``emulated`` (not a
codec — see that module's docstring).
"""

from __future__ import annotations

from types import ModuleType

from llm_rosetta.formats.batch import DIALECTS

from . import anthropic_inline, gemini_file, gemini_inline, openai_file

CODECS: dict[str, ModuleType] = {
    "openai_file": openai_file,
    "anthropic_inline": anthropic_inline,
    "gemini_inline": gemini_inline,
    "gemini_file": gemini_file,
}

assert set(CODECS) == set(DIALECTS), (
    f"batch codec registry {sorted(CODECS)} does not match the declared "
    f"dialects {sorted(DIALECTS)}"
)

__all__ = ["CODECS"]
