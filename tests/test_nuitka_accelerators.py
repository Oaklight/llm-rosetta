"""The Nuitka binary ships the C accelerators of the standard library.

Nuitka does not follow an import written inside ``try/except ImportError``, so a
standalone build drops ``_json`` and ``_bisect`` unless the recipe names them.
The 0.14.3 production binary had no ``_json.so``: ``json`` ran its pure-Python
scanner and encoder, which held about a third of the gateway's GIL time in a
``py-spy`` profile.  This test reads the Makefile's two flag lists
(``build-binary`` and ``build-binary-musl``) and fails when either one lacks an
accelerator listed in ``ACCELERATORS``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

MAKEFILE = (Path(__file__).resolve().parents[1] / "Makefile").read_text(
    encoding="utf-8"
)

#: Modules whose absence turns a C implementation into a Python one.
ACCELERATORS = ("_json", "_bisect")


def _variable(name: str) -> str:
    match = re.search(rf"^{name} :=(.*)$", MAKEFILE, re.MULTILINE)
    assert match, f"{name} is not defined in the Makefile"
    return match.group(1)


def _recipe(target: str) -> str:
    lines = MAKEFILE.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"{target}:"))
    end = next(
        i for i in range(start + 1, len(lines)) if re.match(r"^[a-z][a-z-]*:", lines[i])
    )
    return "\n".join(lines[start:end])


@pytest.mark.parametrize("module", ACCELERATORS)
def test_the_accelerator_variable_names_the_module(module):
    assert f"--include-module={module}" in _variable("NUITKA_ACCELERATORS")


def test_the_native_flags_use_the_accelerator_variable():
    start = MAKEFILE.index("NUITKA_FLAGS =")
    block = MAKEFILE[start : MAKEFILE.index("\n\n", start)]
    assert "$(NUITKA_ACCELERATORS)" in block


def test_the_musl_recipe_uses_the_accelerator_variable():
    assert "$(NUITKA_ACCELERATORS)" in _recipe("build-binary-musl")
