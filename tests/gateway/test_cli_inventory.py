"""Every command line entry point, and the area it belongs to (#1704).

``llm-rosetta`` is the one entry point.  What counts as a *user command* is
what a wheel or the binary ships and an operator runs: a console script, or an
area of the dispatcher.  Developer tools (``tools/``, ``scripts/``) are run from
a checkout and never ship, so they are not areas.

``INVENTORY`` is the one place that says, per entry point, its area and its
fate: ``entry`` (the dispatcher), ``alias`` (kept, runs the same code as an
area), ``dropped`` (removed; it must not come back) or ``dev`` (a repository
tool, not a user command).  A new or missing console script or ``python -m``
module fails here and the message says what to add.
"""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest

from llm_rosetta import cli

ROOT = Path(__file__).resolve().parents[2]

#: ``(kind, name)`` -> ``(fate, what it is)``.
INVENTORY: dict[tuple[str, str], tuple[str, str]] = {
    ("script", "llm-rosetta"): ("entry", "the dispatcher: every area"),
    ("script", "llm-rosetta-gateway"): ("alias", "`llm-rosetta serve`"),
    ("module", "packages/llm-rosetta/src/llm_rosetta/__main__.py"): (
        "alias",
        "`python -m llm_rosetta` is `llm-rosetta`",
    ),
    ("script", "llm-rosetta-usage"): ("dropped", "`llm-rosetta gateway usage`"),
    ("script", "llm-rosetta-migrate"): ("dropped", "`llm-rosetta gateway migrate`"),
    ("script", "llm-rosetta-plugins"): ("dropped", "`llm-rosetta ext`"),
    ("module", "packages/llm-rosetta-gateway/src/llm_rosetta_gateway/__main__.py"): (
        "dropped",
        "`python -m llm_rosetta serve`",
    ),
    (
        "module",
        "packages/llm-rosetta-gateway/src/llm_rosetta_gateway/resource_bridge/__main__.py",
    ): ("alias", "`llm-rosetta-gateway resource-bridge`"),
    ("module", "tools/conformance/__main__.py"): (
        "dev",
        "probe harness, never shipped",
    ),
    ("module", "tools/theme_matrix/__main__.py"): (
        "dev",
        "theme matrix harness, never shipped",
    ),
}

FATES = {"entry", "alias", "dropped", "dev"}


def _scripts(pyproject: Path) -> set[str]:
    text = pyproject.read_text()
    match = re.search(r"^\[project\.scripts\]\n(.*?)(?=^\[|\Z)", text, re.M | re.S)
    if match is None:
        return set()
    return set(re.findall(r"^([\w.-]+)\s*=", match.group(1), re.M))


def _modules() -> set[str]:
    found: set[str] = set()
    for base in ("packages", "tools"):
        for path in (ROOT / base).rglob("__main__.py"):
            if "node_modules" in path.parts or "build" in path.parts:
                continue
            found.add(path.relative_to(ROOT).as_posix())
    return found


def _placed(kind: str) -> set[str]:
    return {
        name
        for (k, name), (fate, _) in INVENTORY.items()
        if k == kind and fate != "dropped"
    }


def _dropped(kind: str) -> set[str]:
    return {
        name
        for (k, name), (fate, _) in INVENTORY.items()
        if k == kind and fate == "dropped"
    }


def test_every_console_script_is_placed():
    scripts = set()
    for pyproject in sorted((ROOT / "packages").glob("*/pyproject.toml")):
        scripts |= _scripts(pyproject)
    new = sorted(scripts - _placed("script") - _dropped("script"))
    gone = sorted(_placed("script") - scripts)
    back = sorted(scripts & _dropped("script"))
    assert not new, (
        f"add {new} to INVENTORY as a ('script', name) row: its area and fate"
    )
    assert not gone, (
        f"{gone} is in INVENTORY but no [project.scripts] declares it: drop the row or mark it dropped"
    )
    assert not back, (
        f"{back} was dropped from the CLI and must not be a console script again"
    )


def test_every_python_dash_m_module_is_placed():
    modules = _modules()
    new = sorted(modules - _placed("module"))
    gone = sorted(_placed("module") - modules)
    back = sorted(modules & _dropped("module"))
    assert not new, (
        f"add {new} to INVENTORY as a ('module', path) row: its area and fate"
    )
    assert not gone, (
        f"{gone} is in INVENTORY but the file does not exist: drop the row or mark it dropped"
    )
    assert not back, f"{back} was dropped from the CLI and must not return"


def test_every_entry_has_a_known_fate():
    assert {fate for fate, _ in INVENTORY.values()} <= FATES


def test_an_alias_is_not_a_second_implementation():
    # The gateway script ends in the code ``llm-rosetta serve`` runs.
    from llm_rosetta_gateway import cli as gateway_cli

    text = (ROOT / "packages/llm-rosetta-gateway/pyproject.toml").read_text()
    assert 'llm-rosetta-gateway = "llm_rosetta_gateway:main"' in text
    assert gateway_cli.main is importlib.import_module("llm_rosetta_gateway").main


def test_the_declared_gateway_commands_carry_the_summary_the_binary_registers():
    # The pip install reads a summary from the target's docstring and the
    # binary registers it explicitly; the help lines must be the same text.
    from llm_rosetta_gateway import cli as gateway_cli

    text = (ROOT / "packages/llm-rosetta-gateway/pyproject.toml").read_text()
    declared = dict(
        re.findall(
            r'^(\w+)\s*=\s*"([\w.]+:\w+)"',
            text.split('[project.entry-points."llm_rosetta.commands"]')[1],
            re.M,
        )
    )
    assert set(declared) == {spec.name for spec in gateway_cli._COMMANDS}
    for spec in gateway_cli._COMMANDS:
        module, attr = declared[spec.name].split(":")
        doc = (getattr(importlib.import_module(module), attr).__doc__ or "").strip()
        assert doc.splitlines()[0].strip() == spec.summary, spec.name


def test_the_ext_summary_names_every_ext_verb(capsys):
    # Both sides are read from what a user sees: `ext --help` lists the verbs
    # the parser has, `help` prints the summary.
    cli.main(["ext", "--help"])
    usage = capsys.readouterr().out
    block = usage.split("<action>", 2)[-1].split("options:")[0]
    names = re.findall(r"^ {4}([\w-]+) {2,}\S", block, re.M)
    assert len(names) > 5

    cli.main(["help"])
    line = next(
        row
        for row in capsys.readouterr().out.splitlines()
        if row.lstrip().startswith("ext ")
    )
    missing = [n for n in names if not re.search(rf"\b{re.escape(n)}\b", line)]
    assert missing == []


@pytest.mark.parametrize("name", ["ext", "help"])
def test_each_core_command_is_listed_by_help(name, capsys):
    cli.main(["help"])
    rows = [
        r.split()[0] for r in capsys.readouterr().out.splitlines() if r.startswith("  ")
    ]
    assert name in rows
