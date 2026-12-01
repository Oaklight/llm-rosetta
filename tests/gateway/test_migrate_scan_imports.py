"""``llm-rosetta gateway migrate --scan`` names the replacement of a removed import (#919).

The scan reads the import statements of ``.py`` files against
``retired_names.RETIRED_MODULES``.  A listed path is reported only when it does
not resolve in the installed core.  The 0.13.0 forwarders removed in 0.14.0
are rows now, so an import of one names the home its warning used to give.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_rosetta.api import retired_names

from llm_rosetta_gateway.config.migrate import migrate_0140 as mig


def _imports(tmp_path: Path, source: str) -> list[tuple]:
    (tmp_path / "app.py").write_text(source)
    return sorted(
        (item.line, item.old, item.new)
        for item in mig.scan_path(tmp_path)
        if item.action == "import"
    )


def test_a_removed_package_import_names_its_replacement(tmp_path, capsys) -> None:
    found = _imports(
        tmp_path,
        "import llm_rosetta.converters.openai_chat\n"
        "from llm_rosetta.converters.anthropic.converter import X\n",
    )

    assert found == [
        (
            1,
            "llm_rosetta.converters.openai_chat",
            "llm_rosetta.converters.llm.chat_completions",
        ),
        (
            2,
            "llm_rosetta.converters.anthropic.converter",
            "llm_rosetta.converters.llm.messages",
        ),
    ]
    assert mig.main(["--scan", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "imports removed module 'llm_rosetta.converters.openai_chat'" in out
    assert "import 'llm_rosetta.converters.llm.chat_completions' instead" in out
    assert "2 removed import(s)" in out


def test_a_removed_submodule_imported_from_its_package(tmp_path) -> None:
    """``from pkg import mod`` is the only spelling that shows a removed submodule."""
    found = _imports(
        tmp_path,
        "from llm_rosetta.converters.base.tools import (\n    batch,\n    ToolChoiceSpec,\n)\n",
    )

    assert found == [
        (1, "llm_rosetta.converters.base.tools.batch", "llm_rosetta.ir.tools.batch")
    ]


def test_a_path_without_replacement_says_so(tmp_path) -> None:
    (tmp_path / "app.py").write_text("from llm_rosetta.provider_names import x\n")

    [item] = [i for i in mig.scan_path(tmp_path) if i.action == "import"]

    assert item.new is None
    assert "has no public replacement" in item.detail


def test_a_listed_path_that_still_resolves_is_not_reported(
    tmp_path, monkeypatch
) -> None:
    """A row whose path still exists is silent, whatever the table says."""
    rows = (
        retired_names.RetiredModule("llm_rosetta.formats", "llm_rosetta.api"),
        *retired_names.RETIRED_MODULES,
    )
    monkeypatch.setattr(retired_names, "RETIRED_MODULES", rows)

    found = _imports(
        tmp_path,
        "import llm_rosetta.formats\n"
        "from llm_rosetta.formats import catalog\n"
        "import llm_rosetta.converters.openai_chat\n",
    )

    assert [old for _, old, _ in found] == ["llm_rosetta.converters.openai_chat"]


def test_every_row_that_still_resolves_is_silent(tmp_path) -> None:
    """The real table: only rows whose path is gone produce an item."""
    lines = [f"import {row.path}" for row in retired_names.RETIRED_MODULES]
    found = _imports(tmp_path, "\n".join(lines) + "\n")

    reported = {old for _, old, _ in found}
    for row in retired_names.RETIRED_MODULES:
        assert (row.path in reported) is (not mig._resolves(row.path)), row.path


def test_relative_imports_and_unparsable_files_are_skipped(tmp_path) -> None:
    (tmp_path / "rel.py").write_text("from .openai_chat import x\n")
    (tmp_path / "broken.py").write_text(
        "import llm_rosetta.converters.openai_chat\ndef (\n"
    )

    assert [i for i in mig.scan_path(tmp_path) if i.action == "import"] == []


def test_a_removed_forwarder_import_names_the_home_its_warning_named(
    tmp_path, capsys
) -> None:
    found = _imports(
        tmp_path,
        "import llm_rosetta.types.ir\n"
        "from llm_rosetta.converters.base.context import ConversionContext\n"
        "import llm_rosetta.auto_detect\n",
    )

    assert found == [
        (1, "llm_rosetta.types.ir", "llm_rosetta.ir.model"),
        (
            2,
            "llm_rosetta.converters.base.context",
            "llm_rosetta.ir.context",
        ),
        (3, "llm_rosetta.auto_detect", "llm_rosetta"),
    ]
    assert mig.main(["--scan", str(tmp_path)]) == 1
    assert "3 removed import(s)" in capsys.readouterr().out


#: Every 0.13.0 path removed in 0.14.0 and the home its warning named.
FORWARDER_IMPORTS = [
    ("llm_rosetta.auto_detect", "llm_rosetta"),
    ("llm_rosetta.capabilities", None),
    ("llm_rosetta.converters.base.context", "llm_rosetta.ir.context"),
    ("llm_rosetta.gateway", "llm_rosetta_gateway"),
    (
        "llm_rosetta.observability",
        "llm_rosetta_gateway.observability",
    ),
    ("llm_rosetta.routing", "llm_rosetta.contracts.routing"),
    ("llm_rosetta.shims.providers", "llm_rosetta.api"),
    ("llm_rosetta.types.ir", "llm_rosetta.ir.model"),
]


@pytest.mark.parametrize(("old", "new"), FORWARDER_IMPORTS)
def test_every_removed_forwarder_import_is_reported(tmp_path, old, new) -> None:
    found = _imports(tmp_path, f"import {old}\n")

    assert found == [(1, old, new)], old
