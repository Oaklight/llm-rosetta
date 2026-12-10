"""Startup points core at the ROOT's extensions directory (#1703 E6, #2070)."""

from __future__ import annotations

import os
from pathlib import Path

from _ext_wheels import build_wheel
from llm_rosetta.api import extensions_dir, get_shim, install_wheel
from llm_rosetta_gateway import cli


def _raw(tmp_path: Path) -> dict:
    return {"providers": {}, "server": {"data_dir": str(tmp_path / "state")}}


def _root(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("LLM_ROSETTA_EXTENSIONS_DIR", raising=False)
    monkeypatch.setenv("LLM_ROSETTA_HOME", str(tmp_path / "root"))


def test_startup_chooses_the_roots_extensions_folder(tmp_path, monkeypatch):
    _root(monkeypatch, tmp_path)
    seen: list[object] = []
    monkeypatch.setattr(
        cli, "apply_shim_sources", lambda raw, path: seen.append(raw) or "report"
    )

    result = cli._apply_shim_sources_or_exit(_raw(tmp_path), str(tmp_path / "c.jsonc"))

    assert extensions_dir() == tmp_path / "root" / "extensions"
    # Nothing is installed there and no source is configured: no rebuild.
    assert result is None and seen == []


def test_an_extension_already_in_that_folder_is_loaded_without_a_shims_section(
    tmp_path, monkeypatch
):
    _root(monkeypatch, tmp_path)
    target = tmp_path / "root" / "extensions"
    target.mkdir(parents=True)
    install_wheel(build_wheel("acme", "0.1.0", ["acme--chat_completions"]), dest=target)
    assert get_shim("acme--chat_completions") is None

    report = cli._apply_shim_sources_or_exit(_raw(tmp_path), str(tmp_path / "c.jsonc"))

    assert report is not None
    assert get_shim("acme--chat_completions") is not None


def test_startup_puts_the_tools_bin_first_on_path(tmp_path, monkeypatch):
    from llm_rosetta_gateway.config.settings import configure_extensions

    _root(monkeypatch, tmp_path)
    tools_bin = tmp_path / "root" / "tools" / "bin"
    tools_bin.mkdir(parents=True)
    monkeypatch.setenv("PATH", "/usr/bin")

    configure_extensions()
    configure_extensions()

    assert os.environ["PATH"].split(os.pathsep)[0] == str(tools_bin)
    assert os.environ["PATH"].split(os.pathsep).count(str(tools_bin)) == 1
