"""The one-shot migration from the pre-ROOT layout (#2070).

The migration runs once, writes ``state/migrated.json``, and never searches
the old locations again.  These cases pin the four things an operator relies
on: files land where the new code reads them, SQLite travels with its
sidecars, a conflict is archived instead of overwritten, and a second start
does nothing.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pytest

from llm_rosetta_gateway.config.migrate.layout import migrate_layout


@pytest.fixture(autouse=True)
def _legacy_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(home / ".cache"))
    monkeypatch.setenv("LLM_ROSETTA_HOME", str(tmp_path / "root"))
    monkeypatch.chdir(tmp_path)
    return home


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _legacy_gateway(home: Path) -> Path:
    return home / ".config" / "llm-rosetta-gateway"


def _legacy_core(home: Path) -> Path:
    return home / ".config" / "llm-rosetta"


def _root(tmp_path: Path) -> Path:
    return tmp_path / "root"


def test_config_data_extensions_tools_and_cache_move(tmp_path, _legacy_home):
    legacy = _legacy_gateway(_legacy_home)
    _write(legacy / "config.jsonc", "{}")
    _write(legacy / "data" / "acp" / "claude--messages" / "claude" / "settings.json")
    _write(legacy / "data" / "extensions" / "llm_rosetta_ext" / "acme" / "x.py")
    _write(legacy / "data" / "tools" / "bin" / "claude")
    _write(legacy / "shims-cache" / "manifests" / "src-1" / "index.json")
    _write(
        _legacy_home
        / ".cache"
        / "llm-rosetta"
        / "shims"
        / "manifests"
        / "src-2"
        / "index.json"
    )
    _write(_legacy_core(_legacy_home) / "acp" / "agy" / "settings.json")
    _write(_legacy_core(_legacy_home) / "argo.jsonc", "{}")
    _write(_legacy_core(_legacy_home) / "asksage.jsonc", "{}")

    result = migrate_layout()

    root = _root(tmp_path)
    assert result.migrated and not result.errors
    assert (root / "config.jsonc").is_file()
    assert (
        root / "data" / "lanes" / "claude--messages" / "claude" / "settings.json"
    ).is_file()
    assert (root / "extensions" / "llm_rosetta_ext" / "acme" / "x.py").is_file()
    assert (root / "tools" / "bin" / "claude").is_file()
    assert (root / "cache" / "manifests" / "src-1" / "index.json").is_file()
    assert (root / "cache" / "manifests" / "src-2" / "index.json").is_file()
    assert (root / "data" / "lanes" / "agy" / "settings.json").is_file()
    assert (root / "argo.jsonc").is_file() and (root / "asksage.jsonc").is_file()
    assert not (legacy / "config.jsonc").exists()
    assert not (legacy / "data").exists()


def test_sqlite_moves_with_its_sidecars(tmp_path, _legacy_home):
    legacy = _legacy_gateway(_legacy_home)
    db = legacy / "data" / "gateway.db"
    db.parent.mkdir(parents=True)
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (v TEXT)")
    conn.execute("INSERT INTO t VALUES ('x')")
    conn.commit()
    conn.close()
    _write(db.with_name("gateway.db-wal"), "wal")
    _write(db.with_name("gateway.db-shm"), "shm")

    result = migrate_layout()

    moved = _root(tmp_path) / "data" / "gateway.db"
    assert result.errors == []
    assert moved.is_file()
    assert (moved.with_name("gateway.db-wal")).is_file()
    assert (moved.with_name("gateway.db-shm")).is_file()
    assert not db.exists()


def test_a_conflict_keeps_the_newer_file_and_archives_the_other(tmp_path, _legacy_home):
    legacy = _legacy_gateway(_legacy_home)
    old = _write(legacy / "data" / "keys.db", "old")
    os.utime(old, (1, 1))
    newer = _write(_root(tmp_path) / "data" / "keys.db", "new")
    os.utime(newer, (2, 2))

    result = migrate_layout()

    assert (_root(tmp_path) / "data" / "keys.db").read_text() == "new"
    archived = list(
        (_root(tmp_path) / "state" / "migration-conflicts").rglob("keys.db")
    )
    assert [path.read_text() for path in archived] == ["old"]
    assert [action.action for action in result.actions].count("archived") == 1


def test_a_second_start_is_silent(tmp_path, _legacy_home):
    _write(_legacy_gateway(_legacy_home) / "config.jsonc", "{}")

    first = migrate_layout()
    second = migrate_layout()

    assert first.migrated and first.actions
    assert not second.migrated
    assert second.actions == []
    marker = json.loads((_root(tmp_path) / "state" / "migrated.json").read_text())
    assert marker["version"] == 1


def test_a_working_directory_config_is_copied_not_moved(tmp_path, _legacy_home):
    project = tmp_path / "project"
    local = _write(project / "config.jsonc", "{}")
    os.chdir(project)
    monkeypatch_cwd = project  # noqa: F841 - documents the intent

    migrate_layout()

    assert local.is_file(), "a project file is left where the operator keeps it"
    assert (_root(tmp_path) / "config.jsonc").read_text() == "{}"


def test_the_root_inside_a_legacy_directory_is_not_moved_into_itself(
    tmp_path, _legacy_home
):
    legacy = _legacy_core(_legacy_home)
    _write(legacy / "argo.jsonc", "{}")
    os.environ["LLM_ROSETTA_HOME"] = str(legacy)

    result = migrate_layout()

    assert result.migrated
    assert (
        legacy.joinpath("migrated.json").exists()
        or (legacy / "state" / "migrated.json").exists()
    )
    assert (legacy / "argo.jsonc").is_file()
    assert not list((legacy / "state" / "migration-conflicts").rglob("argo.jsonc"))


def test_a_tunnel_profile_moves_to_data_and_its_socket_is_not_moved(
    tmp_path, _legacy_home
):
    tunnel = _legacy_gateway(_legacy_home) / "tunnel"
    _write(tunnel / "profile.json", "{}")
    _write(tunnel / "ssh-abc")

    migrate_layout()

    root = _root(tmp_path)
    assert (root / "data" / "tunnel" / "profile.json").read_text() == "{}"
    assert not (root / "state" / "tunnel" / "ssh-abc").exists()
    assert list((root / "state" / "migration-conflicts").rglob("ssh-abc"))


def test_the_roots_own_old_names_move_too(tmp_path, _legacy_home):
    """A Docker volume mounted at /config holds the old names already."""
    root = _root(tmp_path)
    _write(root / "data" / "acp" / "claude--messages" / "claude" / "settings.json")
    _write(root / "shims-cache" / "manifests" / "src-1" / "index.json")

    migrate_layout()

    assert (
        root / "data" / "lanes" / "claude--messages" / "claude" / "settings.json"
    ).is_file()
    assert (root / "cache" / "manifests" / "src-1" / "index.json").is_file()
    assert not (root / "data" / "acp").exists()
    assert not (root / "shims-cache").exists()


def test_an_old_volume_is_cleaned_even_after_the_marker(tmp_path, _legacy_home):
    """A dev image wrote the marker before the ROOT's old names were moved."""
    root = _root(tmp_path)
    assert migrate_layout().migrated is True
    _write(root / "data" / "acp" / "claude" / "settings.json")
    _write(root / "shims-cache" / "index.json")

    second = migrate_layout()

    assert second.migrated is False
    assert second.actions
    assert (root / "data" / "lanes" / "claude" / "settings.json").is_file()
    assert (root / "cache" / "index.json").is_file()
