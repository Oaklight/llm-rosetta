"""Offline CLI saves against real editors and disposable SQLite stores."""

import json
import os
import sqlite3
import subprocess
import sys

import pytest


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("LLM_ROSETTA_HOME", str(tmp_path / "root"))
    editor = tmp_path / "editor"
    editor.write_text(
        f"#!{sys.executable}\nimport os, pathlib, sys\n"
        "pathlib.Path(sys.argv[1]).write_text(os.environ['NEW_CONFIG'])\n"
    )
    editor.chmod(0o700)
    monkeypatch.setenv("EDITOR", str(editor))
    return tmp_path / "config.jsonc"


def _run(*args, **kwargs):
    return subprocess.run(
        [sys.executable, "-m", "llm_rosetta", *map(str, args)],
        capture_output=True,
        text=True,
        **kwargs,
    )


def _edit(path, old, new, *flags):
    path.write_text(old)
    return _run(
        "serve",
        "--edit",
        "--config",
        path,
        *flags,
        env={**os.environ, "NEW_CONFIG": json.dumps(new)},
    )


def _details(directory):
    with sqlite3.connect(
        (directory / "gateway.db").as_uri() + "?mode=ro", uri=True
    ) as db:
        return [json.loads(row[0]) for row in db.execute("SELECT details FROM ops_log")]


def test_first_start_keeps_request_history_and_offline_edit(isolated, tmp_path):
    from llm_rosetta_gateway.config.migrate.layout import migrate_layout

    legacy = tmp_path / "xdg/llm-rosetta-gateway/data"
    legacy.mkdir(parents=True)
    with sqlite3.connect(legacy / "gateway.db") as db:
        db.execute("CREATE TABLE request_log (id TEXT)")
        db.execute("INSERT INTO request_log VALUES ('historical')")
    run = _edit(isolated, '{"server":{"port":8000}}', {"server": {"port": 8001}})
    assert run.returncode == 0, run.stderr
    active = tmp_path / "root/data"
    assert not (tmp_path / "root/state/migrated.json").exists()
    assert (legacy / "gateway.db").is_file()
    assert not (active / "gateway.db").exists()
    result = migrate_layout()
    assert result.migrated and not result.errors
    assert _details(active)[0]["changed_fields"] == ["server.port"]
    with sqlite3.connect(active / "gateway.db") as db:
        assert db.execute("SELECT id FROM request_log").fetchall() == [("historical",)]


@pytest.mark.parametrize("newest", ["active", "legacy", "tie"])
def test_edit_does_not_change_the_layout_conflict_winner(isolated, tmp_path, newest):
    from llm_rosetta_gateway.config.audit import record_save
    from llm_rosetta_gateway.config.migrate.layout import migrate_layout

    active = tmp_path / "root/data"
    for label, directory in [
        ("active", active),
        ("legacy", tmp_path / "xdg/llm-rosetta/data"),
    ]:
        directory.mkdir(parents=True)
        path = directory / "gateway.db"
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE history (origin TEXT)")
            db.execute("INSERT INTO history VALUES (?)", (label,))
        stamp = 20 if newest == label else 10
        os.utime(path, (stamp, stamp))
    record_save(str(isolated), {}, {"server": {"port": 8001}})
    assert not migrate_layout().errors
    expected = "legacy" if newest == "legacy" else "active"
    with sqlite3.connect(active / "gateway.db") as db:
        assert db.execute("SELECT origin FROM history").fetchall() == [(expected,)]
    assert _details(active)[0]["changed_fields"] == ["server"]


def test_serve_editor_uses_relative_override(isolated, tmp_path):
    run = _edit(
        isolated,
        '{"server":{"data_dir":"configured"}}',
        {"server": {"data_dir": "configured", "port": 8001}},
        "--data-dir",
        "overridden",
    )
    assert run.returncode == 0, run.stderr
    assert _details(tmp_path / "overridden")[0]["changed_fields"] == ["server.port"]
    assert not (tmp_path / "configured").exists()
    assert not (tmp_path / "root/data/gateway.db").exists()


@pytest.mark.parametrize("old", ["{", "[]"])
def test_document_repair_is_a_value_free_event(isolated, tmp_path, old):
    run = _edit(isolated, old, {})
    assert run.returncode == 0, run.stderr
    assert _details(tmp_path / "root/data") == [
        {"entity": "config", "action": "repaired", "changed_fields": []}
    ]


@pytest.mark.parametrize("after", [{"server": None}, {"server": {"data_dir": 123}}])
def test_editor_invalid_target_reports_saved(isolated, tmp_path, after):
    run = _edit(isolated, "{}", after)
    assert run.returncode == 1
    assert "Config was saved, but its audit row could not be written" in run.stderr
    assert json.loads(isolated.read_text()) == after
    assert not (tmp_path / "root/data/gateway.db").exists()


def test_apply_post_save_error_is_json(isolated, tmp_path):
    (tmp_path / "blocked").touch()
    isolated.write_text(
        json.dumps(
            {
                "config_version": 6,
                "server": {"data_dir": "blocked"},
                "providers": {},
                "models": {},
            }
        )
    )
    run = _run(
        "gateway",
        "config",
        "apply",
        "--json",
        "--config",
        isolated,
        input=json.dumps({"server": {"port": 8001}}),
    )
    assert run.returncode == 1
    error = json.loads(run.stderr)
    assert error["ok"] is False and error["saved"] is True
    assert error["code"] == "audit-failed" and error["path"] == str(isolated)
    assert json.loads(isolated.read_text())["server"]["port"] == 8001


def test_wizard_save_failure_cannot_be_cleared_by_quitting(isolated, tmp_path):
    blocked = tmp_path / "not-a-directory"
    blocked.touch()
    isolated.write_text(
        json.dumps(
            {"config_version": 6, "server": {"port": 8000, "data_dir": str(blocked)}}
        )
    )
    answers = ["server", "", "8001", "", "", "", "", "", "save", "quit"]
    run = _run(
        "gateway",
        "configure",
        "--config",
        isolated,
        "--force",
        "--yes",
        input="\n".join(answers) + "\n",
    )
    assert json.loads(isolated.read_text())["server"]["port"] == 8001
    assert "Config was saved, but its audit row could not be written" in run.stderr
    assert run.returncode == 1


@pytest.mark.parametrize("answers", ["quit\n", "save\nquit\n"])
def test_wizard_quit_without_edits_is_success(isolated, tmp_path, answers):
    original = '{"config_version":6,"server":{"port":8000}}'
    isolated.write_text(original)
    run = _run(
        "gateway", "configure", "--config", isolated, "--force", "--yes", input=answers
    )
    assert run.returncode == 0, run.stderr
    assert isolated.read_text() == original
    assert not (tmp_path / "root/data/gateway.db").exists()
