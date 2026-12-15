"""``llm-rosetta gateway key``: offline management of gateway API keys."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from llm_rosetta_gateway import cli, cli_complete
from llm_rosetta_gateway.cli import keys as keys_cli
from llm_rosetta_gateway.keystore import KeyStore


@pytest.fixture(autouse=True)
def _isolated_layout(tmp_path, monkeypatch):
    home = tmp_path / "home"
    work = tmp_path / "work"
    home.mkdir()
    work.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(home / ".cache"))
    monkeypatch.setenv("LLM_ROSETTA_HOME", str(tmp_path / "root"))
    monkeypatch.chdir(work)


def _write_config(tmp_path: Path, server: dict[str, Any] | None = None) -> Path:
    config = tmp_path / "config.jsonc"
    config.write_text(
        json.dumps({"server": server if server is not None else {"data_dir": "data"}}),
        encoding="utf-8",
    )
    return config


def _validate(keys_db: Path, raw_key: str):
    async def _open():
        store = await KeyStore.create(keys_db)
        try:
            return store.validate(raw_key)
        finally:
            await store.close()

    return asyncio.run(_open())


def _create_in_store(keys_db: Path, label: str) -> tuple[str, str]:
    async def _open():
        store = await KeyStore.create(keys_db)
        try:
            return await store.create_key(label=label)
        finally:
            await store.close()

    return asyncio.run(_open())


def _audit_rows(data_dir: Path) -> list[tuple[str, str, dict[str, Any], str, str]]:
    with sqlite3.connect(data_dir / "gateway.db") as db:
        rows = db.execute(
            "SELECT event_type, message, details, severity, source "
            "FROM ops_log ORDER BY rowid"
        ).fetchall()
    return [
        (event, message, json.loads(details) if details else {}, severity, source)
        for event, message, details, severity, source in rows
    ]


class TestKeyLifecycle:
    def test_create_list_rotate_delete(self, tmp_path, capsys):
        config = _write_config(tmp_path)

        code = keys_cli.key_main(
            [
                "create",
                "--config",
                str(config),
                "--label",
                "ci",
                "--allow-models",
                "gpt-4o, claude-3",
                "--rate-limit",
                "60/m",
                "--json",
            ]
        )
        assert code == 0
        captured = capsys.readouterr()
        created = json.loads(captured.out)
        key_id = created["id"]
        raw_key = created["key"]
        assert raw_key.startswith("rsk-")
        assert created["label"] == "ci"
        assert created["allowed_models"] == ["gpt-4o", "claude-3"]
        assert created["rate_limit"] == "60/m"
        assert "not be shown again" in captured.err
        assert raw_key not in captured.err

        keys_db = tmp_path / "data" / "keys.db"
        result = _validate(keys_db, raw_key)
        assert result is not None
        _, context = result
        assert context.label == "ci"
        assert context.allowed_models == frozenset({"gpt-4o", "claude-3"})
        assert context.rate_limit == "60/m"

        assert keys_cli.key_main(["list", "--config", str(config), "--json"]) == 0
        listed = json.loads(capsys.readouterr().out)["keys"]
        assert len(listed) == 1
        assert listed[0]["id"] == key_id
        assert "key" not in listed[0]
        assert raw_key not in json.dumps(listed)

        assert (
            keys_cli.key_main(["rotate", "--config", str(config), key_id, "--json"])
            == 0
        )
        rotated = json.loads(capsys.readouterr().out)
        assert rotated["id"] == key_id
        assert rotated["key"] != raw_key
        assert _validate(keys_db, raw_key) is None
        assert _validate(keys_db, rotated["key"]) is not None

        assert keys_cli.key_main(["delete", "--config", str(config), key_id]) == 0
        assert "Deleted key" in capsys.readouterr().out
        assert keys_cli.key_main(["list", "--config", str(config), "--json"]) == 0
        assert json.loads(capsys.readouterr().out) == {"keys": []}

    def test_manual_key_is_used_verbatim(self, tmp_path, capsys):
        config = _write_config(tmp_path)

        assert (
            keys_cli.key_main(
                [
                    "create",
                    "--config",
                    str(config),
                    "--manual-key",
                    "manual-secret",
                    "--json",
                ]
            )
            == 0
        )
        assert json.loads(capsys.readouterr().out)["key"] == "manual-secret"

    def test_human_list_shows_no_secret(self, tmp_path, capsys):
        config = _write_config(tmp_path)
        assert (
            keys_cli.key_main(
                ["create", "--config", str(config), "--label", "display", "--json"]
            )
            == 0
        )
        raw_key = json.loads(capsys.readouterr().out)["key"]

        assert keys_cli.key_main(["list", "--config", str(config)]) == 0
        out = capsys.readouterr().out
        assert "display" in out
        assert raw_key not in out


class TestPaths:
    def test_data_dir_option_is_accepted_before_the_subcommand(self, tmp_path, capsys):
        data_dir = tmp_path / "custom"

        assert (
            keys_cli.key_main(
                ["--data-dir", str(data_dir), "create", "--label", "a", "--json"]
            )
            == 0
        )
        capsys.readouterr()
        assert (data_dir / "keys.db").is_file()

        assert keys_cli.key_main(["list", "--data-dir", str(data_dir), "--json"]) == 0
        listed = json.loads(capsys.readouterr().out)["keys"]
        assert [entry["label"] for entry in listed] == ["a"]

    def test_server_api_keys_db_wins(self, tmp_path, capsys):
        custom = tmp_path / "custom-keys.db"
        config = _write_config(
            tmp_path, {"api_keys_db": str(custom), "data_dir": "ignored"}
        )

        assert (
            keys_cli.key_main(["create", "--config", str(config), "--label", "a"]) == 0
        )
        capsys.readouterr()
        assert custom.is_file()
        assert not (tmp_path / "ignored" / "keys.db").exists()

    def test_relative_api_keys_db_is_anchored_at_the_config_file(
        self, tmp_path, capsys
    ):
        config = _write_config(tmp_path, {"api_keys_db": "keys/custom.db"})

        assert (
            keys_cli.key_main(["create", "--config", str(config), "--label", "rel"])
            == 0
        )
        capsys.readouterr()
        assert (tmp_path / "keys" / "custom.db").is_file()
        assert not (Path.cwd() / "keys" / "custom.db").exists()

    def test_api_keys_db_env_placeholder_is_expanded(
        self, tmp_path, capsys, monkeypatch
    ):
        target = tmp_path / "env-keys.db"
        monkeypatch.setenv("ROSETTA_TEST_KEYS_DB", str(target))
        config = _write_config(tmp_path, {"api_keys_db": "${ROSETTA_TEST_KEYS_DB}"})

        assert (
            keys_cli.key_main(["create", "--config", str(config), "--label", "env"])
            == 0
        )
        capsys.readouterr()
        assert target.is_file()

    def test_relative_data_dir_is_anchored_without_a_config(self, capsys):
        assert (
            keys_cli.key_main(
                ["--data-dir", "relative", "create", "--label", "rel", "--json"]
            )
            == 0
        )
        capsys.readouterr()
        assert (Path.cwd() / "relative" / "keys.db").is_file()

    def test_legacy_keys_db_beside_config_is_used(self, tmp_path, capsys):
        config = _write_config(tmp_path)
        legacy = tmp_path / "keys.db"
        _create_in_store(legacy, "legacy-key")

        assert keys_cli.key_main(["list", "--config", str(config), "--json"]) == 0
        listed = json.loads(capsys.readouterr().out)["keys"]
        assert [entry["label"] for entry in listed] == ["legacy-key"]

    def test_no_config_uses_the_root_data_dir(self, capsys):
        from llm_rosetta.api import paths

        assert keys_cli.key_main(["create", "--label", "solo", "--json"]) == 0
        capsys.readouterr()
        assert (paths.data() / "keys.db").is_file()


class TestPreRootLayout:
    def _legacy_gateway(self, tmp_path: Path) -> Path:
        return tmp_path / "home" / ".config" / "llm-rosetta-gateway"

    def test_legacy_keys_db_survives_the_first_key_command(self, tmp_path, capsys):
        from llm_rosetta_gateway.config.migrate.layout import migrate_layout

        legacy = self._legacy_gateway(tmp_path)
        (legacy / "data").mkdir(parents=True)
        (legacy / "config.jsonc").write_text(json.dumps({"server": {}}))
        old_db = legacy / "data" / "keys.db"
        _, old_raw = _create_in_store(old_db, "from-before-root")

        assert keys_cli.key_main(["create", "--label", "after-root", "--json"]) == 0
        created = json.loads(capsys.readouterr().out)
        root = tmp_path / "root"
        assert (root / "config.jsonc").is_file()
        assert (root / "data" / "keys.db").is_file()
        assert not old_db.exists()
        assert _validate(root / "data" / "keys.db", old_raw) is not None
        assert _validate(root / "data" / "keys.db", created["key"]) is not None

        assert keys_cli.key_main(["list", "--json"]) == 0
        labels = [
            entry["label"] for entry in json.loads(capsys.readouterr().out)["keys"]
        ]
        assert set(labels) == {"from-before-root", "after-root"}
        result = migrate_layout()
        assert result.migrated is False and result.errors == []
        conflicts = root / "state" / "migration-conflicts"
        assert not list(conflicts.rglob("keys.db"))

    def test_legacy_config_custom_api_keys_db_is_found(self, tmp_path, capsys):
        legacy = self._legacy_gateway(tmp_path)
        legacy.mkdir(parents=True)
        custom = tmp_path / "outside" / "custom.db"
        custom.parent.mkdir()
        _create_in_store(custom, "custom-key")
        (legacy / "config.jsonc").write_text(
            json.dumps({"server": {"api_keys_db": str(custom)}})
        )

        assert keys_cli.key_main(["list", "--json"]) == 0
        listed = json.loads(capsys.readouterr().out)["keys"]
        assert [entry["label"] for entry in listed] == ["custom-key"]
        assert not (tmp_path / "root" / "data" / "keys.db").exists()

    def test_legacy_gateway_history_and_key_audit_share_the_migrated_store(
        self, tmp_path, capsys
    ):
        legacy = self._legacy_gateway(tmp_path)
        (legacy / "data").mkdir(parents=True)
        (legacy / "config.jsonc").write_text(json.dumps({"server": {}}))
        legacy_db = legacy / "data" / "gateway.db"
        with sqlite3.connect(legacy_db) as db:
            db.execute("CREATE TABLE request_log (id TEXT)")
            db.execute("INSERT INTO request_log VALUES ('historical')")

        assert keys_cli.key_main(["create", "--label", "pre", "--json"]) == 0
        capsys.readouterr()
        root_db = tmp_path / "root" / "data" / "gateway.db"
        assert root_db.is_file() and not legacy_db.exists()
        with sqlite3.connect(root_db) as db:
            assert db.execute("SELECT id FROM request_log").fetchall() == [
                ("historical",)
            ]
        assert _audit_rows(tmp_path / "root" / "data")[0][0] == "key_create"

    def test_layout_migration_failure_stops_before_creating_a_store(
        self, tmp_path, capsys, monkeypatch
    ):
        def fail():
            raise OSError("disk full")

        monkeypatch.setattr(keys_cli, "migrate_layout", fail)
        config = _write_config(tmp_path)

        assert (
            keys_cli.key_main(["create", "--config", str(config), "--label", "x"]) == 1
        )
        assert "Failed to migrate the gateway layout" in capsys.readouterr().err
        assert not (tmp_path / "data" / "keys.db").exists()


class TestConfigRead:
    def test_read_only_command_does_not_rewrite_the_config(self, tmp_path, capsys):
        config = tmp_path / "config.jsonc"
        original = (
            '{\n  // operator note\n  "providers": {},\n  "models": {},\n'
            '  "server": {"data_dir": "data"}\n}\n'
        )
        config.write_text(original, encoding="utf-8")

        assert keys_cli.key_main(["list", "--config", str(config), "--json"]) == 0
        capsys.readouterr()
        assert config.read_text(encoding="utf-8") == original
        assert not (tmp_path / "config.jsonc.pre-migration.bak").exists()

    @pytest.mark.parametrize("content", ["{", "[]"])
    def test_invalid_config_is_a_one_line_error(self, tmp_path, capsys, content):
        config = tmp_path / "config.jsonc"
        config.write_text(content, encoding="utf-8")

        assert keys_cli.key_main(["list", "--config", str(config)]) == 1
        out, err = capsys.readouterr()
        assert out == ""
        assert "error:" in err and "Traceback" not in err


class TestAudit:
    def test_mutations_write_value_free_rows(self, tmp_path, capsys):
        config = _write_config(tmp_path)
        data_dir = tmp_path / "data"

        assert (
            keys_cli.key_main(
                ["create", "--config", str(config), "--label", "ci", "--json"]
            )
            == 0
        )
        created = json.loads(capsys.readouterr().out)
        key_id = created["id"]
        raw_key = created["key"]
        assert _audit_rows(data_dir) == [
            (
                "key_create",
                "API key created: ci",
                {"key_id": key_id, "label": "ci"},
                "info",
                "keys",
            )
        ]

        assert keys_cli.key_main(["list", "--config", str(config), "--json"]) == 0
        capsys.readouterr()
        assert len(_audit_rows(data_dir)) == 1

        assert (
            keys_cli.key_main(["rotate", "--config", str(config), key_id, "--json"])
            == 0
        )
        rotated = json.loads(capsys.readouterr().out)
        assert _audit_rows(data_dir)[-1] == (
            "key_rotate",
            "API key rotated: ci",
            {"key_id": key_id, "label": "ci"},
            "info",
            "keys",
        )

        assert keys_cli.key_main(["delete", "--config", str(config), key_id]) == 0
        capsys.readouterr()
        rows = _audit_rows(data_dir)
        assert rows[-1] == (
            "key_delete",
            "API key deleted: ci",
            {"key_id": key_id, "label": "ci"},
            "info",
            "keys",
        )
        dumped = json.dumps(rows)
        assert raw_key not in dumped and rotated["key"] not in dumped

    def test_create_without_label_uses_no_label_message(self, tmp_path, capsys):
        config = _write_config(tmp_path)

        assert keys_cli.key_main(["create", "--config", str(config), "--json"]) == 0
        created = json.loads(capsys.readouterr().out)
        assert _audit_rows(tmp_path / "data") == [
            (
                "key_create",
                "API key created: (no label)",
                {"key_id": created["id"], "label": ""},
                "info",
                "keys",
            )
        ]

    def test_audit_failure_never_reports_success(self, tmp_path, capsys):
        blocked = tmp_path / "blocked"
        blocked.write_text("not a directory")
        keys_db = tmp_path / "custom-keys.db"
        config = _write_config(
            tmp_path, {"api_keys_db": str(keys_db), "data_dir": str(blocked)}
        )

        code = keys_cli.key_main(
            ["create", "--config", str(config), "--label", "x", "--json"]
        )
        assert code == 1
        out, err = capsys.readouterr()
        assert out == ""
        assert "was created, but its audit row could not be written" in err
        assert "rsk-" not in out + err
        assert keys_db.is_file()
        assert keys_cli.key_main(["list", "--config", str(config), "--json"]) == 0
        listed = json.loads(capsys.readouterr().out)["keys"]
        assert [entry["label"] for entry in listed] == ["x"]

    @pytest.mark.parametrize(
        ("command", "completed"),
        [("rotate", "was rotated"), ("delete", "was deleted")],
    )
    def test_audit_failure_on_existing_key_never_reports_success(
        self, tmp_path, capsys, command, completed
    ):
        blocked = tmp_path / "blocked"
        blocked.write_text("not a directory")
        keys_db = tmp_path / "custom-keys.db"
        key_id, raw_key = _create_in_store(keys_db, "seed")
        config = _write_config(
            tmp_path, {"api_keys_db": str(keys_db), "data_dir": str(blocked)}
        )

        extra = ["--json"] if command == "rotate" else []
        code = keys_cli.key_main([command, "--config", str(config), key_id, *extra])
        assert code == 1
        out, err = capsys.readouterr()
        assert out == ""
        assert completed in err and "audit row could not be written" in err
        assert raw_key not in out + err and "rsk-" not in out + err
        if command == "rotate":
            assert _validate(keys_db, raw_key) is None
        else:
            assert keys_cli.key_main(["list", "--config", str(config), "--json"]) == 0
            assert json.loads(capsys.readouterr().out) == {"keys": []}


class TestOperationalErrors:
    @pytest.mark.parametrize(
        ("action", "args"),
        [
            ("create key", ["create", "--json"]),
            ("list keys", ["list", "--json"]),
            ("delete key", ["delete", "missing"]),
            ("rotate key", ["rotate", "missing", "--json"]),
        ],
    )
    def test_store_failures_are_one_line_errors(self, tmp_path, capsys, action, args):
        blocked = tmp_path / "blocked"
        blocked.write_text("not a directory")
        config = _write_config(tmp_path, {"data_dir": str(blocked)})

        code = keys_cli.key_main([*args, "--config", str(config)])
        assert code == 1
        out, err = capsys.readouterr()
        assert out == ""
        assert f"error: Failed to {action}:" in err
        assert "Traceback" not in err

    def test_duplicate_manual_key_error_is_value_free(self, tmp_path, capsys):
        config = _write_config(tmp_path)
        manual = "manual-secret-value"
        assert (
            keys_cli.key_main(
                ["create", "--config", str(config), "--manual-key", manual]
            )
            == 0
        )
        capsys.readouterr()

        assert (
            keys_cli.key_main(
                ["create", "--config", str(config), "--manual-key", manual]
            )
            == 1
        )
        out, err = capsys.readouterr()
        assert out == ""
        assert "already in use" in err
        assert manual not in out + err
        assert "UNIQUE" not in err and "key_hash" not in err


class TestValidation:
    @pytest.mark.parametrize(
        ("flag", "value", "message"),
        [
            ("--allow-models", "bad$model", "Invalid model name"),
            ("--rate-limit", "nope", "Invalid rate limit"),
            ("--rate-limit", "0/m", "at least one request"),
        ],
    )
    def test_invalid_fields_are_refused(self, tmp_path, capsys, flag, value, message):
        config = _write_config(tmp_path)

        code = keys_cli.key_main(["create", "--config", str(config), flag, value])

        assert code == 1
        assert message in capsys.readouterr().err

    def test_unknown_id_is_refused(self, tmp_path, capsys):
        config = _write_config(tmp_path)

        assert keys_cli.key_main(["delete", "--config", str(config), "missing"]) == 1
        assert "not found" in capsys.readouterr().err
        assert keys_cli.key_main(["rotate", "--config", str(config), "missing"]) == 1
        assert "not found" in capsys.readouterr().err

    def test_explicit_missing_config_is_an_error(self, tmp_path, capsys):
        missing = tmp_path / "nope.jsonc"

        assert keys_cli.key_main(["list", "--config", str(missing)]) == 1
        assert "Config file not found" in capsys.readouterr().err


class TestDispatchAndHelp:
    def test_gateway_area_runs_the_verb(self, tmp_path, capsys):
        config = _write_config(tmp_path)

        assert (
            cli.gateway_main(
                ["key", "create", "--config", str(config), "--label", "via-area"]
            )
            == 0
        )
        capsys.readouterr()
        assert (tmp_path / "data" / "keys.db").is_file()

    def test_binary_forwards_options_before_the_verb(self, tmp_path, capsys):
        config = _write_config(tmp_path)

        assert cli.main(["--config", str(config), "key", "list", "--json"]) == 0
        assert json.loads(capsys.readouterr().out) == {"keys": []}

    def test_help_lists_the_subcommands(self, capsys):
        with pytest.raises(SystemExit) as info:
            keys_cli.key_main(["--help"])

        assert info.value.code == 0
        out = capsys.readouterr().out
        for command in ("create", "list", "delete", "rotate"):
            assert command in out

    def test_no_subcommand_is_exit_2(self, capsys):
        assert keys_cli.key_main([]) == 2
        assert "usage: llm-rosetta gateway key" in capsys.readouterr().out

    def test_completions_include_key_and_its_actions(self):
        assert "key" in cli_complete.VERB_NAMES
        assert cli_complete.complete_gateway(["key"]) == [
            "create",
            "list",
            "delete",
            "rotate",
        ]
