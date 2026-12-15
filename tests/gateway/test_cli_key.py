"""``llm-rosetta gateway key``: offline management of gateway API keys."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from llm_rosetta_gateway import cli, cli_complete
from llm_rosetta_gateway.cli import keys as keys_cli
from llm_rosetta_gateway.keystore import KeyStore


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
