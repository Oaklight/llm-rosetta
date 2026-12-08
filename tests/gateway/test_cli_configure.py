"""Tests for the interactive ``gateway configure`` command."""

from __future__ import annotations

import io
import json

from llm_rosetta_gateway.cli import configure


def _feed(monkeypatch, values, secret: str = "literal-secret") -> None:
    items = iter(values)
    monkeypatch.setattr(configure, "_read_line", lambda prompt: next(items))
    monkeypatch.setattr(configure, "_read_secret", lambda prompt: secret)


def _base_config(tmp_path) -> tuple[str, dict]:
    path = tmp_path / "config.jsonc"
    data = {
        "providers": {
            "openai": {
                "type": "openai--chat_completions",
                "base_url": "https://api.openai.com/v1",
                "api_key": "${OPENAI_API_KEY}",
            }
        },
        "models": {},
        "server": {},
    }
    path.write_text(json.dumps(data, indent=2) + "\n")
    return str(path), data


def test_add_provider_from_the_providers_section(tmp_path, monkeypatch):
    path = tmp_path / "config.jsonc"
    _feed(
        monkeypatch,
        ["2", "openai--chat_completions", "openai", "", "1", "", "n", "b"],
    )

    code = configure.main(
        [
            "--config",
            str(path),
            "--section",
            "providers",
            "--force",
            "--yes",
        ]
    )

    data = json.loads(path.read_text())
    assert code == 0
    assert data["providers"]["openai"] == {
        "type": "openai--chat_completions",
        "base_url": "https://api.openai.com/v1",
        "api_key": "${OPENAI_API_KEY}",
    }


def test_dry_run_shows_the_diff_and_writes_nothing(tmp_path, monkeypatch, capsys):
    path = tmp_path / "config.jsonc"
    _feed(
        monkeypatch,
        ["2", "openai--chat_completions", "openai", "", "1", "", "n", "b"],
    )

    code = configure.main(
        [
            "--config",
            str(path),
            "--section",
            "providers",
            "--force",
            "--yes",
            "--dry-run",
        ]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "Dry run: no changes written." in out
    assert not path.exists()


def test_declining_the_save_writes_nothing(tmp_path, monkeypatch):
    path = tmp_path / "config.jsonc"
    _feed(
        monkeypatch,
        ["2", "openai--chat_completions", "openai", "", "1", "", "n", "b", "n"],
    )

    code = configure.main(
        [
            "--config",
            str(path),
            "--section",
            "providers",
            "--force",
        ]
    )

    assert code == 0
    assert not path.exists()


def test_non_tty_refuses_without_force(tmp_path, monkeypatch):
    path = tmp_path / "config.jsonc"
    monkeypatch.setattr(configure.sys, "stdin", io.StringIO(""))

    code = configure.main(["--config", str(path), "--section", "providers"])

    assert code == 2
    assert not path.exists()


def test_add_model_from_the_models_section(tmp_path, monkeypatch):
    path, _ = _base_config(tmp_path)
    _feed(monkeypatch, ["2", "", "gpt-4o", "", "", "b"])

    code = configure.main(
        [
            "--config",
            path,
            "--section",
            "models",
            "--force",
            "--yes",
        ]
    )

    data = json.loads((tmp_path / "config.jsonc").read_text())
    assert code == 0
    assert data["models"]["gpt-4o"] == {"provider": "openai"}


def test_remove_provider_cascades_like_the_admin_panel(tmp_path, monkeypatch, capsys):
    path = tmp_path / "config.jsonc"
    provider = {
        "type": "chat_completions",
        "base_url": "https://api.example/v1",
        "api_key": "test-key",
    }
    path.write_text(
        json.dumps(
            {
                "providers": {"p": provider, "q": provider},
                "models": {
                    "shared": {"providers": ["p", "q"]},
                    "only_p": {"provider": "p"},
                },
                "server": {},
            },
            indent=2,
        )
        + "\n"
    )
    _feed(monkeypatch, ["4", "p", "y", "1", "b"])

    code = configure.main(
        [
            "--config",
            str(path),
            "--section",
            "providers",
            "--force",
            "--yes",
        ]
    )

    data = json.loads(path.read_text())
    out = capsys.readouterr().out
    assert code == 0
    assert "p" not in data["providers"]
    assert data["models"]["shared"] == {"provider": "q"}
    assert "only_p" not in data["models"]
    assert "Deleted models with no lane left: only_p" in out
    assert "Removed provider lanes from: shared" in out


def test_remove_provider_can_delete_every_affected_model_whole(
    tmp_path, monkeypatch, capsys
):
    path = tmp_path / "config.jsonc"
    provider = {
        "type": "chat_completions",
        "base_url": "https://api.example/v1",
        "api_key": "test-key",
    }
    path.write_text(
        json.dumps(
            {
                "providers": {"p": provider, "q": provider},
                "models": {
                    "shared": {"providers": ["p", "q"]},
                    "only_p": {"provider": "p"},
                    "other": {"provider": "q"},
                },
                "server": {},
            },
            indent=2,
        )
        + "\n"
    )
    _feed(monkeypatch, ["4", "p", "y", "2", "b"])

    code = configure.main(
        [
            "--config",
            str(path),
            "--section",
            "providers",
            "--force",
            "--yes",
        ]
    )

    data = json.loads(path.read_text())
    out = capsys.readouterr().out
    assert code == 0
    assert "p" not in data["providers"]
    assert "shared" not in data["models"]
    assert "only_p" not in data["models"]
    assert data["models"]["other"] == {"provider": "q"}
    assert "Deleted models whole: only_p, shared" in out


def test_server_section_updates_host_and_port(tmp_path, monkeypatch):
    path, _ = _base_config(tmp_path)
    _feed(monkeypatch, ["127.0.0.1", "9000", "", "", "", "", ""])

    code = configure.main(
        [
            "--config",
            path,
            "--section",
            "server",
            "--force",
            "--yes",
        ]
    )

    data = json.loads((tmp_path / "config.jsonc").read_text())
    assert code == 0
    assert data["server"]["host"] == "127.0.0.1"
    assert data["server"]["port"] == 9000


def test_admin_section_sets_a_password(tmp_path, monkeypatch):
    path, _ = _base_config(tmp_path)
    _feed(monkeypatch, ["1", "b"], secret="secret")

    code = configure.main(
        [
            "--config",
            path,
            "--section",
            "admin",
            "--force",
            "--yes",
        ]
    )

    data = json.loads((tmp_path / "config.jsonc").read_text())
    assert code == 0
    assert data["server"]["admin_password"] == "secret"


def test_unknown_provider_type_stays_in_the_menu(tmp_path, monkeypatch, capsys):
    path = tmp_path / "config.jsonc"
    _feed(monkeypatch, ["2", "not-a-provider", "b"])

    code = configure.main(
        [
            "--config",
            str(path),
            "--section",
            "providers",
            "--force",
            "--yes",
        ]
    )

    err = capsys.readouterr().err
    assert code == 0
    assert "unknown provider type or shim" in err
    assert not path.exists()


def test_quitting_the_main_menu_discards_changes(tmp_path, monkeypatch):
    path = tmp_path / "config.jsonc"
    _feed(
        monkeypatch,
        [
            "1",
            "2",
            "openai--chat_completions",
            "openai",
            "",
            "1",
            "",
            "n",
            "b",
            "q",
            "y",
        ],
    )

    code = configure.main(["--config", str(path), "--force"])

    assert code == 0
    assert not path.exists()


def test_the_gateway_registers_configure():
    from llm_rosetta_gateway import cli

    assert "configure" in {spec.name for spec in cli._VERBS}
    assert cli._verb_main("configure") is cli.configure_main
    assert cli.configure_main.__name__ == "configure_main"
