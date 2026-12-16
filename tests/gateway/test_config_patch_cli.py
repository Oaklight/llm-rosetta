"""``llm-rosetta gateway config show/apply``: the machine-readable channel.

The gateway owns ``config.jsonc``; an extension reaches it through these two
verbs.  The tests below pin the contract an extension relies on: a patch
merges key by key, a refused batch leaves the file byte-identical, a dry run
writes nothing, and ``--replace`` really replaces.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from llm_rosetta_gateway.cli import config_cli
from llm_rosetta_gateway.config.migrate.migrations import CURRENT_VERSION
from llm_rosetta_gateway.config.patch import apply_patch

PROVIDER = {
    "type": "openai--chat_completions",
    "base_url": "https://api.openai.com/v1",
    "api_key": "sk-test",
}


def _config(tmp_path: Path, document: dict) -> Path:
    """Write a config at the current schema version (no migration write-back)."""
    path = tmp_path / "config.jsonc"
    path.write_text(json.dumps({"config_version": 6, **document}), encoding="utf-8")
    return path


def _show(path: Path | str, *flags: str) -> tuple[int, dict]:
    """Run ``config show --json`` in process and return ``(exit code, payload)``."""
    import io
    from contextlib import redirect_stderr, redirect_stdout

    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = config_cli.main(["show", "--config", str(path), "--json", *flags])
    return code, json.loads(out.getvalue())


def _apply(path: Path, patch: dict, *flags: str) -> tuple[int, dict]:
    """Run ``config apply`` in process and return ``(exit code, payload)``.

    The patch goes through ``--file`` rather than stdin, which pytest captures.
    """
    import io
    from contextlib import redirect_stderr, redirect_stdout

    patch_file = path.parent / "patch.json"
    patch_file.write_text(json.dumps(patch), encoding="utf-8")
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = config_cli.main(
            [
                "apply",
                "--config",
                str(path),
                "--json",
                "--file",
                str(patch_file),
                *flags,
            ]
        )
    text = out.getvalue().strip() or err.getvalue().strip()
    return code, json.loads(text)


# ---------------------------------------------------------------------------
# apply_patch
# ---------------------------------------------------------------------------


def test_an_unmentioned_section_is_untouched():
    document = {"providers": {"a": PROVIDER}, "models": {"m": "a"}}
    changed = apply_patch(document, {"providers": {"b": PROVIDER}})
    assert set(document["providers"]) == {"a", "b"}
    assert document["models"] == {"m": "a"}
    assert changed == {"providers": ["b"]}


def test_a_named_entry_is_replaced_whole_not_merged():
    document = {"providers": {"a": {**PROVIDER, "proxy": "socks5://x"}}}
    apply_patch(document, {"providers": {"a": {"type": "openai--chat_completions"}}})
    assert document["providers"]["a"] == {"type": "openai--chat_completions"}


def test_null_deletes_one_key_and_a_whole_section():
    document = {"providers": {"a": PROVIDER, "b": PROVIDER}, "debug": {"verbose": True}}
    changed = apply_patch(document, {"providers": {"a": None}, "debug": None})
    assert set(document["providers"]) == {"b"}
    assert "debug" not in document
    assert changed == {"providers": ["a"], "debug": ["<deleted section>"]}


def test_null_on_an_absent_key_is_a_no_op():
    document = {"providers": {}}
    assert apply_patch(document, {"providers": {"ghost": None}}) == {}


def test_a_non_dict_section_value_replaces_the_section():
    document = {"server": {"host": "a"}}
    changed = apply_patch(document, {"server": {"host": "b"}})
    assert document["server"] == {"host": "b"}
    assert changed == {"server": ["host"]}


def test_a_patch_that_is_not_an_object_is_refused():
    not_a_patch: Any = ["providers"]
    with pytest.raises(ValueError):
        apply_patch({}, not_a_patch)


# ---------------------------------------------------------------------------
# config apply
# ---------------------------------------------------------------------------


def test_a_refused_batch_leaves_the_file_byte_identical(tmp_path: Path):
    path = _config(tmp_path, {"providers": {}, "models": {}})
    before = path.read_bytes()
    code, payload = _apply(
        path,
        {
            "providers": {"good": PROVIDER},
            "models": {"m": {"provider": "nobody"}},
        },
    )
    assert code == 1
    assert payload["ok"] is False
    assert payload["errors"]
    assert path.read_bytes() == before


def test_a_dry_run_reports_the_diff_and_writes_nothing(tmp_path: Path):
    path = _config(tmp_path, {"providers": {}, "models": {}})
    before = path.read_bytes()
    code, payload = _apply(path, {"providers": {"a": PROVIDER}}, "--dry-run")
    assert code == 0
    assert payload["dry_run"] is True
    assert payload["diff"]
    assert path.read_bytes() == before


def test_a_written_apply_reports_a_diff(tmp_path: Path):
    """The diff is taken before commit(), which resets the draft's original."""
    path = _config(tmp_path, {"providers": {}, "models": {}})
    code, payload = _apply(path, {"providers": {"a": PROVIDER}})
    assert code == 0
    assert payload["changed"] is True
    assert payload["diff"]
    assert "a" in json.loads(path.read_text(encoding="utf-8"))["providers"]


def test_replace_rewrites_a_section_that_already_exists(tmp_path: Path):
    """A patch that only rewrites existing sections must still write.

    ``_fresh_draft`` hands the draft two skeletons; sharing the section dicts
    between ``data`` and ``original`` would make every in-place merge look
    like no change, and the command would report success without writing.
    """
    path = _config(
        tmp_path, {"providers": {"p1": PROVIDER}, "models": {}, "server": {}}
    )
    code, payload = _apply(
        path,
        {"providers": {"p1": {**PROVIDER, "base_url": "https://new"}}},
        "--replace",
    )
    assert code == 0
    assert payload["changed"] is True
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["providers"]["p1"]["base_url"] == "https://new"


def test_replace_installs_the_patch_over_an_unreadable_file(tmp_path: Path):
    path = tmp_path / "config.jsonc"
    path.write_text("operator's junk", encoding="utf-8")
    code, payload = _apply(path, {"providers": {"p": PROVIDER}}, "--replace")
    assert code == 0
    assert payload["changed"] is True
    assert "p" in json.loads(path.read_text(encoding="utf-8"))["providers"]


def test_an_unreadable_config_is_exit_2_without_replace(tmp_path: Path):
    path = tmp_path / "config.jsonc"
    path.write_text("operator's junk", encoding="utf-8")
    code, payload = _apply(path, {"providers": {"p": PROVIDER}})
    assert code == 2
    assert payload["ok"] is False
    assert payload["code"] == "unreadable"


# ---------------------------------------------------------------------------
# config show
# ---------------------------------------------------------------------------


def test_show_returns_the_document_and_its_references(tmp_path: Path):
    path = _config(
        tmp_path,
        {
            "providers": {"a": PROVIDER},
            "models": {"m": {"provider": "a"}},
            "server": {},
        },
    )
    import io
    from contextlib import redirect_stdout

    out = io.StringIO()
    with redirect_stdout(out):
        assert config_cli.main(["show", "--config", str(path), "--json"]) == 0
    payload = json.loads(out.getvalue())
    assert payload["document"]["models"] == {"m": {"provider": "a"}}
    assert payload["references"]["provider_to_models"] == {"a": ["m"]}


def test_reading_a_document_that_needs_migration_writes_nothing(tmp_path: Path):
    """A read never migrates a file on the side.

    The document a load-time step would change is served from memory; the
    file keeps its bytes and its comments, and ``show`` says the document it
    printed is ahead of the file.
    """
    import io
    from contextlib import redirect_stderr, redirect_stdout

    path = tmp_path / "config.jsonc"
    path.write_text(
        '{\n  // the operator\'s own note\n  "providers": {},\n  "models": {}\n}\n',
        encoding="utf-8",
    )
    before = path.read_bytes()
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        assert config_cli.main(["show", "--config", str(path), "--json"]) == 0
    payload = json.loads(out.getvalue())
    assert payload["migration_pending"] is True
    assert payload["schema_version"] == CURRENT_VERSION
    assert "gateway migrate" in err.getvalue()
    assert path.read_bytes() == before
    assert not (tmp_path / "config.jsonc.pre-migration.bak").exists()


def test_show_reports_the_schema_version_without_a_config_file(tmp_path: Path):
    """The version is a gateway fact; probing it must not create a file."""
    path = tmp_path / "absent" / "config.jsonc"

    code, payload = _show(path)

    assert code == 0
    assert payload["schema_version"] == CURRENT_VERSION
    assert payload["migration_pending"] is False
    assert payload["document"] == {"providers": {}, "models": {}, "server": {}}
    assert payload["provider_state"] == {}
    assert not path.exists()
    assert not path.parent.exists()


def test_show_references_carry_every_lane_and_routing_target(tmp_path: Path):
    path = _config(
        tmp_path,
        {
            "providers": {"a": PROVIDER, "b": PROVIDER, "c": PROVIDER},
            "models": {
                "single": {"provider": "a", "upstream_model": "up-a"},
                "lanes": {
                    "providers": [
                        {"name": "a", "upstream_model": "fast"},
                        {"name": "a", "upstream_model": "slow"},
                        {"name": "b", "upstream_model": "up-b"},
                    ],
                    "routing": {
                        "rules": [
                            {"when": {"images": True}, "use": "a"},
                            {"when": {}, "pause": "b"},
                        ]
                    },
                },
                # A rule may only name a lane; an older or hand-edited
                # document can still name a provider the lanes omit.
                "orphan-rule": {
                    "providers": ["a"],
                    "routing": {"rules": [{"when": {}, "use": "c"}]},
                },
                "plain": "b",
            },
            "embeddings_models": {"embed": "a"},
            "server": {},
        },
    )

    code, payload = _show(path)

    assert code == 0
    refs = payload["references"]
    assert refs["model_lanes"] == {
        "embed": [{"provider": "a", "upstream_model": None}],
        "single": [{"provider": "a", "upstream_model": "up-a"}],
        "lanes": [
            {"provider": "a", "upstream_model": "fast"},
            {"provider": "a", "upstream_model": "slow"},
            {"provider": "b", "upstream_model": "up-b"},
        ],
        "orphan-rule": [{"provider": "a", "upstream_model": None}],
        "plain": [{"provider": "b", "upstream_model": None}],
    }
    assert refs["routing_rules"] == {
        "embed": [],
        "single": [],
        "lanes": [
            {"action": "use", "provider": "a"},
            {"action": "pause", "provider": "b"},
        ],
        "orphan-rule": [{"action": "use", "provider": "c"}],
        "plain": [],
    }
    assert refs["model_to_providers"] == {
        "embed": ["a"],
        "single": ["a"],
        "lanes": ["a", "a", "b"],
        "orphan-rule": ["a", "c"],
        "plain": ["b"],
    }
    assert refs["provider_to_models"] == {
        "a": ["embed", "single", "lanes", "lanes", "orphan-rule"],
        "b": ["lanes", "plain"],
        "c": ["orphan-rule"],
    }


def test_show_filter_applies_to_references_and_provider_state(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setenv("LLM_ROSETTA_HOME", str(tmp_path / "root"))
    path = _config(
        tmp_path,
        {
            "providers": {"alcf-a": PROVIDER, "other": PROVIDER},
            "models": {
                "alcf/m": {
                    "providers": [
                        {"name": "alcf-a", "upstream_model": "up"},
                        "other",
                    ],
                    "routing": {"rules": [{"when": {}, "pause": "other"}]},
                },
                "other/m": "other",
            },
            "server": {},
        },
    )

    code, payload = _show(path, "--filter", "alcf")

    assert code == 0
    assert set(payload["providers"]) == {"alcf-a"}
    assert set(payload["models"]) == {"alcf/m"}
    assert set(payload["provider_state"]) == {"alcf-a"}
    refs = payload["references"]
    assert refs["model_to_providers"] == {"alcf/m": ["alcf-a", "other"]}
    assert refs["provider_to_models"] == {"alcf-a": ["alcf/m"]}
    assert refs["model_lanes"] == {
        "alcf/m": [
            {"provider": "alcf-a", "upstream_model": "up"},
            {"provider": "other", "upstream_model": None},
        ]
    }
    assert refs["routing_rules"] == {
        "alcf/m": [{"action": "pause", "provider": "other"}]
    }


def test_show_provider_state_uses_the_default_data_dir(tmp_path: Path, monkeypatch):
    root = tmp_path / "root"
    monkeypatch.setenv("LLM_ROSETTA_HOME", str(root))
    path = _config(
        tmp_path,
        {
            "providers": {
                "team/a": PROVIDER,
                ".hidden": {**PROVIDER, "api_key": "${SECRET_TOKEN}"},
                "a b": PROVIDER,
            },
            "models": {},
            "server": {},
        },
    )

    code, payload = _show(path)

    assert code == 0
    assert payload["provider_state"] == {
        "team/a": {"auth_state_dir": str(root / "data" / "shim-auth" / "team_a")},
        ".hidden": {"auth_state_dir": str(root / "data" / "shim-auth" / "hidden")},
        "a b": {"auth_state_dir": str(root / "data" / "shim-auth" / "a_b")},
    }
    assert all(
        set(entry) == {"auth_state_dir"} for entry in payload["provider_state"].values()
    )


def test_show_provider_state_follows_an_absolute_server_data_dir(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setenv("LLM_ROSETTA_HOME", str(tmp_path / "root"))
    data_dir = tmp_path / "custom-data"
    path = _config(
        tmp_path,
        {
            "providers": {"provider/one": PROVIDER},
            "models": {},
            "server": {"data_dir": str(data_dir)},
        },
    )

    code, payload = _show(path)

    assert code == 0
    assert payload["provider_state"] == {
        "provider/one": {"auth_state_dir": str(data_dir / "shim-auth" / "provider_one")}
    }


def test_show_provider_state_anchors_a_relative_server_data_dir(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setenv("LLM_ROSETTA_HOME", str(tmp_path / "root"))
    path = _config(
        tmp_path,
        {
            "providers": {"provider/one": PROVIDER},
            "models": {},
            "server": {"data_dir": "relative-data"},
        },
    )

    code, payload = _show(path)

    assert code == 0
    assert payload["provider_state"] == {
        "provider/one": {
            "auth_state_dir": str(
                tmp_path / "relative-data" / "shim-auth" / "provider_one"
            )
        }
    }


def test_show_provider_state_expands_env_in_server_data_dir(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setenv("LLM_ROSETTA_HOME", str(tmp_path / "root"))
    data_dir = tmp_path / "expanded"
    monkeypatch.setenv("MY_DATA_DIR", str(data_dir))
    path = _config(
        tmp_path,
        {
            "providers": {"provider/one": PROVIDER},
            "models": {},
            "server": {"data_dir": "${MY_DATA_DIR}"},
        },
    )

    code, payload = _show(path)

    assert code == 0
    assert payload["provider_state"] == {
        "provider/one": {"auth_state_dir": str(data_dir / "shim-auth" / "provider_one")}
    }
    assert payload["document"]["server"]["data_dir"] == "${MY_DATA_DIR}"


def test_show_provider_state_includes_provider_groups(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LLM_ROSETTA_HOME", str(tmp_path / "root"))
    data_dir = tmp_path / "data"
    path = _config(
        tmp_path,
        {
            "providers": {"flat": PROVIDER},
            "provider_groups": {
                "chatgpt": {
                    "label": "ChatGPT",
                    "api_key": "sk-group",
                    "channels": {
                        "a": {
                            "shim": "openai--chat_completions",
                            "base_url": "https://api.openai.com/v1",
                        },
                        "b": {
                            "shim": "openai--chat_completions",
                            "base_url": "https://api.openai.com/v1",
                        },
                    },
                }
            },
            "models": {"m": {"providers": ["chatgpt/a", "chatgpt/b"]}},
            "server": {"data_dir": str(data_dir)},
        },
    )

    code, payload = _show(path)

    assert code == 0
    group_dir = str(data_dir / "shim-auth" / "chatgpt")
    assert payload["provider_state"] == {
        "flat": {"auth_state_dir": str(data_dir / "shim-auth" / "flat")},
        "chatgpt/a": {"auth_state_dir": group_dir},
        "chatgpt/b": {"auth_state_dir": group_dir},
    }

    code, payload = _show(path, "--filter", "chatgpt")

    assert code == 0
    assert set(payload["provider_state"]) == {"chatgpt/a", "chatgpt/b"}


def test_show_provider_state_tolerates_an_invalid_provider_group(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setenv("LLM_ROSETTA_HOME", str(tmp_path / "root"))
    path = _config(
        tmp_path,
        {
            "providers": {"flat": PROVIDER},
            "provider_groups": {"broken": {"channels": {}}},
            "models": {},
            "server": {},
        },
    )

    code, payload = _show(path)

    assert code == 0
    assert set(payload["provider_state"]) == {"flat"}


def test_show_reports_gateway_schema_version_for_a_newer_document(tmp_path: Path):
    path = _config(
        tmp_path,
        {
            "config_version": CURRENT_VERSION + 1,
            "providers": {"a": PROVIDER},
            "models": {},
            "server": {},
        },
    )

    code, payload = _show(path)

    assert code == 0
    assert payload["schema_version"] == CURRENT_VERSION
    assert payload["migration_pending"] is False
    assert payload["document"]["config_version"] == CURRENT_VERSION + 1


def test_apply_refuses_a_document_that_needs_migration(tmp_path: Path):
    """Writing would carry the migration out as a side effect, so it refuses."""
    path = tmp_path / "config.jsonc"
    path.write_text(json.dumps({"providers": {}, "models": {}}), encoding="utf-8")
    before = path.read_bytes()
    code, payload = _apply(path, {"providers": {"a": PROVIDER}})
    assert code == 2
    assert payload["ok"] is False
    assert payload["code"] == "needs-migration"
    assert "gateway migrate" in payload["errors"][0]
    assert path.read_bytes() == before
    assert not (tmp_path / "config.jsonc.pre-migration.bak").exists()


def test_cli_audit_one_row_and_no_secret(tmp_path: Path):
    path = _config(
        tmp_path,
        {"providers": {"a": PROVIDER}, "models": {}, "server": {"data_dir": "audit"}},
    )
    new = {**PROVIDER, "api_key": "test-value-never-log"}
    assert _apply(path, {"providers": {"a": new}})[0] == 0
    assert _apply(path, {"providers": {"a": new}})[0] == 0
    assert _apply(path, {"providers": {"a": PROVIDER}}, "--dry-run")[0] == 0
    assert _apply(path, {"models": {"bad": "missing-provider"}})[0] != 0
    with sqlite3.connect(tmp_path / "audit/gateway.db") as db:
        rows = db.execute(
            "select message, details from ops_log where event_type = 'config_change'"
        ).fetchall()
    assert len(rows) == 1
    assert json.loads(rows[0][1])["changed_fields"] == ["providers.a.api_key"]
    assert new["api_key"] not in str(rows) and PROVIDER["api_key"] not in str(rows)


def test_wizard_rename_audits_derived_model_edit(tmp_path: Path):
    from llm_rosetta_gateway.cli import configure
    from llm_rosetta_gateway.config.edit import ConfigDraft

    path = _config(
        tmp_path,
        {
            "providers": {"a": PROVIDER},
            "models": {"m": "a"},
            "server": {"data_dir": "audit"},
        },
    )
    draft = ConfigDraft.load(str(path))
    draft.rename_provider("a", "b")
    assert configure._review(draft, yes=True, dry_run=False) == 0
    with sqlite3.connect(tmp_path / "audit/gateway.db") as db:
        (row,) = db.execute("select details from ops_log").fetchall()
    assert set(json.loads(row[0])["changed_fields"]) == {
        "models.m",
        "providers.a",
        "providers.b",
    }


def test_unwritable_audit_store_never_reports_success(tmp_path: Path):
    from llm_rosetta_gateway.cli import configure
    from llm_rosetta_gateway.config.audit import ConfigAuditError
    from llm_rosetta_gateway.config.edit import ConfigDraft

    (tmp_path / "not-a-directory").write_text("regular file")
    path = _config(
        tmp_path,
        {
            "providers": {"a": PROVIDER},
            "models": {},
            "server": {"data_dir": "not-a-directory"},
        },
    )
    draft = ConfigDraft.load(str(path))
    draft.rename_provider("a", "b")
    with pytest.raises(
        ConfigAuditError,
        match="Config was saved, but its audit row could not be written",
    ):
        configure._review(draft, yes=True, dry_run=False)
    assert "b" in json.loads(path.read_text())["providers"]


def test_port_edit_preserves_legacy_logs_and_schema(tmp_path: Path, monkeypatch):
    from llm_rosetta_gateway import cli

    data = tmp_path / "audit"
    data.mkdir()
    legacy = data / "request_log.jsonl"
    history = b'{"model":"historical"}\n'
    legacy.write_bytes(history)
    with sqlite3.connect(data / "gateway.db") as db:
        db.execute(
            "create table schema_version(version integer primary key, applied_at text)"
        )
    path = _config(tmp_path, {"server": {"data_dir": "audit", "port": 8000}})
    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda *a, **kw: path.write_text(path.read_text().replace("8000", "8001")),
    )
    assert cli.serve_main(["--edit", "--config", str(path)]) == 0
    assert legacy.read_bytes() == history
    with sqlite3.connect(data / "gateway.db") as db:
        assert db.execute("select version from schema_version").fetchall() == []
        assert db.execute("select message from ops_log").fetchall() == [
            ("Config server updated: server.port",)
        ]


@pytest.mark.parametrize("content", ["{", "[]"])
def test_editor_rejects_invalid_document_without_audit(
    tmp_path, monkeypatch, capsys, content
):
    from llm_rosetta_gateway import cli

    monkeypatch.setenv("LLM_ROSETTA_HOME", str(tmp_path / "root"))
    path = _config(tmp_path, {"server": {"data_dir": "custom"}})
    monkeypatch.setattr(
        cli.subprocess, "run", lambda *a, **kw: path.write_text(content)
    )
    assert cli.serve_main(["--edit", "--config", str(path)]) == 1
    assert "valid JSONC object" in capsys.readouterr().err
    assert path.read_text() == content
    assert not (tmp_path / "root/data/gateway.db").exists()
    assert not (tmp_path / "custom/gateway.db").exists()
