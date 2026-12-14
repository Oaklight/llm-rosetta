"""Tests for the headless config draft used by ``gateway configure``."""

from __future__ import annotations

import json

import pytest

from llm_rosetta_gateway.config.edit import (
    ConfigConflict,
    ConfigDraft,
    ConfigEditError,
)


def _load(tmp_path, name: str = "config.jsonc") -> ConfigDraft:
    return ConfigDraft.load(str(tmp_path / name))


def test_add_provider_and_model_round_trip(tmp_path):
    draft = _load(tmp_path)
    draft.add_provider("openai", "openai--chat_completions")
    draft.add_model("gpt-4o", "openai")

    result = draft.commit()

    data = json.loads((tmp_path / "config.jsonc").read_text())
    assert result.changed is True
    assert result.previous_kept is False
    assert data["providers"]["openai"] == {
        "type": "openai--chat_completions",
        "base_url": "https://api.openai.com/v1",
        "api_key": "${OPENAI_API_KEY}",
    }
    assert data["models"]["gpt-4o"] == {"provider": "openai"}


def test_unknown_provider_type_is_refused(tmp_path):
    draft = _load(tmp_path)

    with pytest.raises(ConfigEditError, match="unknown provider type or shim"):
        draft.add_provider("p", "not-a-provider")


def test_base_format_needs_an_explicit_base_url(tmp_path):
    draft = _load(tmp_path)

    with pytest.raises(ConfigEditError, match="needs a base URL"):
        draft.add_provider("local", "chat_completions")


def test_retired_provider_type_names_its_replacement(tmp_path):
    draft = _load(tmp_path)

    with pytest.raises(ConfigEditError, match="chat_completions"):
        draft.add_provider("openai", "openai_chat")


def test_validation_reads_shim_before_type(tmp_path):
    """``shim:`` wins over ``type:``, the precedence ``config.resolve`` gives.

    Reading ``type:`` first refuses this entry with "unknown provider type or
    shim", which is what the loader does not do.
    """
    draft = _load(tmp_path)
    draft.data["providers"]["p"] = {
        "type": "not-a-provider",
        "shim": "openai--chat_completions",
        "base_url": "https://api.openai.com/v1",
    }

    assert draft.validate().errors == []


def test_validation_refuses_a_bogus_shim_over_a_valid_type(tmp_path):
    """The precedence does not hide an unknown shim behind a valid type."""
    draft = _load(tmp_path)
    draft.data["providers"]["p"] = {
        "type": "openai--chat_completions",
        "shim": "no_such_shim_xyz",
        "base_url": "https://api.openai.com/v1",
    }

    errors = "\n".join(draft.validate().errors)

    assert "no_such_shim_xyz" in errors


def test_remove_provider_refuses_a_referenced_provider(tmp_path):
    draft = _load(tmp_path)
    draft.add_provider("openai", "openai--chat_completions")
    draft.add_model("gpt-4o", "openai")

    with pytest.raises(ConfigEditError, match="used by models"):
        draft.remove_provider("openai")

    result = draft.remove_provider("openai", cascade="trim")
    assert result.deleted_models == ("gpt-4o",)
    assert result.trimmed_models == ()
    assert "openai" not in draft.providers
    assert "gpt-4o" not in draft.models


def test_remove_provider_delete_cascade_removes_every_affected_model(tmp_path):
    draft = _load(tmp_path)
    draft.add_provider("openai", "openai--chat_completions")
    draft.add_provider("backup", "openai--chat_completions")
    draft.add_model("gpt-4o", "openai")
    draft.add_model("shared", "openai")
    draft.data["models"]["shared"] = {"providers": ["openai", "backup"]}

    result = draft.remove_provider("openai", cascade="delete")

    assert result.deleted_models == ("gpt-4o", "shared")
    assert result.trimmed_models == ()
    assert "openai" not in draft.providers
    assert "gpt-4o" not in draft.models
    assert "shared" not in draft.models
    assert "backup" in draft.providers


def test_commit_detects_a_concurrent_write(tmp_path):
    path = tmp_path / "config.jsonc"
    path.write_text('{"providers": {}, "models": {}, "server": {}}\n')
    draft = ConfigDraft.load(str(path))
    draft.add_provider("openai", "openai--chat_completions")
    path.write_text('{"providers": {}, "models": {}, "server": {}}\n')

    with pytest.raises(ConfigConflict):
        draft.commit()


def test_second_commit_keeps_the_previous_file(tmp_path):
    draft = _load(tmp_path)
    draft.add_provider("openai", "openai--chat_completions")
    first = draft.commit()
    draft.set_server(host="127.0.0.1")
    second = draft.commit()

    assert first.previous_kept is False
    assert second.previous_kept is True
    assert (tmp_path / "config.jsonc.prev").is_file()


def test_validation_reports_a_model_without_a_provider(tmp_path):
    draft = _load(tmp_path)
    draft.data["models"]["gpt-4o"] = {"provider": "missing"}

    validation = draft.validate()

    assert not validation.ok
    assert any("not configured" in error for error in validation.errors)


def test_validation_checks_server_port_and_tls_pair(tmp_path):
    draft = _load(tmp_path)
    draft.set_server(port=70000, tls_cert="cert.pem")

    errors = "\n".join(draft.validate().errors)

    assert "between 1 and 65535" in errors
    assert "tls_cert and server.tls_key" in errors


def test_diff_contains_the_added_provider(tmp_path):
    draft = _load(tmp_path)
    draft.add_provider("openai", "openai--chat_completions")

    diff = draft.diff()

    assert "current" in diff
    assert '+    "openai"' in diff


def test_diff_redacts_literal_credentials(tmp_path):
    draft = _load(tmp_path)
    draft.add_provider(
        "openai", "openai--chat_completions", api_key="sk-live-do-not-print"
    )
    draft.set_admin_password("hunter2-secret")
    draft.data["embeddings_providers"] = {
        "embed": {
            "type": "openai",
            "base_url": "https://api.example.com/v1",
            "api_key": "sk-embed-do-not-print",
        }
    }

    diff = draft.diff()

    assert "sk-live-do-not-print" not in diff
    assert "sk-embed-do-not-print" not in diff
    assert "hunter2-secret" not in diff
    assert "*** redacted (" in diff


def test_diff_keeps_environment_placeholders_visible(tmp_path):
    draft = _load(tmp_path)
    draft.add_provider("openai", "openai--chat_completions")

    diff = draft.diff()

    assert "${OPENAI_API_KEY}" in diff
    assert "*** redacted" not in diff


def test_diff_redacts_a_literal_key_already_on_disk(tmp_path):
    path = tmp_path / "config.jsonc"
    path.write_text(
        '{"providers": {"openai": {"base_url": "https://api.openai.com/v1", '
        '"api_key": "sk-existing-literal"}}, "models": {}}'
    )
    draft = ConfigDraft.load(str(path))
    draft.update_provider("openai", base_url="https://api.openai.com/v2")

    diff = draft.diff()

    assert "sk-existing-literal" not in diff
    assert "*** redacted (" in diff


def test_diff_shows_a_password_only_change(tmp_path):
    draft = _load(tmp_path)
    draft.set_admin_password("hunter2-secret")

    diff = draft.diff()

    assert diff
    assert "admin_password" in diff
    assert "*** redacted (" in diff
    assert "hunter2-secret" not in diff


def test_diff_does_not_flag_an_unchanged_secret(tmp_path):
    path = tmp_path / "config.jsonc"
    path.write_text(
        '{"providers": {"openai": {"base_url": "https://api.openai.com/v1", '
        '"api_key": "sk-stays-the-same"}}, "models": {}}'
    )
    draft = ConfigDraft.load(str(path))
    draft.update_provider("openai", base_url="https://api.openai.com/v2")

    diff = draft.diff()

    changed = [
        line
        for line in diff.splitlines()
        if line[:1] in "+-" and not line.startswith(("+++", "---"))
    ]
    assert not any("api_key" in line for line in changed)
    assert "sk-stays-the-same" not in diff


def test_diff_shows_a_changed_literal_key_without_revealing_it(tmp_path):
    path = tmp_path / "config.jsonc"
    path.write_text(
        '{"providers": {"openai": {"base_url": "https://api.openai.com/v1", '
        '"api_key": "sk-old-secret"}}, "models": {}}'
    )
    draft = ConfigDraft.load(str(path))
    draft.update_provider("openai", api_key="sk-new-secret")

    diff = draft.diff()

    changed = [
        line
        for line in diff.splitlines()
        if line[:1] in "+-" and not line.startswith(("+++", "---"))
    ]
    assert len([line for line in changed if "api_key" in line]) == 2
    assert "sk-old-secret" not in diff
    assert "sk-new-secret" not in diff


def test_admin_password_must_be_literal(tmp_path):
    draft = _load(tmp_path)
    draft.set_server(admin_password="${ADMIN_PASSWORD}")

    errors = "\n".join(draft.validate().errors)

    assert "must be a literal value" in errors
