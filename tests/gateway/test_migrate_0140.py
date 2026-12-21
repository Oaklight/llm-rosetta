"""``llm-rosetta gateway migrate``: the one-shot migration for the 0.14.0 removals (#919).

Config rewrites are checked against the retired-names table itself, so a row
added to the table without a rewrite fails here.
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
from pathlib import Path

import pytest

from llm_rosetta.api import FORMATS_BY_TYPE, retired_names

from llm_rosetta_gateway._vendor import jsonx
from llm_rosetta_gateway.config.migrate import migrate_0140 as mig
from llm_rosetta_gateway.config.migrate.migrations import CURRENT_VERSION

ROWS = retired_names.RETIRED_NAMES


def _load(text: str) -> dict:
    return jsonx.loads(text)


def _config_for(row: retired_names.RetiredName) -> dict:
    """The smallest config that spells *row* where the loader reads it."""
    if row.kind == retired_names.PROVIDER_TYPE:
        return dict(providers=dict(p=dict(type=row.name, api_key="k")))
    if row.kind == retired_names.SHIM:
        return dict(providers=dict(p=dict(shim=row.name, api_key="k")))
    config: dict = dict(
        providers=dict(p=dict(api_key="k", type="chat_completions")),
        models=dict(m=dict(provider="p", type=row.name, capabilities=[row.name])),
    )
    config[f"{row.name}_providers"] = dict(q=dict(format="openai"))
    config[f"default_{row.name}_format"] = "openai"
    config["providers"]["p"][f"{row.name}_format"] = "openai"
    return config


def _strings(value: object) -> list[str]:
    """Every string, key or value, in a decoded config."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [s for item in value for s in _strings(item)]
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in [str(k), *_strings(v)]]
    return []


def _brace(text: str) -> str:
    """Samples spell braces, slashes and the dollar sign as markers."""
    slash = chr(47)
    marks = dict(
        ENV=chr(36) + chr(123) + "OPENAI_API_KEY" + chr(125),
        C=slash * 2,
        BO=slash + "*",
        BC="*" + slash,
        P=slash + "v1" + slash + "embeddings",
    )
    text = text.replace("\u00ab", chr(123)).replace("\u00bb", chr(125))
    for key, value in marks.items():
        text = text.replace(f"@{key}@", value)
    return text


def test_the_table_has_the_rows_the_guide_counts() -> None:
    assert len(ROWS) == 38


@pytest.mark.parametrize("row", ROWS, ids=lambda r: f"{r.kind}:{r.name}")
def test_every_retired_name_migrates(row: retired_names.RetiredName) -> None:
    text = json.dumps(_config_for(row), indent=2)
    result = mig.migrate_config_text(text)
    assert result.error is None
    assert not [i for i in result.items if i.action == "unmapped"]
    new = _load(result.new_text)
    if row.kind == retired_names.MODEL_TYPE:
        assert new["models"]["m"]["type"] == row.replacement
        assert new["models"]["m"]["capabilities"] == [row.replacement]
        assert f"{row.replacement}_providers" in new
        assert f"default_{row.replacement}_format" in new
        assert f"{row.replacement}_format" in new["providers"]["p"]
        keys = [k for k in _strings(new) if k.startswith(f"{row.name}_")]
        assert keys == []
    elif row.kind == retired_names.SHIM:
        assert new["providers"]["p"]["shim"] == row.replacement
        # A preset is spelled as the install entry it maps to (#1660).
        install = new.get("shims", dict()).get("install", [])
        assert "presets" not in new.get("shims", dict())
        if row.install:
            assert row.install in install
        else:
            assert install == []
    else:
        assert new["providers"]["p"]["type"] == row.replacement
    # A second run finds nothing to do.
    again = mig.migrate_config_text(result.new_text)
    assert not again.changed
    # A replacement whose vendor moved to contrib (#1660) is reported as a
    # note on every run; a note is not work left to do.
    assert [i for i in again.items if i.action != "note"] == []


def _doc(*lines: str) -> str:
    return _brace("\n".join(lines) + "\n")


COMMENTED = _doc(
    "«",
    "  @C@ gateway config",
    '  "providers": «',
    "    @BO@ the main one @BC@",
    '    "main": «',
    '      "type": "openai_chat",  @C@ the chat lane',
    '      "api_key": "@ENV@",',
    "    »,",
    '    "claude": «',
    '      "shim": "anthropic",',
    '      "embedding_format": "openai",',
    '      "embedding": «',
    '        "format": "google",',
    "      »,",
    "    »,",
    "  »,",
    '  "models": «',
    '    "emb": «',
    '      "provider": "main",',
    '      "type": "embedding",   @C@ keep this comment',
    '      "capabilities": ["embedding"],',
    "    »,",
    "  »,",
    '  "default_embedding_format": "openai",',
    '  "embedding_providers": «',
    '    "e1": «',
    '      "format": "google",',
    '      "embedding_path": "@P@",',
    "    »,",
    "  »,",
    "»",
)

COMMENTED_EXPECTED = _doc(
    "«",
    "  @C@ gateway config",
    '  "providers": «',
    "    @BO@ the main one @BC@",
    '    "main": «',
    '      "type": "chat_completions",  @C@ the chat lane',
    '      "api_key": "@ENV@",',
    "    »,",
    '    "claude": «',
    '      "shim": "anthropic--messages",',
    '      "embeddings_format": "openai",',
    '      "embeddings": «',
    '        "format": "google_generate",',
    "      »,",
    "    »,",
    "  »,",
    '  "models": «',
    '    "emb": «',
    '      "provider": "main",',
    '      "type": "embeddings",   @C@ keep this comment',
    '      "capabilities": ["embeddings"],',
    "    »,",
    "  »,",
    '  "default_embeddings_format": "openai",',
    '  "embeddings_providers": «',
    '    "e1": «',
    '      "format": "google_generate",',
    '      "embeddings_path": "@P@",',
    "    »,",
    "  »,",
    "»",
)


def test_comments_order_and_formatting_survive() -> None:
    result = mig.migrate_config_text(COMMENTED)
    assert result.error is None
    # Byte-for-byte: only the retired names changed, nothing else moved.
    assert result.new_text == COMMENTED_EXPECTED
    assert [i for i in result.items if i.action == "unmapped"] == []
    for comment in ("@C@ gateway config", "@BO@ the main one @BC@", "@C@ keep this"):
        assert _brace(comment) in result.new_text


def test_rate_limit_trust_proxy_false_is_removed() -> None:
    text = _doc(
        "«",
        '  "server": «',
        '    "rate_limit": « "enabled": true, "trust_proxy": false »,',
        "  »",
        "»",
    )
    result = mig.migrate_config_text(text)
    assert result.error is None
    assert not [i for i in result.items if i.action == "unmapped"]
    new = _load(result.new_text)
    assert new["server"]["rate_limit"] == {"enabled": True}
    item = next(i for i in result.items if i.where == "server.rate_limit.trust_proxy")
    assert (item.action, item.old, item.new) == (
        "rewrite",
        "trust_proxy",
        "(removed)",
    )
    assert not mig.migrate_config_text(result.new_text).changed


def test_rate_limit_trust_proxy_true_needs_the_operator_s_cidrs() -> None:
    text = _doc(
        "«",
        '  "server": «',
        '    "rate_limit": « "trust_proxy": true »,',
        "  »",
        "»",
    )
    result = mig.migrate_config_text(text)
    assert result.error is None
    assert not result.changed
    items = [i for i in result.items if i.action != "note"]
    assert [(i.action, i.where) for i in items] == [
        ("unmapped", "server.rate_limit.trust_proxy")
    ]
    assert "server.trusted_proxies" in items[0].detail
    assert _load(result.new_text)["server"]["rate_limit"]["trust_proxy"] is True


def test_a_bare_retired_provider_key_gets_its_identity_added() -> None:
    text = _doc(
        "«",
        '  "providers": «',
        '    "openai_chat": « "api_key": "k" »,',
        '    "openai_responses": « "api_key": "k" »,',
        '    "anthropic": « "api_key": "k" »,',
        '    "google": « "api_key": "k" »',
        "  »,",
        '  "models": «',
        '    "gpt-4o": "openai_chat",',
        '    "claude": « "provider": "anthropic" »,',
        '    "emb": « "provider": "openai_chat", "type": "embedding" »',
        "  »",
        "»",
    )
    result = mig.migrate_config_text(text)
    assert result.error is None
    assert not [i for i in result.items if i.action == "unmapped"]
    new = _load(result.new_text)
    assert new["providers"]["openai_chat"]["type"] == "chat_completions"
    assert new["providers"]["openai_responses"]["type"] == "openai--open_responses"
    assert new["providers"]["anthropic"]["shim"] == "anthropic--messages"
    assert new["providers"]["google"]["shim"] == "google--google_generate"
    # Model provider references are keys, not retired type names.
    assert new["models"]["gpt-4o"] == "openai_chat"
    assert new["models"]["claude"]["provider"] == "anthropic"
    assert new["models"]["emb"]["provider"] == "openai_chat"
    assert new["models"]["emb"]["type"] == "embeddings"
    adds = {(i.where, i.new) for i in result.items if i.action == "add"}
    assert adds == {
        ("providers.openai_chat.type", "chat_completions"),
        ("providers.openai_responses.type", "openai--open_responses"),
        ("providers.anthropic.shim", "anthropic--messages"),
        ("providers.google.shim", "google--google_generate"),
    }
    again = mig.migrate_config_text(result.new_text)
    assert not again.changed
    assert [i for i in again.items if i.action != "note"] == []


def test_model_provider_lanes_are_not_rewritten() -> None:
    text = _doc(
        "«",
        '  "providers": « "openai_chat": « "api_key": "k" » »,',
        '  "models": «',
        '    "gpt": «',
        '      "providers": [« "name": "openai_chat" », "openai_chat"]',
        "    »",
        "  »",
        "»",
    )
    result = mig.migrate_config_text(text)
    assert result.error is None
    assert not [i for i in result.items if i.action == "unmapped"]
    new = _load(result.new_text)
    assert new["models"]["gpt"]["providers"] == [
        {"name": "openai_chat"},
        "openai_chat",
    ]


def test_presets_become_install_entries_and_comments_stay() -> None:
    text = _doc(
        "«",
        '  "providers": «',
        '    "a": « "shim": "argo--openai_chat" »,',
        '    "b": « "shim": "alcf--sophia" »,',
        "  »,",
        '  "shims": «',
        '    "presets": ["asksage"],  @C@ keep',
        "  »,",
        "»",
    )
    result = mig.migrate_config_text(text)
    # The declared preset and the two a renamed shim needs become install
    # entries in the slot `presets` held, so the comment stays on its line.
    assert _brace(
        '"install": ["argonne:asksage", "argonne:alcf", "argonne:argo"],  @C@ keep'
    ) in (result.new_text)
    new = _load(result.new_text)
    assert new["providers"]["a"]["shim"] == "argo--chat_completions"
    assert new["providers"]["b"]["shim"] == "alcf_sophia--chat_completions"
    assert [(i.old, i.new) for i in result.items if i.where == "shims.presets"] == [
        ("asksage", "argonne:asksage"),
        ("alcf", "argonne:alcf"),
        ("argo", "argonne:argo"),
    ]
    assert not mig.migrate_config_text(result.new_text).changed


def test_0_13_shim_names_get_qualified_and_install_entries() -> None:
    text = _doc(
        "«",
        '  "providers": «',
        '    "deep": « "shim": "deepseek" »,',
        '    "responses": « "shim": "openai_responses" »,',
        '    "moon": « "type": "moonshot" »,',
        '    "grok": « "shim": "xai" »,',
        '    "qwen": « "api_key": "k" »,',
        '    "zhipu": « "api_key": "k" »',
        "  »,",
        '  "shims": « "install": ["xai", "contrib:moonshot"] »',
        "»",
    )
    result = mig.migrate_config_text(text)
    assert result.error is None
    assert not [i for i in result.items if i.action == "unmapped"]
    new = _load(result.new_text)
    assert new["providers"]["deep"]["shim"] == "deepseek--chat_completions"
    assert new["providers"]["responses"]["shim"] == "openai--open_responses"
    assert new["providers"]["moon"]["type"] == "moonshot--chat_completions"
    assert new["providers"]["grok"]["shim"] == "xai--chat_completions"
    assert new["providers"]["qwen"]["shim"] == "qwen--chat_completions"
    assert new["providers"]["zhipu"]["shim"] == "zhipu--chat_completions"
    assert new["shims"]["install"] == [
        "contrib:xai",
        "contrib:moonshot",
        "contrib:qwen",
        "contrib:zhipu",
    ]
    assert not mig.migrate_config_text(result.new_text).changed


def test_shims_remotes_is_reported_and_names_the_way_out() -> None:
    """``remotes`` has no manifest equivalent: it is never rewritten, always reported."""
    text = _doc(
        "«",
        '  "shims": «',
        '    "presets": ["alcf"],',
        '    "remotes": [«"url": "https://github.com/acme/shims", "ref": "v1"»]',
        "  »,",
        "»",
    )
    result = mig.migrate_config_text(text)
    unmapped = [i for i in result.items if i.action == "unmapped"]
    assert [i.where for i in unmapped] == ["shims.remotes"]
    # The operator is told both ways out, and the key itself is left alone.
    assert "shims.sources" in unmapped[0].detail
    assert "extensions directory" in unmapped[0].detail
    new = _load(result.new_text)
    assert new["shims"]["install"] == ["argonne:alcf"]
    assert new["shims"]["remotes"] == [
        {"url": "https://github.com/acme/shims", "ref": "v1"}
    ]


def test_a_preset_a_remote_pinned_is_converted_like_any_other() -> None:
    """The remote path is gone, so a pin no longer keeps a preset out of ``install``."""
    text = _doc(
        "«",
        '  "shims": «',
        '    "presets": ["argo"],',
        '    "remotes": [«"url": "https://github.com/Oaklight/llm-rosetta-shim-argonne"»]',
        "  »,",
        "»",
    )
    result = mig.migrate_config_text(text)
    new = _load(result.new_text)
    assert new["shims"]["install"] == ["argonne:argo"]
    assert "presets" not in new["shims"]
    assert [i.where for i in result.items if i.action == "unmapped"] == [
        "shims.remotes"
    ]


def test_a_needed_preset_creates_the_shims_section_when_absent() -> None:
    text = _doc(
        "«",
        "  @C@ only a shim",
        '  "providers": «',
        '    "a": « "shim": "asksage--anthropic" »,',
        "  »,",
        "»",
    )
    result = mig.migrate_config_text(text)
    assert _brace("@C@ only a shim") in result.new_text
    assert _load(result.new_text)["shims"] == {"install": ["argonne:asksage"]}
    assert not mig.migrate_config_text(result.new_text).changed


def test_preset_already_declared_is_not_added_twice() -> None:
    config = dict(
        providers=dict(a=dict(shim="argo--anthropic")),
        shims=dict(presets=["argo"]),
    )
    result = mig.migrate_config_text(json.dumps(config, indent=2))
    assert _load(result.new_text)["shims"] == {"install": ["argonne:argo"]}
    assert [i.old for i in result.items if i.where == "shims.presets"] == ["argo"]


def test_shims_lists_and_endpoint_shims_are_rewritten() -> None:
    config = dict(
        providers=dict(a=dict(type="chat_completions", embeddings_shim="openai")),
        shims=dict(disabled=["minimax--openai_chat"]),
    )
    result = mig.migrate_config_text(json.dumps(config, indent=2))
    new = _load(result.new_text)
    assert new["providers"]["a"]["embeddings_shim"] == "openai--chat_completions"
    assert new["shims"]["disabled"] == ["minimax--chat_completions"]


def test_a_current_format_that_is_also_a_retired_shim_is_kept() -> None:
    config = dict(providers=dict(a=dict(type="google_generate")))
    assert not mig.migrate_config_text(json.dumps(config)).changed


def test_replacement_formats_are_real_formats() -> None:
    llm = FORMATS_BY_TYPE["llm"]
    assert all(fmt in llm for fmt in mig._format_tag_map().values())
    assert mig._format_tag_map()["openai_responses"] == "open_responses"


def _unmapped(text: str) -> list[mig.Item]:
    result = mig.migrate_config_text(text)
    return [i for i in result.items if i.action == "unmapped"]


def test_a_provider_key_that_is_a_retired_name_gets_an_identity_added() -> None:
    config = dict(providers=dict(anthropic=dict(api_key="k")))
    text = json.dumps(config, indent=2)
    result = mig.migrate_config_text(text)
    new = _load(result.new_text)
    assert new["providers"]["anthropic"] == {
        "api_key": "k",
        "shim": "anthropic--messages",
    }
    [item] = [i for i in result.items if i.action == "add"]
    assert item.where == "providers.anthropic.shim"
    assert item.new == "anthropic--messages"
    assert not [i for i in result.items if i.action == "unmapped"]


def test_a_key_collision_is_reported_and_nothing_is_overwritten() -> None:
    config = dict(embedding_providers=dict(), embeddings_providers=dict())
    text = json.dumps(config)
    result = mig.migrate_config_text(text)
    assert result.new_text == text
    assert [i.old for i in _unmapped(text)] == ["embedding_providers"]


def test_a_compound_retired_name_in_an_unknown_place_is_reported() -> None:
    config = dict(models=dict(m=dict(provider="argo--openai_chat", note="google")))
    items = _unmapped(json.dumps(config))
    assert [i.old for i in items] == ["argo--openai_chat"]
    assert items[0].where == "models.m.provider"


def test_unparseable_config_is_an_error_and_unchanged() -> None:
    result = mig.migrate_config_text("not json")
    assert result.error and not result.changed


# --------------------------------------------------------------------------
# The command: dry run, --write, report, exit codes
# --------------------------------------------------------------------------


def _write(tmp_path: Path, text: str = COMMENTED) -> Path:
    path = tmp_path / "config.jsonc"
    path.write_bytes(text.encode())
    return path


def test_dry_run_prints_a_diff_and_touches_nothing(tmp_path, capsys) -> None:
    path = _write(tmp_path)
    before = path.read_bytes()
    assert mig.main(["--config", str(path)]) == 0
    out = capsys.readouterr().out
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["config.jsonc"]
    assert '-      "type": "openai_chat",' in out
    assert '+      "type": "chat_completions",' in out
    assert "dry run" in out


def test_write_backs_up_then_rewrites_and_is_idempotent(tmp_path) -> None:
    path = _write(tmp_path)
    original = path.read_bytes()
    assert mig.main(["--config", str(path), "--write"]) == 0
    assert path.read_text() == COMMENTED_EXPECTED
    assert (tmp_path / "config.jsonc.bak").read_bytes() == original
    after = path.read_bytes()
    files = sorted(p.name for p in tmp_path.iterdir())
    # The second run has nothing to do: no change, no new backup.
    assert mig.main(["--config", str(path), "--write"]) == 0
    assert path.read_bytes() == after
    assert sorted(p.name for p in tmp_path.iterdir()) == files


def test_only_a_written_config_migration_adds_an_audit_row(tmp_path):
    path = _write(
        tmp_path,
        json.dumps(
            {
                "providers": {"p": {"type": "openai_chat", "api_key": "test-private"}},
                "server": {"data_dir": "audit"},
            }
        ),
    )
    args = ["--config", str(path)]
    store = tmp_path / "audit" / "gateway.db"
    assert mig.main(args) == 0
    assert mig.main([*args, "--check"]) == 3
    assert not store.exists()
    assert mig.main([*args, "--write"]) == 0
    assert _load(path.read_text())["providers"]["p"]["type"] == "chat_completions"
    assert mig.main([*args, "--write"]) == 0
    with sqlite3.connect(store) as db:
        (row,) = db.execute(
            "SELECT message, details FROM ops_log WHERE event_type='config_change'"
        ).fetchall()
    assert json.loads(row[1])["changed_fields"] == ["providers.p.type"]
    assert "test-private" not in str(row)


def test_write_keeps_a_bom_and_crlf(tmp_path) -> None:
    text = COMMENTED.replace("\n", "\r\n")
    path = tmp_path / "config.jsonc"
    path.write_bytes(b"\xef\xbb\xbf" + text.encode())
    assert mig.main(["--config", str(path), "--write"]) == 0
    expected = COMMENTED_EXPECTED.replace("\n", "\r\n").encode()
    assert path.read_bytes() == b"\xef\xbb\xbf" + expected


def test_check_exits_3_when_rewrites_are_pending(tmp_path) -> None:
    path = _write(tmp_path)
    assert mig.main(["--config", str(path), "--check"]) == 3
    assert mig.main(["--config", str(path), "--write"]) == 0
    assert mig.main(["--config", str(path), "--check"]) == 0


def test_unmapped_items_exit_1_and_the_rest_is_still_written(tmp_path) -> None:
    config = dict(
        providers=dict(other=dict(type="openai_chat")),
        shims=dict(remotes=[{"url": "https://github.com/acme/shims"}]),
    )
    path = _write(tmp_path, json.dumps(config, indent=2))
    assert mig.main(["--config", str(path), "--write"]) == 1
    new = _load(path.read_text())
    assert new["providers"]["other"]["type"] == "chat_completions"
    assert new["shims"]["remotes"] == [{"url": "https://github.com/acme/shims"}]


def test_unparseable_and_missing_files_exit_2(tmp_path) -> None:
    bad = _write(tmp_path, "not json")
    assert mig.main(["--config", str(bad)]) == 2
    assert mig.main(["--config", str(tmp_path / "missing.jsonc")]) == 2


def test_json_report(tmp_path, capsys) -> None:
    path = _write(tmp_path)
    assert mig.main(["--config", str(path), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["exit_code"] == 0 and report["write"] is False
    assert report["configs"][0]["changed"] is True
    olds = [i["old"] for i in report["items"]]
    assert "openai_chat" in olds and "embedding_providers" in olds
    assert all(i["scope"] == "config" for i in report["items"])


# --------------------------------------------------------------------------
# The database
# --------------------------------------------------------------------------


def _make_db(path: Path) -> None:
    counters = dict(
        by_source_provider=dict(openai_chat=3, chat_completions=2, anthropic=1),
        by_target_provider=dict(anthropic=4, main=1),
    )
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE request_log (id TEXT, source_provider TEXT, "
        "target_provider TEXT, target_provider_name TEXT, model_type TEXT)"
    )
    conn.execute(
        "CREATE TABLE error_dumps (id TEXT, source_provider TEXT, target_provider TEXT)"
    )
    conn.execute("CREATE TABLE metrics (key TEXT PRIMARY KEY, value TEXT)")
    rows = [
        ("1", "openai_chat", "anthropic", "anthropic", "llm"),
        ("2", "openai_responses", "google", "google", "embedding"),
        ("3", "chat_completions", "messages", "claude", "decision"),
        ("4", "anthropic", "openai_chat", None, "llm"),
    ]
    conn.executemany("INSERT INTO request_log VALUES (?, ?, ?, ?, ?)", rows)
    conn.execute("INSERT INTO error_dumps VALUES ('e1', 'google', 'openai_responses')")
    conn.execute("INSERT INTO metrics VALUES ('counters', ?)", (json.dumps(counters),))
    conn.commit()
    conn.close()


def _dump(path: Path) -> list:
    conn = sqlite3.connect(path)
    try:
        return [
            conn.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()
            for table in ("request_log", "error_dumps", "metrics")
        ]
    finally:
        conn.close()


def test_db_dry_run_counts_and_changes_nothing(tmp_path) -> None:
    db = tmp_path / "gateway.db"
    _make_db(db)
    before = db.read_bytes()
    result = mig.migrate_db(db)
    assert result.error is None and result.backup is None
    assert db.read_bytes() == before
    rewrites = [i for i in result.items if i.action == "rewrite"]
    counts = dict(((i.where, i.old), i.count) for i in rewrites)
    assert counts[("request_log.source_provider", "openai_chat")] == 1
    assert counts[("request_log.source_provider", "openai_responses")] == 1
    assert counts[("request_log.source_provider", "anthropic")] == 1
    assert counts[("request_log.target_provider", "anthropic")] == 1
    assert counts[("request_log.target_provider", "google")] == 1
    assert counts[("request_log.target_provider", "openai_chat")] == 1
    assert counts[("request_log.model_type", "embedding")] == 1
    assert counts[("request_log.model_type", "decision")] == 1
    assert counts[("error_dumps.source_provider", "google")] == 1
    assert counts[("error_dumps.target_provider", "openai_responses")] == 1
    assert counts[(mig._COUNTER_SOURCE, "openai_chat")] == 3


def test_db_write_is_one_backed_up_idempotent_rewrite(tmp_path) -> None:
    db = tmp_path / "gateway.db"
    _make_db(db)
    legacy = _dump(db)
    result = mig.migrate_db(db, write=True)
    assert result.error is None and result.backup
    assert _dump(Path(result.backup)) == legacy
    requests, dumps, metrics = _dump(db)
    assert requests == [
        ("1", "chat_completions", "messages", "anthropic", "llm"),
        ("2", "open_responses", "google_generate", "google", "embeddings"),
        ("3", "chat_completions", "messages", "claude", "decisions"),
        ("4", "messages", "chat_completions", None, "llm"),
    ]
    assert dumps == [("e1", "google_generate", "open_responses")]
    counters = json.loads(metrics[0][1])
    assert counters["by_source_provider"] == dict(chat_completions=5, messages=1)
    # by_target_provider mixes provider names and tags: left as it was.
    assert counters["by_target_provider"] == dict(anthropic=4, main=1)
    assert [i.old for i in result.items if i.action == "note"] == ["anthropic"]
    assert not [i for i in result.items if i.action == "unmapped"]
    # Second run: nothing pending, no second backup.
    files = sorted(p.name for p in tmp_path.iterdir())
    again = mig.migrate_db(db, write=True)
    assert again.pending == 0 and again.backup is None
    assert sorted(p.name for p in tmp_path.iterdir()) == files


def test_db_write_rolls_back_as_a_whole(tmp_path, monkeypatch) -> None:
    db = tmp_path / "gateway.db"
    _make_db(db)
    legacy = _dump(db)

    def partial(conn, counters):
        conn.execute("UPDATE request_log SET source_provider = 'x'")
        raise sqlite3.OperationalError("boom")

    monkeypatch.setattr(mig, "_apply_db", partial)
    result = mig.migrate_db(db, write=True)
    assert result.error and "boom" in result.error
    assert _dump(db) == legacy


def test_db_write_refuses_while_a_process_holds_the_file(tmp_path, monkeypatch) -> None:
    db = tmp_path / "gateway.db"
    _make_db(db)
    legacy = _dump(db)
    monkeypatch.setattr(mig, "db_holders", lambda path: [4242])
    result = mig.migrate_db(db, write=True)
    assert result.error and "4242" in result.error
    assert _dump(db) == legacy
    assert [p.name for p in tmp_path.iterdir()] == ["gateway.db"]


def test_db_write_with_force_against_a_lock_exits_2_with_one_line(
    tmp_path, capsys
) -> None:
    db = tmp_path / "gateway.db"
    _make_db(db)
    holder = sqlite3.connect(db, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    try:
        code = mig.main(["--db", str(db), "--write", "--force"])
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert code == 2
    lines = [x for x in capsys.readouterr().err.splitlines() if x]
    assert len(lines) == 1
    assert "locked by another writer" in lines[0] and "--force" in lines[0]


def test_db_write_refuses_while_another_connection_writes(tmp_path) -> None:
    db = tmp_path / "gateway.db"
    _make_db(db)
    holder = sqlite3.connect(db, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    try:
        result = mig.migrate_db(db, write=True)
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert result.error and "locked" in result.error


def test_db_without_the_optional_tables_or_columns_is_fine(tmp_path) -> None:
    db = tmp_path / "gateway.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE request_log (id TEXT, source_provider TEXT)")
    conn.execute("INSERT INTO request_log VALUES ('1', 'google')")
    conn.commit()
    conn.close()
    result = mig.migrate_db(db, write=True)
    assert result.error is None
    conn = sqlite3.connect(db)
    rows = conn.execute("SELECT source_provider FROM request_log").fetchall()
    conn.close()
    assert rows == [("google_generate",)]


def test_db_command_accepts_a_data_directory_and_reports_exit_codes(
    tmp_path, capsys
) -> None:
    _make_db(tmp_path / "gateway.db")
    # The kept by_target_provider key is a note: it does not make the exit 1.
    assert mig.main(["--db", str(tmp_path), "--write", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["databases"][0]["backup"]
    assert [n["old"] for n in report["notes"]] == ["anthropic"]
    assert all(i["action"] != "note" for i in report["items"])
    # A finished migration stays at 0 on every later run.
    assert mig.main(["--db", str(tmp_path), "--write"]) == 0
    assert "NOTE" in capsys.readouterr().out
    assert mig.main(["--db", str(tmp_path / "nope.db")]) == 2


# --------------------------------------------------------------------------
# The source scan
# --------------------------------------------------------------------------


def _snapshot(root: Path) -> list:
    files = [p for p in sorted(root.rglob("")) if p.is_file()]
    return [(str(p), p.read_bytes()) for p in files]


def test_scan_reports_retired_names_and_edits_nothing(tmp_path, capsys) -> None:
    (tmp_path / "app.py").write_text(
        "from x import convert\n"
        'convert(body, "openai_chat", "anthropic")\n'
        "label = 'embedding'\n"
        "cfg = dict(embedding_providers=1)\n"
        'key = "embedding_providers"\n'
    )
    (tmp_path / "conf.yaml").write_text(
        "providers:\n  a:\n    type: openai_chat\n    shim: argo--anthropic  # old\n"
    )
    (tmp_path / "conf.json").write_text(json.dumps(dict(type="google-genai")))
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "skip.py").write_text('x = "openai_chat"\n')
    (tmp_path / "notes.txt").write_text('"openai_chat"\n')
    before = _snapshot(tmp_path)

    items = mig.scan_path(tmp_path)

    found = sorted((Path(i.file).name, i.line, i.old) for i in items)
    assert found == [
        ("app.py", 2, "anthropic"),
        ("app.py", 2, "openai_chat"),
        ("app.py", 5, "embedding_providers"),
        ("conf.json", 1, "google-genai"),
        ("conf.yaml", 3, "openai_chat"),
        ("conf.yaml", 4, "argo--anthropic"),
    ]
    assert _snapshot(tmp_path) == before
    assert mig.main(["--scan", str(tmp_path)]) == 1
    assert "chat_completions" in capsys.readouterr().out


def test_scan_ignores_names_that_are_already_current(tmp_path, capsys) -> None:
    """No finding for a current format, a current shim or a vendor word."""
    (tmp_path / "ok.py").write_text(
        'a = "google_generate"\n'
        'b = "google_interactions"\n'
        'c = "google--google_generate"\n'
        'd = "openai"\n'
        'e = "openai--chat_completions"\n'
        'f = convert(body, "messages", source_provider="chat_completions")\n'
        'g = dict(embeddings_providers=1, default_embeddings_format="openai")\n'
    )
    (tmp_path / "ok.yaml").write_text(
        "providers:\n  a:\n    type: google_generate\n    shim: openai--open_responses\n"
    )

    assert mig.scan_path(tmp_path) == []
    assert mig.main(["--scan", str(tmp_path)]) == 0


def test_scan_reports_old_names_beside_current_ones(tmp_path) -> None:
    (tmp_path / "mixed.py").write_text(
        'ok = "google_generate"\n'
        'old = "openai_chat"\n'
        'older = "volcengine--openai_chat"\n'
        'vendor = "openai"\n'
        'kind = "google"\n'
    )

    found = sorted((i.line, i.old, i.new) for i in mig.scan_path(tmp_path))

    assert found == [
        (2, "openai_chat", "chat_completions (provider_type)"),
        (3, "volcengine--openai_chat", "volcengine--chat_completions (shim)"),
        (5, "google", "google_generate (provider_type)"),
    ]


def test_db_with_a_row_that_needs_a_person_still_exits_1(tmp_path, monkeypatch) -> None:
    _make_db(tmp_path / "gateway.db")
    extra = mig.Item("db", "unmapped", "gateway.db", "request_log.x", None, "old")
    real = mig.migrate_db

    def with_extra(*args, **kwargs):
        result = real(*args, **kwargs)
        result.items.append(extra)
        return result

    monkeypatch.setattr(mig, "migrate_db", with_extra)
    assert mig.main(["--db", str(tmp_path), "--write"]) == 1


def test_scan_skips_a_file_that_config_rewrites(tmp_path, capsys) -> None:
    conf = tmp_path / "config.jsonc"
    conf.write_text(json.dumps(dict(providers=dict(p=dict(type="openai_chat")))))
    other = tmp_path / "app.py"
    other.write_text('x = "openai_chat"\n')
    argv = ["--config", str(conf), "--scan", str(tmp_path), "--json"]
    assert mig.main(argv + ["--write"]) == 1
    items = json.loads(capsys.readouterr().out)["items"]
    scans = [i for i in items if i["scope"] == "scan"]
    assert [(Path(i["file"]).name, i["action"]) for i in scans] == [
        ("app.py", "mention")
    ]
    assert "UNMAPPED" not in mig.Item(**scans[0]).render()
    # The config alone, scanned and rewritten in one run, is a clean run.
    conf.write_text(json.dumps(dict(providers=dict(p=dict(type="openai_chat")))))
    assert mig.main(["--config", str(conf), "--scan", str(conf), "--write"]) == 0


def _versioned(tmp_path: Path, version: int) -> Path:
    config = dict(
        config_version=version,
        providers=dict(
            main=dict(
                type="openai_chat",
                base_url="http://upstream.invalid/v1",
                api_key="k",
                embedding_format="openai",
            )
        ),
        models=dict(),
    )
    return _write(tmp_path, "// keep me\n" + json.dumps(config, indent=2))


def test_a_config_that_passes_check_is_not_rewritten_by_the_first_load(
    tmp_path,
) -> None:
    from llm_rosetta_gateway.config.loader import load_gateway_config

    path = _versioned(tmp_path, CURRENT_VERSION - 1)
    assert mig.main(["--config", str(path), "--check"]) == 3
    assert mig.main(["--config", str(path), "--write"]) == 0
    assert mig.main(["--config", str(path), "--check"]) == 0
    written = path.read_bytes()
    assert (
        f'"config_version": {CURRENT_VERSION}'.encode() in written
        and b"// keep me" in written
    )
    load_gateway_config(str(path))
    assert path.read_bytes() == written
    assert sorted(p.name for p in tmp_path.iterdir() if "pre-migration" in p.name) == []


def test_the_0_13_0_fixture_migrates_to_a_config_the_gateway_loads(
    tmp_path,
) -> None:
    from llm_rosetta_gateway.config.loader import load_gateway_config

    fixture = Path(__file__).parent / "fixtures" / "config_0_13_0.jsonc"
    result = mig.migrate_config_text(fixture.read_text(), str(fixture))
    assert result.error is None
    assert not [i for i in result.items if i.action == "unmapped"]

    adds = {(i.where, i.new) for i in result.items if i.action == "add"}
    assert adds == {
        ("providers.openai_chat.type", "chat_completions"),
        ("providers.openai_responses.type", "openai--open_responses"),
        ("providers.anthropic.shim", "anthropic--messages"),
        ("providers.google.shim", "google--google_generate"),
    }
    rewrites = {i.where for i in result.items if i.action == "rewrite"}
    assert {
        "providers.claude_work.shim",
        "providers.openai_chat.embedding_format",
        "providers.openai_chat.embedding_path",
        "providers.jina.embedding_format",
        "providers.jina.embedding_path",
        "providers.cohere.embedding_format",
        "providers.cohere.embedding_path",
        "models.text-embedding-3-small.type",
        "models.jina-embeddings-v3.type",
        "models.embed-v4.0.type",
        "embedding_providers",
        "embedding_providers.local_embed.embedding_path",
        "embedding_models",
        "default_embedding_format",
        "server.rate_limit.trust_proxy",
    } <= rewrites

    new = _load(result.new_text)
    assert new["providers"]["openai_chat"]["type"] == "chat_completions"
    assert new["providers"]["openai_responses"]["type"] == "openai--open_responses"
    assert new["providers"]["anthropic"]["shim"] == "anthropic--messages"
    assert new["providers"]["google"]["shim"] == "google--google_generate"
    assert new["providers"]["claude_work"]["shim"] == "anthropic--messages"
    assert new["providers"]["openai_chat"]["embeddings_format"] == "openai"
    assert "embedding_providers" not in new
    assert new["embeddings_providers"]["local_embed"]["embeddings_path"] == (
        "/v1/embeddings"
    )
    assert new["models"]["gpt-4o"] == "openai_chat"
    assert new["models"]["claude-haiku-4-5"]["provider"] == "claude_work"
    assert new["models"]["text-embedding-3-small"]["type"] == "embeddings"
    assert new["embeddings_models"]["bge-m3"] == "local_embed"
    assert new["default_embeddings_format"] == "openai"
    assert "trust_proxy" not in new["server"]["rate_limit"]

    again = mig.migrate_config_text(result.new_text)
    assert not again.changed

    path = tmp_path / "config.jsonc"
    path.write_text(result.new_text)
    config = load_gateway_config(str(path))
    assert {
        "anthropic",
        "claude_work",
        "cohere",
        "google",
        "jina",
        "openai_chat",
        "openai_responses",
    } <= set(config.providers)
    assert config.provider_types["openai_chat"] == "chat_completions"
    assert config.provider_types["openai_responses"] == "open_responses"
    assert config.provider_types["anthropic"] == "messages"
    assert config.provider_types["google"] == "google_generate"
    assert {"bge-m3", "text-embedding-3-small"} <= set(config.embeddings_models)
    assert config.rerank_models["bge-reranker-v2-m3"] is not None
    assert config.default_embeddings_format == "openai"
    assert config.default_rerank_format == "jina"


def test_a_load_time_migration_the_tool_cannot_run_is_pending(
    tmp_path, monkeypatch
) -> None:
    from llm_rosetta_gateway.config.migrate import migrations

    def restructures(raw):
        raw = dict(raw, moved=True, config_version=migrations.CURRENT_VERSION)
        return raw, True

    monkeypatch.setattr(migrations, "migrate", restructures)
    path = _versioned(tmp_path, 3)
    assert mig.main(["--config", str(path), "--write"]) == 0
    items = mig.migrate_config_text(path.read_text()).items
    assert [i.action for i in items] == ["pending"]
    assert mig.main(["--config", str(path), "--check"]) == 3


def test_scan_of_a_clean_tree_exits_0(tmp_path) -> None:
    (tmp_path / "ok.py").write_text('fmt = "chat_completions"\n')
    assert mig.main(["--scan", str(tmp_path)]) == 0


def test_the_scan_vocabulary_is_the_table_plus_derived_keys() -> None:
    vocab = mig._scan_vocabulary()
    bare_shims = set(
        [
            "openai",
            "google",
            "anthropic",
            "deepseek",
            "moonshot",
            "qwen",
            "xai",
            "zhipu",
        ]
    )
    current = set(["google_generate", "google_interactions"])
    for row in ROWS:
        if row.kind == retired_names.MODEL_TYPE:
            continue
        left_out = row.name in current or (
            row.kind == retired_names.SHIM and row.name in bare_shims
        )
        notes = vocab.get(row.name, [])
        listed = any(note.endswith(f"({row.kind})") for note in notes)
        assert listed is not left_out, row
    assert "embedding" not in vocab and "decision" not in vocab
    assert vocab["default_decision_format"] == ["default_decisions_format"]
    assert vocab["google"] == ["google_generate (provider_type)"]
    assert "google_generate" not in vocab and "google_interactions" not in vocab
    assert "openai" not in vocab


# --------------------------------------------------------------------------
# The provider tag ``embedding`` (a typed request was logged under its type)
# --------------------------------------------------------------------------


def _make_embedding_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE request_log (id TEXT, source_provider TEXT, "
        "target_provider TEXT, model_type TEXT, total_tokens INTEGER)"
    )
    conn.execute(
        "CREATE TABLE error_dumps (id TEXT, source_provider TEXT, target_provider TEXT)"
    )
    conn.execute("CREATE TABLE metrics (key TEXT PRIMARY KEY, value TEXT)")
    conn.executemany(
        "INSERT INTO request_log VALUES (?, ?, ?, ?, ?)",
        [
            ("1", "embedding", "embedding", "embeddings", 7),
            ("2", "embedding", "openai", "embeddings", 11),
            ("3", "chat_completions", "embedding", "embeddings", 13),
            ("4", "chat_completions", "messages", "llm", 17),
        ],
    )
    conn.execute("INSERT INTO error_dumps VALUES ('e1', 'embedding', 'embedding')")
    counters = dict(
        by_source_provider=dict(embedding=5, embeddings=2, chat_completions=1),
        by_target_provider=dict(embedding=4, main=1),
    )
    conn.execute("INSERT INTO metrics VALUES ('counters', ?)", (json.dumps(counters),))
    conn.commit()
    conn.close()


def _provider_columns(path: Path) -> list:
    conn = sqlite3.connect(path)
    try:
        return conn.execute(
            "SELECT id, source_provider, target_provider, model_type, total_tokens "
            "FROM request_log ORDER BY id"
        ).fetchall()
    finally:
        conn.close()


def test_db_dry_run_reports_the_embedding_provider_tag(tmp_path) -> None:
    db = tmp_path / "gateway.db"
    _make_embedding_db(db)
    before = db.read_bytes()

    result = mig.migrate_db(db)

    assert db.read_bytes() == before
    counts = dict(
        ((i.where, i.old), (i.new, i.count))
        for i in result.items
        if i.action == "rewrite"
    )
    assert counts[("request_log.source_provider", "embedding")] == ("embeddings", 2)
    assert counts[("request_log.target_provider", "embedding")] == ("embeddings", 2)
    assert counts[("error_dumps.source_provider", "embedding")] == ("embeddings", 1)
    assert counts[("error_dumps.target_provider", "embedding")] == ("embeddings", 1)
    assert counts[(mig._COUNTER_SOURCE, "embedding")] == ("embeddings", 5)
    notes = [(i.where, i.old) for i in result.items if i.action == "note"]
    assert notes == [(mig._COUNTER_TARGET, "embedding")]


def test_db_write_rewrites_the_embedding_provider_tag_and_nothing_else(
    tmp_path,
) -> None:
    db = tmp_path / "gateway.db"
    _make_embedding_db(db)

    result = mig.migrate_db(db, write=True)

    assert result.error is None and result.backup
    assert _provider_columns(db) == [
        ("1", "embeddings", "embeddings", "embeddings", 7),
        ("2", "embeddings", "openai", "embeddings", 11),
        ("3", "chat_completions", "embeddings", "embeddings", 13),
        ("4", "chat_completions", "messages", "llm", 17),
    ]
    conn = sqlite3.connect(db)
    try:
        dumps = conn.execute("SELECT * FROM error_dumps").fetchall()
        counters = json.loads(
            conn.execute("SELECT value FROM metrics WHERE key = 'counters'").fetchone()[
                0
            ]
        )
    finally:
        conn.close()
    assert dumps == [("e1", "embeddings", "embeddings")]
    assert counters["by_source_provider"] == dict(embeddings=7, chat_completions=1)
    # The target counter mixes provider names and tags, so it is only reported.
    assert counters["by_target_provider"] == dict(embedding=4, main=1)


def test_db_embedding_rewrite_is_idempotent(tmp_path) -> None:
    db = tmp_path / "gateway.db"
    _make_embedding_db(db)
    mig.migrate_db(db, write=True)
    after_first = _dump(db)
    files = sorted(p.name for p in tmp_path.iterdir())

    again = mig.migrate_db(db, write=True)

    assert again.error is None and again.backup is None
    assert [i for i in again.items if i.action == "rewrite"] == []
    assert _dump(db) == after_first
    assert sorted(p.name for p in tmp_path.iterdir()) == files


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_db_backup_keeps_the_database_permission_bits(tmp_path) -> None:
    # The backup holds every row of the database; a 0600 database must not
    # leave a copy the umask made world-readable beside it.
    db = tmp_path / "gateway.db"
    _make_db(db)
    db.chmod(0o600)
    old_umask = os.umask(0o022)
    try:
        result = mig.migrate_db(db, write=True)
    finally:
        os.umask(old_umask)
    assert result.error is None and result.backup is not None
    assert stat.S_IMODE(Path(result.backup).stat().st_mode) == 0o600


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_db_backup_mode_is_exact_not_filtered_by_the_umask(tmp_path) -> None:
    # A group-shared database keeps its group bits in the backup.
    db = tmp_path / "gateway.db"
    _make_db(db)
    db.chmod(0o660)
    old_umask = os.umask(0o022)
    try:
        result = mig.migrate_db(db, write=True)
    finally:
        os.umask(old_umask)
    assert result.backup is not None
    assert stat.S_IMODE(Path(result.backup).stat().st_mode) == 0o660


def test_db_backup_never_overwrites_an_existing_backup(tmp_path, monkeypatch) -> None:
    db = tmp_path / "gateway.db"
    _make_db(db)
    old = tmp_path / "gateway.db.bak"
    old.write_bytes(b"an older backup")
    # Freeze the clock so every run lands in the same second.
    monkeypatch.setattr(mig.time, "strftime", lambda fmt: "20260101T000000")
    stamped = tmp_path / "gateway.db.bak-20260101T000000"
    stamped.write_bytes(b"a same-second backup")
    result = mig.migrate_db(db, write=True)
    assert result.error is None
    assert old.read_bytes() == b"an older backup"
    assert stamped.read_bytes() == b"a same-second backup"
    assert result.backup is not None
    assert Path(result.backup).name == "gateway.db.bak-20260101T000000-1"


def test_db_backup_that_cannot_be_written_is_an_error_not_a_crash(
    tmp_path, monkeypatch
) -> None:
    db = tmp_path / "gateway.db"
    _make_db(db)
    before = db.read_bytes()

    def refuse(*args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(mig.os, "open", refuse)
    result = mig.migrate_db(db, write=True)
    assert result.error is not None and "could not write the backup" in result.error
    assert db.read_bytes() == before


def test_db_backup_that_fails_midway_leaves_no_file(tmp_path, monkeypatch) -> None:
    db = tmp_path / "gateway.db"
    _make_db(db)
    real_connect = mig.sqlite3.connect

    class Broken:
        def __init__(self, conn):
            self._conn = conn

        def backup(self, target):
            raise mig.sqlite3.OperationalError("disk I/O error")

        def __getattr__(self, name):
            return getattr(self._conn, name)

    def connect(target, *args, **kwargs):
        conn = real_connect(target, *args, **kwargs)
        return Broken(conn) if "mode=ro" in str(target) else conn

    monkeypatch.setattr(mig.sqlite3, "connect", connect)
    result = mig.migrate_db(db, write=True)
    assert result.error is not None
    assert not (tmp_path / "gateway.db.bak").exists()


def test_db_backup_refuses_a_name_that_appeared_after_it_was_chosen(
    tmp_path, monkeypatch
) -> None:
    # The race O_EXCL closes: another writer creates the chosen name first.
    db = tmp_path / "gateway.db"
    _make_db(db)
    taken = tmp_path / "gateway.db.bak"
    taken.write_bytes(b"someone else's backup")
    monkeypatch.setattr(mig, "_backup_name", lambda path: taken)
    result = mig.migrate_db(db, write=True)
    assert result.error is not None
    assert taken.read_bytes() == b"someone else's backup"


def _retired_argo():
    from llm_rosetta.extensions import RetiredEntryPoint

    return [
        RetiredEntryPoint("argo", "argo_shim:register", "llm-rosetta-shim-argo 0.3.1")
    ]


def test_a_retired_entry_point_gets_a_note_and_changes_nothing_else(
    tmp_path, capsys, monkeypatch
) -> None:
    path = tmp_path / "config.jsonc"
    path.write_text("{}\n")
    assert mig.main(["--config", str(path)]) == 0
    plain = capsys.readouterr().out
    assert "retired entry point" not in plain

    monkeypatch.setattr(mig, "retired_entry_points", _retired_argo)
    assert mig.main(["--config", str(path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith(plain)
    assert (
        "NOTE: retired entry point argo from llm-rosetta-shim-argo 0.3.1: the group "
        "llm_rosetta.shim_providers was retired in 0.14.0; its shims are not "
        "loaded; publish them as an extension (llm-rosetta ext new). "
    ) in out
    assert "llm-rosetta ext new` to scaffold" in out
    assert path.read_text() == "{}\n"


def test_the_retired_entry_point_note_keeps_check_and_write_semantics(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(mig, "retired_entry_points", _retired_argo)
    path = tmp_path / "config.jsonc"
    path.write_text(json.dumps(_config_for(ROWS[0])))
    before = path.read_text()
    assert mig.main(["--config", str(path), "--check"]) == 3
    assert path.read_text() == before
    assert mig.main(["--config", str(path), "--write"]) == 0
    assert path.read_text() != before


def test_the_retired_entry_point_note_leaves_json_output_valid(
    tmp_path, capsys, monkeypatch
) -> None:
    monkeypatch.setattr(mig, "retired_entry_points", _retired_argo)
    path = tmp_path / "config.jsonc"
    path.write_text("{}\n")
    assert mig.main(["--config", str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["exit_code"] == 0


# --------------------------------------------------------------------------
# Discovery under the one ROOT (#2070)
# --------------------------------------------------------------------------


def test_no_arguments_migrate_the_root_config(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("LLM_ROSETTA_HOME", str(tmp_path))
    config = tmp_path / "config.jsonc"
    config.write_text(json.dumps(_config_for(ROWS[0])), encoding="utf-8")

    assert mig.main(["--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [entry["path"] for entry in report["configs"]] == [str(config)]
    assert [item["action"] for item in report["items"]].count("rewrite") == 1

    assert mig.main(["--write"]) == 0
    after = config.read_text(encoding="utf-8")
    assert _load(after)["providers"]["p"]["type"] == ROWS[0].replacement
    assert config.with_name(config.name + ".bak").is_file()


def test_no_arguments_pick_up_the_root_database(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("LLM_ROSETTA_HOME", str(tmp_path))
    (tmp_path / "config.jsonc").write_text(
        json.dumps({"providers": {}, "models": {}}), encoding="utf-8"
    )
    data = tmp_path / "data"
    data.mkdir()
    _make_db(data / "gateway.db")

    assert mig.main(["--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [Path(entry["path"]).name for entry in report["databases"]] == ["gateway.db"]
    rewrites = [item for item in report["items"] if item["action"] == "rewrite"]
    assert rewrites and {item["where"] for item in rewrites} >= {
        "request_log.source_provider"
    }
