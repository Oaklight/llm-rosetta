"""The extension listing parses a manifest once, and again when its file changes."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from llm_rosetta.contracts import SURFACE_VERSION
from llm_rosetta.extensions import _install, installed_extensions


def _text(ext_id: str, version: str = "0.1.0") -> str:
    return (
        f"id: {ext_id}\nname: {ext_id}\nversion: {version}\nmaturity: experimental\n"
        f"requires:\n  surface: {SURFACE_VERSION}\n  ir: 1\nprovides:\n  shims: [{ext_id}--chat_completions]\n"
    )


def _put(dest: Path, ext_id: str, text: str, settled: bool = True) -> Path:
    folder = dest / "llm_rosetta_ext" / ext_id
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "plugin.yaml"
    manifest.write_text(text, encoding="utf-8")
    if settled:  # older than the cache's settle window, as an installed one is
        past = time.time() - 60
        os.utime(manifest, (past, past))
    return folder


@pytest.fixture
def parses(monkeypatch):
    """Count YAML parses; start from an empty cache."""
    _install._MANIFEST_CACHE.clear()
    calls: list[int] = []
    real = _install.yaml_load

    def counting(text):
        calls.append(1)
        return real(text)

    monkeypatch.setattr(_install, "yaml_load", counting)
    return calls


def test_a_second_listing_parses_nothing(tmp_path, parses):
    for ext in ("a", "b", "c"):
        _put(tmp_path, ext, _text(ext))

    first = installed_extensions(tmp_path)
    second = installed_extensions(tmp_path)

    assert len(parses) == 3
    assert (
        [item.id for item in first] == [item.id for item in second] == ["a", "b", "c"]
    )
    assert first[0].manifest is second[0].manifest


def test_a_just_written_manifest_is_never_trusted(tmp_path, parses):
    # Same length, same timestamp tick: only the settle window protects this.
    folder = _put(tmp_path, "a", _text("a", "0.1.0"), settled=False)
    assert installed_extensions(tmp_path)[0].version == "0.1.0"
    (folder / "plugin.yaml").write_text(_text("a", "0.2.0"), encoding="utf-8")

    assert installed_extensions(tmp_path)[0].version == "0.2.0"
    assert len(parses) == 2


def test_a_rewritten_manifest_is_read_again(tmp_path, parses):
    folder = _put(tmp_path, "a", _text("a", "0.1.0"))
    assert installed_extensions(tmp_path)[0].version == "0.1.0"

    (folder / "plugin.yaml").write_text(_text("a", "0.2.0"), encoding="utf-8")

    assert installed_extensions(tmp_path)[0].version == "0.2.0"
    assert len(parses) == 2


def test_a_replaced_manifest_file_is_read_again(tmp_path, parses):
    folder = _put(tmp_path, "a", _text("a", "0.1.0"))
    installed_extensions(tmp_path)
    staged = folder / "plugin.yaml.new"
    staged.write_text(_text("a", "0.3.0"), encoding="utf-8")
    old = (folder / "plugin.yaml").stat()
    os.utime(staged, ns=(old.st_atime_ns, old.st_mtime_ns))  # identical mtime

    os.replace(staged, folder / "plugin.yaml")

    assert installed_extensions(tmp_path)[0].version == "0.3.0"


def test_a_removed_extension_leaves_the_listing(tmp_path, parses):
    import shutil

    _put(tmp_path, "a", _text("a"))
    folder = _put(tmp_path, "b", _text("b"))
    assert [i.id for i in installed_extensions(tmp_path)] == ["a", "b"]

    shutil.rmtree(folder)

    assert [i.id for i in installed_extensions(tmp_path)] == ["a"]


def test_a_failed_parse_is_not_cached(tmp_path, parses):
    folder = _put(tmp_path, "a", "id: a\n")
    broken = installed_extensions(tmp_path)[0]
    assert broken.manifest is None and broken.reason

    (folder / "plugin.yaml").write_text(_text("a"), encoding="utf-8")

    fixed = installed_extensions(tmp_path)[0]
    assert fixed.manifest is not None and fixed.reason is None


def test_a_deleted_manifest_is_missing_not_served_from_the_cache(tmp_path, parses):
    folder = _put(tmp_path, "a", _text("a"))
    assert installed_extensions(tmp_path)[0].manifest is not None

    (folder / "plugin.yaml").unlink()

    item = installed_extensions(tmp_path)[0]
    assert item.manifest is None and "does not exist" in (item.reason or "")


def test_the_cache_is_bounded(tmp_path, parses, monkeypatch):
    monkeypatch.setattr(_install, "_MANIFEST_CACHE_LIMIT", 4)
    for i in range(10):
        _put(tmp_path, f"e{i}", _text(f"e{i}"))

    installed_extensions(tmp_path)

    assert len(_install._MANIFEST_CACHE) <= 4
