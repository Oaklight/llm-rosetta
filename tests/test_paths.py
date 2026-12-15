"""The one on-disk layout (#2070).

The ROOT is chosen once per platform, ``LLM_ROSETTA_HOME`` moves it, and the
two older directory variables still name their own directory.  These cases
pin the table an operator relies on: where the config, databases, lane
profiles, locks and caches land on Linux, macOS and Windows.
"""

from __future__ import annotations

import pytest

from llm_rosetta import paths
from llm_rosetta.extensions import ExtensionInstallError, extensions_dir

VARIABLES = (
    "LLM_ROSETTA_BINARY_LAYOUT",
    paths.HOME_ENV,
    paths.EXTENSIONS_ENV,
    paths.TOOLS_ENV,
    "XDG_DATA_HOME",
    "LOCALAPPDATA",
    "HOME",
    "USERPROFILE",
)


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(paths.sys, "platform", "linux")


def _home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))


def _platform(monkeypatch, name):
    monkeypatch.setattr(paths.sys, "platform", name)


# ── the ROOT ──


def test_the_linux_root_is_the_data_home(monkeypatch, tmp_path):
    _home(monkeypatch, tmp_path)
    assert paths.root() == tmp_path / ".local" / "share" / "llm-rosetta"


def test_xdg_data_home_wins_on_linux(monkeypatch, tmp_path):
    _home(monkeypatch, tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert paths.root() == tmp_path / "xdg" / "llm-rosetta"


def test_the_macos_root_is_application_support(monkeypatch, tmp_path):
    _home(monkeypatch, tmp_path)
    _platform(monkeypatch, "darwin")
    assert paths.root() == (
        tmp_path / "Library" / "Application Support" / "llm-rosetta"
    )


def test_the_windows_root_is_local_app_data(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    _platform(monkeypatch, "win32")
    assert paths.root() == tmp_path / "local" / "llm-rosetta"


def test_the_windows_root_falls_back_to_the_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    _platform(monkeypatch, "win32")
    assert paths.root() == tmp_path / "AppData" / "Local" / "llm-rosetta"


def test_the_home_variable_moves_the_root(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.HOME_ENV, str(tmp_path / "custom"))
    assert paths.root() == tmp_path / "custom"


def test_a_relative_home_variable_anchors_at_the_current_directory(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(paths.HOME_ENV, "relative-root")
    assert paths.root() == tmp_path / "relative-root"


def test_the_home_variable_expands_a_tilde(monkeypatch, tmp_path):
    _home(monkeypatch, tmp_path)
    monkeypatch.setenv(paths.HOME_ENV, "~/moved")
    assert paths.root() == tmp_path / "moved"


def test_a_root_filesystem_home_is_refused(monkeypatch):
    monkeypatch.setenv("HOME", "/")
    with pytest.raises(paths.HomeError, match="filesystem root"):
        paths.root()


def test_an_unknown_home_is_refused(monkeypatch):
    monkeypatch.setenv("HOME", "~")
    with pytest.raises(paths.HomeError, match="unknown"):
        paths.root()


def test_extensions_translates_an_unusable_home(monkeypatch):
    monkeypatch.setenv("HOME", "/")
    with pytest.raises(ExtensionInstallError, match="LLM_ROSETTA_EXTENSIONS_DIR"):
        extensions_dir()


# ── the siblings ──


def test_every_sibling_hangs_off_the_root(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.HOME_ENV, str(tmp_path / "root"))
    root = tmp_path / "root"
    assert paths.config_file() == root / "config.jsonc"
    assert paths.extensions() == root / "extensions"
    assert paths.tools() == root / "tools"
    assert paths.data() == root / "data"
    assert paths.state() == root / "state"
    assert paths.cache() == root / "cache"


def test_the_extension_directory_variable_still_wins(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.EXTENSIONS_ENV, str(tmp_path / "exts"))
    assert paths.extensions() == tmp_path / "exts"


@pytest.mark.parametrize("binary", [False, True])
def test_tools_keep_the_install_layout(monkeypatch, tmp_path, binary):
    if binary:
        monkeypatch.setenv("LLM_ROSETTA_BINARY_LAYOUT", "1")
    monkeypatch.setenv(paths.EXTENSIONS_ENV, str(tmp_path / "exts"))
    monkeypatch.setenv(paths.HOME_ENV, str(tmp_path / "root"))
    assert paths.tools() == (tmp_path / "root" if binary else tmp_path) / "tools"


def test_the_tools_variable_still_wins(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.TOOLS_ENV, str(tmp_path / "bin"))
    assert paths.tools() == tmp_path / "bin"


def test_a_lane_home_is_per_provider(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.HOME_ENV, str(tmp_path / "root"))
    assert paths.lane_home("Claude School") == (
        tmp_path / "root" / "data" / "lanes" / "Claude_School"
    )
    assert paths.lane_home("..") == (tmp_path / "root" / "data" / "lanes" / "provider")


# ── locks ──


def test_a_lock_lives_under_state_and_creates_its_directory(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.HOME_ENV, str(tmp_path / "root"))
    path = paths.lock("extensions.lock")
    assert path == tmp_path / "root" / "state" / "locks" / "extensions.lock"
    assert path.parent.is_dir()
    assert not path.exists(), "the caller creates the lock file when it acquires it"


@pytest.mark.parametrize("name", ["", ".", "..", "../escape", "a/b", "/abs"])
def test_a_lock_name_cannot_escape_the_directory(monkeypatch, tmp_path, name):
    monkeypatch.setenv(paths.HOME_ENV, str(tmp_path / "root"))
    with pytest.raises(ValueError, match="lock file name"):
        paths.lock(name)


# ── the whole layout ──


def test_ensure_creates_every_directory_and_is_idempotent(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.HOME_ENV, str(tmp_path / "root"))
    root = tmp_path / "root"

    assert paths.ensure() == root
    for name in paths.LAYOUT_DIRS:
        assert (root / name).is_dir(), name
    assert not (root / "config.jsonc").exists()
    assert paths.ensure() == root
