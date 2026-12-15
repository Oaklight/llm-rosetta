"""The one on-disk layout every install shares (#2070).

A native install, a Nuitka binary and a container all resolve the same ROOT,
and ``LLM_ROSETTA_HOME`` moves that ROOT and nothing else (the Docker image
sets it to ``/config``).  The ROOT holds six siblings::

    <ROOT>/
      config.jsonc
      extensions/
      tools/
      data/
        keys.db
        gateway.db
        lanes/<provider>/
        tunnel/
      state/
        tunnel/
        run/
        locks/
      cache/
        manifests/

``config.jsonc`` is a file at the ROOT; there is no extra ``config/`` layer.
``data/`` is what an operator backs up (databases, vendor login stores, the
tunnel profile); ``state/`` and ``cache/`` may be deleted and rebuilt.

The per-user ROOT is ``$XDG_DATA_HOME/llm-rosetta`` or
``~/.local/share/llm-rosetta`` on Linux, ``~/Library/Application
Support/llm-rosetta`` on macOS, and ``%LOCALAPPDATA%\\llm-rosetta`` on Windows.
A default ROOT never falls back to a path under ``/``: a container uid with no
passwd entry gets ``HOME=/``, and an install there would write into the image
root or fail late and obscurely.

The two environment variables that predate the ROOT still name their own
directory and win over it: ``LLM_ROSETTA_EXTENSIONS_DIR`` and
``LLM_ROSETTA_TOOLS_DIR``.  They exist for a host that installs extensions
somewhere it controls; an ordinary install leaves both unset.

This module is data only: it imports the standard library, creates nothing
except through :func:`ensure` and :func:`lock`, and is safe to import before
the package's own registries load.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

#: The variable that moves the ROOT.
HOME_ENV = "LLM_ROSETTA_HOME"

#: The variables that name one directory instead of the ROOT.
EXTENSIONS_ENV = "LLM_ROSETTA_EXTENSIONS_DIR"
TOOLS_ENV = "LLM_ROSETTA_TOOLS_DIR"

#: The configuration file's name inside the ROOT.
CONFIG_FILENAME = "config.jsonc"

#: The directories a complete layout holds.  ``config.jsonc`` is a file and is
#: created by the command that writes a configuration, not here.
LAYOUT_DIRS: tuple[str, ...] = (
    "extensions",
    "tools",
    "data",
    "state",
    "state/run",
    "state/tunnel",
    "state/locks",
    "cache",
)


__all__ = [
    "CONFIG_FILENAME",
    "EXTENSIONS_ENV",
    "HOME_ENV",
    "LAYOUT_DIRS",
    "TOOLS_ENV",
    "HomeError",
    "cache",
    "config_file",
    "data",
    "ensure",
    "extensions",
    "lane_home",
    "lock",
    "root",
    "slug_of",
    "state",
    "tools",
]


class HomeError(Exception):
    """No usable per-user ROOT can be derived from the environment."""


def _env_path(name: str) -> Path | None:
    raw = os.environ.get(name)
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = Path(os.path.abspath(path))
    return path


def _home() -> Path:
    home = os.path.expanduser("~")
    if home == "~" or not os.path.isabs(home):
        raise HomeError("the home directory is unknown")
    path = Path(home)
    if path == Path(path.anchor):
        raise HomeError(f"the home directory is the filesystem root ({home!r})")
    return path


def _platform_root() -> Path:
    if sys.platform.startswith("win"):
        base = os.environ.get("LOCALAPPDATA")
        if base and os.path.isabs(base):
            return Path(base) / "llm-rosetta"
        return _home() / "AppData" / "Local" / "llm-rosetta"
    if sys.platform == "darwin":
        return _home() / "Library" / "Application Support" / "llm-rosetta"
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg and os.path.isabs(xdg):
        return Path(xdg) / "llm-rosetta"
    return _home() / ".local" / "share" / "llm-rosetta"


def root() -> Path:
    """Return the per-user ROOT.

    ``LLM_ROSETTA_HOME`` wins; a relative value is anchored at the current
    directory.  Otherwise the platform default applies.  Nothing is created.

    Returns:
        The ROOT path.

    Raises:
        HomeError: There is no environment variable and the home directory is
            unknown or is ``/``.
    """
    configured = _env_path(HOME_ENV)
    return configured if configured is not None else _platform_root()


def config_file() -> Path:
    """Return the configuration file's path inside the ROOT."""
    return root() / CONFIG_FILENAME


def extensions() -> Path:
    """Return the extensions directory.

    ``LLM_ROSETTA_EXTENSIONS_DIR`` wins; otherwise ``<ROOT>/extensions``.
    A host that configures the directory through
    :func:`llm_rosetta.extensions.configure_extensions_dir` still wins over
    both.
    """
    configured = _env_path(EXTENSIONS_ENV)
    return configured if configured is not None else root() / "extensions"


def _tools_for(extensions_dir: Path | None = None) -> Path:
    """Resolve tools without probing, moving or merging existing installs."""
    configured = _env_path(TOOLS_ENV)
    if configured is not None:
        return configured
    if os.environ.get("LLM_ROSETTA_BINARY_LAYOUT") == "1":
        return root() / "tools"
    return (extensions_dir or extensions()).parent / "tools"


def tools() -> Path:
    """Return the tools override, else the layout's tools directory.

    Native installations keep programs beside the extensions directory. The
    binary container defaults to ROOT/tools independently of an extensions
    override. Its Dockerfile declares that layout even for ``docker exec``.
    """
    return _tools_for()


def data() -> Path:
    """Return the persistent data directory (databases, login stores)."""
    return root() / "data"


def state() -> Path:
    """Return the runtime state directory (sockets, PID files, locks)."""
    return root() / "state"


def cache() -> Path:
    """Return the rebuildable cache directory."""
    return root() / "cache"


def slug_of(provider: str) -> str:
    """Return a directory name for a provider: readable, no separators."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", provider).lstrip(".") or "provider"


def lane_home(provider: str) -> Path:
    """Return the profile directory of one process lane.

    Every process lane (ACP, ``claude_cli``, a future ``codex_cli``) keeps its
    vendor login and settings in its own directory under ``data/lanes`` so two
    providers never share a sign-in.
    """
    return data() / "lanes" / slug_of(provider)


def lock(name: str) -> Path:
    """Return a lock file under ``state/locks``, creating the directory.

    A lock lives beside the ROOT so every writer that shares the ROOT finds
    it.  The configuration file's own write lock stays a sidecar of that file
    (``<config>.lock``): it must also cover writers that resolved another
    ROOT.

    Args:
        name: The lock's file name.  A path separator or ``.``/``..`` is
            refused, so a caller cannot escape the lock directory.

    Returns:
        The lock file's path.  The file itself is created by the caller when
        it acquires the lock.

    Raises:
        ValueError: *name* is empty, is a directory traversal, or holds a
            path separator.
    """
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError(f"{name!r} is not a lock file name")
    directory = state() / "locks"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / name


def ensure() -> Path:
    """Create the ROOT and every directory of the layout.

    Idempotent; never touches ``config.jsonc`` or an existing file.

    Returns:
        The ROOT.
    """
    base = root()
    base.mkdir(parents=True, exist_ok=True)
    for name in LAYOUT_DIRS:
        (base / name).mkdir(parents=True, exist_ok=True)
    return base
