"""Move a pre-ROOT installation into the one layout (#2070).

Before 0.14.0 the gateway kept its config and data under
``~/.config/llm-rosetta-gateway`` (or ``~/.llm-rosetta-gateway``), core kept
extensions under the per-user data directory, and the shim cache lived in a
third place.  This module performs the one-time move into::

    <ROOT>/config.jsonc
    <ROOT>/extensions/
    <ROOT>/tools/
    <ROOT>/data/
    <ROOT>/state/
    <ROOT>/cache/

It runs once, under ``state/locks/layout.lock``, and writes
``state/migrated.json`` last.  A later start sees the marker and does nothing;
there is no ongoing fallback to the old locations.

Conflicts are archived, never overwritten blindly: a file that exists on both
sides keeps the newer one (modification time), and the other moves to
``state/migration-conflicts/<timestamp>/``.  A SQLite database is moved with
its ``-wal``, ``-shm`` and ``-journal`` sidecars so no committed page is left
behind.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from collections.abc import Iterator

from llm_rosetta.api import paths

from ..io import _lock_exclusive

#: The marker's file name inside ``state``.
MARKER_NAME = "migrated.json"

#: The marker's schema version.  A higher value is left alone (a newer
#: installation already migrated this ROOT).
MARKER_VERSION = 1

#: Where a conflicting file is kept.
CONFLICTS_DIRNAME = "migration-conflicts"

#: The SQLite sidecars that travel with a database.
_SQLITE_SUFFIXES = ("", "-wal", "-shm", "-journal")

#: Configuration files a legacy directory may hold.
_CONFIG_NAMES = (
    "argo.jsonc",
    "asksage.jsonc",
    "config.argoapi.jsonc",
    "config.jsonc",
    "config.jsonc.bak",
    "config.jsonc.pre-migration.bak",
    "config.jsonc.prev",
)


@dataclass(frozen=True)
class LayoutAction:
    """One item the migration moved, copied, archived or kept."""

    source: str
    destination: str
    action: str
    detail: str | None = None


@dataclass
class LayoutMigration:
    """What one migration run did, or why it did nothing."""

    root: str
    migrated: bool
    marker: str
    actions: list[LayoutAction] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _now() -> float:
    return time.time()


def _stamp(when: float) -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(when))


def _xdg(name: str, fallback: str) -> Path:
    base = os.environ.get(name)
    if base and os.path.isabs(base):
        return Path(base)
    return Path.home() / fallback


def _legacy_config_dirs() -> list[Path]:
    """The directories a pre-ROOT install may have used, most specific first."""
    candidates = [
        _xdg("XDG_CONFIG_HOME", ".config") / "llm-rosetta-gateway",
        Path.home() / ".llm-rosetta-gateway",
        _xdg("XDG_CONFIG_HOME", ".config") / "llm-rosetta",
    ]
    seen: list[Path] = []
    for path in candidates:
        if path not in seen:
            seen.append(path)
    return seen


def _legacy_cache_dirs() -> list[Path]:
    candidates = [
        _xdg("XDG_CACHE_HOME", ".cache") / "llm-rosetta" / "shims",
        Path.home() / ".cache" / "llm-rosetta" / "shims",
    ]
    return list(dict.fromkeys(candidates))


def _marker_done(marker: Path) -> bool:
    try:
        document = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(document, dict) and document.get("version", 0) >= MARKER_VERSION


@contextlib.contextmanager
def _lock(path: Path) -> Iterator[None]:
    """Hold the layout lock for the whole run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as handle:
        _lock_exclusive(handle)
        yield


@contextlib.contextmanager
def offline_gateway_data(directory: Path) -> Iterator[Path]:
    """Hold the first-start layout stable while appending an offline audit row.

    The active database after migration is the newest existing copy, with
    ties kept in placement order. Append to that copy in place: creating or
    touching a different copy would change which history wins at startup.
    """
    root = paths.root()
    marker = root / "state" / MARKER_NAME
    if directory.resolve() != (root / "data").resolve() or _marker_done(marker):
        yield directory
        return
    with _lock(root / "state/locks/layout.lock"):
        target = directory
        if not _marker_done(marker):
            candidates = [
                directory,
                *(
                    legacy / "data"
                    for legacy in _legacy_config_dirs()
                    if not directory.resolve().is_relative_to(
                        (legacy / "data").resolve()
                    )
                ),
            ]
            databases = [
                path / "gateway.db"
                for path in candidates
                if (path / "gateway.db").is_file()
            ]
            if databases:
                target = max(databases, key=lambda db: db.stat().st_mtime).parent
        yield target


def _label(source: Path) -> str:
    """A collision-free archive label for a source path."""
    text = str(source).strip(os.sep).replace(os.sep, "_").replace(":", "_")
    return text or "root"


def _archive(source: Path, conflicts: Path, result: LayoutMigration, why: str) -> None:
    target = conflicts / _label(source.parent) / source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target = target.with_name(f"{target.name}.{int(_now())}")
    _transfer(source, target)
    result.actions.append(LayoutAction(str(source), str(target), "archived", why))


def _transfer(source: Path, target: Path) -> None:
    """Move *source* to *target*, across filesystems when needed."""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(source, target)
    except OSError:
        if source.is_dir() and not source.is_symlink():
            shutil.move(str(source), str(target))
        else:
            shutil.copy2(str(source), str(target), follow_symlinks=False)
            source.unlink()


def _place(
    source: Path,
    target: Path,
    conflicts: Path,
    result: LayoutMigration,
    *,
    copy: bool = False,
) -> None:
    """Put one item at *target*, merging a directory and archiving a conflict."""
    if source.resolve() == target.resolve():
        return
    if not target.exists() and not target.is_symlink():
        if copy:
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir() and not source.is_symlink():
                shutil.copytree(source, target, symlinks=True, dirs_exist_ok=True)
            else:
                shutil.copy2(source, target, follow_symlinks=False)
            result.actions.append(
                LayoutAction(str(source), str(target), "copied", None)
            )
        else:
            _transfer(source, target)
            result.actions.append(LayoutAction(str(source), str(target), "moved", None))
        return
    if source.is_dir() and not source.is_symlink() and target.is_dir():
        _merge_tree(source, target, conflicts, result)
        return
    try:
        source_newer = source.stat().st_mtime > target.stat().st_mtime
    except OSError:
        source_newer = False
    if copy:
        _archive(source, conflicts, result, "target exists")
        return
    if source_newer:
        _archive(target, conflicts, result, "replaced by a newer source")
        _transfer(source, target)
        result.actions.append(
            LayoutAction(str(source), str(target), "moved", "newer than the target")
        )
    else:
        _archive(source, conflicts, result, "target is newer")


def _place_sqlite(
    source: Path,
    target: Path,
    conflicts: Path,
    result: LayoutMigration,
) -> None:
    """Move a database with its sidecars, keeping the newer copy whole."""
    source_group = [
        source.with_name(source.name + suffix) for suffix in _SQLITE_SUFFIXES
    ]
    target_group = [
        target.with_name(target.name + suffix) for suffix in _SQLITE_SUFFIXES
    ]
    target_exists = any(path.exists() for path in target_group)
    if not target_exists:
        for src, dst in zip(source_group, target_group):
            if src.exists():
                _transfer(src, dst)
        result.actions.append(
            LayoutAction(str(source), str(target), "moved", "with SQLite sidecars")
        )
        return
    try:
        source_newer = source.stat().st_mtime > target.stat().st_mtime
    except OSError:
        source_newer = False
    loser = target_group if source_newer else source_group
    winner = source_group if source_newer else target_group
    for path in loser:
        if path.exists():
            _archive(path, conflicts, result, "database kept the newer copy")
    if source_newer:
        for src, dst in zip(winner, target_group):
            if src.exists():
                _transfer(src, dst)
        result.actions.append(
            LayoutAction(
                str(source), str(target), "moved", "newer database replaced the target"
            )
        )
    else:
        result.actions.append(
            LayoutAction(
                str(source), str(target), "kept", "the target database is newer"
            )
        )


def _merge_tree(
    source: Path,
    target: Path,
    conflicts: Path,
    result: LayoutMigration,
    *,
    copy: bool = False,
    rename: dict[str, str] | None = None,
    skip: set[str] | None = None,
) -> None:
    """Merge every child of *source* into *target*."""
    if not source.is_dir():
        return
    source_real = source.resolve()
    if target.resolve().is_relative_to(source_real):
        return
    names = rename or {}
    ignored = skip or set()
    target.mkdir(parents=True, exist_ok=True)
    entries = sorted(source.iterdir(), key=lambda path: path.name)
    databases = {
        child.name
        for child in entries
        if child.name.endswith(".db") and not child.is_dir()
    }
    # A database's sidecars travel with it in _place_sqlite.  They are still
    # in this directory's snapshot, so processing them again would try to move
    # paths that no longer exist.
    sidecars = {
        database + suffix
        for database in databases
        for suffix in _SQLITE_SUFFIXES
        if suffix
    }
    for child in entries:
        if child.name in ignored or child.name in sidecars:
            continue
        destination = target / names.get(child.name, child.name)
        if child.name.endswith(".db") and not child.is_dir():
            _place_sqlite(child, destination, conflicts, result)
        else:
            _place(child, destination, conflicts, result, copy=copy)
    _prune(source)


def _prune(path: Path) -> None:
    """Remove *path* when it is an empty directory."""
    with contextlib.suppress(OSError):
        path.rmdir()


def _migrate_config_files(
    root: Path, conflicts: Path, result: LayoutMigration, when: float
) -> None:
    """Place the configuration files, the working directory copy included.

    A ``./config.jsonc`` is copied, not moved: it is a project file the
    operator may still pass with ``--config``.  Every other legacy config is
    moved.  The first ``config.jsonc`` wins; the rest go to the archive.
    """
    sources: list[tuple[Path, bool]] = []
    cwd_config = Path.cwd() / "config.jsonc"
    if cwd_config.is_file():
        sources.append((cwd_config, True))
    for directory in _legacy_config_dirs():
        for name in _CONFIG_NAMES:
            candidate = directory / name
            if candidate.is_file():
                sources.append((candidate, False))
    for source, copy in sources:
        target = root / source.name
        if source.name == "config.jsonc" and target.exists():
            if copy:
                continue
            # The active config is the oldest thing an operator expects to
            # keep; a same-named file is archived, not replaced.
            _archive(source, conflicts, result, "the ROOT already has config.jsonc")
            continue
        _place(source, target, conflicts, result, copy=copy)
    _drop_stale_locks(result)


def _drop_stale_locks(result: LayoutMigration) -> None:
    """Drop an empty legacy lock sidecar; it carries no state."""
    for directory in _legacy_config_dirs():
        sidecar = directory / "config.jsonc.lock"
        if sidecar.is_file() and sidecar.stat().st_size == 0:
            sidecar.unlink()
            result.actions.append(
                LayoutAction(str(sidecar), "", "removed", "empty lock sidecar")
            )


def _migrate_root_legacy(root: Path, conflicts: Path, result: LayoutMigration) -> None:
    """Move the old names a pre-ROOT installation left *inside* the ROOT.

    A container has always mounted the ROOT at ``/config``, so its old
    ``data/acp`` and ``shims-cache`` sit beside the new tree rather than in a
    legacy configuration directory.  They are the same move: the lane profiles
    become ``data/lanes`` and the shim cache becomes ``cache``.
    """
    _merge_tree(root / "data" / "acp", root / "data" / "lanes", conflicts, result)
    _merge_tree(root / "shims-cache", root / "cache", conflicts, result)
    _prune(root / "data" / "acp")
    _prune(root / "shims-cache")


def _migrate_legacy_dir(
    root: Path, legacy: Path, conflicts: Path, result: LayoutMigration
) -> None:
    """Move one legacy configuration directory's tree into the ROOT."""
    if not legacy.is_dir():
        return
    if legacy.resolve() == root.resolve():
        return
    # A pre-ROOT gateway kept extensions and tools under its data directory;
    # at the ROOT they are siblings of ``data``, not children of it.  The
    # ``acp`` directory is ``lanes`` now: every process lane uses it.
    _merge_tree(legacy / "data" / "extensions", root / "extensions", conflicts, result)
    _merge_tree(legacy / "data" / "tools", root / "tools", conflicts, result)
    _merge_tree(
        legacy / "data",
        root / "data",
        conflicts,
        result,
        rename={"acp": "lanes"},
        skip={"extensions", "tools"},
    )
    _merge_tree(legacy / "extensions", root / "extensions", conflicts, result)
    _merge_tree(legacy / "tools", root / "tools", conflicts, result)
    _merge_tree(legacy / "shims-cache", root / "cache", conflicts, result)
    if legacy.name == "llm-rosetta":
        _merge_tree(legacy / "acp", root / "data" / "lanes", conflicts, result)
    if legacy.name == "llm-rosetta-gateway":
        _migrate_tunnel(legacy / "tunnel", root, conflicts, result)
    for name in ("data", "extensions", "tools", "shims-cache", "acp", "tunnel"):
        _prune(legacy / name)
    _prune(legacy)


def _migrate_tunnel(
    tunnel: Path, root: Path, conflicts: Path, result: LayoutMigration
) -> None:
    """Split the old tunnel directory: profile to data, sockets to state."""
    if not tunnel.is_dir():
        return
    profile = tunnel / "profile.json"
    if profile.is_file():
        _place(profile, root / "data" / "tunnel" / "profile.json", conflicts, result)
    for child in sorted(tunnel.iterdir()):
        if child.name == "profile.json" or child.is_dir():
            continue
        # A control socket cannot be moved; the next start creates its own.
        _archive(child, conflicts, result, "a control socket is not moved")
    _prune(tunnel)


def _write_marker(marker: Path, result: LayoutMigration) -> None:
    marker.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "version": MARKER_VERSION,
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "root": result.root,
        "actions": [asdict(action) for action in result.actions],
        "errors": result.errors,
    }
    tmp = marker.with_name(marker.name + ".tmp")
    tmp.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(tmp, marker)
    result.marker = str(marker)


def _ensure_layout(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name in paths.LAYOUT_DIRS:
        (root / name).mkdir(parents=True, exist_ok=True)


def migrate_layout(root: str | os.PathLike[str] | None = None) -> LayoutMigration:
    """Move a pre-ROOT installation into the one layout, once.

    Args:
        root: The ROOT; :func:`llm_rosetta.paths.root` by default.

    Returns:
        What the run did.  ``migrated`` is ``False`` when the marker already
        exists, so a second start is silent and changes nothing.

    Raises:
        OSError: The ROOT itself cannot be created.  A failure inside one
            legacy tree is recorded in ``errors`` and does not stop the rest.
    """
    target_root = Path(root) if root is not None else paths.root()
    marker = target_root / "state" / MARKER_NAME
    result = LayoutMigration(root=str(target_root), migrated=False, marker=str(marker))
    _ensure_layout(target_root)
    with _lock(target_root / "state" / "locks" / "layout.lock"):
        when = _now()
        conflicts = target_root / "state" / CONFLICTS_DIRNAME / _stamp(when)
        # The ROOT's own old names are checked on every start: a container
        # volume can carry a marker from a build that did not move them yet.
        try:
            _migrate_root_legacy(target_root, conflicts, result)
        except OSError as exc:
            result.errors.append(f"{target_root}: {exc}")
        if _marker_done(marker):
            return result
        try:
            _migrate_config_files(target_root, conflicts, result, when)
            for legacy in _legacy_config_dirs():
                try:
                    _migrate_legacy_dir(target_root, legacy, conflicts, result)
                except OSError as exc:
                    result.errors.append(f"{legacy}: {exc}")
            for cache in _legacy_cache_dirs():
                try:
                    _merge_tree(cache, target_root / "cache", conflicts, result)
                except OSError as exc:
                    result.errors.append(f"{cache}: {exc}")
        except OSError as exc:
            result.errors.append(f"{target_root}: {exc}")
        _write_marker(marker, result)
        result.migrated = True
    return result
