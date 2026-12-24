"""Read-only classification of an existing store, before anything writes to it.

``PersistenceManager`` used to back up and integrity-check every existing
database on every open.  On a large store that is minutes of disk I/O before
the server listens, to protect against a migration that is almost never
pending.  This module answers the narrower question first — *does opening this
file change it beyond a no-op?* — with one read-only connection, so a normal
restart pays one catalogue read.
"""

from __future__ import annotations

import enum
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from ._common import _LEGACY_LOG, _LEGACY_METRICS


class StoreState(enum.Enum):
    """What an open would find on disk."""

    #: No file, an empty file, or a database with no tables: nothing to lose.
    FRESH = "fresh"
    #: Tables exist but the schema version is absent, zero or behind this
    #: build, so the open will write to it.
    LEGACY = "legacy"
    #: At this build's schema version; the open writes no schema change.
    CURRENT = "current"
    #: Recorded by a newer build.  Opened as before (a rollback keeps working);
    #: this build's migrations are no-ops on it.
    NEWER = "newer"
    #: The file exists but cannot be read as a SQLite database.
    UNREADABLE = "unreadable"


@dataclass(frozen=True)
class StoreInspection:
    """The result of :func:`inspect_store`."""

    state: StoreState
    #: The recorded schema version; ``None`` when none is recorded.
    version: int | None = None
    #: Legacy JSONL/JSON files the open would import into the store.
    legacy_files: bool = False
    #: Why the file could not be read (``UNREADABLE`` only).
    error: str | None = None

    @property
    def needs_backup(self) -> bool:
        """Whether the open would modify data that already exists."""
        if self.state is StoreState.LEGACY:
            return True
        return self.legacy_files and self.state in (
            StoreState.CURRENT,
            StoreState.NEWER,
        )


def _has_legacy_files(data_dir: Path) -> bool:
    return (data_dir / _LEGACY_LOG).exists() or (data_dir / _LEGACY_METRICS).exists()


def inspect_store(db_path: Path, expected_version: int) -> StoreInspection:
    """Classify the database at *db_path* without writing to it.

    Uses SQLite's read-only mode, so it cannot create tables, change the
    journal mode or checkpoint a pending ``-wal``; a store whose write-ahead log
    holds the latest rows is read through it.
    """
    legacy = _has_legacy_files(db_path.parent)
    try:
        if not db_path.exists() or db_path.stat().st_size == 0:
            return StoreInspection(StoreState.FRESH, legacy_files=legacy)
    except OSError as exc:
        return StoreInspection(StoreState.UNREADABLE, error=str(exc))
    try:
        conn = sqlite3.connect(
            f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=5
        )
        try:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            version: int | None = None
            if "schema_version" in tables:
                row = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()
                version = row[0] if row and row[0] is not None else None
        finally:
            conn.close()
    except sqlite3.Error as exc:
        return StoreInspection(StoreState.UNREADABLE, error=str(exc))
    if not tables:
        return StoreInspection(StoreState.FRESH, legacy_files=legacy)
    if version is not None and version > expected_version:
        return StoreInspection(StoreState.NEWER, version, legacy)
    if version == expected_version:
        return StoreInspection(StoreState.CURRENT, version, legacy)
    return StoreInspection(StoreState.LEGACY, version, legacy)
