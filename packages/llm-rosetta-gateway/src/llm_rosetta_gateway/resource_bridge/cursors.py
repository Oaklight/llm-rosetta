"""Durable read positions for the resource bridge.

The bridge advances its position only after a request has been handled, so a
crash replays the last message instead of losing it.  That makes the cursor a
plain last-handled message id per channel.  The positions survive a restart in
a small JSON file; tests can use the in-memory store.

The state directory is validated rather than trusted: it must exist (or be
created), be owned by the running user, and not be writable by group or other.
The file itself is written with mode ``0600`` through an atomic replace, so a
crash leaves either the old map or the new one.
"""

from __future__ import annotations

import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Protocol

STATE_FILENAME = "cursor-state.json"
STATE_VERSION = 1


class CursorStoreError(ValueError):
    """The cursor state cannot be read or safely written."""


class CursorStore(Protocol):
    """A last-handled message id per channel."""

    def get(self, channel: str) -> str | None: ...

    def set(self, channel: str, message_id: str) -> None: ...


class MemoryCursorStore:
    """An in-process cursor map; the default for tests and one-shot runs."""

    def __init__(self, initial: dict[str, str] | None = None) -> None:
        self._positions = dict(initial or {})

    def get(self, channel: str) -> str | None:
        return self._positions.get(channel)

    def set(self, channel: str, message_id: str) -> None:
        self._positions[channel] = message_id


def _check_state_dir(path: Path) -> None:
    """Create *path* if needed, then refuse an unsafe state directory."""
    if path.exists() and not path.is_dir():
        raise CursorStoreError(f"state path {path} is not a directory")
    try:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError as exc:
        raise CursorStoreError(f"cannot create state directory {path}: {exc}") from exc
    try:
        info = path.stat()
    except OSError as exc:
        raise CursorStoreError(f"cannot stat state directory {path}: {exc}") from exc
    if not stat.S_ISDIR(info.st_mode):
        raise CursorStoreError(f"state path {path} is not a directory")
    if hasattr(os, "geteuid") and info.st_uid != os.geteuid():
        raise CursorStoreError(
            f"state directory {path} is owned by uid {info.st_uid}, not {os.geteuid()}"
        )
    if info.st_mode & 0o022:
        raise CursorStoreError(
            f"state directory {path} is writable by group or other; chmod 700 it"
        )


class FileCursorStore(MemoryCursorStore):
    """A cursor map persisted to ``<state-dir>/cursor-state.json``."""

    def __init__(self, state_dir: str | os.PathLike[str]) -> None:
        path = Path(state_dir)
        _check_state_dir(path)
        self._dir = path
        self._file = path / STATE_FILENAME
        super().__init__(self._load())

    def _load(self) -> dict[str, str]:
        if not self._file.exists():
            return {}
        try:
            raw = json.loads(self._file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise CursorStoreError(
                f"cannot read cursor state {self._file}: {exc}"
            ) from exc
        if not isinstance(raw, dict) or raw.get("version") != STATE_VERSION:
            raise CursorStoreError(f"cursor state {self._file} has an unknown format")
        positions = raw.get("channels")
        if not isinstance(positions, dict):
            raise CursorStoreError(f"cursor state {self._file} has no channel map")
        return {
            channel: message_id
            for channel, message_id in positions.items()
            if isinstance(channel, str) and isinstance(message_id, str)
        }

    def set(self, channel: str, message_id: str) -> None:
        super().set(channel, message_id)
        self._write()

    def _write(self) -> None:
        payload = {
            "version": STATE_VERSION,
            "channels": dict(sorted(self._positions.items())),
        }
        encoded = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=".cursor-", dir=self._dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(tmp_name, 0o600)
            os.replace(tmp_name, self._file)
        except OSError as exc:
            raise CursorStoreError(
                f"cannot write cursor state {self._file}: {exc}"
            ) from exc
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
