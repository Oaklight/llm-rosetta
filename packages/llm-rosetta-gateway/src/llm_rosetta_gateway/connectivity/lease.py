"""Local ownership leases for fixed tunnels.

A fixed tunnel (for example a named Cloudflare tunnel) maps one public
hostname to one local service.  Two live processes using the same tunnel
token or hostname fight over the connection, so the provider takes a lease
file per resource key before spawning the tunnel client.

Leases are advisory files under a private directory.  A lease whose owner pid
is no longer alive is stale and may be reclaimed.  This is enough to protect
against a second process on the same machine; the tunnel provider itself
arbitrates across machines.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .errors import ConnectivityConflictError


def default_lease_dir() -> Path:
    """Return the per-user directory holding tunnel lease files.

    ``LLM_ROSETTA_CONNECTIVITY_DIR`` overrides the default, which lives beside
    the gateway's other runtime state under ``<ROOT>/state/tunnels``.
    """
    override = str(os.environ.get("LLM_ROSETTA_CONNECTIVITY_DIR") or "").strip()
    if override:
        return Path(override).expanduser()
    from llm_rosetta.api import paths

    return paths.state() / "tunnels"


def _pid_is_alive(pid: int) -> bool:
    """Return whether *pid* names a live process."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        process_query_limited_information = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(
            process_query_limited_information, False, pid
        )
        if handle:
            ctypes.windll.kernel32.CloseHandle(handle)
            return True
        # Access denied means the process exists but belongs to another user.
        return ctypes.windll.kernel32.GetLastError() == 5
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _read_record(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _lease_path(directory: Path, key: str) -> Path:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    return directory / f"{digest}.json"


def _clean_keys(keys: list[str]) -> list[str]:
    """Return non-blank unique resource keys, preserving order."""
    clean: list[str] = []
    seen: set[str] = set()
    for key in keys:
        text = str(key or "").strip()
        if text and text not in seen:
            seen.add(text)
            clean.append(text)
    return clean


def _owner_pid(record: dict[str, Any] | None) -> int:
    """Return the recorded owner pid, or 0 when missing or malformed."""
    if record is None:
        return 0
    try:
        return int(record.get("owner_pid") or 0)
    except (TypeError, ValueError):
        return 0


def _lease_record(key: str, owner: dict[str, Any], token: str) -> dict[str, Any]:
    """Build the JSON document stored in one lease file."""
    return {
        "resource_key": key,
        "provider": str(owner.get("provider") or ""),
        "display_target": str(owner.get("display_target") or key),
        "owner_pid": int(owner.get("pid") or os.getpid()),
        "owner_port": int(owner.get("port") or 0),
        "owner_instance": str(owner.get("instance") or ""),
        "child_pid": 0,
        "token": token,
        "acquired_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


@contextlib.contextmanager
def _lease_lock(lock_path: Path):
    """Hold an advisory lock around one key's claim/reclaim sequence.

    The lock serialises stale-lease reclamation across processes so one
    process cannot unlink another process's freshly written lease.
    """
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if os.name == "nt":
            import msvcrt

            if os.fstat(descriptor).st_size == 0:
                os.write(descriptor, b"\0")
            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        try:
            if os.name == "nt":
                import msvcrt

                os.lseek(descriptor, 0, os.SEEK_SET)
                msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


def _claim_lease_path(path: Path, record: dict[str, Any]) -> None:
    """Create *path* exclusively, reclaiming a stale lease once.

    The caller holds :func:`_lease_lock` for this key.

    Raises:
        ConnectivityConflictError: If a live owner holds ``path`` or a
            concurrent writer wins the stale-reclaim race.
    """
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        holder_pid = _owner_pid(_read_record(path))
        if holder_pid and _pid_is_alive(holder_pid):
            raise ConnectivityConflictError(
                f"fixed tunnel {record['display_target']} "
                f"({record['provider']}) is already held by pid {holder_pid}"
            ) from None
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
        try:
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            raise ConnectivityConflictError(
                f"fixed tunnel {record['display_target']} "
                f"({record['provider']}) could not be leased"
            ) from None
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2, sort_keys=True)
            handle.write("\n")
    except BaseException:
        with contextlib.suppress(OSError):
            path.unlink()
        raise


class TunnelLease:
    """One or more exclusive lease files held by this process.

    Args:
        files: Paths of the lease files owned by this holder.
        token: Random value written to each lease to recognise ownership.
        directory: Directory that contains *files*.
        keys: Resource keys held by this lease.
    """

    def __init__(
        self,
        files: list[Path],
        token: str,
        directory: Path | None,
        keys: list[str] | None = None,
    ) -> None:
        self._files = list(files)
        self._token = token
        self._directory = directory
        self._keys = list(keys or [])
        self._released = False

    @classmethod
    def acquire(
        cls,
        *,
        keys: list[str],
        owner: dict[str, Any] | None = None,
        directory: Path | str | None = None,
    ) -> TunnelLease:
        """Take exclusive leases for *keys*.

        Args:
            keys: Resource keys to hold; blank and duplicate keys are ignored.
            owner: Extra fields recorded in each lease document.  ``pid``,
                ``provider``, ``display_target`` and ``port`` are copied when
                present.
            directory: Lease directory override; defaults to
                :func:`default_lease_dir`.

        Returns:
            The held lease.  The returned object is always usable; with no
            keys it is a no-op.

        Raises:
            ConnectivityConflictError: If another live process holds any key.
        """
        clean_keys = _clean_keys(keys)
        if not clean_keys:
            return cls([], "", None)

        base = Path(directory).expanduser() if directory else default_lease_dir()
        base.mkdir(parents=True, exist_ok=True, mode=0o700)
        if os.name != "nt":
            with contextlib.suppress(OSError):
                os.chmod(base, 0o700)

        token = secrets.token_hex(12)
        owner_values = dict(owner or {})
        acquired: list[Path] = []
        try:
            for key in clean_keys:
                path = _lease_path(base, key)
                record = _lease_record(key, owner_values, token)
                with _lease_lock(path.with_suffix(".lock")):
                    _claim_lease_path(path, record)
                acquired.append(path)
        except BaseException:
            for path in acquired:
                with contextlib.suppress(OSError):
                    path.unlink()
            raise
        return cls(acquired, token, base, clean_keys)

    @property
    def keys(self) -> tuple[str, ...]:
        """Resource keys held by this lease."""
        return tuple(self._keys)

    def update_child(self, child_pid: int) -> None:
        """Record the tunnel child pid in every held lease."""
        if not self._files or not child_pid:
            return
        for path in self._files:
            record = _read_record(path)
            if record is None or record.get("token") != self._token:
                continue
            record["child_pid"] = int(child_pid)
            temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            try:
                temporary.write_text(
                    json.dumps(record, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                os.replace(temporary, path)
            except OSError:
                with contextlib.suppress(OSError):
                    temporary.unlink()

    def release(self) -> None:
        """Release every lease held by this object.  Idempotent."""
        if self._released:
            return
        self._released = True
        for path in self._files:
            record = _read_record(path)
            if record is None:
                continue
            if record.get("token") != self._token:
                continue
            with contextlib.suppress(OSError):
                path.unlink()


__all__ = ["TunnelLease", "default_lease_dir"]
