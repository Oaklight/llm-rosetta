"""Backup, integrity check and WAL checkpoint management."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ._common import (
    _BACKUP_DIR,
    _BACKUP_INITIAL_DELAY,
    _BACKUP_MAX_KEEP,
    _BACKUP_POLL_INTERVAL,
    _BACKUP_PREFIX,
    _PREMIGRATE_PREFIX,
    _WAL_CHECKPOINT_INTERVAL,
    logger,
)
from ._state import _StoreState


class _BackupMixin(_StoreState):
    """Backup, integrity check and WAL checkpoint management."""

    # ------------------------------------------------------------------
    # Backup and integrity
    # ------------------------------------------------------------------

    @property
    def _backup_dir(self) -> Path:
        return self._data_dir / _BACKUP_DIR

    def _backups(self, prefix: str) -> list[Path]:
        """Completed backups with *prefix*, oldest first.

        A copy in progress is written under a ``.tmp`` name that this glob
        cannot match, so only a finished file is ever listed or rotated.
        """
        found = [p for p in self._backup_dir.glob(f"{prefix}*.db") if p.is_file()]
        return sorted(found, key=lambda p: (p.stat().st_mtime, p.name))

    def _rotate(self, prefix: str) -> None:
        """Delete all but the newest ``_BACKUP_MAX_KEEP`` backups of a kind."""
        existing = self._backups(prefix)
        for old in existing[: max(0, len(existing) - _BACKUP_MAX_KEEP)]:
            try:
                old.unlink()
            except OSError:
                pass

    def _sweep_stale_tmp(self) -> None:
        """Remove copies a crash left behind.

        A copy still being written has a fresh mtime, so only a ``.tmp`` that
        has not changed for an hour is an orphan.
        """
        cutoff = time.time() - 3600
        for stale in self._backup_dir.glob("*.db.tmp"):
            try:
                if stale.stat().st_mtime < cutoff:
                    stale.unlink()
            except OSError:
                pass

    def _backup_target(self, prefix: str, label: str = "") -> tuple[Path, Path]:
        """The final and the in-progress path of a new backup."""
        self._backup_dir.mkdir(parents=True, exist_ok=True)
        self._sweep_stale_tmp()
        ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        base = f"{prefix}{label}{ts}"
        final = self._backup_dir / f"{base}.db"
        n = 1
        while final.exists():
            final = self._backup_dir / f"{base}-{n}.db"
            n += 1
        return final, final.with_name(final.name + ".tmp")

    async def _create_backup(self, *, label: str = "") -> Path:
        """Copy the database aside before a migration changes it.

        The copy is written next to its final name and renamed into place once
        complete, so a crash or a full disk never leaves a truncated file that
        looks like a backup, and the previous backups are rotated only after a
        new one exists.  A failure raises: a migration that needs a safety copy
        does not run without one.
        """
        final, tmp = self._backup_target(_PREMIGRATE_PREFIX, label)
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(None, self._sync_backup, tmp)
            os.replace(tmp, final)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        self._rotate(_PREMIGRATE_PREFIX)
        size_mb = final.stat().st_size / (1024 * 1024)
        logger.info("Pre-migration backup created: %s (%.1f MB)", final, size_mb)
        return final

    def _sync_backup(self, dest: Path) -> None:
        """Run sqlite3.backup() synchronously (called from executor)."""
        src_conn = sqlite3.connect(str(self.db_path))
        dst_conn = sqlite3.connect(str(dest))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()

    def _backup_wait(self) -> float:
        """Seconds until a scheduled backup is due; 0 or less when due now.

        Anchored on the newest scheduled backup on disk, so the clock survives
        a restart.  Nothing is due while the store has not changed since that
        backup, which is what keeps an idle gateway from writing copies of the
        same data.
        """
        interval = self._backup_interval
        if not interval:
            return float("inf")
        done = self._backups(_BACKUP_PREFIX)
        if not done:
            return 0.0
        newest = done[-1].stat().st_mtime
        wait = newest + interval - time.time()
        if wait > 0:
            return wait
        changed = max(
            (p.stat().st_mtime for p in (self.db_path, self._wal_path) if p.exists()),
            default=0.0,
        )
        return 0.0 if changed > newest else float(_BACKUP_POLL_INTERVAL)

    async def scheduled_backup(self, *, force: bool = False) -> dict[str, Any]:
        """Snapshot the live store, check the snapshot, rotate old copies.

        The snapshot is ``VACUUM INTO`` from a read-only connection: one read
        transaction, so a consistent image, and in WAL mode it never blocks the
        writer.  (It does hold the WAL open for its duration, so a checkpoint
        cannot truncate until it ends, and it shares the disk with the writer.)  ``quick_check`` then runs on the *copy*, so the integrity scan
        costs the live connections nothing.  A snapshot that fails the check
        is discarded and the earlier backups are left alone.

        Returns:
            ``{"status": "skipped" | "ok" | "failed", ...}``.
        """
        if not force and self._backup_wait() > 0:
            return {"status": "skipped"}
        final, tmp = self._backup_target(_BACKUP_PREFIX)
        self._snapshot_stop.clear()
        loop = asyncio.get_running_loop()
        work = loop.run_in_executor(None, self._sync_snapshot, tmp)
        try:
            verdict = await asyncio.shield(work)
        except asyncio.CancelledError:
            # Shutdown.  The thread cannot be cancelled, so stop it and wait:
            # the store must not close under it, and its file must be gone.
            self._interrupt_snapshot()
            await asyncio.gather(work, return_exceptions=True)
            tmp.unlink(missing_ok=True)
            raise
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            logger.warning("Scheduled database backup failed: %s", exc)
            return {"status": "failed", "error": str(exc)}
        if verdict != "ok":
            tmp.unlink(missing_ok=True)
            logger.error("Database integrity issue found in snapshot: %s", verdict)
            return {"status": "failed", "integrity": verdict}
        os.replace(tmp, final)
        self._rotate(_BACKUP_PREFIX)
        size_mb = final.stat().st_size / (1024 * 1024)
        logger.info(
            "Database backup created: %s (%.1f MB, integrity ok)", final, size_mb
        )
        return {"status": "ok", "path": str(final), "integrity": "ok"}

    def _sync_snapshot(self, dest: Path) -> str:
        """Write a snapshot to *dest* and return its ``quick_check`` verdict."""
        if self._snapshot_stop.is_set():
            raise sqlite3.OperationalError("interrupted")
        src = sqlite3.connect(f"{self.db_path.resolve().as_uri()}?mode=ro", uri=True)
        self._snapshot_conn = src
        src.set_progress_handler(self._snapshot_should_stop, 1000)
        try:
            src.execute("VACUUM INTO ?", (str(dest),))
        finally:
            self._snapshot_conn = None
            src.close()
        if self._snapshot_stop.is_set():
            raise sqlite3.OperationalError("interrupted")
        copy = sqlite3.connect(str(dest))
        self._snapshot_conn = copy
        copy.set_progress_handler(self._snapshot_should_stop, 1000)
        try:
            row = copy.execute("PRAGMA quick_check").fetchone()
        finally:
            self._snapshot_conn = None
            copy.close()
        return str(row[0]) if row else "no result"

    def _snapshot_should_stop(self) -> int:
        """Progress-handler callback: non-zero aborts the running statement.

        ``Connection.interrupt`` only reaches a statement that is already
        running; polling the flag also covers a stop that arrives just before
        the statement starts.
        """
        return 1 if self._snapshot_stop.is_set() else 0

    def _interrupt_snapshot(self) -> None:
        """Abort a snapshot in progress (shutdown); its thread cleans up."""
        self._snapshot_stop.set()
        conn = self._snapshot_conn
        if conn is not None:
            try:
                conn.interrupt()
            except sqlite3.Error:
                pass

    async def _periodic_backup(self) -> None:
        """Background task: a scheduled backup when one is due."""
        await asyncio.sleep(_BACKUP_INITIAL_DELAY)
        while True:
            failed = False
            try:
                failed = (await self.scheduled_backup())["status"] == "failed"
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failed = True
                logger.warning("Periodic backup error: %s", exc)
            # A failure leaves no new file, so the store still looks due; wait
            # a full poll rather than repeating a heavy copy every minute.
            delay = _BACKUP_POLL_INTERVAL if failed else self._backup_wait()
            await asyncio.sleep(max(60.0, min(delay, _BACKUP_POLL_INTERVAL)))

    def start_backup_task(self) -> None:
        """Start the scheduled backup task (a no-op when disabled)."""
        if not self._backup_interval:
            return
        if self._backup_task is None or self._backup_task.done():
            self._backup_task = asyncio.create_task(
                self._periodic_backup(), name="persistence-backup"
            )

    async def stop_backup_task(self) -> None:
        """Cancel the backup task and wait for its snapshot thread to stop."""
        task = self._backup_task
        if task is None:
            return
        self._backup_task = None
        if not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    # ------------------------------------------------------------------
    # WAL checkpoint management
    # ------------------------------------------------------------------

    @property
    def _wal_path(self) -> Path:
        return self.db_path.with_suffix(".db-wal")

    def wal_size(self) -> int:
        """Return current WAL file size in bytes, 0 if absent."""
        try:
            return self._wal_path.stat().st_size
        except FileNotFoundError:
            return 0

    async def wal_checkpoint(self) -> dict[str, Any]:
        """Run a WAL checkpoint and return status."""
        wal_before = self.wal_size()
        try:
            row = await self._checkpoint_truncate()
            busy, log_frames, checkpointed = row if row else (0, 0, 0)
        except Exception as exc:
            logger.warning("WAL checkpoint failed: %s", exc)
            return {"ok": False, "error": str(exc), "wal_before": wal_before}

        wal_after = self.wal_size()
        if busy:
            logger.warning(
                "WAL checkpoint incomplete — database busy (log=%d, checkpointed=%d)",
                log_frames,
                checkpointed,
            )
        return {
            "ok": not busy,
            "wal_before": wal_before,
            "wal_after": wal_after,
            "log_frames": log_frames,
            "checkpointed": checkpointed,
        }

    async def _periodic_wal_checkpoint(self) -> None:
        """Background task: checkpoint WAL every interval or when oversized."""
        # Check immediately on startup — don't wait a full interval if WAL
        # is already huge (e.g. after ungraceful shutdown).
        wal_bytes = self.wal_size()
        if wal_bytes > self._wal_max_bytes:
            logger.info(
                "WAL size %d bytes exceeds cap %d on startup, checkpointing",
                wal_bytes,
                self._wal_max_bytes,
            )
            await self.wal_checkpoint()
        while True:
            await asyncio.sleep(_WAL_CHECKPOINT_INTERVAL)
            try:
                wal_bytes = self.wal_size()
                if wal_bytes > self._wal_max_bytes:
                    logger.info(
                        "WAL size %d bytes exceeds cap %d, checkpointing",
                        wal_bytes,
                        self._wal_max_bytes,
                    )
                result = await self.wal_checkpoint()
                if result.get("ok") and result.get("wal_before", 0) > 0:
                    logger.debug(
                        "WAL checkpoint: %d → %d bytes",
                        result["wal_before"],
                        result.get("wal_after", 0),
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Periodic WAL checkpoint error: %s", exc)

    def start_wal_task(self) -> None:
        """Start the periodic WAL checkpoint background task."""
        if self._wal_task is None or self._wal_task.done():
            self._wal_task = asyncio.create_task(
                self._periodic_wal_checkpoint(),
                name="persistence-wal-checkpoint",
            )

    async def stop_wal_task(self) -> None:
        """Cancel the WAL checkpoint background task."""
        if self._wal_task is not None and not self._wal_task.done():
            self._wal_task.cancel()
            try:
                await self._wal_task
            except asyncio.CancelledError:
                pass
            self._wal_task = None
