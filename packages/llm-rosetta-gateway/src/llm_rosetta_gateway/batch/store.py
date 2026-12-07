"""The client-batch mapping store: one row per batch the gateway accepted.

Two properties are the whole reason this table exists:

* the row is written **before** the upstream submit, so a restart between
  the submit call and its answer leaves a record instead of a lost job;
* a duplicate create is the same request while its outcome may still be an
  upstream job — so the dedupe index matches an active row, and also a
  finished one whose outcome is unknown (``retry_safe = 0``).  A cleanly
  finished job releases the key, which is how a client asks for the work
  again without the gateway guessing.

Reconciliation at startup is deliberately conservative: a row still in
``submitting`` may or may not have reached the upstream, so it is finished
with ``retry_safe = 0`` and a message, never resubmitted.  An operator (or a
future upstream cross-check) clears the flag with :meth:`allow_retry`.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

#: The upstream create has not been answered yet.
STATE_SUBMITTING = "submitting"
#: The upstream id is recorded.
STATE_SUBMITTED = "submitted"
#: The client's job is over.
STATE_FINISHED = "finished"

#: What a reconciled ``submitting`` row says, and what a client sees.
UNKNOWN_OUTCOME = (
    "the gateway restarted before the upstream submission was recorded; the "
    "outcome is unknown and the job is not resubmitted automatically"
)

_COLUMNS = (
    "client_batch_id, client_format, client_dialect, provider, "
    "upstream_format, upstream_dialect, upstream_id, model, state, "
    "retry_safe, last_error, dedupe_key, client_file_id, item_order, "
    "created_at, submitted_at, expires_at, finished_at, mode, job_id"
)

#: A batch relayed to an upstream that runs it.
MODE_NATIVE = "native"
#: A batch the gateway executes itself, item by item (B5).
MODE_EMULATED = "emulated"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class BatchClientJob:
    """One client batch, as the gateway remembers it.

    Attributes:
        client_batch_id: The id the client was given and polls by.
        client_format: The client's wire format (``chat_completions``, ...).
        client_dialect: The client's batch codec id.
        provider: The upstream provider's configured name.
        upstream_format: The upstream's wire format.
        upstream_dialect: The upstream's batch codec id.
        upstream_id: The provider's own batch id, once the create answered.
        model: The model every item was translated for.
        state: ``submitting``, ``submitted`` or ``finished``.
        retry_safe: False when the submission outcome is unknown.
        last_error: The failure that finished the row, when there was one.
        dedupe_key: The key a duplicate create is matched on.
        client_file_id: The gateway file the create read, for a client
            dialect that arrives as a file (``openai_file``).
        item_order: The client refs in the order they were submitted.  A
            positional upstream (``gemini_inline``) returns results in that
            order only, so this is how the proxy gives each result back its
            client's own key.
        created_at: When the row was written (ISO 8601, UTC).
        submitted_at: When the upstream id was recorded.
        expires_at: The upstream job's own deadline, when it reported one.
        finished_at: When the client's job ended.
        mode: ``native`` (relayed or converted and submitted) or
            ``emulated`` (the gateway runs the items itself).
        job_id: The ``jobs`` row that executes an emulated batch.
    """

    client_batch_id: str
    client_format: str
    client_dialect: str
    provider: str
    upstream_format: str
    upstream_dialect: str
    upstream_id: str | None
    model: str
    state: str
    retry_safe: bool
    last_error: str | None
    dedupe_key: str
    client_file_id: str | None
    item_order: tuple[str, ...]
    created_at: str
    submitted_at: str | None
    expires_at: str | None
    finished_at: str | None
    mode: str = MODE_NATIVE
    job_id: str | None = None


class BatchClientJobStore:
    """Reads and writes ``batch_client_jobs`` for one persistence manager."""

    def __init__(self, persistence: Any) -> None:
        self._p = persistence

    # ------------------------------------------------------------------
    # Create
    # ------------------------------------------------------------------

    async def create(
        self,
        *,
        client_format: str,
        client_dialect: str,
        provider: str,
        upstream_format: str,
        upstream_dialect: str,
        model: str,
        dedupe_key: str,
        client_file_id: str | None = None,
        item_order: tuple[str, ...] = (),
        mode: str = MODE_NATIVE,
        expires_at: str | None = None,
    ) -> tuple[BatchClientJob, bool]:
        """Record a batch before submitting it.

        The row is written before the upstream call, so the caller can hold
        an id even when the submit fails.

        Args:
            client_format: The client's wire format.
            client_dialect: The client's batch codec id.
            provider: The upstream provider's configured name.
            upstream_format: The upstream's wire format.
            upstream_dialect: The upstream's batch codec id.
            model: The model the batch was translated for.
            dedupe_key: The key a duplicate create is matched on.
            client_file_id: The gateway file the create read, for a client
                dialect that arrives as a file.
            item_order: The client refs in the order they are submitted.
            mode: ``native`` for a relayed or converted batch, ``emulated``
                for one the gateway runs itself.
            expires_at: The batch's own deadline, when the gateway sets one
                (an emulated batch's window).

        Returns:
            ``(job, created)``.  ``created`` is False when an existing row
            owns *dedupe_key* — an active batch, or one whose submission
            outcome is unknown — and that row is returned instead.
        """
        client_batch_id = f"bcl_{uuid.uuid4().hex}"
        try:
            async with self._p.transaction() as conn:
                await conn.execute(
                    "INSERT INTO batch_client_jobs ("
                    "client_batch_id, client_format, client_dialect, provider, "
                    "upstream_format, upstream_dialect, model, state, "
                    "retry_safe, dedupe_key, client_file_id, item_order, "
                    "created_at, mode, expires_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?)",
                    (
                        client_batch_id,
                        client_format,
                        client_dialect,
                        provider,
                        upstream_format,
                        upstream_dialect,
                        model,
                        STATE_SUBMITTING,
                        dedupe_key,
                        client_file_id,
                        json.dumps(list(item_order)),
                        _now_iso(),
                        mode,
                        expires_at,
                    ),
                )
        except sqlite3.IntegrityError:
            existing = await self.active_for_key(dedupe_key)
            if existing is None:
                raise
            return existing, False
        job = await self.get(client_batch_id)
        assert job is not None  # just inserted
        return job, True

    async def active_for_key(self, dedupe_key: str) -> BatchClientJob | None:
        """The row that owns *dedupe_key*, or ``None``.

        Matches the dedupe index's predicate exactly: an active row, or a
        finished row whose submission outcome is unknown.
        """
        row = await self._p.connection.execute_fetchone(
            f"SELECT {_COLUMNS} FROM batch_client_jobs WHERE dedupe_key = ? "
            "AND (finished_at IS NULL OR retry_safe = 0) LIMIT 1",
            (dedupe_key,),
        )
        return _row_to_job(row) if row else None

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    async def get(self, client_batch_id: str) -> BatchClientJob | None:
        """Return one row, or ``None``."""
        row = await self._p.connection.execute_fetchone(
            f"SELECT {_COLUMNS} FROM batch_client_jobs WHERE client_batch_id = ?",
            (client_batch_id,),
        )
        return _row_to_job(row) if row else None

    async def list_submitting(self) -> list[BatchClientJob]:
        """Every row whose upstream submission was never recorded."""
        rows = await self._p.connection.execute_fetchall(
            f"SELECT {_COLUMNS} FROM batch_client_jobs WHERE state = ?",
            (STATE_SUBMITTING,),
        )
        return [_row_to_job(row) for row in rows]

    # ------------------------------------------------------------------
    # Transitions
    # ------------------------------------------------------------------

    async def record_submitted(
        self,
        client_batch_id: str,
        upstream_id: str,
        *,
        expires_at: str | None = None,
    ) -> bool:
        """Record the upstream id a submit answered with.

        Args:
            client_batch_id: The row to move.
            upstream_id: The provider's own batch id.
            expires_at: The upstream's deadline, when the create body named
                one.

        Returns:
            Whether a ``submitting`` row was moved.  False for an unknown id
            or a row that already left ``submitting``.
        """
        async with self._p.transaction() as conn:
            cur = await conn.execute(
                "UPDATE batch_client_jobs SET state = ?, upstream_id = ?, "
                "submitted_at = ?, expires_at = COALESCE(?, expires_at) "
                "WHERE client_batch_id = ? AND state = ?",
                (
                    STATE_SUBMITTED,
                    upstream_id,
                    _now_iso(),
                    expires_at,
                    client_batch_id,
                    STATE_SUBMITTING,
                ),
            )
            return cur.rowcount > 0

    async def record_job(self, client_batch_id: str, job_id: str) -> bool:
        """Record the jobs row that executes an emulated batch.

        Positional upstreams apart, this is the agenda a restart resumes: the
        row is ``submitted`` once the job owns it, and the job's own recovery
        returns an interrupted run to the queue.  A row whose create died
        before this call stays ``submitting`` and is reconciled exactly as a
        native submission is — never run twice.

        Returns:
            Whether a row was moved.
        """
        async with self._p.transaction() as conn:
            cur = await conn.execute(
                "UPDATE batch_client_jobs SET state = ?, job_id = ?, "
                "submitted_at = ? WHERE client_batch_id = ? AND state = ?",
                (
                    STATE_SUBMITTED,
                    job_id,
                    _now_iso(),
                    client_batch_id,
                    STATE_SUBMITTING,
                ),
            )
            return cur.rowcount > 0

    async def finish(
        self,
        client_batch_id: str,
        *,
        error: str | None = None,
        retry_safe: bool = True,
    ) -> bool:
        """Close a row.

        Args:
            client_batch_id: The row to close.
            error: The failure that ended it, when there was one.
            retry_safe: False when the outcome is unknown; the row then keeps
                owning its dedupe key so a duplicate create cannot submit the
                work a second time.

        Returns:
            Whether a row was closed.  False when it was already finished.
        """
        async with self._p.transaction() as conn:
            cur = await conn.execute(
                "UPDATE batch_client_jobs SET state = ?, finished_at = ?, "
                "last_error = ?, retry_safe = ? "
                "WHERE client_batch_id = ? AND finished_at IS NULL",
                (
                    STATE_FINISHED,
                    _now_iso(),
                    error,
                    1 if retry_safe else 0,
                    client_batch_id,
                ),
            )
            return cur.rowcount > 0

    async def allow_retry(self, client_batch_id: str) -> bool:
        """Release an unknown-outcome row's dedupe key.

        The operator's (or an upstream cross-check's) answer to "that
        submission did not happen, or it is known and abandoned": once the
        flag is clear, a duplicate create is new work again.
        """
        async with self._p.transaction() as conn:
            cur = await conn.execute(
                "UPDATE batch_client_jobs SET retry_safe = 1 "
                "WHERE client_batch_id = ? AND retry_safe = 0",
                (client_batch_id,),
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Restart
    # ------------------------------------------------------------------

    async def reconcile_startup(self) -> int:
        """Finish every row whose submission was never recorded.

        A ``submitting`` row may or may not have reached the upstream.  It is
        finished with ``retry_safe = 0`` and :data:`UNKNOWN_OUTCOME`, never
        resubmitted: a second submit could run the client's work twice.

        Returns:
            How many rows were reconciled.
        """
        async with self._p.transaction() as conn:
            cur = await conn.execute(
                "UPDATE batch_client_jobs SET state = ?, finished_at = ?, "
                "retry_safe = 0, last_error = ? WHERE state = ?",
                (STATE_FINISHED, _now_iso(), UNKNOWN_OUTCOME, STATE_SUBMITTING),
            )
            return cur.rowcount

    # ------------------------------------------------------------------
    # Retention
    # ------------------------------------------------------------------

    async def purge_expired(self, cutoff_for: Callable[[str], str]) -> int:
        """Delete finished rows and their item rows, per dialect (#2000).

        Only a finished row is purged: a row still submitting, submitted or
        running may be a live job, and the vendor's own window (never longer
        than the retention defaults) closes before this cutoff anyway.

        Args:
            cutoff_for: A dialect -> ISO cutoff.  A row is expired when its
                ``created_at`` is earlier than its own dialect's cutoff.

        Returns:
            How many client job rows were removed.
        """
        dialects = await self._p.connection.execute_fetchall(
            "SELECT DISTINCT client_dialect FROM batch_client_jobs"
        )
        removed = 0
        async with self._p.transaction() as conn:
            for (dialect,) in dialects:
                cutoff = cutoff_for(dialect)
                await conn.execute(
                    "DELETE FROM batch_emulated_items WHERE client_batch_id IN ("
                    "SELECT client_batch_id FROM batch_client_jobs "
                    "WHERE client_dialect = ? AND state = ? AND created_at < ?)",
                    (dialect, STATE_FINISHED, cutoff),
                )
                cur = await conn.execute(
                    "DELETE FROM batch_client_jobs "
                    "WHERE client_dialect = ? AND state = ? AND created_at < ?",
                    (dialect, STATE_FINISHED, cutoff),
                )
                removed += cur.rowcount or 0
        return removed


def _row_to_job(row: Any) -> BatchClientJob:
    """One selected row, as the record."""
    return BatchClientJob(
        client_batch_id=row[0],
        client_format=row[1],
        client_dialect=row[2],
        provider=row[3],
        upstream_format=row[4],
        upstream_dialect=row[5],
        upstream_id=row[6],
        model=row[7],
        state=row[8],
        retry_safe=bool(row[9]),
        last_error=row[10],
        dedupe_key=row[11],
        client_file_id=row[12],
        item_order=tuple(json.loads(row[13] or "[]")),
        created_at=row[14],
        submitted_at=row[15],
        expires_at=row[16],
        finished_at=row[17],
        mode=row[18],
        job_id=row[19],
    )


__all__ = [
    "MODE_EMULATED",
    "MODE_NATIVE",
    "STATE_FINISHED",
    "STATE_SUBMITTED",
    "STATE_SUBMITTING",
    "UNKNOWN_OUTCOME",
    "BatchClientJob",
    "BatchClientJobStore",
]
