"""SQLite-backed API key storage with hash-based validation.

Keys are stored as SHA-256 hashes — plaintext is never persisted.
An in-memory cache (hash → KeyContext) keeps auth lookups at O(1)
without hitting SQLite on every request.
"""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llm_rosetta_gateway._vendor import aiosqlite
from llm_rosetta_gateway.observability.maintenance import Registry, StepContext
from llm_rosetta.contracts.usage import INTERNAL_LABEL, INTERNAL_SUBJECT

from .maintenance import build_registry

logger = logging.getLogger("llm-rosetta.keystore")

_DB_FILENAME = "keys.db"

#: This store's versioned migrations, in version order.  ``(version,
#: description, statements)`` — the same table shape the request log keeps, so
#: there is one way to read a store's history in this codebase.  The statements
#: are applied by the steps in
#: The columns the v5 rebuild carries across: everything the store keeps, which
#: is every column but the one being dropped.
_REBUILD_COLUMNS = (
    "id, key_hash, label, created, rotated, last_used, usage_bucket, "
    "allowed_models, rate_limit"
)

#: :mod:`~llm_rosetta_gateway.keystore.maintenance`, which also records them in
#: this store's ``schema_version`` ledger.
VERSIONS: list[tuple[int, str, list[str]]] = [
    (1, "add api_keys.last_used", ["ALTER TABLE api_keys ADD COLUMN last_used TEXT"]),
    (
        2,
        "add api_keys.usage_bucket",
        ["ALTER TABLE api_keys ADD COLUMN usage_bucket TEXT"],
    ),
    (
        3,
        "add api_keys.allowed_models",
        [
            "ALTER TABLE api_keys ADD COLUMN allowed_models TEXT NOT NULL DEFAULT '[\"*\"]'"
        ],
    ),
    (
        4,
        "add api_keys.rate_limit",
        ["ALTER TABLE api_keys ADD COLUMN rate_limit TEXT NOT NULL DEFAULT ''"],
    ),
    # v5 rebuilds the table rather than `ALTER TABLE ... DROP COLUMN`: the
    # drop refuses when an index names the column and needs SQLite 3.35.5,
    # and this step is mandatory — a refusal would be a boot failure over a
    # column the code no longer reads.  `key_hash` stays UNIQUE, so the table
    # keeps the one index it had; any other index on this store is gone after
    # the rebuild, and none exists.
    (
        5,
        "drop api_keys.allowed_shims",
        [
            "DROP TABLE IF EXISTS api_keys_v5",
            """CREATE TABLE api_keys_v5 (
                id          TEXT PRIMARY KEY,
                key_hash    TEXT NOT NULL UNIQUE,
                label       TEXT NOT NULL DEFAULT '',
                created     TEXT NOT NULL,
                rotated     TEXT,
                last_used   TEXT,
                usage_bucket TEXT,
                allowed_models TEXT NOT NULL DEFAULT '["*"]',
                rate_limit  TEXT NOT NULL DEFAULT ''
            )""",
            f"INSERT INTO api_keys_v5 ({_REBUILD_COLUMNS}) "
            f"SELECT {_REBUILD_COLUMNS} FROM api_keys",
            "DROP TABLE api_keys",
            "ALTER TABLE api_keys_v5 RENAME TO api_keys",
        ],
    ),
]

#: ``VERSIONS`` statements are ``ALTER``/``CREATE``/``INSERT`` on this store's
#: own table only: the runner inspects each one for the column it adds.


def _quota(raw: str | None) -> str:
    """A stored quota spec with its unreadable parts dropped.

    The admin API validates before it stores; this guard is for a record the
    column's earlier integer form wrote, or one edited by hand — a limit that
    cannot be parsed is no limit, never a request-time error.  A dropped part
    is logged: it is the one change to a limit that would otherwise be silent.
    """
    from .._vendor.ratelimit import parse_quota

    kept: list[str] = []
    for part in str(raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            parsed = parse_quota(part)
        except ValueError:
            logger.warning("Dropping unreadable rate limit %r from a key record", part)
            continue
        if parsed["limit"] < 1:
            logger.warning("Dropping a zero rate limit %r from a key record", part)
            continue
        kept.append(part)
    return ", ".join(kept)


def _model_names(raw: str | None) -> frozenset[str]:
    """A stored model allowlist, with "nothing readable" meaning no model.

    Unlike the shim list, this is an authorization control: a column that
    cannot be read must not widen a key to every model, so it denies instead.
    An explicit ``[]`` says the same thing — there is a stored state for "this
    key may call no model", and it is the one a damaged record lands in.
    """
    try:
        names = json.loads(raw or "")
    except (json.JSONDecodeError, TypeError):
        logger.warning("Key allowlist is unreadable; the key may call no model")
        return frozenset()
    if not isinstance(names, list):
        logger.warning("Key allowlist is not a list; the key may call no model")
        return frozenset()
    return frozenset(str(n) for n in names if str(n).strip())


@dataclass(frozen=True)
class KeyContext:
    """Per-request auth context attached via ContextVar after validation."""

    label: str
    #: Models this key may call; ``{"*"}`` is every model the gateway serves.
    allowed_models: frozenset[str] = frozenset({"*"})
    #: This key's own request quota, in the settings fields' ``N/unit`` form
    #: (``"60/m"`` or ``"30/m, 500/h"``); empty means no per-key limit.
    rate_limit: str = ""
    key_hash: str = ""
    # None means "not attributed to a credential" (internal token, anonymous).
    usage_bucket: str | None = None
    #: True only for the gateway's own startup token.  A key's ``label`` is an
    #: operator-chosen display string, so it must not grant internal powers.
    internal: bool = False


def _hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode()).hexdigest()


def _generate_key() -> str:
    return f"rsk-{secrets.token_hex(24)}"


def _generate_id() -> str:
    return uuid.uuid4().hex[:8]


# The admin panel's own token authenticates its test traffic.  That traffic
# is real usage the dashboard counts, so it is attributed like any credential
# — through a bucket of its own.  The value is deliberately not a uuid5 hex,
# which no credential bucket can ever collide with.  It is the same subject the
# usage report classes as "internal", so it is named there and imported here:
# the writer and the reader of those rows cannot drift apart.
INTERNAL_USAGE_BUCKET = INTERNAL_SUBJECT
# ``INTERNAL_LABEL`` is imported above and exported from this module too: this
# is where the gateway's key vocabulary lives, so its readers (the auth
# middleware, the admin routes) need one import, not two.


# Fixed namespace for the deterministic per-credential usage bucket.  The
# bucket derives from the key hash, so the same upstream key imported into a
# fresh database lands in the same bucket.
_KEY_ID_NAMESPACE = uuid.UUID("8b9c1a2e-5d3f-4a6b-9c0d-1e2f3a4b5c6d")


def key_bucket(key_hash: str) -> str:
    """Derive the stable per-credential usage bucket id from a key hash.

    The bucket identifies the credential (the secret value), not the
    ``api_keys`` row: rotating a key yields a new secret and therefore a new
    bucket.  It is computed once at key creation and stored on the row, so
    the request log can attribute usage without keeping the secret around.

    The full ``uuid5`` hex is used, not a prefix: the bucket is a grouping
    key for ``request_log``, never a display value, so shortening it would
    only buy a silent failure mode (two secrets colliding on one bucket and
    their usage merging).

    Args:
        key_hash: SHA-256 hex digest of the raw API key.

    Returns:
        A 32-character hex bucket id.
    """
    return uuid.uuid5(_KEY_ID_NAMESPACE, key_hash).hex


class KeyStore:
    """Async SQLite-backed API key store with in-memory validation cache.

    Use the async :meth:`create` classmethod to construct instances::

        ks = await KeyStore.create("/var/data/keys.db")

    ``validate()`` and ``has_keys()`` remain synchronous (pure cache
    lookups) so they can be called from the hot auth path without await.
    """

    def __init__(self) -> None:
        self._conn: aiosqlite.Connection = None  # type: ignore[assignment]  # ty: ignore[invalid-assignment]
        self._db_path: Path = Path()
        self._cache: dict[str, tuple[str, KeyContext]] = {}
        self._last_touch: dict[str, float] = {}
        # The registry that brought this store up to the current schema, kept so
        # that what the open did — per step, with its result — is readable
        # afterwards instead of only logged.
        self.maintenance: Registry | None = None

    @classmethod
    async def create(cls, db_path: str | Path) -> KeyStore:
        """Async factory: create a KeyStore with an open connection.

        The table is created with the columns a store started with, and the
        versioned migrations that follow are steps in this store's own registry
        (:mod:`~llm_rosetta_gateway.keystore.maintenance`):

        - ``api_keys.last_used`` and ``api_keys.usage_bucket`` are added by
          migrations rather than by the ``CREATE TABLE``, so a fresh store and a
          store from any earlier release arrive at the same schema by the same
          route, and the ledger records which versions a given file has;
        - the bucket backfill is a step of its own rather than a tail on the DDL
          helper it used to hide in, so it reports what it repaired;
        - a ``keys.db`` written before there was a ledger is adopted — the
          columns it already has say which versions it already has — and that
          inference is one named step instead of a tacit ``PRAGMA`` check.

        A failing step still raises out of here: this registry is
        ``Policy.MANDATORY``, because a store whose schema is not what this code
        expects is one the gateway must not serve from.
        """
        instance = cls()
        instance._db_path = Path(db_path)
        instance._db_path.parent.mkdir(parents=True, exist_ok=True)
        instance._conn = await aiosqlite.connect(str(instance._db_path))
        try:
            await instance._conn.execute("PRAGMA journal_mode=WAL")
            await instance._conn.execute("PRAGMA synchronous=NORMAL")
            await instance._conn.execute(
                """CREATE TABLE IF NOT EXISTS api_keys (
                    id          TEXT PRIMARY KEY,
                    key_hash    TEXT NOT NULL UNIQUE,
                    label       TEXT NOT NULL DEFAULT '',
                    created     TEXT NOT NULL,
                    rotated     TEXT
                )"""
            )
            await instance._conn.commit()
            instance.maintenance = build_registry()
            await instance.maintenance.run(StepContext(keystore=instance))
            await instance._refresh_cache()
        except BaseException:
            # A failed open (a MANDATORY migration raising) must not leave its
            # connection and worker thread behind.  Closed, not committed.
            await instance._conn.close()
            raise
        return instance

    async def _refresh_cache(self) -> None:
        """Rebuild the in-memory hash → (id, KeyContext) lookup."""
        cursor = await self._conn.execute(
            "SELECT id, key_hash, label, allowed_models, rate_limit, "
            "usage_bucket FROM api_keys"
        )
        rows = await cursor.fetchall()
        cache: dict[str, tuple[str, KeyContext]] = {}
        for (
            row_id,
            key_hash,
            label,
            models_json,
            rate_limit,
            bucket,
        ) in rows:
            cache[key_hash] = (
                row_id,
                KeyContext(
                    label=label,
                    allowed_models=_model_names(models_json),
                    rate_limit=_quota(rate_limit),
                    usage_bucket=bucket or key_bucket(key_hash),
                ),
            )
        self._cache = cache

    def validate(self, raw_key: str) -> tuple[str, KeyContext] | None:
        """Validate a raw API key and return ``(key_id, context)``, or None.

        Synchronous — uses the in-memory cache only.
        """
        return self._cache.get(_hash_key(raw_key))

    def touch(self, key_id: str, interval: float = 300.0) -> None:
        """Record a last-used timestamp, throttled to one write per *interval* seconds.

        Remains synchronous — schedules the async write as a fire-and-forget
        task so it can be called from the sync auth-hook hot path without await.
        """
        now = time.monotonic()
        if now - self._last_touch.get(key_id, 0) < interval:
            return
        self._last_touch[key_id] = now

        import asyncio

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        loop.create_task(self._touch_write(key_id))

    async def _touch_write(self, key_id: str) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        try:
            await self._conn.execute(
                "UPDATE api_keys SET last_used = ? WHERE id = ?", (ts, key_id)
            )
            await self._conn.commit()
        except Exception as exc:
            logger.debug("touch write failed for key %s: %s", key_id, exc)

    async def backfill_last_used(self, request_log_db_path: str | Path) -> int:
        """Backfill last_used from request log for keys that have no value yet."""
        import sqlite3 as _sqlite3

        try:
            log_conn = _sqlite3.connect(str(request_log_db_path))
        except Exception:
            return 0
        # A clear hides a range before the rows are deleted; reading through
        # the hidden window would stamp a key with a request the operator has
        # already removed.  The ranges live in the same database and this
        # connection is read-only, so the clause is built here.
        try:
            hidden_rows = log_conn.execute(
                "SELECT start_ts, end_ts FROM hidden_ranges "
                "WHERE table_name = 'request_log'"
            ).fetchall()
        except _sqlite3.OperationalError:
            hidden_rows = []
        hidden = ""
        hidden_params: list[str] = []
        if hidden_rows:
            hidden = (
                " AND NOT ("
                + " OR ".join("(timestamp >= ? AND timestamp < ?)" for _ in hidden_rows)
                + ")"
            )
            hidden_params = [bound for pair in hidden_rows for bound in pair]

        updated = 0
        try:
            cursor = await self._conn.execute(
                "SELECT id, label, last_used FROM api_keys"
            )
            rows = await cursor.fetchall()
            for row_id, label, last_used in rows:
                if last_used or not label:
                    continue
                r = log_conn.execute(
                    "SELECT MAX(timestamp) FROM request_log "
                    f"WHERE api_key_label = ?{hidden}",
                    (label, *hidden_params),
                ).fetchone()
                if r and r[0]:
                    await self._conn.execute(
                        "UPDATE api_keys SET last_used = ? WHERE id = ?",
                        (r[0], row_id),
                    )
                    updated += 1
            if updated:
                await self._conn.commit()
        finally:
            log_conn.close()
        return updated

    def has_keys(self) -> bool:
        """Check if any keys exist (synchronous cache check)."""
        return bool(self._cache)

    async def create_key(
        self,
        label: str = "",
        allowed_models: list[str] | None = None,
        rate_limit: str = "",
        manual_key: str | None = None,
    ) -> tuple[str, str]:
        """Create a new API key.

        Returns:
            (id, raw_key) — the raw key is shown once and never stored.
        """
        key_id = _generate_id()
        raw_key = manual_key or _generate_key()
        key_hash = _hash_key(raw_key)
        models = json.dumps(["*"] if allowed_models is None else allowed_models)
        created = datetime.now(timezone.utc).isoformat()
        await self._conn.execute(
            "INSERT INTO api_keys "
            "(id, key_hash, label, allowed_models, rate_limit, "
            "created, usage_bucket) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                key_id,
                key_hash,
                label,
                models,
                _quota(rate_limit),
                created,
                key_bucket(key_hash),
            ),
        )
        await self._conn.commit()
        await self._refresh_cache()
        return key_id, raw_key

    async def list_keys(self) -> list[dict[str, Any]]:
        """List all keys without secrets."""
        cursor = await self._conn.execute(
            "SELECT id, label, allowed_models, rate_limit, created, "
            "rotated, last_used FROM api_keys"
        )
        rows = await cursor.fetchall()
        result = []
        for row in rows:
            (
                row_id,
                label,
                models_json,
                rate_limit,
                created,
                rotated,
                last_used,
            ) = row
            entry: dict[str, Any] = {
                "id": row_id,
                "label": label,
                "allowed_models": sorted(_model_names(models_json)),
                "rate_limit": _quota(rate_limit),
                "created": created,
            }
            if rotated:
                entry["rotated"] = rotated
            if last_used:
                entry["last_used"] = last_used
            result.append(entry)
        return result

    async def label_bucket_map(self) -> dict[str, str]:
        """Map a label to its usage bucket, dropping ambiguous labels.

        Used to attribute log rows written before the bucket column existed.
        A label two live keys share cannot say which of them produced a row,
        so it is dropped rather than guessed at.  Rows labelled with the
        admin panel's own token are attributed to it unless a real key has
        claimed that label.
        """
        seen: dict[str, set[str]] = {}
        for key in await self.usage_keys():
            bucket = key["usage_bucket"]
            label = key["label"]
            if bucket and label:
                seen.setdefault(label, set()).add(bucket)
        mapping = {label: next(iter(b)) for label, b in seen.items() if len(b) == 1}
        if INTERNAL_LABEL not in mapping:
            mapping[INTERNAL_LABEL] = INTERNAL_USAGE_BUCKET
        return mapping

    async def usage_keys(self) -> list[dict[str, Any]]:
        """Return id, label, and usage bucket for every key.

        Server-side only — the bucket is what the request log records, so the
        admin usage route joins on it instead of exposing key hashes.
        """
        cursor = await self._conn.execute(
            "SELECT id, label, usage_bucket FROM api_keys"
        )
        rows = await cursor.fetchall()
        return [
            {"id": row_id, "label": label, "usage_bucket": bucket}
            for row_id, label, bucket in rows
        ]

    async def update(
        self,
        key_id: str,
        label: str | None = None,
        allowed_models: list[str] | None = None,
        rate_limit: str | None = None,
    ) -> bool:
        """Update a key's label, model allowlist or rate limit."""
        parts: list[str] = []
        params: list[Any] = []
        if label is not None:
            parts.append("label = ?")
            params.append(label)
        if allowed_models is not None:
            parts.append("allowed_models = ?")
            params.append(json.dumps(allowed_models))
        if rate_limit is not None:
            parts.append("rate_limit = ?")
            params.append(_quota(rate_limit))
        if not parts:
            return await self._key_exists(key_id)
        params.append(key_id)
        cur = await self._conn.execute(
            f"UPDATE api_keys SET {', '.join(parts)} WHERE id = ?", params
        )
        await self._conn.commit()
        if cur.rowcount == 0:
            return False
        await self._refresh_cache()
        return True

    async def delete(self, key_id: str) -> bool:
        """Delete a key by id.  Returns True if found."""
        cur = await self._conn.execute("DELETE FROM api_keys WHERE id = ?", (key_id,))
        await self._conn.commit()
        if cur.rowcount == 0:
            return False
        await self._refresh_cache()
        return True

    async def rotate(self, key_id: str) -> str | None:
        """Rotate a key: generate new raw key, update hash.  Returns new raw key.

        The credential changes, so the usage bucket is recomputed — a rotated
        key starts a fresh usage bucket.
        """
        row = await self._conn.execute_fetchone(
            "SELECT id FROM api_keys WHERE id = ?", (key_id,)
        )
        if not row:
            return None
        new_key = _generate_key()
        new_hash = _hash_key(new_key)
        rotated = datetime.now(timezone.utc).isoformat()
        await self._conn.execute(
            "UPDATE api_keys SET key_hash = ?, rotated = ?, usage_bucket = ? "
            "WHERE id = ?",
            (new_hash, rotated, key_bucket(new_hash), key_id),
        )
        await self._conn.commit()
        await self._refresh_cache()
        return new_key

    async def import_from_config(self, config_keys: list[dict[str, str]]) -> int:
        """Import plaintext keys from config into SQLite (idempotent)."""
        imported = 0
        for entry in config_keys:
            raw_key = entry.get("key", "")
            if not raw_key:
                continue
            key_hash = _hash_key(raw_key)
            await self._conn.execute(
                "INSERT OR IGNORE INTO api_keys "
                "(id, key_hash, label, created, usage_bucket) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    entry.get("id", _generate_id()),
                    key_hash,
                    entry.get("label", ""),
                    entry.get("created", ""),
                    key_bucket(key_hash),
                ),
            )
            cursor = await self._conn.execute("SELECT changes()")
            row = await cursor.fetchone()
            if row and row[0]:
                imported += 1
        if imported:
            await self._conn.commit()
            await self._refresh_cache()
        return imported

    async def close(self) -> None:
        """Close the database connection."""
        if self._conn is not None:
            try:
                await self._conn.close()
            except Exception:
                pass

    async def _key_exists(self, key_id: str) -> bool:
        row = await self._conn.execute_fetchone(
            "SELECT 1 FROM api_keys WHERE id = ?", (key_id,)
        )
        return row is not None
