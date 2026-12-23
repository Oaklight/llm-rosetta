"""Tests for the observability PersistenceManager (standalone, no gateway)."""

import pytest

from llm_rosetta_gateway.observability import PersistenceManager, RequestLogEntry


@pytest.fixture
async def pm(tmp_path):
    """Create a PersistenceManager using a temp directory."""
    return await PersistenceManager.create(str(tmp_path), success_max=100)


class TestPersistenceManager:
    @pytest.mark.asyncio
    async def test_insert_and_query(self, pm):
        entry = RequestLogEntry.create(
            model="gpt-4o",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=False,
            status_code=200,
            duration_ms=50.0,
        )
        await pm.insert_log_entries([entry.to_dict()])
        entries, total = await pm.query_log_entries(limit=10)
        assert total == 1
        assert entries[0]["model"] == "gpt-4o"

    @pytest.mark.asyncio
    async def test_metrics_save_load(self, pm):
        data = {"total_requests": 42, "total_errors": 3}
        await pm.save_metrics(data)
        loaded = await pm.load_metrics()
        assert loaded == data

    @pytest.mark.asyncio
    async def test_count_methods(self, pm):
        for sc in [200, 200, 500]:
            entry = RequestLogEntry.create(
                model="gpt-4o",
                source_provider="openai_chat",
                target_provider="anthropic",
                is_stream=False,
                status_code=sc,
                duration_ms=10.0,
            )
            await pm.insert_log_entries([entry.to_dict()])
        assert await pm.count_log_entries() == 3
        assert await pm.count_success_entries() == 2
        assert await pm.count_error_entries() == 1

    @pytest.mark.asyncio
    async def test_activity_by_model(self, pm):
        for stamp, model in (
            ("2026-11-02T10:00:00+00:00", "old"),
            ("2026-11-02T12:00:00+00:00", "fresh"),
            ("2026-11-02T11:00:00+00:00", "fresh"),
        ):
            await pm.insert_log_entries(
                [
                    {
                        "id": stamp + model,
                        "timestamp": stamp,
                        "model": model,
                        "source_provider": "openai_chat",
                        "target_provider": "anthropic",
                        "is_stream": False,
                        "status_code": 200,
                        "duration_ms": 1.0,
                    }
                ]
            )

        activity = await pm.log_activity_by_model("2026-11-02T00:00:00+00:00")

        assert activity["fresh"]["requests"] == 2
        assert activity["fresh"]["last_seen"] == "2026-11-02T12:00:00+00:00"
        assert activity["old"]["requests"] == 1

    @pytest.mark.asyncio
    async def test_clear_log(self, pm):
        entry = RequestLogEntry.create(
            model="gpt-4o",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=False,
            status_code=200,
            duration_ms=10.0,
        )
        await pm.insert_log_entries([entry.to_dict()])
        assert await pm.count_log_entries() == 1
        await pm.clear_log()
        assert await pm.count_log_entries() == 0

    @pytest.mark.asyncio
    async def test_db_file_sizes(self, pm):
        sizes = pm.db_file_sizes()
        assert "db_bytes" in sizes
        assert sizes["db_bytes"] >= 0

    @pytest.mark.asyncio
    async def test_close(self, pm):
        await pm.close()
        # Should not raise on double close
        await pm.close()


class TestPersistenceRetention:
    @pytest.mark.asyncio
    async def test_prune_success(self, tmp_path):
        pm = await PersistenceManager.create(str(tmp_path), success_max=5)
        for i in range(10):
            entry = RequestLogEntry.create(
                model=f"model-{i}",
                source_provider="openai_chat",
                target_provider="anthropic",
                is_stream=False,
                status_code=200,
                duration_ms=10.0,
            )
            await pm.insert_log_entries([entry.to_dict()])
        # After pruning, should have at most success_max
        assert await pm.count_success_entries() <= 5

    @pytest.mark.asyncio
    async def test_errors_not_pruned_by_count(self, tmp_path):
        pm = await PersistenceManager.create(str(tmp_path), success_max=5)
        # Add errors
        for i in range(10):
            entry = RequestLogEntry.create(
                model=f"err-{i}",
                source_provider="openai_chat",
                target_provider="anthropic",
                is_stream=False,
                status_code=500,
                duration_ms=10.0,
            )
            await pm.insert_log_entries([entry.to_dict()])
        assert await pm.count_error_entries() == 10


class TestSchemaVersioning:
    async def test_new_db_has_latest_version(self, tmp_path):
        pm = await PersistenceManager.create(str(tmp_path))
        version = await pm.schema_version()
        # Read off the table rather than restating the number, so adding a
        # migration does not need this test edited.
        assert version == PersistenceManager._MIGRATIONS[-1][0]

    async def test_schema_version_table_exists(self, pm):
        row = await pm._conn.execute_fetchone(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_version'"
        )
        assert row is not None

    async def test_migration_history_recorded(self, pm):
        cursor = await pm._conn.execute(
            "SELECT version, applied_at FROM schema_version ORDER BY version"
        )
        rows = await cursor.fetchall()
        assert [r[0] for r in rows] == [
            v for v, _d, _s in PersistenceManager._MIGRATIONS
        ]
        # applied_at should be ISO timestamps
        assert "T" in rows[0][1]

    async def test_error_dumps_indexes_exist(self, pm):
        cursor = await pm._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' "
            "AND tbl_name='error_dumps'"
        )
        indexes = {r[0] for r in await cursor.fetchall()}
        assert "idx_ed_model" in indexes
        assert "idx_ed_error_phase" in indexes

    async def test_error_dumps_has_tool_name_collisions_column(self, pm):
        """Migration v3 adds the tool-name collision column."""
        cursor = await pm._conn.execute("PRAGMA table_info(error_dumps)")
        columns = {r[1] for r in await cursor.fetchall()}
        assert "tool_name_collisions" in columns

    async def test_request_log_has_api_key_bucket_column(self, pm):
        """Migration v4 adds the per-key usage attribution column."""
        cursor = await pm._conn.execute("PRAGMA table_info(request_log)")
        columns = {r[1] for r in await cursor.fetchall()}
        assert "api_key_bucket" in columns

    async def test_request_log_has_user_agent_column(self, pm):
        """Migration v11 adds the client's User-Agent, for the routing panel."""
        cursor = await pm._conn.execute("PRAGMA table_info(request_log)")
        columns = {r[1] for r in await cursor.fetchall()}
        assert "user_agent" in columns

    @pytest.mark.asyncio
    async def test_user_agent_round_trips(self, pm):
        entry = RequestLogEntry.create(
            model="gpt-4o",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=False,
            status_code=200,
            duration_ms=50.0,
            user_agent="claude-cli/1.2.3 (external, cli)",
        )
        await pm.insert_log_entries([entry.to_dict()])
        entries, _total = await pm.query_log_entries(limit=10)
        assert entries[0]["user_agent"] == "claude-cli/1.2.3 (external, cli)"

    async def test_request_log_has_conversation_id_column(self, pm):
        """Migration v12 adds the id the routing page groups by."""
        cursor = await pm._conn.execute("PRAGMA table_info(request_log)")
        columns = {r[1] for r in await cursor.fetchall()}
        assert "conversation_id" in columns

    async def test_conversation_id_round_trips(self, pm):
        conversation = "0123456789abcdef0123456789abcdef"
        entry = RequestLogEntry.create(
            model="gpt-4o",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=False,
            status_code=200,
            duration_ms=50.0,
            conversation_id=conversation,
        )
        await pm.insert_log_entries([entry.to_dict()])
        entries, _total = await pm.query_log_entries(limit=10)
        assert entries[0]["conversation_id"] == conversation

    async def test_request_log_has_upstream_model_column(self, pm):
        """Migration v13 adds the lane a row was served by (#1430)."""
        cursor = await pm._conn.execute("PRAGMA table_info(request_log)")
        columns = {r[1] for r in await cursor.fetchall()}
        assert "upstream_model" in columns

    async def test_upstream_model_round_trips(self, pm):
        entry = RequestLogEntry.create(
            model="gpt-4o",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=False,
            status_code=200,
            duration_ms=50.0,
            upstream_model="gpt-4o-eco",
        )
        await pm.insert_log_entries([entry.to_dict()])
        entries, _total = await pm.query_log_entries(limit=10)
        assert entries[0]["upstream_model"] == "gpt-4o-eco"

    async def test_a_lane_without_an_alias_omits_the_key(self, pm):
        entry = RequestLogEntry.create(
            model="gpt-4o",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=False,
            status_code=200,
            duration_ms=50.0,
        )
        await pm.insert_log_entries([entry.to_dict()])
        entries, _total = await pm.query_log_entries(limit=10)
        assert entries[0].get("upstream_model") is None

    async def test_a_row_without_a_conversation_omits_the_key(self, pm):
        """A NULL column reads as absent, so a reader can tell it was not measured."""
        entry = RequestLogEntry.create(
            model="gpt-4o",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=False,
            status_code=200,
            duration_ms=50.0,
        )
        await pm.insert_log_entries([entry.to_dict()])
        entries, _total = await pm.query_log_entries(limit=10)
        assert entries[0].get("conversation_id") is None

    async def test_the_origin_columns_round_trip_and_stay_apart_from_client_ip(
        self, pm
    ):
        """Migration v17: the peer and the raw chain are kept beside the resolved client."""
        entry = RequestLogEntry.create(
            model="gpt-4o",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=False,
            status_code=200,
            duration_ms=50.0,
            client_ip="198.51.100.7",
            peer_ip="172.29.0.1",
            forwarded_for="198.51.100.7, 127.0.0.1",
        )
        await pm.insert_log_entries([entry.to_dict()])
        entries, _total = await pm.query_log_entries(limit=10)
        assert entries[0]["client_ip"] == "198.51.100.7"
        assert entries[0]["peer_ip"] == "172.29.0.1"
        assert entries[0]["forwarded_for"] == "198.51.100.7, 127.0.0.1"

    async def test_a_row_without_the_origin_columns_omits_the_keys(self, pm):
        entry = RequestLogEntry.create(
            model="gpt-4o",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=False,
            status_code=200,
            duration_ms=50.0,
        )
        await pm.insert_log_entries([entry.to_dict()])
        entries, _total = await pm.query_log_entries(limit=10)
        assert "peer_ip" not in entries[0]
        assert "forwarded_for" not in entries[0]

    async def test_a_store_from_before_the_origin_columns_migrates_and_keeps_its_rows(
        self, tmp_path
    ):
        """The production database gains both columns at startup, rows intact."""
        pm = await PersistenceManager.create(str(tmp_path))
        entry = RequestLogEntry.create(
            model="gpt-4o",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=False,
            status_code=200,
            duration_ms=50.0,
            client_ip="172.29.0.1",
        )
        await pm.insert_log_entries([entry.to_dict()])
        await pm._conn.execute("ALTER TABLE request_log DROP COLUMN peer_ip")
        await pm._conn.execute("ALTER TABLE request_log DROP COLUMN forwarded_for")
        # A store from before either pending step: the runner applies every
        # version above the highest recorded one, so both records go.
        await pm._conn.execute("DELETE FROM schema_version WHERE version >= 17")
        await pm._conn.commit()
        await pm.close()

        reopened = await PersistenceManager.create(str(tmp_path))
        try:
            cursor = await reopened._conn.execute("PRAGMA table_info(request_log)")
            columns = {r[1] for r in await cursor.fetchall()}
            assert {"peer_ip", "forwarded_for"} <= columns
            entries, _total = await reopened.query_log_entries(limit=10)
            assert entries[0]["client_ip"] == "172.29.0.1"
            assert "peer_ip" not in entries[0]
        finally:
            await reopened.close()

    async def test_a_store_from_before_the_column_migrates_and_keeps_its_rows(
        self, tmp_path
    ):
        """A gateway on an older database gains the column without losing rows."""
        pm = await PersistenceManager.create(str(tmp_path))
        entry = RequestLogEntry.create(
            model="gpt-4o",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=False,
            status_code=200,
            duration_ms=50.0,
        )
        await pm.insert_log_entries([entry.to_dict()])
        # Rewind the store to the release before the column: drop it and the
        # migration record, keeping the row a user's database would hold.
        await pm._conn.execute("ALTER TABLE request_log DROP COLUMN conversation_id")
        await pm._conn.execute("ALTER TABLE request_log DROP COLUMN upstream_model")
        await pm._conn.execute("DELETE FROM schema_version WHERE version >= 12")
        await pm._conn.commit()
        await pm.close()

        reopened = await PersistenceManager.create(str(tmp_path))
        assert await reopened.schema_version() == PersistenceManager._MIGRATIONS[-1][0]
        entries, _total = await reopened.query_log_entries(limit=10)
        assert [e["id"] for e in entries] == [entry.id]
        # The historical row is readable and carries no invented id.
        assert entries[0].get("conversation_id") is None
        # A row written after the upgrade carries one.
        fresh = RequestLogEntry.create(
            model="gpt-4o",
            source_provider="openai_chat",
            target_provider="anthropic",
            is_stream=False,
            status_code=200,
            duration_ms=50.0,
            conversation_id="f" * 32,
        )
        await reopened.insert_log_entries([fresh.to_dict()])
        entries, _total = await reopened.query_log_entries(limit=10)
        assert entries[0]["conversation_id"] == "f" * 32
        await reopened.close()

    async def test_foreign_keys_enabled(self, pm):
        row = await pm._conn.execute_fetchone("PRAGMA foreign_keys")
        assert row[0] == 1

    async def test_error_dumps_fk_on_new_db(self, tmp_path):
        """New databases should have FK constraint on error_dumps.request_log_id."""
        pm = await PersistenceManager.create(str(tmp_path))
        cursor = await pm._conn.execute("PRAGMA foreign_key_list(error_dumps)")
        fks = await cursor.fetchall()
        assert len(fks) >= 1
        # FK should reference request_log(id)
        fk = fks[0]
        assert fk[2] == "request_log"  # table
        assert fk[3] == "request_log_id"  # from
        assert fk[4] == "id"  # to

    async def test_idempotent_migrations(self, tmp_path):
        """Running migrations twice should not fail."""
        pm = await PersistenceManager.create(str(tmp_path))
        v1 = await pm.schema_version()
        await pm.close()
        # Re-open — migrations should detect already-applied and skip
        pm2 = await PersistenceManager.create(str(tmp_path))
        v2 = await pm2.schema_version()
        assert v1 == v2

    async def test_bootstrap_detects_old_style_migration(self, tmp_path):
        """Databases that had _migrate_add_columns should get v1 auto-detected."""
        from llm_rosetta_gateway._vendor import aiosqlite

        db_path = tmp_path / "gateway.db"
        # Simulate old database: create tables manually without schema_version data
        conn = await aiosqlite.connect(str(db_path))
        await conn.executescript("""
            CREATE TABLE request_log (
                id TEXT PRIMARY KEY, timestamp TEXT NOT NULL,
                model TEXT NOT NULL, source_provider TEXT NOT NULL,
                target_provider TEXT NOT NULL, is_stream INTEGER NOT NULL,
                status_code INTEGER NOT NULL, duration_ms REAL NOT NULL,
                error_detail TEXT, api_key_label TEXT,
                target_provider_name TEXT, client_ip TEXT,
                profile TEXT, input_tokens INTEGER,
                output_tokens INTEGER, total_tokens INTEGER,
                cache_read_tokens INTEGER, cache_creation_tokens INTEGER,
                reasoning_tokens INTEGER
            );
            CREATE TABLE metrics (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE dump_bodies (
                hash TEXT PRIMARY KEY, data BLOB NOT NULL,
                orig_bytes INTEGER NOT NULL, created TEXT NOT NULL
            );
            CREATE TABLE error_dumps (
                id TEXT PRIMARY KEY, request_log_id TEXT,
                timestamp TEXT NOT NULL, model TEXT,
                source_provider TEXT, target_provider TEXT,
                provider_name TEXT, status_code INTEGER,
                error_phase TEXT, body_hash TEXT,
                response_text TEXT, upstream_url TEXT,
                converted_body_hash TEXT
            );
            CREATE TABLE ops_log (
                id TEXT PRIMARY KEY, timestamp TEXT NOT NULL,
                event_type TEXT NOT NULL, severity TEXT NOT NULL,
                message TEXT NOT NULL, details TEXT, source TEXT
            );
        """)
        await conn.close()

        # Now open with PersistenceManager — should bootstrap v1 and apply
        # every migration after it.
        pm = await PersistenceManager.create(str(tmp_path))
        assert await pm.schema_version() == PersistenceManager._MIGRATIONS[-1][0]


class TestWALCheckpoint:
    async def test_wal_size_initially_zero_or_small(self, pm):
        assert pm.wal_size() >= 0

    async def test_wal_checkpoint_returns_status(self, pm):
        result = await pm.wal_checkpoint()
        assert result["ok"] is True
        assert "wal_before" in result
        assert "wal_after" in result

    async def test_wal_checkpoint_after_inserts(self, pm):
        for i in range(10):
            entry = RequestLogEntry.create(
                model=f"m-{i}",
                source_provider="openai_chat",
                target_provider="anthropic",
                is_stream=False,
                status_code=200,
                duration_ms=10.0,
            )
            await pm.insert_log_entries([entry.to_dict()])
        result = await pm.wal_checkpoint()
        assert result["ok"] is True

    async def test_start_stop_wal_task(self, pm):
        pm.start_wal_task()
        assert pm._wal_task is not None
        assert not pm._wal_task.done()
        await pm.stop_wal_task()
        assert pm._wal_task is None

    async def test_close_stops_wal_task(self, tmp_path):
        pm = await PersistenceManager.create(str(tmp_path))
        pm.start_wal_task()
        assert pm._wal_task is not None
        await pm.close()
        assert pm._wal_task is None


def _downgrade(tmp_path, to_version):
    """Make a closed store look like it was last migrated at *to_version*."""
    import sqlite3

    conn = sqlite3.connect(str(tmp_path / "gateway.db"))
    conn.execute("DELETE FROM schema_version WHERE version > ?", (to_version,))
    conn.commit()
    conn.close()


def _version(path):
    import sqlite3

    conn = sqlite3.connect(str(path))
    try:
        return conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
    finally:
        conn.close()


class TestStartupBackupPolicy:
    async def test_current_store_restart_does_no_backup_or_scan(
        self, tmp_path, monkeypatch
    ):
        pm = await PersistenceManager.create(str(tmp_path))
        await pm.close()

        def boom(*_a, **_k):
            raise AssertionError("a current store must not be copied or scanned")

        monkeypatch.setattr(PersistenceManager, "_sync_backup", boom)
        monkeypatch.setattr(PersistenceManager, "_sync_snapshot", boom)
        pm2 = await PersistenceManager.create(str(tmp_path))
        await pm2.close()
        assert not (tmp_path / "backups").exists()

    async def test_fresh_store_has_no_backup(self, tmp_path):
        pm = await PersistenceManager.create(str(tmp_path))
        assert not (tmp_path / "backups").exists()
        await pm.close()

    async def test_migration_is_backed_up_before_it_writes(self, tmp_path):
        pm = await PersistenceManager.create(str(tmp_path))
        await pm.close()
        _downgrade(tmp_path, 3)
        pm2 = await PersistenceManager.create(str(tmp_path))
        await pm2.close()
        backups = list((tmp_path / "backups").glob("premigrate-v3-*.db"))
        assert len(backups) == 1
        assert _version(backups[0]) == 3  # the copy predates the migration
        assert _version(tmp_path / "gateway.db") == (
            PersistenceManager.expected_schema_version()
        )

    async def test_failed_backup_blocks_the_migration(self, tmp_path, monkeypatch):
        pm = await PersistenceManager.create(str(tmp_path))
        await pm.close()
        _downgrade(tmp_path, 3)

        def fail(self, dest):
            dest.write_bytes(b"partial")
            raise OSError("disk full")

        monkeypatch.setattr(PersistenceManager, "_sync_backup", fail)
        with pytest.raises(OSError, match="disk full"):
            await PersistenceManager.create(str(tmp_path))
        assert _version(tmp_path / "gateway.db") == 3
        names = [p.name for p in (tmp_path / "backups").iterdir()]
        assert names == []  # no partial file is left looking like a backup

    async def test_failed_backup_keeps_earlier_backups(self, tmp_path, monkeypatch):
        pm = await PersistenceManager.create(str(tmp_path))
        await pm.close()
        _downgrade(tmp_path, 3)
        pm = await PersistenceManager.create(str(tmp_path))
        await pm.close()
        before = sorted((tmp_path / "backups").iterdir())
        _downgrade(tmp_path, 3)
        monkeypatch.setattr(
            PersistenceManager,
            "_sync_backup",
            lambda self, dest: (_ for _ in ()).throw(OSError("nope")),
        )
        with pytest.raises(OSError):
            await PersistenceManager.create(str(tmp_path))
        assert sorted((tmp_path / "backups").iterdir()) == before

    async def test_missing_version_table_is_legacy(self, tmp_path):
        import sqlite3

        pm = await PersistenceManager.create(str(tmp_path))
        await pm.close()
        conn = sqlite3.connect(str(tmp_path / "gateway.db"))
        conn.execute("DROP TABLE schema_version")
        conn.commit()
        conn.close()
        pm2 = await PersistenceManager.create(str(tmp_path))
        await pm2.close()
        assert len(list((tmp_path / "backups").glob("premigrate-v0-*.db"))) == 1

    async def test_backup_false_skips_the_copy(self, tmp_path):
        pm = await PersistenceManager.create(str(tmp_path))
        await pm.close()
        _downgrade(tmp_path, 3)
        pm2 = await PersistenceManager.create(str(tmp_path), backup=False)
        await pm2.close()
        assert not (tmp_path / "backups").exists()

    async def test_unreadable_store_is_refused_untouched(self, tmp_path):
        db = tmp_path / "gateway.db"
        db.write_bytes(b"this is not a sqlite database" * 100)
        before = db.read_bytes()
        with pytest.raises(RuntimeError, match="cannot read"):
            await PersistenceManager.create(str(tmp_path))
        assert db.read_bytes() == before
        assert not (tmp_path / "backups").exists()

    async def test_legacy_files_on_existing_store_are_backed_up(self, tmp_path):
        pm = await PersistenceManager.create(str(tmp_path))
        await pm.close()
        (tmp_path / "metrics.json").write_text("{}")
        pm2 = await PersistenceManager.create(str(tmp_path))
        await pm2.close()
        assert len(list((tmp_path / "backups").glob("premigrate-*.db"))) == 1


class TestInspectStore:
    def _inspect(self, tmp_path):
        from llm_rosetta_gateway.observability.persistence.store_state import (
            inspect_store,
        )

        return inspect_store(
            tmp_path / "gateway.db", PersistenceManager.expected_schema_version()
        )

    async def test_states(self, tmp_path):
        from llm_rosetta_gateway.observability.persistence.store_state import (
            StoreState,
        )

        assert self._inspect(tmp_path).state is StoreState.FRESH
        (tmp_path / "gateway.db").write_bytes(b"")
        assert self._inspect(tmp_path).state is StoreState.FRESH
        (tmp_path / "gateway.db").unlink()
        pm = await PersistenceManager.create(str(tmp_path))
        await pm.close()
        assert self._inspect(tmp_path).state is StoreState.CURRENT
        _downgrade(tmp_path, 3)
        found = self._inspect(tmp_path)
        assert (found.state, found.version) == (StoreState.LEGACY, 3)
        _downgrade(tmp_path, 0)
        assert self._inspect(tmp_path).state is StoreState.LEGACY
        import sqlite3

        conn = sqlite3.connect(str(tmp_path / "gateway.db"))
        conn.execute("INSERT INTO schema_version VALUES (999, 'x')")
        conn.commit()
        conn.close()
        assert self._inspect(tmp_path).state is StoreState.NEWER

    def test_wal_only_version_is_read_without_writing(self, tmp_path):
        import sqlite3

        from llm_rosetta_gateway.observability.persistence.store_state import (
            StoreState,
        )

        db = tmp_path / "gateway.db"
        writer = sqlite3.connect(str(db))
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE request_log (id TEXT)")
        writer.execute("CREATE TABLE schema_version (version INTEGER, applied_at TEXT)")
        writer.execute("INSERT INTO schema_version VALUES (2, 'x')")
        writer.commit()
        wal = tmp_path / "gateway.db-wal"
        assert wal.stat().st_size > 0
        main_before = db.stat().st_size
        wal_before = wal.stat().st_size
        found = self._inspect(tmp_path)
        assert (found.state, found.version) == (StoreState.LEGACY, 2)
        assert db.stat().st_size == main_before
        assert wal.stat().st_size == wal_before
        writer.close()


class TestScheduledBackup:
    async def test_snapshot_is_checked_and_recent_one_skips(self, tmp_path):
        pm = await PersistenceManager.create(str(tmp_path))
        first = await pm.scheduled_backup()
        assert first["status"] == "ok"
        assert first["integrity"] == "ok"
        assert _version(first["path"]) == PersistenceManager.expected_schema_version()
        assert (await pm.scheduled_backup())["status"] == "skipped"
        assert len(list((tmp_path / "backups").glob("gateway-*.db"))) == 1
        await pm.close()

    async def test_unchanged_store_is_not_copied_again(self, tmp_path):
        pm = await PersistenceManager.create(str(tmp_path), backup_interval=1)
        assert (await pm.scheduled_backup())["status"] == "ok"
        import os
        import time

        for p in (tmp_path / "backups").glob("gateway-*.db"):
            old = time.time() - 100
            os.utime(p, (old, old))
        for p in tmp_path.glob("gateway.db*"):
            os.utime(p, (old - 100, old - 100))
        assert (await pm.scheduled_backup())["status"] == "skipped"
        await pm.close()

    async def test_rotation_keeps_newest_copies_only(self, tmp_path):
        pm = await PersistenceManager.create(str(tmp_path))
        for _ in range(5):
            assert (await pm.scheduled_backup(force=True))["status"] == "ok"
        assert len(list((tmp_path / "backups").glob("gateway-*.db"))) == 3
        assert not list((tmp_path / "backups").glob("*.tmp"))
        await pm.close()

    async def test_failed_integrity_keeps_good_backups(self, tmp_path, monkeypatch):
        pm = await PersistenceManager.create(str(tmp_path))
        await pm.scheduled_backup(force=True)
        good = sorted((tmp_path / "backups").iterdir())
        monkeypatch.setattr(
            PersistenceManager, "_sync_snapshot", lambda self, dest: "row 1 corrupt"
        )
        result = await pm.scheduled_backup(force=True)
        assert result["status"] == "failed"
        assert sorted((tmp_path / "backups").iterdir()) == good
        await pm.close()

    async def test_does_not_touch_premigration_backups(self, tmp_path):
        pm = await PersistenceManager.create(str(tmp_path))
        await pm.close()
        _downgrade(tmp_path, 3)
        pm = await PersistenceManager.create(str(tmp_path))
        for _ in range(5):
            await pm.scheduled_backup(force=True)
        assert len(list((tmp_path / "backups").glob("premigrate-*.db"))) == 1
        await pm.close()

    async def test_task_runs_after_delay_and_stops_cleanly(self, tmp_path, monkeypatch):
        import asyncio

        from llm_rosetta_gateway.observability.persistence import backup

        monkeypatch.setattr(backup, "_BACKUP_INITIAL_DELAY", 0.05)
        pm = await PersistenceManager.create(str(tmp_path))
        pm.start_backup_task()
        assert not (tmp_path / "backups").exists()  # nothing at readiness
        for _ in range(100):
            await asyncio.sleep(0.05)
            if list((tmp_path / "backups").glob("gateway-*.db")):
                break
        assert list((tmp_path / "backups").glob("gateway-*.db"))
        await pm.close()
        assert pm._backup_task is None

    async def test_close_cancels_task_before_it_starts(self, tmp_path):
        pm = await PersistenceManager.create(str(tmp_path))
        pm.start_backup_task()
        assert pm._backup_task is not None
        await pm.close()
        assert pm._backup_task is None
        assert not (tmp_path / "backups").exists()

    async def test_interval_zero_disables_the_task(self, tmp_path):
        pm = await PersistenceManager.create(str(tmp_path), backup_interval=0)
        pm.start_backup_task()
        assert pm._backup_task is None
        await pm.close()


class TestBackfillTotalTokens:
    """The backfill and the writer have to apply one rule (review on #1014).

    The old backfill rewrote *any* stored total below input + output + cache,
    which for the OpenAI-shaped standards is the provider's own answer — their
    cached counters sit inside the prompt count.  Every restart then moved
    those rows, and a row's meaning depended on whether a restart had touched
    it.
    """

    @staticmethod
    def _row(row_id, *, target="chat_completions", total=None, inp=40, out=5, **extra):
        entry = RequestLogEntry.create(
            model="m",
            source_provider="chat_completions",
            target_provider=target,
            is_stream=False,
            status_code=200,
            duration_ms=1.0,
            input_tokens=inp,
            output_tokens=out,
            total_tokens=total,
        )
        row = entry.to_dict() | {"id": row_id}
        row.update(extra)
        return row

    @pytest.mark.asyncio
    async def test_a_provider_total_below_the_additive_sum_survives(self, pm):
        """OpenAI reports cached tokens inside the prompt: 50 is the answer."""
        await pm.insert_log_entries(
            [self._row("openai", total=50, inp=40, out=5, cache_read_tokens=20)]
        )

        assert await pm.backfill_total_tokens() == 0

        entries, _ = await pm.query_log_entries(limit=10)
        assert entries[0]["total_tokens"] == 50

    @pytest.mark.asyncio
    async def test_a_derived_anthropic_total_is_corrected(self, pm):
        """Messages reports no total, and its cache tokens are additive."""
        await pm.insert_log_entries(
            [
                self._row(
                    "anthropic", target="messages", total=45, cache_read_tokens=20
                ),
            ]
        )

        assert await pm.backfill_total_tokens() == 1

        entries, _ = await pm.query_log_entries(limit=10)
        assert entries[0]["total_tokens"] == 65

    @pytest.mark.asyncio
    async def test_the_retired_anthropic_spelling_is_not_repaired(self, pm):
        """Only ``llm-rosetta gateway migrate --db`` rewrites the tag, then the repair runs."""
        await pm.insert_log_entries(
            [
                self._row("legacy", target="anthropic", total=45, cache_read_tokens=20),
            ]
        )
        assert await pm.backfill_total_tokens() == 0

    @pytest.mark.asyncio
    async def test_a_missing_total_is_filled(self, pm):
        """A NULL counts as nothing in every view that sums the column."""
        await pm.insert_log_entries([self._row("gap", total=None)])

        assert await pm.backfill_total_tokens() == 1

        entries, _ = await pm.query_log_entries(limit=10)
        assert entries[0]["total_tokens"] == 45

    @pytest.mark.asyncio
    async def test_a_row_with_no_usage_at_all_is_left_alone(self, pm):
        """An error entry has nothing to total; it must not become 0."""
        entry = RequestLogEntry.create(
            model="m",
            source_provider="chat_completions",
            target_provider="chat_completions",
            is_stream=False,
            status_code=502,
            duration_ms=1.0,
        )
        await pm.insert_log_entries([entry.to_dict()])

        assert await pm.backfill_total_tokens() == 0

    @pytest.mark.asyncio
    async def test_second_run_is_a_noop(self, pm):
        await pm.insert_log_entries(
            [
                self._row(
                    "anthropic", target="messages", total=45, cache_read_tokens=20
                ),
                self._row("openai", total=50, cache_read_tokens=20),
                self._row("gap", total=None),
            ]
        )

        first = await pm.backfill_total_tokens()
        after_first = {
            e["id"]: e["total_tokens"]
            for e in (await pm.query_log_entries(limit=10))[0]
        }
        assert await pm.backfill_total_tokens() == 0

        after_second = {
            e["id"]: e["total_tokens"]
            for e in (await pm.query_log_entries(limit=10))[0]
        }
        assert after_first == after_second
        # 1 derived Messages row + 1 blank row; the OpenAI row keeps its own.
        assert first == 2


class TestUsageByModel:
    """The reading that answers "which models moved the tokens".

    The subject cut answers who spent them; the model name is a column of the
    row rather than an attribution, so it is a second read.  It feeds the usage
    CLI's model table, which is why the two must agree about a row's model
    type and about what a window means.
    """

    @staticmethod
    def _row(
        row_id: str,
        model: str,
        total: int,
        *,
        model_type: str | None = None,
        minutes: int = 5,
    ) -> dict:
        from datetime import datetime, timedelta, timezone

        entry = RequestLogEntry.create(
            model=model,
            source_provider="chat_completions",
            target_provider="chat_completions",
            is_stream=False,
            status_code=200,
            duration_ms=1.0,
            input_tokens=total,
            output_tokens=0,
            total_tokens=total,
        )
        row = entry.to_dict() | {"id": row_id}
        row["timestamp"] = (
            datetime.now(timezone.utc) - timedelta(minutes=minutes)
        ).isoformat()
        if model_type is not None:
            row["model_type"] = model_type
        return row

    @pytest.mark.asyncio
    async def test_one_model_keeps_its_types_apart(self, pm):
        """The same name can serve two model types, and each is its own row."""
        await pm.insert_log_entries(
            [
                self._row("chat", "shared-name", 100, model_type="llm"),
                self._row("embed", "shared-name", 300, model_type="embeddings"),
            ]
        )

        groups = (await pm.query_usage_by_model())["groups"]
        by_type = {group["model_type"]: group["windows"]["24h"] for group in groups}
        assert by_type["llm"]["total_tokens"] == 100
        assert by_type["llm"]["request_count"] == 1
        assert by_type["embeddings"]["total_tokens"] == 300

    @pytest.mark.asyncio
    async def test_the_biggest_model_comes_first(self, pm):
        """Ordered by the widest window, so the leader is the month's leader."""
        await pm.insert_log_entries(
            [
                self._row("small", "gpt-5-nano", 10),
                self._row("big", "gpt-5", 900),
            ]
        )

        groups = (await pm.query_usage_by_model())["groups"]
        assert [group["model"] for group in groups] == ["gpt-5", "gpt-5-nano"]

    @pytest.mark.asyncio
    async def test_a_row_predating_the_column_counts_as_chat(self, pm):
        """A row written before ``model_type`` existed has no type to report."""
        await pm.insert_log_entries([self._row("old", "gpt-5", 40)])

        groups = (await pm.query_usage_by_model())["groups"]
        assert groups[0]["model_type"] == "llm"

    @pytest.mark.asyncio
    async def test_the_windows_narrow_with_age(self, pm):
        """A row older than a day is in the week and out of the day."""
        await pm.insert_log_entries(
            [
                self._row("today", "gpt-5", 100, minutes=10),
                self._row("yesterday", "gpt-5", 7, minutes=60 * 30),
            ]
        )

        windows = (await pm.query_usage_by_model())["groups"][0]["windows"]
        assert windows["24h"]["total_tokens"] == 100
        assert windows["7d"]["total_tokens"] == 107


class TestScheduledBackupShutdown:
    async def test_close_interrupts_a_running_snapshot_and_removes_its_file(
        self, tmp_path
    ):
        import asyncio
        import threading

        pm = await PersistenceManager.create(str(tmp_path))
        started = threading.Event()
        real = PersistenceManager._sync_snapshot

        def slow(self, dest):
            started.set()
            while not self._snapshot_stop.wait(0.01):
                pass
            return real(self, dest)  # raises: the stop flag is set

        PersistenceManager._sync_snapshot = slow
        try:
            task = asyncio.create_task(pm.scheduled_backup(force=True))
            while not started.is_set():
                await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            PersistenceManager._sync_snapshot = real
        await pm.close()
        backups = tmp_path / "backups"
        assert not backups.exists() or not list(backups.iterdir())


class TestScheduledBackupRobustness:
    async def test_failed_backup_waits_a_full_poll_before_retrying(
        self, tmp_path, monkeypatch
    ):
        import asyncio

        from llm_rosetta_gateway.observability.persistence import backup

        monkeypatch.setattr(backup, "_BACKUP_INITIAL_DELAY", 0)
        sleeps: list[float] = []
        real_sleep = asyncio.sleep

        async def fake_sleep(delay):
            sleeps.append(delay)
            await real_sleep(0.01 if delay == 0 else 5)

        monkeypatch.setattr(backup.asyncio, "sleep", fake_sleep)
        monkeypatch.setattr(
            PersistenceManager, "_sync_snapshot", lambda self, dest: "corrupt"
        )
        pm = await PersistenceManager.create(str(tmp_path))
        pm.start_backup_task()
        for _ in range(100):
            await real_sleep(0.02)
            if len(sleeps) >= 2:
                break
        await pm.close()
        assert sleeps[1] == backup._BACKUP_POLL_INTERVAL

    async def test_stop_flag_set_before_the_statement_starts_aborts_it(self, tmp_path):
        pm = await PersistenceManager.create(str(tmp_path))
        await pm.scheduled_backup(force=True)  # something to copy
        pm._snapshot_stop.set()  # a shutdown that lands before the statement
        with pytest.raises(Exception, match="interrupted"):
            pm._sync_snapshot(tmp_path / "x.db.tmp")
        await pm.close()

    async def test_orphaned_tmp_copies_are_swept(self, tmp_path):
        import os
        import time

        pm = await PersistenceManager.create(str(tmp_path))
        backups = tmp_path / "backups"
        backups.mkdir()
        stale = backups / "gateway-20200101-000000.db.tmp"
        fresh = backups / "gateway-20991231-000000.db.tmp"
        stale.write_bytes(b"x")
        fresh.write_bytes(b"x")
        old = time.time() - 7200
        os.utime(stale, (old, old))
        await pm.scheduled_backup(force=True)
        assert not stale.exists()
        assert fresh.exists()  # could be a copy in progress
        await pm.close()
