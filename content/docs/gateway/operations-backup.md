---
title: "Backup and recovery"
---


Locate the active installation with:

```bash
llm-rosetta-gateway paths
```

Back up the active configuration, extensions, tools and persistent data, including `keys.db` and `gateway.db`. Treat backups as sensitive. The state and cache directories are normally rebuildable.

For a consistent SQLite backup, stop writers before copying database files, or use SQLite's online backup mechanism. Do not copy only the main database file while WAL writes are active. Restore into a separate installation first, verify configuration and credentials, then test health and a representative request. See [files and directories](paths/) and [rollback](upgrading/).
