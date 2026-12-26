#!/bin/bash
cd /tmp/gwbench-db-remaining
{
echo "HOST $(hostname -f 2>/dev/null || hostname) DATE $(date -u +%FT%TZ)"
echo "UNAME $(uname -a)"
echo "LSB $(lsb_release -ds 2>/dev/null || head -1 /etc/os-release)"
echo "PYTHON $(python3 --version 2>&1)"
python3 - <<'PY'
import sqlite3, platform
print('PYTHON_PLATFORM', platform.platform())
print('SQLITE', sqlite3.sqlite_version)
PY
echo "SYSTEMD $(systemd-run --version 2>/dev/null | head -1)"
echo "GIT $(git --version 2>&1)"
echo "NPROC $(nproc)"
echo "MEM $(free -h | head -2)"
echo "DF $(df -h /tmp | tail -1)"
echo "ULIMIT_NOFILE $(ulimit -n) $(ulimit -Hn)"
echo "LOAD $(cat /proc/loadavg)"
echo "PSI_IO $(head -1 /proc/pressure/io)"
echo "PSI_CPU $(head -1 /proc/pressure/cpu)"
echo "PRESERVED_SIZES"
du -sh /tmp/gwbench-phase2 /tmp/gwbench /tmp/gwbench-c3-2026-12-26 /tmp/gwbench-db-accept-2026-12-26 /tmp/rosetta-2230-p1p2-2026-12-26 /tmp/rosetta-2230-perf /tmp/rosetta-p1-profile 2>/dev/null
} | tee logs/env-2026-12-26.txt
