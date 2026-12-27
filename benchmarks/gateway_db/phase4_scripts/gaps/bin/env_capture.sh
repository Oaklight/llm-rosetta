#!/bin/bash
cd /tmp/gwbench-db-gaps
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
echo "SYSTEMD_USER_DELEGATES"
cat /run/user/$(id -u)/systemd/../systemd/delegated-cgroup-controllers 2>/dev/null || \
  systemctl --user show -p Delegate --value 2>/dev/null || true
ls /sys/fs/cgroup/$(cat /proc/self/cgroup | cut -d: -f3)
echo "PRESERVED_SIZES"
du -sh /tmp/USER-gwbench-phase2 /tmp/USER-gwbench /tmp/USER-gwbench-c3-2026-12-26 /tmp/USER-gwbench-db-accept-2026-12-26 /tmp/USER-gwbench-db-remaining-2026-12-26 /tmp/USER-rosetta-2230-p1p2-2026-12-26 /tmp/USER-rosetta-2230-perf /tmp/rosetta-p1-profile 2>/dev/null
} | tee logs/env-2026-12-27.txt
