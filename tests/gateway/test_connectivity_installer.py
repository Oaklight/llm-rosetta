"""The pinned cloudflared installer used by the panel and the CLI."""

from __future__ import annotations

import hashlib
import io
import os
import tarfile
from pathlib import Path
from typing import Any

import pytest

from llm_rosetta_gateway.connectivity import ConnectivityError
from llm_rosetta_gateway.connectivity.installer import (
    ASSETS,
    Asset,
    install_cloudflared,
    installed_version,
    platform_key,
)

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX test script")


def _script(version: str = "2026.12.2") -> bytes:
    return (
        f"#!/bin/sh\necho 'cloudflared version {version} (built 2026-12-16)'\n"
    ).encode()


def _asset(data: bytes, *, name: str = "cloudflared-test") -> Asset:
    return Asset(name, hashlib.sha256(data).hexdigest())


class _Fetcher:
    """A downloader that records each call and writes fixed bytes."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.calls: list[tuple[str, Any]] = []

    def __call__(
        self, url: str, dest: Path, *, proxy: Any = None, timeout: Any = None
    ) -> None:
        self.calls.append((url, proxy))
        dest.write_bytes(self.data)


def _fetch(data: bytes) -> _Fetcher:
    return _Fetcher(data)


def test_platform_key_covers_the_pinned_builds():
    assert platform_key("Linux", "x86_64") == "linux-x86_64"
    assert platform_key("Linux", "aarch64") == "linux-aarch64"
    assert platform_key("Darwin", "arm64") == "darwin-arm64"
    assert platform_key("Windows", "AMD64") == "windows-amd64"
    assert platform_key("SunOS", "sparc") is None


def test_install_writes_a_versioned_binary_and_shared_link(tmp_path):
    data = _script()
    asset = _asset(data)
    fetch = _fetch(data)

    result = install_cloudflared(
        directory=tmp_path,
        assets={"linux-x86_64": asset},
        fetch=fetch,
        system="Linux",
        machine="x86_64",
    )

    link = tmp_path / "bin" / "cloudflared"
    final = tmp_path / "cloudflared" / "2026.12.2" / "cloudflared"
    assert result["status"] == "installed"
    assert result["path"] == str(link)
    assert result["version"] == "2026.12.2"
    assert link.resolve() == final.resolve()
    assert final.read_bytes() == data
    assert os.access(final, os.X_OK)
    assert fetch.calls[0][0].endswith("/cloudflared-test")

    again = install_cloudflared(
        directory=tmp_path,
        assets={"linux-x86_64": asset},
        fetch=_fetch(data),
        system="Linux",
        machine="x86_64",
    )
    assert again["status"] == "current"


def test_update_replaces_the_version_and_prunes_the_old_one(tmp_path):
    old = _script("2026.12.2")
    new = _script("2026.12.3")
    install_cloudflared(
        directory=tmp_path,
        assets={"linux-x86_64": _asset(old)},
        fetch=_fetch(old),
        system="Linux",
        machine="x86_64",
    )

    result = install_cloudflared(
        directory=tmp_path,
        version="2026.12.3",
        assets={"linux-x86_64": _asset(new)},
        fetch=_fetch(new),
        system="Linux",
        machine="x86_64",
    )

    assert result["status"] == "updated"
    assert result["previous_version"] == "2026.12.2"
    assert result["version"] == "2026.12.3"
    versions = sorted(p.name for p in (tmp_path / "cloudflared").iterdir())
    assert versions == ["2026.12.3"]


def test_a_checksum_mismatch_installs_nothing(tmp_path):
    data = _script()
    with pytest.raises(ConnectivityError, match="checksum mismatch"):
        install_cloudflared(
            directory=tmp_path,
            assets={"linux-x86_64": Asset("cloudflared-test", "0" * 64)},
            fetch=_fetch(data),
            system="Linux",
            machine="x86_64",
        )
    assert not (tmp_path / "bin" / "cloudflared").exists()
    assert not (tmp_path / "cloudflared" / "2026.12.2").exists()


def test_a_tgz_asset_is_extracted(tmp_path):
    data = _script()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        info = tarfile.TarInfo("cloudflared")
        info.size = len(data)
        info.mode = 0o755
        archive.addfile(info, io.BytesIO(data))
    payload = buffer.getvalue()
    asset = Asset(
        "cloudflared-test.tgz",
        hashlib.sha256(payload).hexdigest(),
        member="cloudflared",
    )

    result = install_cloudflared(
        directory=tmp_path,
        assets={"darwin-arm64": asset},
        fetch=_fetch(payload),
        system="Darwin",
        machine="arm64",
    )

    assert result["status"] == "installed"
    assert installed_version(tmp_path / "bin" / "cloudflared") == "2026.12.2"


def test_a_binary_that_does_not_run_is_not_installed(tmp_path):
    data = b"not executable output\n"
    asset = _asset(data)
    with pytest.raises(ConnectivityError, match="reports"):
        install_cloudflared(
            directory=tmp_path,
            assets={"linux-x86_64": asset},
            fetch=_fetch(data),
            system="Linux",
            machine="x86_64",
        )
    assert not (tmp_path / "bin" / "cloudflared").exists()


def test_unsupported_platform_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no cloudflared release"):
        install_cloudflared(
            directory=tmp_path,
            assets={},
            fetch=_fetch(b""),
            system="Plan9",
            machine="mips",
        )


def test_proxy_reaches_the_downloader(tmp_path):
    data = _script()
    asset = _asset(data)
    fetch = _fetch(data)
    install_cloudflared(
        directory=tmp_path,
        assets={"linux-x86_64": asset},
        fetch=fetch,
        proxy="http://proxy.test:3128",
        system="Linux",
        machine="x86_64",
    )
    assert fetch.calls[0][1] == "http://proxy.test:3128"


def test_the_pinned_table_covers_the_published_assets():
    assert set(ASSETS) == {
        "linux-x86_64",
        "linux-aarch64",
        "darwin-x86_64",
        "darwin-arm64",
        "windows-amd64",
    }
    assert all(len(asset.sha256) == 64 for asset in ASSETS.values())


def test_resolver_finds_the_shared_tools_bin(tmp_path, monkeypatch):
    from llm_rosetta_gateway.connectivity import binary

    monkeypatch.setenv("LLM_ROSETTA_TOOLS_DIR", str(tmp_path))
    monkeypatch.delenv("CLOUDFLARED_BIN", raising=False)
    monkeypatch.setattr(binary.shutil, "which", lambda name: None)
    link = tmp_path / "bin" / "cloudflared"
    link.parent.mkdir(parents=True)
    link.write_text("#!/bin/sh\n", encoding="utf-8")
    link.chmod(0o755)
    assert binary.resolve_cloudflared() == str(link)
