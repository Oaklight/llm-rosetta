"""Install a pinned ``cloudflared`` release for the current platform.

The admin panel's Install button and ``llm-rosetta gateway connectivity
install-cloudflared`` both use this module.  It follows the layout
``ext install-cli`` uses: a versioned directory under ``<tools>/cloudflared/``
and a shared link in ``<tools>/bin/``.  The version and each platform's
SHA-256 are pinned here, so a bump is a reviewed diff; the download is checked
before it becomes executable, and nothing is installed unless the binary runs.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from collections.abc import Callable

from .errors import ConnectivityError

#: The release installed by the button and the CLI command.
PINNED_VERSION = "2026.12.2"

_RELEASE = (
    f"https://github.com/cloudflare/cloudflared/releases/download/{PINNED_VERSION}"
)

#: The most bytes a download may hold.
MAX_DOWNLOAD = 256 * 1024 * 1024

#: Timeout for each network operation, in seconds.
DEFAULT_TIMEOUT = 120

#: ``fetch(url, dest, *, proxy, timeout)`` used by tests.
Fetch = Callable[..., None]


@dataclass(frozen=True)
class Asset:
    """One release artifact for a platform."""

    name: str
    sha256: str
    #: The file inside a ``.tgz`` archive; ``None`` for a raw binary.
    member: str | None = None


#: Assets for the platforms this module installs, keyed by ``system-machine``.
ASSETS: dict[str, Asset] = {
    "linux-x86_64": Asset(
        "cloudflared-linux-amd64",
        "758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2",
    ),
    "linux-aarch64": Asset(
        "cloudflared-linux-arm64",
        "4dcab96c353485a9b7f3919c2762f2875560553469460c821a696b6f16e2d947",
    ),
    "darwin-x86_64": Asset(
        "cloudflared-darwin-amd64.tgz",
        "9baf2bba0c2d8e7cf4e78e7a452cd69a045d4c02d4b46e2267d2bb8e5230bbe7",
        member="cloudflared",
    ),
    "darwin-arm64": Asset(
        "cloudflared-darwin-arm64.tgz",
        "fc141a98e7ea45a691b9c5b72fde614b1e5f17bf4ae3e499084a8da6d6595082",
        member="cloudflared",
    ),
    "windows-amd64": Asset(
        "cloudflared-windows-amd64.exe",
        "6957105acaf646bd45a85f651057bde93738a7124dc41d6324f8abfe530a7264",
    ),
}


class _HttpsOnly(urllib.request.HTTPRedirectHandler):
    """Refuse a redirect that leaves https."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        if urllib.parse.urlsplit(newurl).scheme != "https":
            raise ConnectivityError(f"a redirect to {newurl!r} leaves https")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def platform_key(system: str | None = None, machine: str | None = None) -> str | None:
    """Return the asset key for a platform, or ``None`` when unsupported."""
    sysname = (system or platform.system()).strip().lower()
    m = (machine or platform.machine()).strip().lower()
    if sysname == "linux" and m in {"x86_64", "amd64"}:
        return "linux-x86_64"
    if sysname == "linux" and m in {"aarch64", "arm64"}:
        return "linux-aarch64"
    if sysname == "darwin" and m in {"x86_64", "amd64"}:
        return "darwin-x86_64"
    if sysname == "darwin" and m in {"arm64", "aarch64"}:
        return "darwin-arm64"
    if sysname == "windows" and m in {"amd64", "x86_64"}:
        return "windows-amd64"
    return None


def installed_version(binary: Path | str) -> str | None:
    """Return the version a binary reports, or ``None`` when it cannot run."""
    try:
        result = subprocess.run(
            [str(binary), "--version"],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    for token in (result.stdout or "").split():
        if token[:1].isdigit():
            return token
    return None


def _download(
    url: str, dest: Path, *, proxy: str | None = None, timeout: float = DEFAULT_TIMEOUT
) -> None:
    """Stream an https URL into *dest*, with an optional proxy."""
    if urllib.parse.urlsplit(url).scheme != "https":
        raise ConnectivityError(f"{url!r} is not an https URL")
    handlers: list[urllib.request.BaseHandler] = [_HttpsOnly()]
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    opener = urllib.request.build_opener(*handlers)
    request = urllib.request.Request(url, headers={"User-Agent": "llm-rosetta-gateway"})
    total = 0
    try:
        with opener.open(request, timeout=timeout) as response, dest.open("wb") as out:
            while chunk := response.read(1 << 16):
                total += len(chunk)
                if total > MAX_DOWNLOAD:
                    raise ConnectivityError(
                        f"download of {url} exceeds {MAX_DOWNLOAD} bytes"
                    )
                out.write(chunk)
    except ConnectivityError:
        raise
    except (urllib.error.URLError, OSError) as exc:
        raise ConnectivityError(f"cannot download {url}: {exc}") from None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _extract(archive: Path, asset: Asset, dest: Path) -> None:
    """Write the executable from *archive* to *dest*."""
    if asset.member is None:
        shutil.copyfile(archive, dest)
        return
    try:
        with tarfile.open(archive) as bundle:
            member = bundle.getmember(asset.member)
            if not member.isfile():
                raise ConnectivityError(
                    f"cloudflared archive member {asset.member!r} is not a file"
                )
            source = bundle.extractfile(member)
            if source is None:  # pragma: no cover - getmember found a file
                raise ConnectivityError("cloudflared archive member is unreadable")
            with source, dest.open("wb") as out:
                shutil.copyfileobj(source, out)
    except (tarfile.TarError, KeyError) as exc:
        raise ConnectivityError(f"cloudflared archive cannot be read: {exc}") from None


def _point_link(link: Path, target: Path) -> None:
    """Make *link* a relative symlink to *target*, replacing what was there."""
    link.parent.mkdir(parents=True, exist_ok=True)
    temporary = link.parent / f".{link.name}.new"
    with contextlib.suppress(FileNotFoundError):
        temporary.unlink()
    temporary.symlink_to(os.path.relpath(target, link.parent))
    os.replace(temporary, link)


def install_cloudflared(
    *,
    directory: Path | str | None = None,
    proxy: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    force: bool = False,
    version: str = PINNED_VERSION,
    assets: dict[str, Asset] | None = None,
    fetch: Fetch | None = None,
    system: str | None = None,
    machine: str | None = None,
) -> dict[str, Any]:
    """Install or update the pinned ``cloudflared`` for this platform.

    Args:
        directory: Tools directory override; defaults to the gateway's tools
            directory (``<ROOT>/tools``).
        proxy: Proxy URL used for the download.
        timeout: Timeout for each network operation.
        force: Reinstall even when the pinned version is already present.
        version: The pinned release version (tests may override it).
        assets: The asset table (tests may override it).
        fetch: Downloader used by tests; the stdlib streamer by default.
        system: Platform system override (tests).
        machine: Platform machine override (tests).

    Returns:
        ``{"status": "installed" | "updated" | "current", "path",
        "version", "previous_version", "sha256", "size"}``.

    Raises:
        ValueError: The platform is unsupported.
        ConnectivityError: The download, checksum, or install failed.
    """
    key = platform_key(system, machine)
    table = assets if assets is not None else ASSETS
    if key is None or key not in table:
        raise ValueError(
            "no cloudflared release is available for this platform "
            f"({(system or platform.system())}/{(machine or platform.machine())}); "
            "install it yourself and set connectivity.options.binary"
        )
    asset = table[key]
    if version == PINNED_VERSION:
        url = f"{_RELEASE}/{asset.name}"
    else:
        url = (
            "https://github.com/cloudflare/cloudflared/releases/download/"
            f"{version}/{asset.name}"
        )
    tools = Path(directory).expanduser() if directory is not None else None
    if tools is None:
        from llm_rosetta.api import tools_dir

        tools = tools_dir()
    root = tools / "cloudflared"
    executable = "cloudflared.exe" if os.name == "nt" else "cloudflared"
    link = tools / "bin" / executable
    final_dir = root / version
    final = final_dir / executable
    previous = installed_version(link) if link.exists() else None
    if (
        final.is_file()
        and installed_version(final) == version
        and link.exists()
        and not force
    ):
        return {
            "status": "current",
            "path": str(link),
            "version": version,
            "previous_version": previous or version,
            "sha256": asset.sha256,
            "size": final.stat().st_size,
        }

    root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".stage-", dir=root))
    downloader = fetch or _download
    try:
        archive = stage / "download"
        downloader(url, archive, proxy=proxy, timeout=timeout)
        got = _sha256(archive)
        if got != asset.sha256:
            raise ConnectivityError(
                f"cloudflared checksum mismatch for {asset.name}: "
                f"expected {asset.sha256}, got {got}"
            )
        staged = stage / executable
        _extract(archive, asset, staged)
        os.chmod(staged, 0o700)
        reported = installed_version(staged)
        if reported != version:
            raise ConnectivityError(
                f"the downloaded cloudflared reports {reported!r}, expected {version}"
            )
        shutil.rmtree(final_dir, ignore_errors=True)
        final_dir.mkdir(parents=True)
        os.replace(staged, final)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    _point_link(link, final)
    for entry in root.iterdir():
        if entry.is_dir() and entry != final_dir:
            shutil.rmtree(entry, ignore_errors=True)
    return {
        "status": "updated" if previous else "installed",
        "path": str(link),
        "version": version,
        "previous_version": previous,
        "sha256": asset.sha256,
        "size": final.stat().st_size,
    }


__all__ = [
    "ASSETS",
    "DEFAULT_TIMEOUT",
    "MAX_DOWNLOAD",
    "PINNED_VERSION",
    "Asset",
    "install_cloudflared",
    "installed_version",
    "platform_key",
]
