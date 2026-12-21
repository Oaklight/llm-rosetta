"""What this gateway runs, and what PyPI has for it.

The console asks two questions of this module: is there a newer release than
the one in memory, and — when the operator presses update — may this process
replace itself.  Both are facts about the running installation, so they live
beside the gateway rather than in the admin layer.

Only PyPI is asked.  Every release that is not a development build — alpha,
beta, release candidate and final — is published there, and development
builds on TestPyPI are not offered at all: :func:`release_channel` decides
from the running version which of those a build may see.  A stable build is
offered finals only; a release candidate is offered later candidates and
finals.

Nothing here talks to PyPI on import.  :func:`check` caches a successful
answer for :data:`CACHE_SECONDS` and a failed one for
:data:`FAILURE_CACHE_SECONDS`, so a panel left open costs one request per six
hours, and a gateway that cannot reach the index costs one timeout per five
minutes rather than one per page load.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

#: The JSON API of the package index.  Both distributions are asked for; the
#: gateway one did not exist before the split (epic #1127), and a 404 from a
#: not-yet-published distribution is an ordinary answer, not an error.
PYPI_JSON = "https://pypi.org/pypi/{name}/json"
PYPI_RELEASE_JSON = "https://pypi.org/pypi/{name}/{version}/json"
CORE_DIST = "llm-rosetta"
GATEWAY_DIST = "llm-rosetta-gateway"

#: What an update is for: one version per distribution key (``core``,
#: ``gateway``; ``None`` for a distribution that has none), or a bare version
#: string meaning both at that version.  A mapping rather than a ``dict`` so
#: a ``dict[str, str]`` is accepted as-is.
Targets = Mapping[str, str | None] | str

#: A released binary is a GitHub release asset.  GitHub serves those through
#: its own CDN, so the notice names this URL and nothing else.
BINARY_ASSET_URL = (
    "https://github.com/Oaklight/llm-rosetta/releases/download/v{version}/{asset}"
)
BINARY_ASSET = "llm-rosetta-gateway-{version}-{platform}{exe}"
RELEASE_PAGE = "https://github.com/Oaklight/llm-rosetta/releases/tag/v{version}"
#: The release's asset list names each file's size and ``sha256`` digest;
#: that digest is what a downloaded binary is checked against.
RELEASE_API = (
    "https://api.github.com/repos/Oaklight/llm-rosetta/releases/tags/v{version}"
)
DOCKER_IMAGE = "oaklight/llm-rosetta-gateway:{version}"

#: How long one probe of PyPI is reused.  A release is not news for six hours.
CACHE_SECONDS = 6 * 3600

#: How long a *failed* probe is reused.  A machine with no route to PyPI must
#: not pay a timeout on every panel load, and five minutes is short enough
#: that a fixed network is noticed without a restart.
FAILURE_CACHE_SECONDS = 5 * 60

#: A self-update runs ``pip`` and then restarts; a slow index must not hold an
#: admin request open forever.
INSTALL_TIMEOUT = 600.0

#: A downloaded binary is staged beside the running one as
#: ``.<name>.download-<pid>``; the replaced one is kept as ``<name>.old`` until
#: the new one has run for :data:`OLD_KEEP_SECONDS`.
DOWNLOAD_MARK = ".download-"
OLD_SUFFIX = ".old"
OLD_KEEP_SECONDS = 120.0
#: How long the staged binary gets to answer ``--version``; a onefile build
#: unpacks itself first.
SMOKE_TIMEOUT = 90.0

_VERSION_RE = re.compile(
    r"^(?:(\d+)!)?(\d+(?:\.\d+)*)(?:(a|b|rc)(\d+))?(?:\.post(\d+))?(?:\.dev(\d+))?$",
    re.IGNORECASE,
)

#: A development build, and the pre-release forms (:func:`release_channel`).
_DEV_RE = re.compile(r"\.dev\d+", re.IGNORECASE)
_PRE_RE = re.compile(r"(a|b|rc)\d+$", re.IGNORECASE)


def parse_version(text: str) -> tuple[Any, ...]:
    """Return a sort key for a PEP 440 version string.

    The key orders every form the index serves: ``0.14.0.dev22`` sorts before
    ``0.14.0a1``, which sorts before ``0.14.0``, which sorts before
    ``0.14.0.post1``.  A local segment (``+g1234abc``) is dropped: it names a
    build, not a release order, and pip ignores it when resolving.  Text the
    pattern does not know sorts below every real version.

    Args:
        text: A version string, normally from ``__version__`` or PyPI.

    Returns:
        A tuple usable with ``<`` and ``>``.
    """
    raw = (text or "").strip().split("+", 1)[0]
    match = _VERSION_RE.match(raw)
    if not match:
        return (-1,)
    epoch = int(match.group(1) or 0)
    release = [int(part) for part in match.group(2).split(".")]
    if len(release) < 4:
        release += [0] * (4 - len(release))
    pre_kind = (match.group(3) or "").lower()
    pre_num = int(match.group(4) or 0)
    dev_num = match.group(6)
    # A bare ``.dev`` release is the first step towards its final version, so
    # it sorts below every alpha.  A pre-release sorts below the final.
    if pre_kind:
        pre_key: tuple[int, int] = ({"a": 1, "b": 2, "rc": 3}[pre_kind], pre_num)
    elif dev_num is not None:
        pre_key = (0, 0)
    else:
        pre_key = (4, 0)
    post_key = (0, 0) if match.group(5) is None else (1, int(match.group(5)))
    # A dev build sorts *below* the version it leads to, so ``0.15.0rc1.dev0``
    # is older than ``0.15.0rc1`` and the console never offers a downgrade.
    dev_key = (0, int(dev_num)) if dev_num is not None else (1, 0)
    return (epoch, *release, *pre_key, *post_key, *dev_key)


def is_newer(candidate: str, current: str) -> bool:
    """Whether ``candidate`` is a later release than ``current``."""
    return parse_version(candidate) > parse_version(current)


def running_versions() -> dict[str, str]:
    """The core and gateway versions this process imported."""
    from llm_rosetta.api import __version__ as core_version

    from . import __version__ as gateway_version

    return {"core": core_version, "gateway": gateway_version}


_REQ_NAME = re.compile(
    r"^\s*llm-rosetta(?![\w.-])\s*(?:\[[^\]]*\])?\s*([^;]*)", re.IGNORECASE
)
_CLAUSE = re.compile(r"^\s*(>=|<=|==|!=|>|<)\s*([^\s,]+)\s*$")


def core_requirement() -> str | None:
    """The core range the installed gateway declares, e.g. ``>=0.14.1.dev0,<0.15``.

    Read from the gateway's own package metadata, so it is the range pip held
    the pair to at install time.  ``None`` when the metadata is missing (a
    source tree that was never installed), which is "unknown", not a failure.
    """
    try:
        requirements = importlib.metadata.requires(GATEWAY_DIST) or []
    except importlib.metadata.PackageNotFoundError:
        return None
    for requirement in requirements:
        match = _REQ_NAME.match(requirement)
        if match and ";" not in requirement:
            return match.group(1).strip().strip("()") or None
    return None


def _satisfies(version: str, spec: str) -> bool | None:
    """Whether *version* meets *spec*, a comma-joined list of simple clauses.

    ``None`` when a clause is not one of the plain comparisons: the check
    must not call a pair broken on a range it cannot read.
    """
    key = parse_version(version)
    for raw in spec.split(","):
        if not raw.strip():
            continue
        match = _CLAUSE.match(raw)
        if not match:
            return None
        op, bound = match.groups()
        other = parse_version(bound)
        if not {
            ">=": key >= other,
            "<=": key <= other,
            ">": key > other,
            "<": key < other,
            "==": key == other,
            "!=": key != other,
        }[op]:
            return False
    return True


def core_compat(current: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Whether the running core is one the running gateway declares it supports.

    The two distributions are versioned independently and updated one at a
    time, so a pair can drift outside the range the gateway was built for.
    The answer is local: no request is made.

    Returns:
        ``{"ok", "core", "gateway", "requirement"}``; ``ok`` is ``True``,
        ``False`` or ``None`` when the range or a version is unknown.
    """
    current = current or running_versions()
    requirement = core_requirement()
    core = current.get("core") or ""
    result: dict[str, Any] = {
        "ok": None,
        "core": core,
        "gateway": current.get("gateway") or "",
        "requirement": requirement,
    }
    if requirement and core:
        result["ok"] = _satisfies(core, requirement)
    return result


def is_editable(dist_name: str) -> bool:
    """Whether a distribution is installed from a source checkout.

    An editable install is a working tree someone is changing; replacing it
    with an index release would silently detach their edits, so the console
    does not offer to update such a process.
    """
    try:
        distribution = importlib.metadata.distribution(dist_name)
        raw = distribution.read_text("direct_url.json")
    except Exception:
        return False
    if not raw:
        return False
    try:
        direct = json.loads(raw)
    except ValueError:
        return False
    return bool((direct.get("dir_info") or {}).get("editable"))


def pip_available() -> bool:
    """Whether this interpreter can run ``pip`` as a module."""
    return importlib.util.find_spec("pip") is not None


def self_update_status(targets: Targets | None) -> dict[str, Any]:
    """Whether this process may install ``targets`` and restart into them.

    Args:
        targets: The versions the probe found, per distribution key or as one
            version for both; ``None`` or empty when there is none.

    Returns:
        ``{"allowed": bool, "reason": str | None}``; ``reason`` is a stable
        word the admin panel translates.
    """
    if not targets or not _as_targets(targets):
        return {"allowed": False, "reason": "no_update"}
    for name in (GATEWAY_DIST, CORE_DIST):
        if is_editable(name):
            return {"allowed": False, "reason": "editable_install"}
    if install_kind() == "binary":
        return _binary_gate(_as_targets(targets))
    if not pip_available():
        return {"allowed": False, "reason": "no_pip"}
    return {"allowed": True, "reason": None}


# -- Which releases this build may see -------------------------------------


def release_channel(version: str) -> str:
    """The channel a running version belongs to.

    Args:
        version: The version string, normally ``__version__``.

    Returns:
        ``"dev"`` for a development build, ``"prerelease"`` for an alpha,
        beta or release candidate, and ``"stable"`` for a final release.  A
        local build segment (``+g1234abc``) does not change the answer.
    """
    base = (version or "").strip().split("+", 1)[0]
    if _DEV_RE.search(base):
        return "dev"
    if _PRE_RE.search(base):
        return "prerelease"
    return "stable"


def offered_versions(releases: dict[str, Any], channel: str) -> list[str]:
    """The published versions *channel* may be offered.

    Development builds are never offered — they live on TestPyPI, which this
    module does not ask — and a stable build is offered finals only, so an
    alpha or a release candidate of the next minor is not pushed at it.
    """
    versions = []
    for version in releases:
        if not isinstance(version, str):
            continue
        base = version.split("+", 1)[0]
        if _DEV_RE.search(base):
            continue
        if channel == "stable" and _PRE_RE.search(base):
            continue
        versions.append(version)
    return versions


def latest_release(releases: dict[str, Any], channel: str) -> str | None:
    """The newest offered version in a PyPI ``releases`` mapping."""
    versions = offered_versions(releases, channel)
    if not versions:
        return None
    return max(versions, key=parse_version)


# -- How this installation would take an update ---------------------------


def metadata_installed(name: str) -> bool:
    """Whether *name* has distribution metadata in this interpreter."""
    try:
        importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return False
    except Exception:
        return False
    return True


def in_container() -> bool:
    """Whether this process runs in a container."""
    return Path("/.dockerenv").exists() or Path("/run/.containerenv").exists()


def install_kind() -> str:
    """How this installation is updated.

    Returns:
        ``"editable"`` for a source checkout, ``"container"`` inside a
        container (the image is the artifact, not the files in it),
        ``"binary"`` when no distribution metadata is present — a Nuitka
        build — ``"pip"`` when pip can replace this environment, and
        ``"unknown"`` otherwise.
    """
    if is_editable(CORE_DIST) or is_editable(GATEWAY_DIST):
        return "editable"
    if in_container():
        return "container"
    if not metadata_installed(GATEWAY_DIST) and not metadata_installed(CORE_DIST):
        return "binary"
    if pip_available():
        return "pip"
    return "unknown"


_ARCHES = {
    "x86_64": "x86_64",
    "amd64": "x86_64",
    "aarch64": "arm64",
    "arm64": "arm64",
}


def _is_musl() -> bool:
    """Whether the C library is musl, by the one call glibc answers."""
    try:
        os.confstr("CS_GNU_LIBC_VERSION")
    except (AttributeError, OSError, ValueError):
        return True
    return False


def binary_platform() -> str | None:
    """The platform tag the release names this binary build by."""
    import platform as _platform

    system = _platform.system().lower()
    arch = _ARCHES.get(_platform.machine().lower())
    if arch is None:
        return None
    if system == "linux":
        return f"linux-{arch}" + ("-musl" if _is_musl() else "")
    if system == "darwin" and arch == "arm64":
        return "macos-arm64"
    if system == "windows" and arch == "x86_64":
        return "windows-x86_64"
    return None


def binary_url(version: str) -> str:
    """The release asset this machine's binary is downloaded from."""
    tag = binary_platform()
    if tag is None:
        return RELEASE_PAGE.format(version=version)
    asset = BINARY_ASSET.format(
        version=version, platform=tag, exe=".exe" if tag.startswith("windows") else ""
    )
    return BINARY_ASSET_URL.format(version=version, asset=asset)


#: The two distributions by their payload key.  They are released
#: independently, so every answer is per distribution: a version is never
#: assumed to be the same for both.
DISTS: dict[str, str] = {"core": CORE_DIST, "gateway": GATEWAY_DIST}


def _as_targets(targets: Targets) -> dict[str, str]:
    """Normalise *targets* to ``{"core": version, "gateway": version}``.

    A bare version string means both distributions at that version, which is
    what a caller written before the two were versioned apart passes.
    """
    if isinstance(targets, str):
        return {"core": targets, "gateway": targets}
    return {key: value for key, value in targets.items() if value}


def _pip_command(targets: Targets) -> str:
    pinned = _as_targets(targets)
    pre = any(_PRE_RE.search(version.split("+", 1)[0]) for version in pinned.values())
    packages = " ".join(
        f"{DISTS[key]}=={pinned[key]}" for key in ("core", "gateway") if key in pinned
    )
    return f"pip install{' --pre' if pre else ''} --upgrade {packages}"


def install_hint(targets: Targets | None, kind: str | None = None) -> dict[str, Any]:
    """The action that would take this installation to *targets*.

    Args:
        targets: The versions on offer, per distribution key (``core``,
            ``gateway``), or one version for both; ``None`` or empty when
            there is nothing on offer.
        kind: :func:`install_kind`, when the caller already knows it.

    Returns:
        ``{"kind": str, "command": str | None, "url": str | None}`` — a
        pip command, a release asset URL or a ``docker pull`` line.  A
        source checkout gets no command: its package manager owns it.

        A pip install pins each distribution to its own target.  A binary and
        a container are the gateway's artifacts, named by the gateway's
        version, so a core-only update has no action for them.
    """
    kind = kind or install_kind()
    pinned = _as_targets(targets) if targets else {}
    if not pinned:
        return {"kind": kind, "command": None, "url": None}
    if kind == "pip":
        return {"kind": kind, "command": _pip_command(pinned), "url": None}
    gateway = pinned.get("gateway")
    if not gateway:
        return {"kind": kind, "command": None, "url": None}
    if kind == "binary":
        return {"kind": kind, "command": None, "url": binary_url(gateway)}
    if kind == "container":
        return {
            "kind": kind,
            "command": f"docker pull {DOCKER_IMAGE.format(version=gateway)}",
            "url": None,
        }
    return {"kind": kind, "command": None, "url": None}


def read_changelog(lang: str) -> str:
    """Return the bundled changelog, or ``""`` when the build has none.

    The file is written into the wheel by the release workflow from the docs
    branch, so a source checkout or a wheel built without it simply has no
    changelog to show — the panel then hides the "what changed" entry instead
    of inventing one.
    """
    name = (
        "CHANGELOG.zh.md"
        if (lang or "").lower().startswith("zh")
        else "CHANGELOG.en.md"
    )
    try:
        return (Path(__file__).with_name(name)).read_text(encoding="utf-8")
    except OSError:
        return ""


async def _fetch_releases(client: Any, name: str) -> dict[str, Any] | None:
    """Every version PyPI publishes for ``name``, or ``None``.

    ``info.version`` is not enough: PyPI keeps it on the newest *final*
    release, so a release candidate — and every version currently offered to
    a candidate — is invisible there.
    """
    try:
        response = await client.get(PYPI_JSON.format(name=name))
    except Exception:
        return None
    if response.status_code != 200:
        return None
    try:
        releases = response.json().get("releases")
    except ValueError:
        return None
    return releases if isinstance(releases, dict) else None


def _pick_updates(
    current: dict[str, str], latest: dict[str, str | None]
) -> dict[str, str | None]:
    """Per distribution, the published version that is newer than what runs.

    The two distributions are versioned independently, so each answers for
    itself: ``{"core": "0.14.1", "gateway": None}`` is a core-only update, and
    the pair may carry two different numbers.

    Args:
        current: The versions this process imported.
        latest: The newest version each distribution publishes, or ``None``.

    Returns:
        One entry per key of *latest*: the newer version, or ``None``.
    """
    return {
        key: (version if version and is_newer(version, current.get(key, "0")) else None)
        for key, version in latest.items()
    }


def _update_url(updates: dict[str, str | None]) -> str | None:
    """The PyPI project page of the release on offer."""
    key = "gateway" if updates.get("gateway") else "core"
    version = updates.get(key)
    if not version:
        return None
    return f"https://pypi.org/project/{DISTS[key]}/{version}/"


_cache: dict[str, Any] = {"at": 0.0, "payload": None, "ttl": CACHE_SECONDS}


async def check(proxy: str | None = None, *, force: bool = False) -> dict[str, Any]:
    """Probe PyPI for a newer release, reusing the last answer for six hours.

    Args:
        proxy: The gateway's proxy URL, when one is configured.
        force: Ignore the cache (the panel's own refresh button).

    Returns:
        The payload the admin endpoint serves: what is running, each
        distribution's ``channel``, what PyPI offers each channel, the
        ``updates`` each distribution has (its own version, or ``None``), the
        ``update`` that names the release on offer, and the ``install`` action
        for this installation.  ``update`` is the gateway's version when the
        gateway has one, otherwise the core's: the binaries and the image a
        binary or container install would take are the gateway's artifacts.
        A development build is answered without a request: its releases live
        on TestPyPI and are not offered.
    """
    now = time.time()
    if not force and _cache["payload"] and now - _cache["at"] < _cache["ttl"]:
        return _cache["payload"]

    current = running_versions()
    channels = {
        key: release_channel(current.get(key) or "") for key in ("core", "gateway")
    }
    # One channel for the payload, the narrower of the two for what each
    # distribution may be offered; a development build of either means the
    # operator is on a line PyPI releases do not belong to, so nothing is
    # asked and nothing is offered.
    channel = (
        "dev"
        if "dev" in channels.values()
        else "prerelease"
        if "prerelease" in channels.values()
        else "stable"
    )
    kind = install_kind()

    if channel == "dev":
        payload = {
            "checked": False,
            "checked_at": int(now),
            "channel": channel,
            "channels": channels,
            "current": current,
            "compat": core_compat(current),
            "latest": {"core": None, "gateway": None},
            "updates": {"core": None, "gateway": None},
            "update": None,
            "self_update": {"allowed": False, "reason": "development_build"},
            "install": install_hint(None, kind),
        }
        _cache["payload"] = payload
        _cache["at"] = now
        _cache["ttl"] = CACHE_SECONDS
        return payload

    from ._vendor.httpclient import AsyncClient

    core_latest: str | None = None
    gateway_latest: str | None = None
    try:
        async with AsyncClient(timeout=6, proxy=proxy) as client:
            # One round trip, not two: an index that hangs costs the panel one
            # timeout rather than a queue of them.
            core_releases, gateway_releases = await asyncio.gather(
                _fetch_releases(client, CORE_DIST),
                _fetch_releases(client, GATEWAY_DIST),
            )
        if core_releases is not None:
            core_latest = latest_release(core_releases, channels["core"])
        if gateway_releases is not None:
            gateway_latest = latest_release(gateway_releases, channels["gateway"])
    except Exception:
        core_latest = gateway_latest = None

    latest = {"core": core_latest, "gateway": gateway_latest}
    updates = _pick_updates(current, latest)
    target = updates.get("gateway") or updates.get("core")
    payload = {
        "checked": core_latest is not None or gateway_latest is not None,
        "checked_at": int(now),
        "channel": channel,
        "channels": channels,
        "current": current,
        "compat": core_compat(current),
        "latest": latest,
        "updates": updates,
        "update": (
            {
                "version": target,
                "core": updates.get("core"),
                "gateway": updates.get("gateway"),
                "url": _update_url(updates),
            }
            if target
            else None
        ),
        "self_update": self_update_status(updates),
        "install": install_hint(updates, kind),
    }
    # A success is reused for six hours; a failure for five minutes, so an
    # offline gateway costs one timeout per window rather than one per panel
    # load, and a fixed network is picked up without a restart.
    _cache["payload"] = payload
    _cache["at"] = now
    _cache["ttl"] = CACHE_SECONDS if payload["checked"] else FAILURE_CACHE_SECONDS
    return payload


async def published_targets(
    targets: Targets, proxy: str | None = None
) -> list[tuple[str, str]]:
    """The ``(distribution, version)`` pairs PyPI publishes for *targets*.

    A release before the two-distribution split has only the core package;
    asking for the gateway one would make pip fail the whole install.
    """
    from ._vendor.httpclient import AsyncClient

    pinned = _as_targets(targets)
    found: list[tuple[str, str]] = []
    try:
        async with AsyncClient(timeout=8, proxy=proxy) as client:
            for key in ("core", "gateway"):
                version = pinned.get(key)
                if not version:
                    continue
                name = DISTS[key]
                try:
                    response = await client.get(
                        PYPI_RELEASE_JSON.format(name=name, version=version)
                    )
                except Exception:
                    continue
                if response.status_code == 200:
                    found.append((name, version))
    except Exception:
        return found
    return found


def binary_path() -> Path | None:
    """The file this running binary was started from, or ``None``.

    A onefile build runs from an unpacked copy, so ``sys.executable`` is not
    the file an update replaces; Nuitka records the launcher's own path.
    """
    compiled = globals().get("__compiled__")
    argv0 = getattr(compiled, "original_argv0", None) or (
        sys.argv[0] if sys.argv else ""
    )
    if not argv0:
        return None
    found = argv0 if os.sep in argv0 else shutil.which(argv0)
    if not found:
        return None
    path = Path(found).resolve()
    return path if path.is_file() else None


def _binary_gate(pinned: Mapping[str, str]) -> dict[str, Any]:
    """Whether a binary may replace itself with the offered gateway release."""
    if not pinned.get("gateway"):
        # A core-only release has no binary of its own.
        return {"allowed": False, "reason": "no_update"}
    if binary_platform() is None:
        return {"allowed": False, "reason": "unsupported_platform"}
    path = binary_path()
    if path is None or not os.access(path.parent, os.W_OK):
        return {"allowed": False, "reason": "not_writable"}
    return {"allowed": True, "reason": None}


def _staged_name(path: Path) -> Path:
    return path.with_name(f".{path.name}{DOWNLOAD_MARK}{os.getpid()}")


def _remove(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        pass


def cleanup_update_leftovers() -> None:
    """Remove what an earlier binary update left beside this binary.

    Half-downloaded files (a crash or a kill mid-download) go at once.  The
    previous binary, kept for a manual rollback, goes after this one has run
    for :data:`OLD_KEEP_SECONDS`: a process that dies sooner leaves it in place.
    """
    path = binary_path()
    if path is None or install_kind() != "binary":
        return
    for stale in path.parent.glob(f".{path.name}{DOWNLOAD_MARK}*"):
        _remove(stale)
    old = path.with_name(path.name + OLD_SUFFIX)
    if old.exists():
        timer = threading.Timer(OLD_KEEP_SECONDS, _remove, args=(old,))
        timer.daemon = True
        timer.start()


async def _asset_digest(client: Any, version: str, asset: str) -> tuple[str, int]:
    """The ``(sha256, size)`` the release publishes for *asset*.

    Raises:
        RuntimeError: The release lists no such asset, or no digest for it —
            a binary that cannot be checked is not installed.
    """
    response = await client.get(
        RELEASE_API.format(version=version),
        headers={"Accept": "application/vnd.github+json"},
    )
    if response.status_code != 200:
        raise RuntimeError(f"the release list answered HTTP {response.status_code}")
    for entry in response.json().get("assets") or []:
        if entry.get("name") != asset:
            continue
        digest = str(entry.get("digest") or "")
        if not digest.startswith("sha256:"):
            raise RuntimeError(f"the release publishes no sha256 for {asset}")
        return digest.split(":", 1)[1].lower(), int(entry.get("size") or 0)
    raise RuntimeError(f"the release has no asset named {asset}")


async def _download(
    client: Any, url: str, target: Path, expected: str, size: int
) -> None:
    """Stream *url* into *target*, checking the size cap and the sha256."""
    digest = hashlib.sha256()
    received = 0
    response = await client.get(url, stream=True)
    async with response:
        if response.status_code != 200:
            raise RuntimeError(f"the download answered HTTP {response.status_code}")
        with open(target, "wb") as handle:
            async for chunk in response.aiter_bytes(65536):
                received += len(chunk)
                if size and received > size:
                    raise RuntimeError("the download is larger than the release says")
                digest.update(chunk)
                handle.write(chunk)
    if size and received != size:
        raise RuntimeError(f"the download is {received} bytes, expected {size}")
    if digest.hexdigest() != expected:
        raise RuntimeError("the download does not match the published sha256")


async def _smoke(target: Path, version: str) -> None:
    """Run the staged binary's ``--version`` and require the release number."""
    process = await asyncio.create_subprocess_exec(
        str(target),
        "--version",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        output, _ = await asyncio.wait_for(process.communicate(), SMOKE_TIMEOUT)
    except asyncio.TimeoutError:
        process.kill()
        raise RuntimeError("the new binary did not answer --version in time") from None
    text = (output or b"").decode("utf-8", "replace")
    if process.returncode != 0 or version not in text:
        raise RuntimeError(f"the new binary failed its check: {text.strip()[-300:]}")


def _swap(path: Path, staged: Path) -> None:
    """Put *staged* where *path* is, keeping the old file as ``<name>.old``.

    Both moves are renames inside one directory, so a running binary is never
    overwritten in place: Linux and macOS let the old file's inode live on, and
    Windows allows renaming a running executable but not deleting it.  If the
    second move fails the first is undone.
    """
    old = path.with_name(path.name + OLD_SUFFIX)
    _remove(old)
    os.replace(path, old)
    try:
        os.replace(staged, path)
    except OSError:
        os.replace(old, path)
        raise


async def install_binary(
    version: str, proxy: str | None = None, timeout: float = INSTALL_TIMEOUT
) -> dict[str, Any]:
    """Replace this running binary with release *version* of the gateway.

    The file is downloaded beside the running one, checked against the
    release's sha256, run once with ``--version``, and only then swapped in.
    Every failure before the swap leaves the running binary untouched and the
    staged file deleted.  The caller restarts.

    Returns:
        The same shape as :func:`install`; ``targets`` names what the panel
        should wait for (the gateway alone, a binary has its core built in).
    """
    result: dict[str, Any] = {
        "ok": False,
        "output": "",
        "dists": [GATEWAY_DIST],
        "versions": {GATEWAY_DIST: version},
        "targets": {"gateway": version},
    }
    path = binary_path()
    tag = binary_platform()
    if path is None or tag is None:
        result["output"] = "this binary cannot be located or has no release build"
        return result
    asset = BINARY_ASSET.format(
        version=version, platform=tag, exe=".exe" if tag.startswith("windows") else ""
    )
    staged = _staged_name(path)
    from ._vendor.httpclient import AsyncClient

    try:
        async with AsyncClient(timeout=60, proxy=proxy) as client:
            expected, size = await _asset_digest(client, version, asset)
            await asyncio.wait_for(
                _download(
                    client,
                    BINARY_ASSET_URL.format(version=version, asset=asset),
                    staged,
                    expected,
                    size,
                ),
                timeout,
            )
        staged.chmod(path.stat().st_mode | 0o111)
        await _smoke(staged, version)
        _swap(path, staged)
    except Exception as exc:  # noqa: BLE001 - the output is what the operator reads
        _remove(staged)
        result["output"] = f"{type(exc).__name__}: {exc}"[:1000]
        return result
    result["ok"] = True
    result["output"] = (
        f"installed {asset}; the previous binary is {path.name}{OLD_SUFFIX}"
    )
    return result


async def install(
    targets: Targets, proxy: str | None = None, timeout: float = INSTALL_TIMEOUT
) -> dict[str, Any]:
    """Install *targets* — with pip, or by swapping a binary — without restarting.

    The caller decides whether to restart: a failed install leaves the old
    code running and the output says why.

    Args:
        targets: The versions to install, per distribution key, or one version
            for both.
        proxy: The gateway's proxy URL, when one is configured.
        timeout: Seconds before pip is killed.

    Returns:
        ``{"ok": bool, "output": str, "dists": list[str], "versions": dict}`` —
        ``output`` is the tail of pip's combined stdout and stderr, and
        ``versions`` is what each installed distribution was pinned to.
    """
    if install_kind() == "binary":
        version = _as_targets(targets).get("gateway")
        if not version:
            return {
                "ok": False,
                "output": "a binary updates with a gateway release",
                "dists": [],
                "versions": {},
            }
        return await install_binary(version, proxy, timeout)
    pairs = await published_targets(targets, proxy=proxy)
    dists = [name for name, _ in pairs]
    if not pairs:
        wanted = ", ".join(sorted(set(_as_targets(targets).values())))
        return {
            "ok": False,
            "output": f"PyPI publishes no {wanted} release to install",
            "dists": [],
            "versions": {},
        }
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--upgrade",
        "--no-input",
        "--disable-pip-version-check",
        # The wheels are used once and then the process restarts; a copy left
        # in pip's cache is disk the operator never asked for.
        "--no-cache-dir",
    ]
    if proxy:
        command += ["--proxy", proxy]
    command += [f"{name}=={version}" for name, version in pairs]
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
    except OSError as exc:
        return {
            "ok": False,
            "output": f"cannot start pip: {exc}",
            "dists": dists,
            "versions": dict(pairs),
        }
    try:
        output, _ = await asyncio.wait_for(process.communicate(), timeout)
    except asyncio.TimeoutError:
        process.kill()
        return {
            "ok": False,
            "output": f"pip did not finish within {timeout:.0f}s",
            "dists": dists,
            "versions": dict(pairs),
        }
    text = (output or b"").decode("utf-8", "replace")
    return {
        "ok": process.returncode == 0,
        "output": text[-4000:],
        "dists": dists,
        "versions": dict(pairs),
    }


def _command_line() -> list[str]:
    """This process's own argv, for re-executing it unchanged.

    ``/proc/self/cmdline`` is the argument vector the kernel actually started,
    which is what a restart must repeat; ``sys.argv`` loses the interpreter
    wrapper (``python -m``) and the executable path.
    """
    try:
        raw = Path("/proc/self/cmdline").read_bytes()
    except OSError:
        return [sys.executable, "-m", "llm_rosetta_gateway", *sys.argv[1:]]
    parts = [part.decode("utf-8", "replace") for part in raw.split(b"\0") if part]
    return parts or [sys.executable]


def restart_process() -> None:
    """Replace this process image with the same command line.

    ``execv`` keeps the PID, so a supervisor (systemd, Docker) needs no restart
    policy for this to work, and a process without one still comes back.
    Called from a loop callback after the update response has been written.
    """
    if install_kind() == "binary":
        # The unpacked interpreter of a onefile build is not the program; the
        # launcher file is, and it now holds the new release.
        path = binary_path()
        if path is not None:
            os.execv(str(path), [str(path), *sys.argv[1:]])
    os.execv(sys.executable, _command_line())
