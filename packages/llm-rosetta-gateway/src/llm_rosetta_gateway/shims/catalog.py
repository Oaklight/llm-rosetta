"""Manifest sources, and the shims that stand-alone vendors provide.

A provider shim set that left core lives in a shim source repository that
publishes a versioned extension index, ``index.json`` (:data:`SHIM_SOURCES`:
``argonne`` and ``contrib``).  The gateway reads those indexes through
``extensions.sources`` and installs vendors through ``extensions.install``; the Available
view of the admin Shims page lists what a source's index publishes.

:data:`STANDALONE_VENDORS` records the five vendor groups that the 0.14.x
``shims.presets`` keys named.  Two things still read it: the sentence a missing
standalone shim gets (:func:`source_package_advice`, and
:func:`legacy_shim_migration_advice` for an older spelling), which names the
``extensions.install`` entry to declare, and ``llm-rosetta gateway migrate``, which rewrites
an old ``shims.presets`` key into that entry.  The retired-names table
(``llm_rosetta.retired_names``) names the replacement of the older spellings;
a test here keeps the two lists in step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StandaloneVendor:
    """A vendor group a 0.14.x ``shims.presets`` key named.

    Attributes:
        key: The retired preset key (``"alcf"``).
        label: Human-readable name, for a message.
        source: The manifest source that publishes it.
        install: The ``extensions.install`` selector that installs it.
        vendors: The vendors the selector installs.
        shims: Canonical names of the shims those vendors provide.
        repos: The repository URLs that publish the package.
    """

    key: str
    label: str
    source: str
    install: str
    vendors: tuple[str, ...]
    shims: tuple[str, ...]
    repos: tuple[str, ...]

    @property
    def repo_keys(self) -> set[str]:
        """The normalised form of every URL in :attr:`repos`."""
        return {repo_key(url) for url in self.repos}


_GH = "https://github.com/Oaklight/"

#: The five groups ``shims.presets`` named in 0.14.x.
STANDALONE_VENDORS: tuple[StandaloneVendor, ...] = (
    StandaloneVendor(
        "alcf",
        "ALCF",
        "argonne",
        "argonne:alcf",
        ("alcf",),
        (
            "alcf_metis--chat_completions",
            "alcf_minerva--chat_completions",
            "alcf_sophia--chat_completions",
        ),
        (_GH + "llm-rosetta-ext-argonne",),
    ),
    StandaloneVendor(
        "argo",
        "Argo",
        "argonne",
        "argonne:argo",
        ("argo",),
        ("argo--chat_completions", "argo--messages", "argo--open_responses"),
        (_GH + "llm-rosetta-ext-argonne",),
    ),
    StandaloneVendor(
        "free",
        "Free Endpoints",
        "contrib",
        "contrib:tag:tier:free",
        ("kilo_free", "llm7", "opencode_zen_free", "ovhcloud"),
        (
            "kilo_free--chat_completions",
            "llm7--chat_completions",
            "opencode_zen_free--chat_completions",
            "ovhcloud--chat_completions",
        ),
        (_GH + "llm-rosetta-ext-contrib",),
    ),
    StandaloneVendor(
        "asksage",
        "AskSage",
        "argonne",
        "argonne:asksage",
        ("asksage",),
        (
            "asksage--chat_completions",
            "asksage--messages",
            "asksage--open_responses",
            "asksage--google_generate",
            "asksage--embeddings",
        ),
        (_GH + "llm-rosetta-ext-argonne",),
    ),
    StandaloneVendor(
        "opendesign",
        "OpenDesign",
        "contrib",
        "contrib:opendesign",
        ("opendesign",),
        (
            "opendesign--chat_completions",
            "opendesign--messages",
            "opendesign--open_responses",
        ),
        (_GH + "llm-rosetta-ext-contrib",),
    ),
)


def get_standalone(key: str) -> StandaloneVendor | None:
    """The vendor group the retired preset *key* named, or ``None``."""
    for vendor in STANDALONE_VENDORS:
        if vendor.key == key:
            return vendor
    return None


def find_standalone(shim_name: str) -> StandaloneVendor | None:
    """The vendor group whose package provides *shim_name*, or ``None``."""
    for vendor in STANDALONE_VENDORS:
        if shim_name in vendor.shims:
            return vendor
    return None


@dataclass(frozen=True)
class ExternalVendorRef:
    """One vendor whose shim code does not live in this process right now.

    Returned by :func:`external_vendor`, which is the single lookup both a
    vendor that moved out of core (:data:`llm_rosetta.retired_names.MOVED_VENDORS`)
    and a vendor that was always external (:data:`STANDALONE_VENDORS`) answer
    through — same shape, so a consumer applies one policy (never auto-install,
    always warn) to either kind without caring which table it came from.

    Attributes:
        vendor: The vendor name (the shim-name prefix).
        source: The catalogue source key that publishes it (``argonne``/``contrib``).
        install_selector: The exact ``extensions.install`` entry that installs it.
        moved_in: The release that removed the vendor from core, or ``None``
            when the vendor was never bundled in core.
    """

    vendor: str
    source: str
    install_selector: str
    moved_in: str | None = None


def _source_for_repo(repository: str) -> str | None:
    """The catalogue source key that publishes *repository*, or ``None``."""
    key = repo_key(repository)
    for source in SHIM_SOURCES:
        if repo_key(source.repo) == key:
            return source.key
    return None


def _standalone_vendor_name(group: StandaloneVendor, shim_name: str) -> str:
    """Which of *group*'s ``vendors`` actually provides *shim_name*.

    Most groups name one vendor for several shims (``alcf``'s three
    endpoints); the ``free`` tag-group names four vendors, one per shim, in
    the same order as :attr:`StandaloneVendor.shims`.  A name this group's
    ``shims`` does not have (should not happen: the caller already matched
    *shim_name* against it) falls back to the first vendor rather than raise.
    """
    if len(group.vendors) == 1:
        return group.vendors[0]
    try:
        index = group.shims.index(shim_name)
    except ValueError:
        return group.vendors[0]
    return group.vendors[index] if index < len(group.vendors) else group.vendors[0]


def external_vendor(shim_name: str | None) -> ExternalVendorRef | None:
    """The externalized vendor that provides *shim_name*, or ``None``.

    Checks the vendors that moved out of core first
    (:data:`llm_rosetta.retired_names.MOVED_VENDORS`), then the vendors that
    were always external (:data:`STANDALONE_VENDORS`).  Both tables keep their
    own data and their own historical meaning (see their docstrings); this is
    only the one place that reads both and answers in one shape, so every
    externalized vendor gets the same runtime policy regardless of which
    table lists it.

    Args:
        shim_name: A shim name (``"volcengine--chat_completions"``), a bare
            vendor name (``"xai"``), or ``None``.

    Returns:
        The vendor's reference, or ``None`` when *shim_name* belongs to
        neither table.
    """
    if not shim_name:
        return None
    from llm_rosetta.api import retired_names

    moved = retired_names.moved_vendor(shim_name)
    if moved is not None:
        source = _source_for_repo(moved.repository)
        if source is not None:
            return ExternalVendorRef(
                vendor=moved.vendor,
                source=source,
                install_selector=f"{source}:{moved.vendor}",
                moved_in=moved.moved_in,
            )
    group = find_standalone(shim_name)
    if group is not None:
        return ExternalVendorRef(
            vendor=_standalone_vendor_name(group, shim_name),
            source=group.source,
            install_selector=group.install,
            moved_in=None,
        )
    return None


def external_vendor_for_probe(probe_id: str | None) -> ExternalVendorRef | None:
    """The externalized vendor whose ``quota.py`` provides *probe_id*, or ``None``.

    Only a vendor that moved out of core carries a quota probe today; a
    vendor that was always external has none to find.
    """
    if not probe_id:
        return None
    from llm_rosetta.api import retired_names

    moved = retired_names.moved_probe_vendor(probe_id)
    if moved is None:
        return None
    source = _source_for_repo(moved.repository)
    if source is None:
        return None
    return ExternalVendorRef(
        vendor=moved.vendor,
        source=source,
        install_selector=f"{source}:{moved.vendor}",
        moved_in=moved.moved_in,
    )


def legacy_shim_migration_advice(shim_name: str | None) -> str:
    """The sentence to append when a config still spells a renamed shim.

    A shim that moved to a standalone package keeps its name, so a config that
    names it only needs the install declared; a shim that was *renamed* needs
    the canonical spelling too.

    Args:
        shim_name: The shim the provider names, if any.

    Returns:
        The sentence to append, or ``""`` when the name is not a recorded
        older spelling of a standalone vendor's shim.
    """
    if not shim_name:
        return ""
    from llm_rosetta.api import retired_names

    canonical = retired_names.replacement_for(shim_name, retired_names.SHIM)
    vendor = find_standalone(canonical) if canonical else None
    if vendor is None:
        return ""
    return (
        f" Use the canonical shim {canonical!r} with "
        f"extensions.install: ['{vendor.install}'] and configure its connection "
        "defaults."
    )


def source_package_advice(shim_name: str | None) -> str:
    """The sentence to append when a shim belongs to a standalone package.

    Covers the name that is already canonical, where only the install is
    missing; :func:`legacy_shim_migration_advice` covers the older spelling.
    """
    vendor = find_standalone(shim_name) if shim_name else None
    if vendor is None:
        return ""
    return (
        f" The standalone package {vendor.label!r} provides it; declare "
        f"extensions.install: ['{vendor.install}']."
    )


def repo_key(url: str | None) -> str:
    """Normalise a repository URL so two spellings of it compare equal.

    A declaration may carry a trailing slash or a ``.git`` suffix, and GitHub
    answers with or without them; the source list, the update check and the
    catalog all name the same repository, so they key on this form.

    Args:
        url: A repository URL, or ``None``.

    Returns:
        The lowercased URL without a trailing slash or ``.git`` suffix.
    """
    if not url:
        return ""
    out = url.strip().rstrip("/")
    if out.endswith(".git"):
        out = out[:-4]
    return out.lower()


@dataclass(frozen=True)
class ShimSource:
    """A shim source repository that publishes a versioned manifest (#1660).

    Attributes:
        key: The source id, as ``extensions.sources`` and the ``<source>:`` prefix
            of a ``extensions.install`` selector spell it.  It equals the
            manifest's ``source`` field.
        label: Human-readable name.
        repo: The repository URL.
    """

    key: str
    label: str
    repo: str

    @property
    def _owner_repo(self) -> tuple[str, str]:
        owner, name = self.repo.rstrip("/").split("/")[-2:]
        return owner, name

    @property
    def manifest_url(self) -> str:
        """The index URL: ``index.json`` of the repository's latest release."""
        owner, name = self._owner_repo
        return f"https://github.com/{owner}/{name}/releases/latest/download/index.json"

    @property
    def fallback_url(self) -> str | None:
        """The second index URL, or ``None``: a release asset has one home."""
        return None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view."""
        return {
            "key": self.key,
            "label": self.label,
            "repo": self.repo,
            "manifest_url": self.manifest_url,
            "fallback_url": self.fallback_url,
        }


#: The source repositories that publish a manifest.  ``extensions.sources`` names
#: them by key; a URL names any other source.  A vendor's mark and name come
#: from the manifest's release records (``logo`` / ``label``), not from here.
SHIM_SOURCES: tuple[ShimSource, ...] = (
    ShimSource(
        key="argonne",
        label="Argonne",
        repo="https://github.com/Oaklight/llm-rosetta-ext-argonne",
    ),
    ShimSource(
        key="contrib",
        label="Contrib",
        repo="https://github.com/Oaklight/llm-rosetta-ext-contrib",
    ),
)

#: The sources ``extensions.install`` reads when ``extensions.sources`` is not declared.
DEFAULT_SOURCES: tuple[str, ...] = ("contrib", "argonne")


def get_shim_source(key: str) -> ShimSource | None:
    """Return the manifest source with *key*, if any.

    Args:
        key: A source id, e.g. ``"contrib"``.

    Returns:
        The source, or ``None`` for an unknown key.
    """
    for source in SHIM_SOURCES:
        if source.key == key:
            return source
    return None
