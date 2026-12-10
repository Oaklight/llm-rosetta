"""Load admin panel resources from the package.

A/B variant support: ``admin/variants/<name>/`` holds only the files one
experiment changes, not a forked copy of the whole frontend — a lookup
tries that tree first and falls back to the default ``admin/`` one, file by
file.  *variant* is always a string a server-side session assigned
(``middleware.auth.AuthState.create_session``); nothing here trusts it to
name a real directory, and a name that does not resolve to an override
simply serves the default file, so the caller does not have to distinguish
"no variant", "the default variant" and "a variant with no override for
this file" — they all end up in the same branch.
"""

from __future__ import annotations

import importlib.resources
import os
import re

try:  # Python 3.11+
    from importlib.resources.abc import Traversable  # type: ignore
except ImportError:  # Python 3.10 has it only in importlib.abc.
    from importlib.abc import Traversable

_MIME_TYPES = {
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
}

_ALLOWED_PREFIXES = ("css/", "js/")

#: A variant name only ever comes from server config keys
#: (``admin_session.ab_variant``) or the hard-coded default, but it still
#: becomes a path segment below — reject anything that is not a plain
#: identifier rather than trust the caller never to pass through something
#: unexpected.
_VARIANT_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _package() -> Traversable:
    return importlib.resources.files(__package__ or __name__)


def _override_root(variant: str | None) -> Traversable | None:
    """The variant's override directory, or ``None`` for no override at all."""
    if not variant or not _VARIANT_NAME_RE.match(variant):
        return None
    return _package().joinpath("variants", variant)


def load_admin_html(variant: str | None = None) -> str:
    """Return the contents of ``admin.html``, *variant*'s override first.

    Falls back to the default ``admin.html`` when *variant* is unset, not a
    well-formed name, or simply has no override of its own — a variant is
    expected to override only the files one experiment actually changes.
    """
    root = _override_root(variant)
    if root is not None:
        override = root.joinpath("admin.html")
        if override.is_file():
            return override.read_text("utf-8")
    return _package().joinpath("admin.html").read_text("utf-8")


def load_static_file(subpath: str, variant: str | None = None) -> tuple[bytes, str]:
    """Load a static CSS/JS file, *variant*'s override first.

    Returns:
        ``(content_bytes, content_type)`` tuple.

    Raises:
        FileNotFoundError: If the path is invalid or the file doesn't exist
            in the default tree (an invalid or non-overriding *variant*
            still falls back there, same as :func:`load_admin_html`).
    """
    if any(seg == ".." for seg in subpath.split("/")) or not subpath.startswith(
        _ALLOWED_PREFIXES
    ):
        raise FileNotFoundError(subpath)

    ext = os.path.splitext(subpath)[1]
    content_type = _MIME_TYPES.get(ext)
    if not content_type:
        raise FileNotFoundError(subpath)

    root = _override_root(variant)
    if root is not None:
        try:
            data = root.joinpath(subpath).read_bytes()
            return data, content_type
        except (FileNotFoundError, TypeError, IsADirectoryError):
            pass

    try:
        data = _package().joinpath(subpath).read_bytes()
    except (FileNotFoundError, TypeError):
        raise FileNotFoundError(subpath) from None

    return data, content_type
