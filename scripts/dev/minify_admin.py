#!/usr/bin/env python3
"""Minify the admin panel's CSS in place, for a smaller wheel.

Content-only minification: comments and whitespace are stripped, but no
file is renamed and no selector or custom-property name changes.

JS is deliberately **not** minified here. Both lightweight candidates
tried (`rjsmin` 1.3.0 and `jsmin` 3.0.1) corrupt a construct that exists
in this tree today — two adjacent statements with no semicolon between
them, the first ending in a regex literal with escaped slashes (e.g.
``admin/js/tabs/shims-page.js``'s
``const isUrl = (s) => /^https?:\\/\\//i.test(s || '');`` immediately
followed by ``const shortRepo = (url) => ...``): both libraries merge the
two lines and, while doing so, misjudge where the regex literal ends,
eating part of the first statement and producing a syntax error. Minified
JS is unreliable until a safer tool is found, so `admin/js` stays
untouched; see the PR this script shipped in for the measured repro and
the fallback decision.

Backup/restore follows the same idiom ``make build-wheel`` already uses for
the package `__init__.py` files: back up, mutate in place, and let the
caller restore from the backup (or wrap the call in its own
``trap ... EXIT``).

Usage:
    python scripts/dev/minify_admin.py            # minify in place
    python scripts/dev/minify_admin.py --backup-to /tmp/admin-backup
    python scripts/dev/minify_admin.py --restore-from /tmp/admin-backup
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import rcssmin

#: CSS comments cannot nest or contain `/*`, so this reliably strips them
#: without a real parser — used only to validate rcssmin's output below,
#: never to minify (``rcssmin.cssmin`` already handles the real work, and
#: handles the small cases this misses, like a comment-looking string).
_CSS_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)

ADMIN = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "llm-rosetta-gateway"
    / "src"
    / "llm_rosetta_gateway"
    / "admin"
)

#: (source subdirectory, glob, minifier) — the pairs this script walks.
#: CSS only — see the module docstring for why JS is excluded.
_TARGETS = ((ADMIN / "css", "*.css", rcssmin.cssmin),)


def _files() -> list[Path]:
    found: list[Path] = []
    for directory, pattern, _minify in _TARGETS:
        found.extend(sorted(directory.rglob(pattern)))
    return found


def backup(backup_to: Path) -> None:
    """Copy every targeted file to *backup_to*, mirroring its relative path."""
    for path in _files():
        dest = backup_to / path.relative_to(ADMIN)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)


def restore(restore_from: Path) -> None:
    """Copy every file under *restore_from* back over the admin tree."""
    for path in restore_from.rglob("*"):
        if path.is_dir():
            continue
        dest = ADMIN / path.relative_to(restore_from)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)


class MinifyCorrupted(Exception):
    """A minified file's brace balance no longer matches its source.

    No JS test exercises the CSS this script changes (``modules-load.
    test.mjs`` only imports `.js` files), so this is the only automated
    check standing between a minifier bug and a broken shipped stylesheet
    — it is what caught `rjsmin` mangling a regex literal during this
    script's own development, applied here to the CSS side.
    """


def _brace_balance(text: str) -> tuple[int, int]:
    """``(open, close)`` brace counts, comments excluded."""
    stripped = _CSS_COMMENT.sub("", text)
    return stripped.count("{"), stripped.count("}")


def minify() -> tuple[int, int]:
    """Minify every targeted file in place; return ``(before, after)`` bytes.

    Raises:
        MinifyCorrupted: A file's brace balance changed beyond what its own
            comments account for — nothing is written past the first such
            file, so a partially-minified tree is never left behind.
    """
    before = after = 0
    written: list[tuple[Path, str]] = []
    for directory, pattern, fn in _TARGETS:
        for path in sorted(directory.rglob(pattern)):
            text = path.read_text(encoding="utf-8")
            minified = fn(text)
            if _brace_balance(text) != _brace_balance(minified):
                raise MinifyCorrupted(
                    f"{path.relative_to(ADMIN)}: brace balance changed by "
                    "minification — refusing to write a corrupted tree"
                )
            before += len(text.encode("utf-8"))
            after += len(minified.encode("utf-8"))
            written.append((path, minified))
    for path, minified in written:
        path.write_text(minified, encoding="utf-8")
    return before, after


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--backup-to",
        type=Path,
        help="copy the admin css tree here, then minify in place",
    )
    group.add_argument(
        "--restore-from",
        type=Path,
        help="copy a tree saved by --backup-to back over admin/css",
    )
    args = parser.parse_args(argv)

    if args.restore_from is not None:
        if not args.restore_from.is_dir():
            print(f"no backup at {args.restore_from}", file=sys.stderr)
            return 1
        restore(args.restore_from)
        print(f"restored admin/css from {args.restore_from}")
        return 0

    if args.backup_to is not None:
        args.backup_to.mkdir(parents=True, exist_ok=True)
        backup(args.backup_to)
        print(f"backed up admin/css to {args.backup_to}")

    before, after = minify()
    saved = before - after
    pct = (saved / before * 100) if before else 0.0
    print(f"admin/css: {before} -> {after} bytes (-{saved}, -{pct:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
