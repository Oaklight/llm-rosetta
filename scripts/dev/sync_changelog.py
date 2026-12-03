#!/usr/bin/env python3
"""Copy the docs changelogs into the gateway package for a local build.

The release workflows do the same against the docs branches, so a wheel from
PyPI carries the changelog the admin panel shows after an update.  A source
checkout has no copy, and the panel's "what changed" dialog stays closed
without one — run this before testing it.

The bundled file is truncated to the last ``--keep`` version sections: the
admin panel's changelog viewer (``admin/js/core/changelog.js``
``parseChangelog()``) only ever extracts the one ``## v<version>`` section
matching the running version and stops at the next ``## v`` heading, so it
never reads older history — a version outside the kept window already falls
back to the panel's pre-existing "no changelog" state.  Any ``## [...]``
heading before the first ``## v`` (an ``[Unreleased]`` section) is always
kept, since it precedes every version section.

Usage:
    python scripts/dev/sync_changelog.py
    python scripts/dev/sync_changelog.py --docs-en ../docs_en --docs-zh ../docs_zh
    python scripts/dev/sync_changelog.py --keep 5
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PACKAGE = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "llm-rosetta-gateway"
    / "src"
    / "llm_rosetta_gateway"
)

_VERSION_HEADING = re.compile(r"^## v", re.MULTILINE)

DEFAULT_KEEP = 10


def truncate(text: str, keep: int) -> str:
    """Keep every ``## v`` section up to and including the *keep*-th one.

    Anything before the first ``## v`` heading (an ``[Unreleased]`` section,
    say) is always kept, since the admin panel's parser only ever reads the
    one section matching its own version and never walks past the next
    ``## v`` heading to reach it.
    """
    starts = [m.start() for m in _VERSION_HEADING.finditer(text)]
    if len(starts) <= keep:
        return text
    return text[: starts[keep]]


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs-en", type=Path, default=root / "docs_en")
    parser.add_argument("--docs-zh", type=Path, default=root / "docs_zh")
    parser.add_argument(
        "--keep",
        type=int,
        default=DEFAULT_KEEP,
        help=f"versioned sections to keep, beyond [Unreleased] (default {DEFAULT_KEEP})",
    )
    args = parser.parse_args(argv)

    sources = {"en": args.docs_en, "zh": args.docs_zh}
    written: list[tuple[Path, int, int]] = []
    for lang, worktree in sources.items():
        source = worktree / "docs" / "changelog.md"
        if not source.is_file():
            print(
                f"missing {source} — check the {worktree.name} worktree out first",
                file=sys.stderr,
            )
            return 1
        target = PACKAGE / f"CHANGELOG.{lang}.md"
        full_text = source.read_text(encoding="utf-8")
        text = truncate(full_text, args.keep)
        target.write_text(text, encoding="utf-8")
        written.append(
            (target, len(full_text.encode("utf-8")), len(text.encode("utf-8")))
        )

    for target, before, after in written:
        print(f"{target.relative_to(root)}  {before} -> {after} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
