"""Static checks for the generated architecture page.

This runs without a browser.  It parses ``architecture.html`` and checks:

* duplicate element ids;
* every internal ``#anchor`` resolves;
* every section has a TOC link and every TOC link points at a section;
* every ``pre.mmd-src`` panel has a non-empty source, a known Mermaid diagram
  type, and the stage / zoom elements the renderer expects;
* no ``{{placeholder}}`` is left unresolved;
* for ``flowchart`` sources, ``subgraph`` and ``end`` are balanced.

The browser render check is ``check.py``.

Usage::

    python verify.py .
"""

from __future__ import annotations

import html.parser
import pathlib
import re
import sys

KNOWN_DIAGRAM_TYPES = {
    "architecture",
    "block",
    "classDiagram",
    "erDiagram",
    "flowchart",
    "gantt",
    "gitGraph",
    "graph",
    "journey",
    "kanban",
    "mindmap",
    "packet",
    "pie",
    "quadrantChart",
    "sequenceDiagram",
    "stateDiagram",
    "stateDiagram-v2",
    "timeline",
    "xychart",
}


class PageParser(html.parser.HTMLParser):
    """Collect ids, internal anchors, sections and Mermaid panels."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: list[str] = []
        self.hrefs: list[str] = []
        self.sections: list[str] = []
        self.toc_hrefs: list[str] = []
        self.mermaid: list[dict[str, str]] = []
        self._pre: dict[str, str] | None = None
        self._pre_text: list[str] = []
        self._in_toc = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        element_id = values.get("id")
        if element_id:
            self.ids.append(element_id)
        if tag == "a" and values.get("href", "").startswith("#"):
            self.hrefs.append(values["href"])
            if self._in_toc:
                self.toc_hrefs.append(values["href"])
        if tag == "nav" and "toc" in (values.get("class") or "").split():
            self._in_toc = True
        if tag == "section" and element_id:
            self.sections.append(element_id)
        if tag == "pre" and "mmd-src" in (values.get("class") or "").split():
            self._pre = {"id": element_id or "", "class": values.get("class", "")}
            self._pre_text = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "nav" and self._in_toc:
            self._in_toc = False
        if tag == "pre" and self._pre is not None:
            self._pre["source"] = "".join(self._pre_text)
            self.mermaid.append(self._pre)
            self._pre = None
            self._pre_text = []

    def handle_data(self, data: str) -> None:
        if self._pre is not None:
            self._pre_text.append(data)


def first_type(source: str) -> str:
    """The first meaningful token of a Mermaid source, skipping frontmatter."""
    lines = source.splitlines()
    in_frontmatter = False
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("%%"):
            continue
        if stripped == "---":
            in_frontmatter = not in_frontmatter
            continue
        if in_frontmatter:
            continue
        return stripped.split()[0].rstrip(";")
    return ""


def main() -> int:
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    page = root / "architecture.html"
    if not page.exists():
        print(f"missing {page}", file=sys.stderr)
        return 2

    text = page.read_text(encoding="utf-8")
    parser = PageParser()
    parser.feed(text)

    errors: list[str] = []
    ids = parser.ids
    if len(ids) != len(set(ids)):
        seen: set[str] = set()
        for element_id in ids:
            if element_id in seen:
                errors.append(f"duplicate id: {element_id!r}")
            seen.add(element_id)

    id_set = set(ids)
    for href in parser.hrefs:
        target = href[1:]
        if target and target not in id_set:
            errors.append(f"internal link has no target: {href}")

    for section in parser.sections:
        if f"#{section}" not in parser.toc_hrefs:
            errors.append(f"section has no TOC link: {section}")
    for href in parser.toc_hrefs:
        if href[1:] not in parser.sections:
            errors.append(f"TOC link is not a section: {href}")

    if "{{" in text or "}}" in text:
        errors.append("unresolved {{placeholder}} remains in the page")

    for panel in parser.mermaid:
        key = panel["id"][2:] if panel["id"].startswith("m-") else panel["id"]
        source = panel.get("source", "")
        if not source.strip():
            errors.append(f"{key}: empty Mermaid source")
            continue
        diagram_type = first_type(source)
        if diagram_type not in KNOWN_DIAGRAM_TYPES:
            errors.append(f"{key}: unknown Mermaid diagram type {diagram_type!r}")
        for expected in (f"stage-{key}", f"z-{key}"):
            if expected not in id_set:
                errors.append(f"{key}: missing element {expected!r}")
        if f'data-target="{key}"' not in text:
            errors.append(f"{key}: missing zoom input data-target")
        if diagram_type in ("flowchart", "graph"):
            opens = len(re.findall(r"^\s*subgraph\b", source, re.MULTILINE))
            closes = len(re.findall(r"^\s*end\s*$", source, re.MULTILINE))
            if opens != closes:
                errors.append(
                    f"{key}: flowchart subgraph/end mismatch ({opens} opens, {closes} closes)"
                )

    if "http" not in text:
        errors.append("page does not mention http")

    print(
        f"parsed {page.name}: {len(parser.sections)} sections, "
        f"{len(ids)} ids, {len(parser.hrefs)} internal links, "
        f"{len(parser.mermaid)} Mermaid panels"
    )
    if errors:
        print("\nFAILED:")
        for error in errors:
            print(f"  {error}")
        return 1
    print("OK: ids, anchors, TOC, Mermaid headers and subgraph balance")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
