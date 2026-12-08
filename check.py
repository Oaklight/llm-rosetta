"""Render ``architecture.html`` in headless Chromium and check every diagram.

The page is self-contained except for the Mermaid CDN.  This script discovers
every ``pre.mmd-src`` panel (so a new diagram needs no change here), waits for
the page to finish rendering, and fails if any panel reports an error.

Usage::

    python check.py /path/to/docs_arch
    python check.py /path/to/docs_arch --shots /tmp/arch-shots

Needs Playwright and a Chromium.  Set ``CHROMIUM`` to override the default
``/usr/bin/chromium``.
"""

from __future__ import annotations

import argparse
import html.parser
import os
import pathlib
import sys

SHOT_DIR_DEFAULT = "/tmp/llm-rosetta-arch-shots"


class DiagramParser(html.parser.HTMLParser):
    """Collect the Mermaid panel keys from the rendered page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.keys: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "pre" and "mmd-src" in (values.get("class") or "").split():
            panel_id = values.get("id") or ""
            if panel_id.startswith("m-"):
                self.keys.append(panel_id[2:])


def discover_keys(page: pathlib.Path) -> list[str]:
    """The panel keys in page order, from the generated HTML."""
    parser = DiagramParser()
    parser.feed(page.read_text(encoding="utf-8"))
    return parser.keys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".", help="the docs_arch checkout")
    parser.add_argument(
        "--shots",
        default=SHOT_DIR_DEFAULT,
        help="directory for one screenshot per diagram",
    )
    args = parser.parse_args()

    root = pathlib.Path(args.root).resolve()
    page = root / "architecture.html"
    if not page.exists():
        print(f"missing {page}", file=sys.stderr)
        return 2

    keys = discover_keys(page)
    if not keys:
        print("no pre.mmd-src panels found", file=sys.stderr)
        return 2

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print(
            "playwright is not installed in this interpreter; "
            "use the llm-rosetta env or run verify.py for static checks",
            file=sys.stderr,
        )
        return 2

    shots = pathlib.Path(args.shots)
    shots.mkdir(parents=True, exist_ok=True)
    chromium = os.environ.get("CHROMIUM", "/usr/bin/chromium")

    failures: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=chromium, args=["--no-sandbox"])
        page_obj = browser.new_page(viewport={"width": 1500, "height": 1000})
        console: list[str] = []
        page_obj.on(
            "console",
            lambda m: console.append(f"{m.type}: {m.text}")
            if m.type in ("error", "warning")
            else None,
        )
        page_obj.on("pageerror", lambda e: console.append(f"pageerror: {e}"))
        page_obj.goto(f"file://{page}")
        try:
            page_obj.wait_for_function(
                "document.body.dataset.done === '1'", timeout=90000
            )
        except Exception as exc:  # noqa: BLE001 - report the timeout, do not hide it
            print(f"render did not finish: {exc}", file=sys.stderr)
            browser.close()
            return 1

        for key in keys:
            result = page_obj.evaluate(
                """(key) => {
                    const stage = document.getElementById('stage-' + key);
                    if (!stage) return {ok: false, err: 'missing stage'};
                    const rendered = stage.querySelector('.rendered');
                    const error = stage.querySelector('pre.error');
                    const svg = rendered ? rendered.querySelector('svg') : null;
                    const box = svg ? svg.getBoundingClientRect() : null;
                    return {
                        ok: !!rendered && !error,
                        err: error ? error.textContent.slice(0, 500) : '',
                        nodes: rendered ? rendered.querySelectorAll('.node').length : 0,
                        edges: rendered ? rendered.querySelectorAll('.edgePath, path.flowchart-link').length : 0,
                        clusters: rendered ? rendered.querySelectorAll('.cluster').length : 0,
                        w: box ? Math.round(box.width) : 0,
                        h: box ? Math.round(box.height) : 0,
                        zoom: (document.getElementById('z-' + key) || {}).textContent || '',
                    };
                }""",
                key,
            )
            status = "ok" if result["ok"] else "FAIL"
            print(
                f"{key:18} {status:4} "
                f"nodes={result['nodes']:3} edges={result['edges']:3} "
                f"clusters={result['clusters']:2} "
                f"svg={result['w']}x{result['h']} zoom={result['zoom']}"
            )
            if not result["ok"]:
                failures.append(f"{key}: {result['err']}")
            element = page_obj.query_selector(f"#stage-{key}")
            if element is not None:
                element.screenshot(path=str(shots / f"{key}.png"))

        if console:
            print("console issues:")
            for line in console[:20]:
                print(f"  {line}")
        else:
            print("console issues: none")
        browser.close()

    if failures:
        print("\nFAILED:")
        for failure in failures:
            print(f"  {failure}")
        return 1
    print(f"\nall {len(keys)} diagrams rendered; screenshots in {shots}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
