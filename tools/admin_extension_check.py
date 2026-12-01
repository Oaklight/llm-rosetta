"""Drive one extension panel on a real gateway: image, disable, restart, orphan.

The in-process tests prove the record, the filter and the routes.  This
harness starts a throwaway gateway (a temporary config, data directory and
extensions directory), installs an ``antigravity`` extension **outside** the
extensions directory (a folder under ``site-packages``, the pip-package case),
and asks the live gateway the questions #1923 is about:

* the panel shows the row with its origin and version, says why a removal is
  not possible, and offers disable;
* a disable stops the shim resolving, and it stays stopped across a restart;
  an enable brings it back, and it survives a restart too;
* a reload after the folder disappears leaves the shim as an orphan: the panel
  marks it "no installation record" and offers disable (through
  ``shims.disabled``);
* the source catalogue marks a vendor core already provides as ``skipped``,
  agreeing with its own ``core_provides``.

A local loopback HTTP server serves the manifest source; nothing reaches the
network.

Usage::

    python -m tools.admin_extension_check
    python -m tools.admin_extension_check --keep-gateway --out admin-extension-out

Requires Playwright (``pip install 'playwright>=1.40,<2'`` and
``python -m playwright install chromium``).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from llm_rosetta.contracts import IR_VERSION, SURFACE_VERSION

EXT_ID = "antigravity"
SHIM = "antigravity--chat_completions"
VERSION = "0.0.1"


@dataclass
class Check:
    """One question the harness asks, and the answer it got."""

    name: str
    ok: bool
    detail: str


def _extension_files() -> dict[str, str]:
    """The files of a minimal ``antigravity`` extension."""
    return {
        "plugin.yaml": (
            f"id: {EXT_ID}\n"
            f"name: {EXT_ID}\n"
            f"version: {VERSION}\n"
            "maturity: beta\n"
            "requires:\n"
            f"  surface: {SURFACE_VERSION}\n"
            f"  ir: {IR_VERSION}\n"
            "provides:\n"
            f"  shims: [{SHIM}]\n"
        ),
        "llm/chat_completions/provider.yaml": (
            f"name: {SHIM}\n"
            "format: chat_completions\n"
            "model_type: llm\n"
            "connection:\n"
            "  base_url: https://antigravity.invalid\n"
            "  api_key_env: ANTIGRAVITY_KEY\n"
            "  transport: chat_completions\n"
        ),
    }


def _write_extension(root: Path) -> Path:
    """Write the extension under ``<root>/llm_rosetta_ext/<id>``; return the root."""
    folder = root / "llm_rosetta_ext" / EXT_ID
    for name, text in _extension_files().items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


class _IndexHandler(BaseHTTPRequestHandler):
    """Serve the manifest index the source catalogue reads."""

    index: dict[str, Any] = {}

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def do_GET(self) -> None:  # noqa: N802 - http.server's spelling
        body = json.dumps(self.index).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextmanager
def _index_server(port: int) -> Iterator[str]:
    """Serve a manifest index for ``antigravity`` on loopback; yield its URL."""
    handler = type("_Handler", (_IndexHandler,), {})
    handler.index = {
        "index_version": 1,
        "source": "local",
        "generated_at": "2026-01-01T00:00:00Z",
        "extensions": {
            EXT_ID: [
                {
                    "version": VERSION,
                    "url": f"http://127.0.0.1:{port}/{EXT_ID}-{VERSION}.whl",
                    "sha256": "0" * 64,
                    "surface": SURFACE_VERSION,
                    "ir": IR_VERSION,
                    "shims": [SHIM],
                    "tags": [],
                    "maturity": "beta",
                }
            ]
        },
    }
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/index.json"
    finally:
        server.shutdown()
        server.server_close()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _healthy(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=0.5) as response:
            return 200 <= response.status < 300
    except (urllib.error.URLError, OSError):
        return False


class Gateway:
    """A gateway process over one work directory, restartable."""

    def __init__(self, workdir: Path, index_url: str) -> None:
        self.workdir = workdir
        self.index_url = index_url
        self.config = workdir / "config.jsonc"
        self.log_path = workdir / "gateway.log"
        self.data_dir = workdir / "data"
        self.extensions_dir = workdir / "extensions"
        self.site_dir = workdir / "site-packages"
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.proc: subprocess.Popen[bytes] | None = None
        self._log = None

    def prepare(self) -> None:
        self.config.write_text(
            json.dumps(
                {
                    "providers": {},
                    "models": {},
                    "server": {"host": "127.0.0.1", "open_on_no_keys": True},
                    "shims": {"sources": [{"url": self.index_url}]},
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def start(self) -> None:
        import llm_rosetta_gateway

        src = Path(llm_rosetta_gateway.__file__).resolve().parents[1]
        core = Path(__import__("llm_rosetta").__file__).resolve().parents[1]
        env = dict(os.environ)
        env["LLM_ROSETTA_EXTENSIONS_DIR"] = str(self.extensions_dir)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(self.site_dir), str(core), str(src), env.get("PYTHONPATH", "")]
        ).strip(os.pathsep)
        self._log = self.log_path.open("a", encoding="utf-8")
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "from llm_rosetta_gateway import main; main()",
                "--config",
                str(self.config),
                "--port",
                str(self.port),
                "--data-dir",
                str(self.data_dir),
                "--no-banner",
                "--log-level",
                "warning",
            ],
            stdout=self._log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self._log.flush()
                raise RuntimeError(
                    f"gateway exited early:\n{self.log_path.read_text(errors='replace')}"
                )
            if _healthy(self.base_url):
                return
            time.sleep(0.1)
        raise RuntimeError("gateway did not answer /health within 30s")

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=10)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=5)
        self.proc = None
        if self._log is not None:
            self._log.close()
            self._log = None

    def restart(self) -> None:
        self.stop()
        self.start()

    def get(self, path: str) -> Any:
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=30) as r:
            return json.loads(r.read())

    def post(self, path: str, body: Any) -> tuple[int, Any]:
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def shim_names(self) -> set[str]:
        return {row["name"] for row in self.get("/admin/api/config/shims")["shims"]}

    def extension_row(self) -> dict[str, Any] | None:
        rows = self.get("/admin/api/extensions")["extensions"]
        return next((row for row in rows if row["id"] == EXT_ID), None)


class Panel:
    """The browser side of the harness."""

    def __init__(self, page: Any, gateway: Gateway, out_dir: Path) -> None:
        self.page = page
        self.gateway = gateway
        self.out_dir = out_dir

    def open_shims(self, view: str = "sources") -> None:
        self.page.goto(f"{self.gateway.base_url}/admin", wait_until="domcontentloaded")
        self.page.wait_for_selector(".tab[data-tab='dashboard']", timeout=15_000)
        self.page.locator(".tab[data-tab='shims']").click()
        self.page.wait_for_selector("#shimPageSeg", timeout=10_000)
        self.page.locator(f"#shimPageSeg [data-view='{view}']").click()

    def open_sources(self) -> None:
        self.open_shims("sources")
        self.page.wait_for_selector(
            f"#shimExtensionRows .ext-row[data-extension='{EXT_ID}']", timeout=20_000
        )

    def row(self) -> Any:
        return self.page.locator(f"#ext-row-{EXT_ID}")

    def image_row(self) -> Check:
        self.open_sources()
        text = self.row().inner_text()
        remove = self.row().get_by_role("button", name="Remove", exact=False).count()
        disable = self.row().get_by_role("button", name="Disable", exact=False).count()
        ok = VERSION in text and "pip package" in text and remove == 0 and disable == 1
        return Check(
            "image-row-shows-origin-version-and-disable",
            ok,
            f"version shown: {VERSION in text}; pip origin: {'pip package' in text}; "
            f"remove buttons: {remove}; disable buttons: {disable}",
        )

    def disable_image(self) -> Check:
        self.row().get_by_role("button", name="Disable", exact=False).click()
        self.page.wait_for_timeout(800)
        stored = json.loads(self.gateway.config.read_text(encoding="utf-8"))
        section = stored.get("extensions")
        disabled = section.get("disabled") if isinstance(section, dict) else None
        record = self.gateway.extension_row() or {}
        shim_gone = SHIM not in self.gateway.shim_names()
        ok = disabled == [EXT_ID] and record.get("disabled") is True and shim_gone
        return Check(
            "disable-writes-record-and-drops-shim",
            ok,
            f"extensions.disabled={disabled!r}; record disabled="
            f"{record.get('disabled')}; shim loaded={not shim_gone}",
        )

    def row_is_disabled(self) -> Check:
        self.open_sources()
        text = self.row().inner_text().lower()
        enable = self.row().get_by_role("button", name="Enable", exact=False).count()
        return Check(
            "row-reports-disabled",
            "disabled" in text and enable == 1,
            f"disabled tag: {'disabled' in text}; enable buttons: {enable}",
        )

    def enable_image(self) -> Check:
        self.row().get_by_role("button", name="Enable", exact=False).click()
        self.page.wait_for_timeout(1500)
        shim_back = SHIM in self.gateway.shim_names()
        return Check(
            "enable-brings-the-shim-back", shim_back, f"shim loaded={shim_back}"
        )

    def source_vendor_state(self) -> Check:
        """The source card agrees with core_provides (#1923)."""
        self.open_shims("available")
        card = self.page.locator(f"[data-srcvendor$=':{EXT_ID}']")
        card.first.wait_for(timeout=20_000)
        text = card.first.inner_text()
        skipped = "skipped" in text.lower()
        return Check(
            "source-vendor-is-skipped-not-available",
            skipped,
            f"vendor card says skipped: {skipped}",
        )

    def source_links_to_row(self) -> Check:
        """The vendor row's Manage button jumps to the extension row (#1923)."""
        card = self.page.locator(f"[data-srcvendor$=':{EXT_ID}']").first
        card.locator(".shim-card-head").click()
        manage = card.get_by_role("button", name="Manage", exact=False)
        if manage.count() == 0:
            return Check("source-vendor-links-to-row", False, "no Manage button")
        manage.first.click()
        self.page.wait_for_selector(
            f"#ext-row-{EXT_ID}", state="visible", timeout=10_000
        )
        flashed = self.page.evaluate(
            f"document.getElementById('ext-row-{EXT_ID}').classList.contains('is-flash')"
        )
        return Check(
            "source-vendor-links-to-row", bool(flashed), f"row flashed: {flashed}"
        )

    def orphan_row(self) -> Check:
        """After the folder is gone and the shims reload, the leftover is marked."""
        shutil.rmtree(self.gateway.site_dir / "llm_rosetta_ext" / EXT_ID)
        self.gateway.post("/admin/api/config/shims/reload", {})
        row = next(
            (
                item
                for item in self.gateway.get("/admin/api/config/shims")["shims"]
                if item["name"] == SHIM
            ),
            None,
        )
        self.open_sources()
        text = self.row().inner_text()
        disable = self.row().get_by_role("button", name="Disable", exact=False).count()
        ok = (
            row is not None
            and row["origin"] == "orphan"
            and "no installation record" in text
            and disable == 1
        )
        return Check(
            "orphan-is-marked-and-can-be-disabled",
            ok,
            f"inventory origin={row['origin'] if row else None!r}; "
            f"panel says no record: {'no installation record' in text}; "
            f"disable buttons: {disable}",
        )

    def disable_orphan(self) -> Check:
        self.row().get_by_role("button", name="Disable", exact=False).click()
        self.page.wait_for_timeout(800)
        stored = self.gateway.get("/admin/api/config")
        names = (
            stored.get("shims", {}).get("disabled")
            if isinstance(stored.get("shims"), dict)
            else None
        )
        gone = SHIM not in self.gateway.shim_names()
        return Check(
            "orphan-disable-writes-shims-disabled",
            names == [SHIM] and gone,
            f"shims.disabled={names!r}; shim loaded={not gone}",
        )

    def screenshot(self, name: str) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(self.out_dir / f"{name}.png"), full_page=True)


def _run(page: Any, gateway: Gateway, out_dir: Path) -> list[Check]:
    from playwright.sync_api import Error as PlaywrightError

    panel = Panel(page, gateway, out_dir)
    checks: list[Check] = []
    try:
        panel.open_sources()
        checks.append(panel.image_row())
        checks.append(panel.source_vendor_state())
        checks.append(panel.source_links_to_row())
        panel.screenshot("extension-image-row")
        checks.append(panel.disable_image())
        checks.append(panel.row_is_disabled())
        panel.screenshot("extension-disabled")

        gateway.restart()
        checks.append(
            Check(
                "disabled-survives-restart",
                SHIM not in gateway.shim_names(),
                f"shim loaded after restart={SHIM in gateway.shim_names()}",
            )
        )
        panel.open_sources()
        checks.append(panel.row_is_disabled())
        checks.append(panel.enable_image())

        gateway.restart()
        checks.append(
            Check(
                "enabled-survives-restart",
                SHIM in gateway.shim_names(),
                f"shim loaded after restart={SHIM in gateway.shim_names()}",
            )
        )
        panel.open_sources()
        checks.append(panel.orphan_row())
        panel.screenshot("extension-orphan")
        checks.append(panel.disable_orphan())
    except PlaywrightError as exc:
        checks.append(Check("browser", False, str(exc)))
    return checks


def _report(checks: list[Check], out_dir: Path) -> int:
    lines = [
        f"{'PASS' if check.ok else 'FAIL'} {check.name}: {check.detail}"
        for check in checks
    ]
    text = "\n".join(lines)
    print(text)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.txt").write_text(text + "\n", encoding="utf-8")
    return 1 if any(not check.ok for check in checks) else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the checks and return the process exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m tools.admin_extension_check",
        description=(
            "Drive the extension panel against a throwaway gateway: an image "
            "extension, disable/enable across restarts, and an orphaned shim."
        ),
    )
    parser.add_argument(
        "--out",
        default="admin-extension-out",
        help="directory for the report and screenshots (default: %(default)s)",
    )
    parser.add_argument(
        "--keep-gateway",
        action="store_true",
        help="keep the disposable gateway's files on disk",
    )
    args = parser.parse_args(argv)
    out_dir = Path(args.out)

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print(
            "error: Playwright is not installed; run `pip install "
            "'playwright>=1.40,<2'` and then `python -m playwright install chromium`.",
            file=sys.stderr,
        )
        return 2

    workdir = Path(tempfile.mkdtemp(prefix="admin-extension-"))
    gateway = Gateway(workdir, index_url="")
    gateway.prepare()
    _write_extension(gateway.site_dir)
    try:
        with _index_server(_free_port()) as index_url:
            gateway.index_url = index_url
            gateway.prepare()
            gateway.start()
            try:
                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch(headless=True)
                    page = browser.new_page(viewport={"width": 1280, "height": 900})
                    try:
                        checks = _run(page, gateway, out_dir)
                    finally:
                        browser.close()
            finally:
                gateway.stop()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        if args.keep_gateway:
            print(f"gateway workdir kept at {workdir}", file=sys.stderr)
        else:
            shutil.rmtree(workdir, ignore_errors=True)
    return _report(checks, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
