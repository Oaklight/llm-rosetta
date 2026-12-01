"""Drive the admin panel's MCP and permission-widening controls for real.

The in-process route tests prove the handlers; they do not prove that a
browser can reach the controls, that a save survives the round trip, or that
the running gateway reloaded its policy.  This harness starts a throwaway
gateway (a temporary config, a fresh data directory, an ephemeral port), drives
the panel with Playwright, and asks the live gateway the questions the
acceptance in #1922 is about:

* the widening switch is off, the provider refuses a widening conversion with
  a 400, and after the switch is saved the same request is no longer refused
  with that message;
* the MCP pane states that the settings are operator-only, shows the policy
  defaults, and saves the allowlist and a bound.

Usage::

    python -m tools.admin_settings_check
    python -m tools.admin_settings_check --keep-gateway --out admin-settings-out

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
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROVIDER = "Widening Check"
MODEL = "widening-check"

_FIXTURE_CONFIG: dict[str, Any] = {
    "providers": {
        PROVIDER: {
            "type": "messages",
            # Nothing listens here: a request that gets past the widening gate
            # fails at the connection, which is distinguishable from the 400
            # this check is about.
            "base_url": "http://127.0.0.1:9",
            "api_key": "sk-admin-settings-check",
            "enabled": True,
        },
    },
    "models": {
        MODEL: {
            "provider": PROVIDER,
            "capabilities": ["text", "tools"],
        },
    },
    "server": {"host": "127.0.0.1", "open_on_no_keys": True},
}

# The body test_permission_widening_gateway.py uses: a Responses client asks
# for one tool, and Anthropic Messages cannot state that list.
_WIDENING_BODY: dict[str, Any] = {
    "model": MODEL,
    "input": [{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
    "tools": [
        {"type": "function", "name": name, "parameters": {"type": "object"}}
        for name in ("get_weather", "get_time")
    ],
    "tool_choice": {
        "type": "allowed_tools",
        "mode": "auto",
        "tools": [{"type": "function", "name": "get_weather"}],
    },
}


@dataclass
class Check:
    """One question the harness asks, and the answer it got."""

    name: str
    ok: bool
    detail: str


class Panel:
    """The browser side of the harness, with the checks it makes."""

    def __init__(self, page: Any, base_url: str, out_dir: Path) -> None:
        self.page = page
        self.base_url = base_url
        self.out_dir = out_dir

    def _api(self, path: str, body: Any | None = None) -> Any:
        url = f"{self.base_url}{path}"
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST" if data is not None else "GET",
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())

    def _put(self, path: str, body: Any) -> Any:
        url = f"{self.base_url}{path}"
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="PUT",
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def _widening(self) -> tuple[int, str]:
        url = f"{self.base_url}/v1/responses"
        request = urllib.request.Request(
            url,
            data=json.dumps(_WIDENING_BODY).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status, response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8", "replace")

    def open_panel(self) -> None:
        self.page.goto(f"{self.base_url}/admin", wait_until="domcontentloaded")
        self.page.wait_for_selector(".tab[data-tab='dashboard']", timeout=15_000)
        self.page.wait_for_timeout(300)

    def open_provider_editor(self) -> None:
        self.page.locator(".tab[data-tab='providers']").click()
        self.page.wait_for_selector(
            f"#providerGrid .provider-card[data-provider='{PROVIDER}']",
            timeout=15_000,
        )
        card = self.page.locator(
            f"#providerGrid .provider-card[data-provider='{PROVIDER}']"
        )
        card.get_by_role("button", name="Edit").click()
        self.page.wait_for_selector("#providerModal", state="visible", timeout=10_000)
        # The switch sits beside the other per-endpoint flags, in the
        # Capabilities pane, which the drawer opens on Basic.
        self.page.locator("#provTabCaps").click()
        self.page.wait_for_selector("#provPaneCaps:not([hidden])", timeout=10_000)

    def widening_before(self) -> Check:
        status, text = self._widening()
        refused = status == 400 and "allow_permission_widening" in text
        return Check(
            "widening-refused-before",
            refused,
            f"status {status}, widening named: {'allow_permission_widening' in text}",
        )

    def switch_is_off(self) -> Check:
        self.open_provider_editor()
        self.page.wait_for_selector(
            "#provAllowWidening", state="visible", timeout=10_000
        )
        checked = self.page.locator("#provAllowWidening").is_checked()
        return Check(
            "provider-editor-switch-is-off",
            not checked,
            f"checkbox checked={checked}",
        )

    def turn_switch_on_and_save(self) -> Check:
        self.page.locator("#provAllowWidening").check()
        self.page.locator("#providerModal .panel-foot .btn-primary").click()
        self.page.wait_for_selector("#providerModal", state="hidden", timeout=15_000)
        stored = self._api("/admin/api/config")
        value = stored["providers"][PROVIDER].get("allow_permission_widening")
        return Check(
            "provider-switch-saved",
            value is True,
            f"stored allow_permission_widening={value!r}",
        )

    def widening_after(self) -> Check:
        status, text = self._widening()
        allowed = status != 400 or "allow_permission_widening" not in text
        return Check(
            "widening-allowed-after",
            allowed,
            f"status {status}, widening named: {'allow_permission_widening' in text}",
        )

    def switch_reopens_checked(self) -> Check:
        self.open_provider_editor()
        checked = self.page.locator("#provAllowWidening").is_checked()
        self.page.locator("#providerModal .icon-btn").first.click()
        self.page.wait_for_selector("#providerModal", state="hidden", timeout=10_000)
        return Check(
            "provider-editor-reopens-checked",
            checked,
            f"checkbox checked={checked}",
        )

    def open_mcp_pane(self) -> None:
        self.page.locator("#railSettingsBtn").click()
        self.page.wait_for_selector("#tab-settings", state="visible", timeout=10_000)
        self.page.locator("#settingsNav-mcp").click()
        self.page.wait_for_selector("#settingsPane-mcp.is-active", timeout=10_000)

    def mcp_operator_note(self) -> Check:
        self.open_mcp_pane()
        text = self.page.locator("#settingsPane-mcp").inner_text()
        return Check(
            "mcp-operator-only-stated",
            "Operator-only" in text,
            "the pane states the settings are operator-only"
            if "Operator-only" in text
            else "the operator-only warning is missing",
        )

    def mcp_defaults_shown(self) -> Check:
        self.open_mcp_pane()
        value = self.page.locator("#mcpExec_max_steps").input_value()
        return Check(
            "mcp-exec-defaults-shown",
            value == "8",
            f"max_steps field shows {value!r}",
        )

    def save_mcp(self) -> Check:
        self.open_mcp_pane()
        self.page.locator("#mcpAllowHosts").fill("localhost\n10.0.0.0/8")
        self.page.locator("#mcpExec_max_steps").fill("3")
        with self.page.expect_response(
            lambda response: (
                response.url.endswith("/admin/api/config/mcp")
                and response.request.method == "PUT"
            ),
            timeout=15_000,
        ) as caught:
            self.page.locator("#settingsPane-mcp").get_by_role(
                "button", name="Save"
            ).click()
        status = caught.value.status
        body = caught.value.json()
        stored = self._api("/admin/api/config")["mcp"]
        hosts = stored["fetch"]["allow_hosts"]
        ok = (
            status == 200
            and body.get("mcp", {}).get("exec", {}).get("max_steps") == 3
            and hosts == ["10.0.0.0/8", "localhost"]
            and stored["exec"]["max_steps"] == 3
        )
        return Check(
            "mcp-saved",
            ok,
            f"PUT {status}; stored hosts={hosts}, max_steps={stored['exec']['max_steps']}",
        )

    def mcp_values_reopen(self) -> Check:
        self.open_mcp_pane()
        # The save reloads the config and repaints from the response, so a
        # second visit shows the stored values, not the pre-save defaults.
        self.page.locator("#settingsNav-mcp").click()
        self.page.wait_for_timeout(300)
        hosts = self.page.locator("#mcpAllowHosts").input_value()
        steps = self.page.locator("#mcpExec_max_steps").input_value()
        lines = {line.strip() for line in hosts.splitlines() if line.strip()}
        ok = lines == {"localhost", "10.0.0.0/8"} and steps == "3"
        return Check(
            "mcp-values-reopen",
            ok,
            f"textarea={hosts!r}, max_steps={steps!r}",
        )

    def screenshot(self, name: str) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.page.screenshot(path=str(self.out_dir / f"{name}.png"), full_page=True)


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


@contextmanager
def running_gateway(*, keep: bool = False, timeout: float = 30.0) -> Iterator[str]:
    """Run a throwaway gateway configured for both checks; yield its URL."""
    workdir = Path(tempfile.mkdtemp(prefix="admin-settings-"))
    config = workdir / "config.jsonc"
    config.write_text(json.dumps(_FIXTURE_CONFIG, indent=2), encoding="utf-8")
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    log_path = workdir / "gateway.log"
    log = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from llm_rosetta_gateway import main; main()",
            "--config",
            str(config),
            "--port",
            str(port),
            "--data-dir",
            str(workdir / "data"),
            "--no-banner",
            "--log-level",
            "warning",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log.flush()
                raise RuntimeError(
                    f"gateway exited with {proc.returncode} before it was healthy:\n"
                    f"{log_path.read_text(encoding='utf-8', errors='replace')}"
                )
            if _healthy(base_url):
                break
            time.sleep(0.1)
        else:
            raise RuntimeError(
                f"gateway did not answer /health within {timeout:g}s; log: {log_path}"
            )
        yield base_url
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=10)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5)
        log.close()
        if keep:
            print(f"gateway workdir kept at {workdir}", file=sys.stderr)
        else:
            shutil.rmtree(workdir, ignore_errors=True)


def _run_checks(page: Any, base_url: str, out_dir: Path) -> list[Check]:
    from playwright.sync_api import Error as PlaywrightError

    panel = Panel(page, base_url, out_dir)
    checks: list[Check] = []
    try:
        panel.open_panel()
        checks.append(panel.widening_before())
        checks.append(panel.switch_is_off())
        panel.screenshot("provider-editor-before")
        checks.append(panel.turn_switch_on_and_save())
        checks.append(panel.widening_after())
        checks.append(panel.switch_reopens_checked())
        checks.append(panel.mcp_operator_note())
        checks.append(panel.mcp_defaults_shown())
        panel.screenshot("mcp-pane")
        checks.append(panel.save_mcp())
        checks.append(panel.mcp_values_reopen())
        panel.screenshot("mcp-pane-saved")
    except PlaywrightError as exc:
        checks.append(Check("browser", False, str(exc)))
    return checks


def _report(checks: list[Check], out_dir: Path) -> int:
    failed = [check for check in checks if not check.ok]
    lines = []
    for check in checks:
        mark = "PASS" if check.ok else "FAIL"
        lines.append(f"{mark} {check.name}: {check.detail}")
    text = "\n".join(lines)
    print(text)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.txt").write_text(text + "\n", encoding="utf-8")
    return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the checks and return the process exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m tools.admin_settings_check",
        description=(
            "Drive the admin panel's MCP and permission-widening controls "
            "against a throwaway gateway."
        ),
    )
    parser.add_argument(
        "--out",
        default="admin-settings-out",
        help="directory for the report and screenshots (default: %(default)s)",
    )
    parser.add_argument(
        "--keep-gateway",
        action="store_true",
        help="keep the disposable gateway's config, data and log on disk",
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

    try:
        with running_gateway(keep=args.keep_gateway) as base_url:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True)
                page = browser.new_page(viewport={"width": 1280, "height": 900})
                try:
                    checks = _run_checks(page, base_url, out_dir)
                finally:
                    browser.close()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return _report(checks, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
