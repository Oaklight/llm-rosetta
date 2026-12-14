"""``gateway update``: what it reports, when it asks, and what it installs.

The command reads the same probe as the admin panel, so these tests replace
that probe and pip itself; none of them reaches an index or an environment.
"""

from __future__ import annotations

import io
import sys

import pytest

from llm_rosetta_gateway import cli, updates


def _payload(**over):
    payload = {
        "channel": "prerelease",
        "current": {"core": "0.14.0rc1", "gateway": "0.14.0rc1"},
        "latest": {"core": "0.14.0rc2", "gateway": "0.14.0rc2"},
        "update": {"version": "0.14.0rc2"},
        "install": {
            "kind": "pip",
            "command": "pip install --pre --upgrade x",
            "url": None,
        },
    }
    payload.update(over)
    return payload


@pytest.fixture
def probe(monkeypatch):
    seen: dict = {"payload": _payload(), "installed": None, "ok": True}

    async def fake_check(proxy=None, *, force=False):
        return seen["payload"]

    async def fake_install(targets, proxy=None):
        seen["installed"] = targets
        return {"ok": seen["ok"], "output": "Successfully installed", "dists": ["x"]}

    monkeypatch.setattr(updates, "check", fake_check)
    monkeypatch.setattr(updates, "install", fake_install)
    return seen


def test_an_up_to_date_install_says_so(probe, capsys):
    probe["payload"] = _payload(latest={"core": "0.14.0rc1"}, update=None)

    assert cli.update_main([]) == 0
    assert "up to date" in capsys.readouterr().out


def test_check_names_the_upgrade_and_installs_nothing(probe, capsys):
    assert cli.update_main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "update    pip install --pre --upgrade x" in out
    assert probe["installed"] is None


def test_yes_installs_the_offered_release(probe, capsys):
    assert cli.update_main(["--yes"]) == 0
    # A payload without the per-distribution answer means both at the version
    # on offer.
    assert probe["installed"] == {"core": "0.14.0rc2", "gateway": "0.14.0rc2"}
    out = capsys.readouterr().out
    assert "Successfully installed" in out
    assert "restart the gateway" in out


def test_yes_installs_each_distribution_at_its_own_version(probe, capsys):
    probe["payload"] = _payload(
        latest={"core": "0.14.1", "gateway": "0.15.0"},
        update={"version": "0.15.0"},
        updates={"core": "0.14.1", "gateway": "0.15.0"},
    )

    assert cli.update_main(["--yes"]) == 0
    assert probe["installed"] == {"core": "0.14.1", "gateway": "0.15.0"}
    out = capsys.readouterr().out
    assert "latest    gateway 0.15.0" in out
    assert "core    0.14.1" in out


def test_a_failed_install_exits_one(probe, capsys):
    probe["ok"] = False

    assert cli.update_main(["--yes"]) == 1
    assert "restart the gateway" not in capsys.readouterr().out


def test_a_non_interactive_stdin_needs_yes(probe, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))

    assert cli.update_main([]) == 0
    assert probe["installed"] is None
    assert "not installing without --yes" in capsys.readouterr().out


def test_a_binary_is_pointed_at_its_asset(probe, capsys):
    probe["payload"] = _payload(
        install={
            "kind": "binary",
            "command": None,
            "url": "https://example.invalid/llm-rosetta-gateway-0.14.0rc2-linux-x86_64",
        }
    )

    assert cli.update_main(["--yes"]) == 0
    assert probe["installed"] is None
    assert "https://example.invalid/" in capsys.readouterr().out


def test_a_development_build_is_not_offered(probe, capsys):
    probe["payload"] = _payload(
        channel="dev", latest={"core": None}, update=None, install={"kind": "pip"}
    )

    assert cli.update_main([]) == 0
    assert "development build" in capsys.readouterr().out
