"""The console's update probe: version order, the cached probe, the gate.

The probe answers two questions with different stakes.  "Is there a newer
release" only reads; "may this process replace itself" decides whether a
click can run pip over the code that is answering.  Both are tested here,
and pressed against a fake index so no test reaches PyPI.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from _admin_app import fake_app
from llm_rosetta_gateway import updates
from llm_rosetta_gateway.cli import _update_notice


# -- Version order ---------------------------------------------------------


@pytest.mark.parametrize(
    ("older", "newer"),
    [
        ("0.14.0.dev22", "0.14.0a1"),
        ("0.14.0a1", "0.14.0b1"),
        ("0.14.0b1", "0.14.0rc1"),
        ("0.14.0rc1", "0.14.0"),
        ("0.14.0", "0.14.0.post1"),
        ("0.14.0.post1.dev0", "0.14.0.post1"),
        ("0.9.0", "0.14.0"),
        ("0.14.0", "0.14.1"),
        ("0.14.9", "0.15.0"),
        ("0.14.0", "1.0.0"),
    ],
)
def test_the_order_matches_pep_440(older: str, newer: str) -> None:
    assert updates.parse_version(older) < updates.parse_version(newer)


def test_a_local_build_is_the_same_release() -> None:
    """``+g1234abc`` names a build of a version, not a later version."""
    assert updates.parse_version("0.14.0.dev22+g1234abc") == updates.parse_version(
        "0.14.0.dev22"
    )


def test_a_dev_build_of_a_pre_release_sorts_before_it() -> None:
    """PEP 440 puts ``rc1.dev0`` before ``rc1``; offering a downgrade would
    follow from getting this branch wrong."""
    assert updates.parse_version("0.15.0rc1.dev0") < updates.parse_version("0.15.0rc1")
    assert not updates.is_newer("0.15.0rc1.dev0", "0.15.0rc1")


def test_unknown_text_sorts_below_every_release() -> None:
    assert updates.parse_version("not-a-version") < updates.parse_version("0.0.1")


def test_newer_compares_against_the_running_version() -> None:
    assert updates.is_newer("0.14.0", "0.14.0.dev22")
    assert not updates.is_newer("0.13.0", "0.14.0.dev22")
    assert not updates.is_newer("0.14.0", "0.14.0")


# -- The probe -------------------------------------------------------------


class _Response:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeClient:
    """A client that answers from a table and records what was asked.

    ``table`` maps a distribution to a version (one release, final or not) or
    to a ``releases`` mapping when a test needs several versions.
    """

    calls: list[str] = []
    table: dict[str, Any] = {}

    def __init__(self, **_: Any) -> None:
        pass

    async def __aenter__(self) -> _FakeClient:
        return self

    async def __aexit__(self, *_: Any) -> bool:
        return False

    async def get(self, url: str) -> _Response:
        _FakeClient.calls.append(url)
        for name, entry in _FakeClient.table.items():
            if url == f"https://pypi.org/pypi/{name}/json":
                if isinstance(entry, dict):
                    return _Response(200, {"releases": entry})
                return _Response(
                    200, {"info": {"version": entry}, "releases": {entry: []}}
                )
            # A release page exists for every version of a listed name.
            if url.startswith(f"https://pypi.org/pypi/{name}/"):
                return _Response(200, {"info": {"version": "listed"}})
        return _Response(404, {})


@pytest.fixture
def fake_index(monkeypatch: pytest.MonkeyPatch) -> type[_FakeClient]:
    _FakeClient.calls = []
    _FakeClient.table = {}
    monkeypatch.setattr(
        "llm_rosetta_gateway._vendor.httpclient.AsyncClient", _FakeClient
    )
    monkeypatch.setattr(
        updates,
        "_cache",
        {"at": 0.0, "payload": None, "ttl": updates.CACHE_SECONDS},
    )
    return _FakeClient


def test_the_probe_offers_the_newer_release(
    fake_index: type[_FakeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_index.table = {"llm-rosetta": "0.15.0"}
    monkeypatch.setattr(
        updates, "running_versions", lambda: {"core": "0.14.0", "gateway": "0.14.0"}
    )
    payload = asyncio.run(updates.check())
    assert payload["checked"] is True
    assert payload["update"]["version"] == "0.15.0"
    assert payload["updates"] == {"core": "0.15.0", "gateway": None}


def test_each_distribution_gets_its_own_version(
    fake_index: type[_FakeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pair is versioned independently, so a release may name two numbers."""
    fake_index.table = {"llm-rosetta": "0.14.1", "llm-rosetta-gateway": "0.15.0"}
    monkeypatch.setattr(
        updates, "running_versions", lambda: {"core": "0.14.0", "gateway": "0.14.0"}
    )
    payload = asyncio.run(updates.check())
    assert payload["updates"] == {"core": "0.14.1", "gateway": "0.15.0"}
    # The release on offer is the gateway's: the binaries and the image a
    # binary or container install takes are the gateway's artifacts.
    assert payload["update"]["version"] == "0.15.0"
    assert payload["update"]["core"] == "0.14.1"
    assert payload["update"]["gateway"] == "0.15.0"
    assert payload["update"]["url"] == (
        "https://pypi.org/project/llm-rosetta-gateway/0.15.0/"
    )
    assert updates.install_hint(payload["updates"], "pip")["command"] == (
        "pip install --upgrade llm-rosetta==0.14.1 llm-rosetta-gateway==0.15.0"
    )


def test_a_core_only_update_is_offered_as_the_core_release(
    fake_index: type[_FakeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_index.table = {"llm-rosetta": "0.14.1", "llm-rosetta-gateway": "0.14.0"}
    monkeypatch.setattr(
        updates, "running_versions", lambda: {"core": "0.14.0", "gateway": "0.14.0"}
    )
    payload = asyncio.run(updates.check())
    assert payload["updates"] == {"core": "0.14.1", "gateway": None}
    assert payload["update"]["version"] == "0.14.1"
    assert payload["update"]["url"] == "https://pypi.org/project/llm-rosetta/0.14.1/"
    # A binary and a container are the gateway's artifacts, so a core-only
    # update has no action for them.
    assert updates.install_hint(payload["updates"], "binary")["url"] is None
    assert updates.install_hint(payload["updates"], "container")["command"] is None


def test_each_distribution_is_offered_its_own_channel(
    fake_index: type[_FakeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A candidate gateway may take candidates; its stable core may not."""
    fake_index.table = {
        "llm-rosetta": {"0.14.0": [], "0.15.0rc1": []},
        "llm-rosetta-gateway": {"0.14.0rc1": [], "0.15.0rc1": []},
    }
    monkeypatch.setattr(
        updates, "running_versions", lambda: {"core": "0.14.0", "gateway": "0.14.0rc1"}
    )
    payload = asyncio.run(updates.check())
    assert payload["channels"] == {"core": "stable", "gateway": "prerelease"}
    assert payload["channel"] == "prerelease"
    assert payload["updates"] == {"core": None, "gateway": "0.15.0rc1"}


def test_a_release_published_only_as_the_gateway_still_counts(
    fake_index: type[_FakeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The two distributions can land minutes apart; either may carry the news."""
    fake_index.table = {"llm-rosetta-gateway": "0.15.0"}
    monkeypatch.setattr(
        updates, "running_versions", lambda: {"core": "0.14.0", "gateway": "0.14.0"}
    )
    payload = asyncio.run(updates.check())
    assert payload["update"]["version"] == "0.15.0"
    assert payload["updates"] == {"core": None, "gateway": "0.15.0"}


def test_the_probe_reports_no_update_when_running_the_newest(
    fake_index: type[_FakeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_index.table = {"llm-rosetta": "0.13.0"}
    monkeypatch.setattr(
        updates, "running_versions", lambda: {"core": "0.14.0", "gateway": "0.14.0"}
    )
    payload = asyncio.run(updates.check())
    assert payload["update"] is None


def test_a_failed_probe_is_retried_after_a_short_window(
    fake_index: type[_FakeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An offline index is not asked on every panel load, but it is retried."""
    monkeypatch.setattr(
        updates, "running_versions", lambda: {"core": "0.14.0", "gateway": "0.14.0"}
    )
    first = asyncio.run(updates.check())
    assert first["checked"] is False
    assert updates._cache["ttl"] == updates.FAILURE_CACHE_SECONDS

    # Inside the window the failure is reused, not re-asked.
    calls = len(fake_index.calls)
    asyncio.run(updates.check())
    assert len(fake_index.calls) == calls

    # Past it, the probe asks again and can succeed.
    fake_index.table = {"llm-rosetta": "0.15.0"}
    updates._cache["at"] -= updates.FAILURE_CACHE_SECONDS
    second = asyncio.run(updates.check())
    assert second["checked"] is True


def test_a_good_probe_is_reused(
    fake_index: type[_FakeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_index.table = {"llm-rosetta": "0.15.0"}
    monkeypatch.setattr(
        updates, "running_versions", lambda: {"core": "0.14.0", "gateway": "0.14.0"}
    )
    asyncio.run(updates.check())
    calls = len(fake_index.calls)
    asyncio.run(updates.check())
    assert len(fake_index.calls) == calls


# -- The self-update gate --------------------------------------------------


def test_an_editable_install_may_not_update_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        updates,
        "is_editable",
        lambda name: name == "llm-rosetta-gateway",
    )
    status = updates.self_update_status("0.15.0")
    assert status == {"allowed": False, "reason": "editable_install"}


def test_an_interpreter_without_pip_may_not_update_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(updates, "is_editable", lambda name: False)
    monkeypatch.setattr(updates, "pip_available", lambda: False)
    status = updates.self_update_status("0.15.0")
    assert status == {"allowed": False, "reason": "no_pip"}


def test_a_plain_install_may_update_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(updates, "is_editable", lambda name: False)
    monkeypatch.setattr(updates, "pip_available", lambda: True)
    assert updates.self_update_status("0.15.0") == {"allowed": True, "reason": None}


def test_no_offered_version_means_nothing_to_do() -> None:
    assert updates.self_update_status(None)["reason"] == "no_update"


def test_only_published_distributions_are_installed(
    fake_index: type[_FakeClient],
) -> None:
    """Before the split a release has a core package and no gateway one."""
    fake_index.table = {"llm-rosetta": "0.15.0"}
    assert asyncio.run(updates.published_targets("0.15.0")) == [
        ("llm-rosetta", "0.15.0")
    ]

    fake_index.table = {"llm-rosetta": "0.15.0", "llm-rosetta-gateway": "0.15.0"}
    assert asyncio.run(updates.published_targets("0.15.0")) == [
        ("llm-rosetta", "0.15.0"),
        ("llm-rosetta-gateway", "0.15.0"),
    ]


def test_published_targets_asks_each_distribution_for_its_own_version(
    fake_index: type[_FakeClient],
) -> None:
    fake_index.table = {"llm-rosetta": "0.14.1", "llm-rosetta-gateway": "0.15.0"}
    assert asyncio.run(
        updates.published_targets({"core": "0.14.1", "gateway": "0.15.0"})
    ) == [("llm-rosetta", "0.14.1"), ("llm-rosetta-gateway", "0.15.0")]
    # A distribution with no target is not asked about.
    assert asyncio.run(updates.published_targets({"core": "0.14.1"})) == [
        ("llm-rosetta", "0.14.1")
    ]


class _Proc:
    def __init__(self, returncode: int, output: bytes) -> None:
        self.returncode = returncode
        self._output = output

    async def communicate(self) -> tuple[bytes, None]:
        return self._output, None

    def kill(self) -> None:
        pass


def test_install_pins_every_published_distribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _published(
        targets: updates.Targets, proxy: str | None = None
    ) -> list[tuple[str, str]]:
        assert updates._as_targets(targets) == {
            "core": "0.14.1",
            "gateway": "0.15.0",
        }
        return [("llm-rosetta", "0.14.1"), ("llm-rosetta-gateway", "0.15.0")]

    seen: dict[str, tuple[str, ...]] = {}

    async def _spawn(*command: str, **_: Any) -> _Proc:
        seen["command"] = command
        return _Proc(0, b"Successfully installed llm-rosetta-0.14.1")

    monkeypatch.setattr(updates, "published_targets", _published)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _spawn)
    result = asyncio.run(updates.install({"core": "0.14.1", "gateway": "0.15.0"}))
    assert result["ok"] is True
    command = seen["command"]
    assert command[1:4] == ("-m", "pip", "install")
    assert "llm-rosetta==0.14.1" in command
    assert "llm-rosetta-gateway==0.15.0" in command
    assert result["dists"] == ["llm-rosetta", "llm-rosetta-gateway"]
    assert result["versions"] == {
        "llm-rosetta": "0.14.1",
        "llm-rosetta-gateway": "0.15.0",
    }


def test_install_accepts_one_version_for_both(monkeypatch: pytest.MonkeyPatch) -> None:
    """A caller written before the two were versioned apart still works."""
    seen: dict[str, Any] = {}

    async def _published(
        targets: updates.Targets, proxy: str | None = None
    ) -> list[tuple[str, str]]:
        seen["targets"] = targets
        return [("llm-rosetta", "0.15.0"), ("llm-rosetta-gateway", "0.15.0")]

    async def _spawn(*command: str, **_: Any) -> _Proc:
        seen["command"] = command
        return _Proc(0, b"ok")

    monkeypatch.setattr(updates, "published_targets", _published)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _spawn)
    assert asyncio.run(updates.install("0.15.0"))["ok"] is True
    assert seen["targets"] == "0.15.0"
    assert "llm-rosetta==0.15.0" in seen["command"]
    assert "llm-rosetta-gateway==0.15.0" in seen["command"]


def test_a_failing_pip_reports_its_output(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _published(
        targets: updates.Targets, proxy: str | None = None
    ) -> list[tuple[str, str]]:
        return [("llm-rosetta", "0.15.0")]

    async def _spawn(*_: str, **__: Any) -> _Proc:
        return _Proc(1, b"ERROR: Could not find a version")

    monkeypatch.setattr(updates, "published_targets", _published)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _spawn)
    result = asyncio.run(updates.install("0.15.0"))
    assert result["ok"] is False
    assert "Could not find a version" in result["output"]


def test_nothing_to_install_when_no_distribution_has_the_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _published(
        targets: updates.Targets, proxy: str | None = None
    ) -> list[tuple[str, str]]:
        return []

    monkeypatch.setattr(updates, "published_targets", _published)
    result = asyncio.run(updates.install("0.15.0"))
    assert result["ok"] is False
    assert "no 0.15.0 release" in result["output"]


def test_the_command_line_is_the_process_argv() -> None:
    argv = updates._command_line()
    assert argv
    assert all(isinstance(part, str) and part for part in argv)


def test_the_command_line_falls_back_without_proc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _missing(self: Any, *_: Any, **__: Any) -> bytes:
        raise OSError("no /proc here")

    monkeypatch.setattr(updates.Path, "read_bytes", _missing)
    argv = updates._command_line()
    assert argv[:3] == [sys.executable, "-m", "llm_rosetta_gateway"]


# -- The changelog ---------------------------------------------------------


def test_a_build_without_a_changelog_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A source checkout or a wheel built without the file has no dialog."""

    def _missing(self: Any, *_: Any, **__: Any) -> str:
        raise OSError("no such file")

    monkeypatch.setattr(updates.Path, "read_text", _missing)
    assert updates.read_changelog("en") == ""


# -- The routes ------------------------------------------------------------


def _request(body: dict[str, Any] | None = None, config: Any = None) -> Any:
    app = fake_app(gateway_config=config, ops_ctx=None)

    def _json() -> dict[str, Any]:
        if body is None:
            raise ValueError("no body")
        return body

    return SimpleNamespace(app=app, json=_json, query_params={})


def _config(update_check: bool = True, self_update: bool = True) -> Any:
    return SimpleNamespace(
        update_check=update_check, self_update=self_update, proxy=None
    )


def test_the_probe_route_honours_the_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    from llm_rosetta_gateway.admin.routes.updates import get_updates

    async def _never(*_: Any, **__: Any) -> dict[str, Any]:
        raise AssertionError("the probe must not run when the switch is off")

    monkeypatch.setattr(updates, "check", _never)
    response = asyncio.run(get_updates(_request(config=_config(update_check=False))))
    body = json.loads(response.body)
    assert (body["checked"], body["reason"]) == (False, "disabled")
    # The index is not asked, but the running pair is local knowledge.
    assert set(body["current"]) == {"core", "gateway"}
    assert set(body["compat"]) == {"ok", "core", "gateway", "requirement"}


def test_the_apply_route_refuses_when_self_update_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_rosetta_gateway.admin.routes.updates import apply_update

    async def _never(*_: Any, **__: Any) -> dict[str, Any]:
        raise AssertionError("no probe and no install when the switch is off")

    monkeypatch.setattr(updates, "check", _never)
    response = asyncio.run(
        apply_update(_request({"version": "0.15.0"}, config=_config(self_update=False)))
    )
    assert response.status_code == 403
    assert json.loads(response.body)["reason"] == "disabled"


def test_the_apply_route_installs_only_the_version_on_offer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_rosetta_gateway.admin.routes import updates as routes

    async def _check(*_: Any, **__: Any) -> dict[str, Any]:
        return {
            "update": {"version": "0.15.0"},
            "self_update": {"allowed": True, "reason": None},
        }

    installed: list[Any] = []

    async def _install(targets: Any, *_: Any, **__: Any) -> dict[str, Any]:
        installed.append(targets)
        return {"ok": True, "output": "", "dists": ["llm-rosetta"]}

    restarts: list[int] = []
    monkeypatch.setattr(updates, "check", _check)
    monkeypatch.setattr(updates, "install", _install)
    monkeypatch.setattr(updates, "restart_process", lambda: restarts.append(1))

    async def _click() -> Any:
        # The restart is scheduled, not immediate: the response has to leave
        # first.  Both happen on one loop, as they do in the gateway.
        response = await routes.apply_update(
            _request({"version": "0.15.0"}, config=_config())
        )
        await asyncio.sleep(0.9)
        return response

    response = asyncio.run(_click())
    body = json.loads(response.body)
    assert response.status_code == 200
    assert body["status"] == "restarting"
    # A probe that names no per-distribution answer means both at the version
    # on offer.
    assert installed == [{"core": "0.15.0", "gateway": "0.15.0"}]
    assert body["targets"] == {"core": "0.15.0", "gateway": "0.15.0"}
    assert restarts == [1]


def test_the_apply_route_installs_each_distribution_at_its_own_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The probe's per-distribution answer is what pip is asked for."""
    from llm_rosetta_gateway.admin.routes import updates as routes

    async def _check(*_: Any, **__: Any) -> dict[str, Any]:
        return {
            "update": {"version": "0.15.0", "core": "0.14.1", "gateway": "0.15.0"},
            "updates": {"core": "0.14.1", "gateway": "0.15.0"},
            "self_update": {"allowed": True, "reason": None},
        }

    installed: list[Any] = []

    async def _install(targets: Any, *_: Any, **__: Any) -> dict[str, Any]:
        installed.append(targets)
        return {"ok": True, "output": "", "dists": ["llm-rosetta"]}

    monkeypatch.setattr(updates, "check", _check)
    monkeypatch.setattr(updates, "install", _install)
    monkeypatch.setattr(updates, "restart_process", lambda: None)

    response = asyncio.run(
        routes.apply_update(_request({"version": "0.15.0"}, config=_config()))
    )
    body = json.loads(response.body)
    assert response.status_code == 200
    assert installed == [{"core": "0.14.1", "gateway": "0.15.0"}]
    assert body["targets"] == {"core": "0.14.1", "gateway": "0.15.0"}


def test_the_apply_route_names_only_the_distribution_that_moves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``None`` means "stays put"; the panel waits on this answer, so drop it.

    The first cut passed the pair through with ``gateway: None``; the panel
    then waited for a gateway version that is ``null``, which no ``/health``
    answer matches, so a successful core-only install ended in a restart
    timeout.
    """
    from llm_rosetta_gateway.admin.routes import updates as routes

    async def _check(*_: Any, **__: Any) -> dict[str, Any]:
        return {
            "update": {"version": "0.14.1", "core": "0.14.1", "gateway": None},
            "updates": {"core": "0.14.1", "gateway": None},
            "self_update": {"allowed": True, "reason": None},
        }

    installed: list[Any] = []

    async def _install(targets: Any, *_: Any, **__: Any) -> dict[str, Any]:
        installed.append(targets)
        return {"ok": True, "output": "", "dists": ["llm-rosetta"]}

    monkeypatch.setattr(updates, "check", _check)
    monkeypatch.setattr(updates, "install", _install)
    monkeypatch.setattr(updates, "restart_process", lambda: None)

    response = asyncio.run(
        routes.apply_update(_request({"version": "0.14.1"}, config=_config()))
    )
    body = json.loads(response.body)
    assert response.status_code == 200
    assert installed == [{"core": "0.14.1"}]
    assert body["targets"] == {"core": "0.14.1"}


def test_the_apply_route_refuses_a_version_nobody_offered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_rosetta_gateway.admin.routes.updates import apply_update

    async def _check(*_: Any, **__: Any) -> dict[str, Any]:
        return {
            "update": {"version": "0.15.0"},
            "self_update": {"allowed": True, "reason": None},
        }

    monkeypatch.setattr(updates, "check", _check)
    response = asyncio.run(
        apply_update(_request({"version": "9.9.9"}, config=_config()))
    )
    assert response.status_code == 409
    assert json.loads(response.body)["reason"] == "no_update"


def test_a_failed_install_keeps_the_old_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_rosetta_gateway.admin.routes.updates import apply_update

    async def _check(*_: Any, **__: Any) -> dict[str, Any]:
        return {
            "update": {"version": "0.15.0"},
            "self_update": {"allowed": True, "reason": None},
        }

    async def _install(*_: Any, **__: Any) -> dict[str, Any]:
        return {"ok": False, "output": "ERROR: no matching distribution", "dists": []}

    restarts: list[int] = []
    monkeypatch.setattr(updates, "check", _check)
    monkeypatch.setattr(updates, "install", _install)
    monkeypatch.setattr(updates, "restart_process", lambda: restarts.append(1))
    response = asyncio.run(
        apply_update(_request({"version": "0.15.0"}, config=_config()))
    )
    assert response.status_code == 502
    assert "no matching distribution" in json.loads(response.body)["output"]
    assert restarts == []


def test_the_restart_route_replies_first_then_restarts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_rosetta_gateway.admin.routes import updates as routes

    restarts: list[int] = []
    monkeypatch.setattr(updates, "restart_process", lambda: restarts.append(1))

    async def _click() -> Any:
        response = await routes.restart_gateway(_request({}, config=_config()))
        assert restarts == []
        await asyncio.sleep(0.9)
        return response

    response = asyncio.run(_click())
    assert response.status_code == 200
    assert json.loads(response.body) == {"status": "restarting"}
    assert restarts == [1]


def test_the_restart_route_refuses_when_self_update_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_rosetta_gateway.admin.routes import updates as routes

    restarts: list[int] = []
    monkeypatch.setattr(updates, "restart_process", lambda: restarts.append(1))

    async def _click() -> Any:
        response = await routes.restart_gateway(
            _request({}, config=_config(self_update=False))
        )
        await asyncio.sleep(0.9)
        return response

    response = asyncio.run(_click())
    assert response.status_code == 403
    assert restarts == []


# -- Channels --------------------------------------------------------------


@pytest.mark.parametrize(
    ("version", "channel"),
    [
        ("0.14.0.dev59", "dev"),
        ("0.14.0rc2", "prerelease"),
        ("0.14.0a1", "prerelease"),
        ("0.14.0b2", "prerelease"),
        ("0.14.0", "stable"),
        ("0.14.0.post1", "stable"),
        ("0.14.0rc2+g1234abc", "prerelease"),
    ],
)
def test_the_channel_follows_the_running_version(version: str, channel: str) -> None:
    assert updates.release_channel(version) == channel


def test_a_stable_build_is_offered_finals_only() -> None:
    releases = {
        "0.13.0": [],
        "0.14.0": [],
        "0.15.0a1": [],
        "0.15.0rc1": [],
        "0.14.0.dev9": [],
    }
    assert updates.latest_release(releases, "stable") == "0.14.0"
    assert sorted(updates.offered_versions(releases, "stable")) == ["0.13.0", "0.14.0"]


def test_a_candidate_build_is_offered_candidates_and_finals() -> None:
    releases = {"0.14.0rc1": [], "0.14.0rc2": [], "0.14.0.dev9": [], "0.14.0": []}
    assert updates.latest_release(releases, "prerelease") == "0.14.0"


def test_a_development_build_makes_no_request(
    fake_index: type[_FakeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        updates,
        "running_versions",
        lambda: {"core": "0.14.0.dev59", "gateway": "0.14.0.dev59"},
    )
    payload = asyncio.run(updates.check())
    assert payload["channel"] == "dev"
    assert payload["update"] is None
    assert fake_index.calls == []


def test_a_candidate_offers_a_later_candidate(
    fake_index: type[_FakeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_index.table = {
        "llm-rosetta": {"0.14.0rc1": [], "0.14.0rc2": [], "0.14.0.dev9": []}
    }
    monkeypatch.setattr(
        updates,
        "running_versions",
        lambda: {"core": "0.14.0rc1", "gateway": "0.14.0rc1"},
    )
    payload = asyncio.run(updates.check())
    assert payload["channel"] == "prerelease"
    assert payload["update"]["version"] == "0.14.0rc2"


def test_a_stable_build_is_not_offered_a_candidate(
    fake_index: type[_FakeClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_index.table = {"llm-rosetta": {"0.14.0": [], "0.15.0rc1": []}}
    monkeypatch.setattr(
        updates, "running_versions", lambda: {"core": "0.14.0", "gateway": "0.14.0"}
    )
    assert asyncio.run(updates.check())["update"] is None


# -- The install hint ------------------------------------------------------


def test_a_pip_install_gets_the_command() -> None:
    assert updates.install_hint("0.15.0", "pip")["command"] == (
        "pip install --upgrade llm-rosetta==0.15.0 llm-rosetta-gateway==0.15.0"
    )
    assert updates.install_hint("0.15.0rc1", "pip")["command"].startswith(
        "pip install --pre --upgrade"
    )


def test_a_pip_install_pins_each_distribution_to_its_own_version() -> None:
    assert (
        updates.install_hint({"core": "0.14.1", "gateway": "0.15.0"}, "pip")["command"]
        == "pip install --upgrade llm-rosetta==0.14.1 llm-rosetta-gateway==0.15.0"
    )
    # A distribution with no target is left to pip's own resolution.
    assert updates.install_hint({"core": "0.14.1"}, "pip")["command"] == (
        "pip install --upgrade llm-rosetta==0.14.1"
    )
    assert updates.install_hint({"gateway": "0.15.0rc1"}, "pip")["command"] == (
        "pip install --pre --upgrade llm-rosetta-gateway==0.15.0rc1"
    )


def test_nothing_on_offer_gives_no_action() -> None:
    for empty in (None, {}, {"core": None, "gateway": None}):
        hint = updates.install_hint(empty, "pip")
        assert hint["command"] is None and hint["url"] is None


def test_a_binary_install_gets_the_release_asset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(updates, "binary_platform", lambda: "linux-x86_64")
    hint = updates.install_hint("0.15.0", "binary")
    assert hint["url"] == (
        "https://github.com/Oaklight/llm-rosetta/releases/download/v0.15.0/"
        "llm-rosetta-gateway-0.15.0-linux-x86_64"
    )


def test_a_windows_binary_names_its_exe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(updates, "binary_platform", lambda: "windows-x86_64")
    assert updates.binary_url("0.15.0").endswith(
        "llm-rosetta-gateway-0.15.0-windows-x86_64.exe"
    )


def test_a_container_gets_a_pull_line() -> None:
    assert updates.install_hint("0.15.0", "container")["command"] == (
        "docker pull oaklight/llm-rosetta-gateway:0.15.0"
    )


def test_a_source_checkout_gets_no_command() -> None:
    hint = updates.install_hint("0.15.0", "editable")
    assert hint["command"] is None and hint["url"] is None


def test_the_notice_names_the_version_and_the_action() -> None:
    line = _update_notice(
        {
            "current": {"gateway": "0.14.0"},
            "update": {"version": "0.15.0"},
            "install": {"command": "pip install --upgrade x"},
        }
    )
    assert line == (
        "  update available: 0.15.0 (running 0.14.0) — pip install --upgrade x"
    )


def test_the_notice_is_silent_when_up_to_date() -> None:
    assert _update_notice({"update": None}) is None


def test_the_notice_names_the_distribution_that_moves() -> None:
    line = _update_notice(
        {
            "current": {"gateway": "0.14.0", "core": "0.14.0"},
            "update": {"version": "0.14.1"},
            "updates": {"core": "0.14.1", "gateway": None},
            "install": {"command": "pip install --upgrade llm-rosetta==0.14.1"},
        }
    )
    assert line == (
        "  update available: core 0.14.1 (running 0.14.0) — "
        "pip install --upgrade llm-rosetta==0.14.1"
    )


def test_the_notice_names_both_when_they_move_apart() -> None:
    line = _update_notice(
        {
            "current": {"gateway": "0.14.0", "core": "0.14.0"},
            "update": {"version": "0.15.0"},
            "updates": {"core": "0.14.1", "gateway": "0.15.0"},
            "install": {},
        }
    )
    assert line == (
        "  update available: gateway 0.15.0 (running 0.14.0), "
        "core 0.14.1 (running 0.14.0)"
    )


def test_the_notice_keeps_one_version_when_the_pair_moves_together() -> None:
    line = _update_notice(
        {
            "current": {"gateway": "0.14.0", "core": "0.14.0"},
            "update": {"version": "0.15.0"},
            "updates": {"core": "0.15.0", "gateway": "0.15.0"},
            "install": {},
        }
    )
    assert line == "  update available: 0.15.0 (running 0.14.0)"


# -- The install kind ------------------------------------------------------


def test_an_editable_checkout_is_its_own_kind(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(updates, "is_editable", lambda name: True)
    assert updates.install_kind() == "editable"


def test_a_container_is_updated_by_pulling_the_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(updates, "is_editable", lambda name: False)
    monkeypatch.setattr(updates, "in_container", lambda: True)
    assert updates.install_kind() == "container"


def test_a_build_without_metadata_is_a_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(updates, "is_editable", lambda name: False)
    monkeypatch.setattr(updates, "in_container", lambda: False)
    monkeypatch.setattr(updates, "metadata_installed", lambda name: False)
    assert updates.install_kind() == "binary"


def test_a_metadata_install_with_pip_is_a_pip_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(updates, "is_editable", lambda name: False)
    monkeypatch.setattr(updates, "in_container", lambda: False)
    monkeypatch.setattr(updates, "metadata_installed", lambda name: True)
    monkeypatch.setattr(updates, "pip_available", lambda: True)
    assert updates.install_kind() == "pip"


# -- The pair of packages ---------------------------------------------------


@pytest.mark.parametrize(
    ("core", "spec", "ok"),
    [
        ("0.14.2.dev5", ">=0.14.1.dev0,<0.15", True),
        ("0.14.1.dev0", ">=0.14.1.dev0,<0.15", True),
        ("0.14.0", ">=0.14.1.dev0,<0.15", False),
        ("0.15.0", ">=0.14.1.dev0,<0.15", False),
        ("0.14.2", "~=0.14.1", None),
        ("0.14.2", "", True),
    ],
)
def test_a_core_is_checked_against_the_declared_range(
    core: str, spec: str, ok: bool | None
) -> None:
    assert updates._satisfies(core, spec) is ok


def test_core_compat_reads_the_gateways_declared_range(monkeypatch) -> None:
    monkeypatch.setattr(updates, "core_requirement", lambda: ">=0.14.1.dev0,<0.15")
    fits = updates.core_compat({"core": "0.14.2", "gateway": "0.14.2"})
    assert fits == {
        "ok": True,
        "core": "0.14.2",
        "gateway": "0.14.2",
        "requirement": ">=0.14.1.dev0,<0.15",
    }
    assert updates.core_compat({"core": "0.13.0", "gateway": "0.14.2"})["ok"] is False


def test_an_unknown_range_is_not_a_failure(monkeypatch) -> None:
    monkeypatch.setattr(updates, "core_requirement", lambda: None)
    assert updates.core_compat({"core": "0.14.2", "gateway": "0.14.2"})["ok"] is None


def test_the_installed_gateway_declares_a_readable_core_range() -> None:
    requirement = updates.core_requirement()
    if requirement is not None:  # a source tree that was never installed has none
        assert updates._satisfies("0.14.2", requirement) is not None


def test_the_probe_payload_carries_the_compat_answer() -> None:
    payload = asyncio.run(updates.check(None, force=True))
    assert set(payload["compat"]) == {"ok", "core", "gateway", "requirement"}


def test_serve_warns_when_the_core_is_out_of_range(monkeypatch) -> None:
    from llm_rosetta_gateway import cli

    monkeypatch.setattr(
        updates,
        "core_compat",
        lambda current=None: {
            "ok": False,
            "core": "0.13.0",
            "gateway": "0.14.2",
            "requirement": ">=0.14.1.dev0,<0.15",
        },
    )
    notice = cli._compat_notice()
    assert notice is not None
    assert "0.13.0" in notice and ">=0.14.1.dev0,<0.15" in notice
    monkeypatch.setattr(
        updates, "core_compat", lambda current=None: {"ok": True, "core": "0.14.2"}
    )
    assert cli._compat_notice() is None


# -- pip leaves no wheel cache -------------------------------------------------


def test_pip_install_keeps_no_wheel_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _published(
        targets: updates.Targets, proxy: str | None = None
    ) -> list[tuple[str, str]]:
        return [("llm-rosetta-gateway", "0.15.0")]

    seen: dict[str, tuple[str, ...]] = {}

    async def _spawn(*command: str, **_: Any) -> _Proc:
        seen["command"] = command
        return _Proc(0, b"ok")

    monkeypatch.setattr(updates, "install_kind", lambda: "pip")
    monkeypatch.setattr(updates, "published_targets", _published)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _spawn)
    asyncio.run(updates.install({"gateway": "0.15.0"}))
    assert "--no-cache-dir" in seen["command"]


# -- a binary replaces itself -----------------------------------------------------


class _Chunks:
    def __init__(self, status: int, body: bytes) -> None:
        self.status_code = status
        self._body = body

    async def __aenter__(self) -> _Chunks:
        return self

    async def __aexit__(self, *_: Any) -> None:
        return None

    async def aiter_bytes(self, size: int = 4096):
        for start in range(0, len(self._body), size):
            yield self._body[start : start + size]


class _Client:
    def __init__(self, response: Any) -> None:
        self._response = response

    async def get(self, url: str, **_: Any) -> Any:
        return self._response


def test_download_accepts_the_published_digest(tmp_path: Path) -> None:
    import hashlib

    body = b"binary-bytes" * 100
    target = tmp_path / "staged"
    asyncio.run(
        updates._download(
            _Client(_Chunks(200, body)),
            "u",
            target,
            hashlib.sha256(body).hexdigest(),
            len(body),
        )
    )
    assert target.read_bytes() == body


@pytest.mark.parametrize(
    ("digest", "size", "message"),
    [
        ("0" * 64, 1200, "sha256"),
        (None, 5, "larger"),
        (None, 5000, "expected"),
    ],
)
def test_download_refuses_a_wrong_digest_or_size(
    tmp_path: Path, digest: str | None, size: int, message: str
) -> None:
    import hashlib

    body = b"binary-bytes" * 100
    expected = digest or hashlib.sha256(body).hexdigest()
    with pytest.raises(RuntimeError, match=message):
        asyncio.run(
            updates._download(
                _Client(_Chunks(200, body)), "u", tmp_path / "s", expected, size
            )
        )


def test_swap_keeps_the_old_binary_beside_the_new(tmp_path: Path) -> None:
    path = tmp_path / "gw"
    path.write_bytes(b"old")
    staged = tmp_path / ".gw.download-1"
    staged.write_bytes(b"new")
    updates._swap(path, staged)
    assert path.read_bytes() == b"new"
    assert (tmp_path / "gw.old").read_bytes() == b"old"
    assert not staged.exists()


def test_a_failed_swap_puts_the_old_binary_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "gw"
    path.write_bytes(b"old")
    staged = tmp_path / ".gw.download-1"
    staged.write_bytes(b"new")
    real = os.replace
    calls = {"n": 0}

    def _replace(src: Any, dst: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk full")
        real(src, dst)

    monkeypatch.setattr(os, "replace", _replace)
    with pytest.raises(OSError):
        updates._swap(path, staged)
    assert path.read_bytes() == b"old"


def _binary_env(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    monkeypatch.setattr(updates, "install_kind", lambda: "binary")
    monkeypatch.setattr(updates, "binary_path", lambda: path)
    monkeypatch.setattr(updates, "binary_platform", lambda: "linux-x86_64")


def test_install_binary_failure_leaves_the_running_file_and_no_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "gw"
    path.write_bytes(b"old")
    _binary_env(monkeypatch, path)

    async def _digest(*_: Any) -> tuple[str, int]:
        return "0" * 64, 3

    async def _bad(client: Any, url: str, target: Path, *_: Any) -> None:
        target.write_bytes(b"xx")
        raise RuntimeError("the download does not match the published sha256")

    monkeypatch.setattr(updates, "_asset_digest", _digest)
    monkeypatch.setattr(updates, "_download", _bad)
    result = asyncio.run(updates.install_binary("0.15.0"))
    assert result["ok"] is False
    assert "sha256" in result["output"]
    assert path.read_bytes() == b"old"
    assert not list(tmp_path.glob(".gw.download-*"))
    assert not (tmp_path / "gw.old").exists()


def test_install_binary_swaps_after_a_passing_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "gw"
    path.write_bytes(b"old")
    _binary_env(monkeypatch, path)
    checked: list[str] = []

    async def _digest(*_: Any) -> tuple[str, int]:
        return "0" * 64, 3

    async def _good(client: Any, url: str, target: Path, *_: Any) -> None:
        assert url.endswith("llm-rosetta-gateway-0.15.0-linux-x86_64")
        target.write_bytes(b"new")

    async def _smoke(target: Path, version: str) -> None:
        checked.append(version)

    monkeypatch.setattr(updates, "_asset_digest", _digest)
    monkeypatch.setattr(updates, "_download", _good)
    monkeypatch.setattr(updates, "_smoke", _smoke)
    result = asyncio.run(updates.install_binary("0.15.0"))
    assert result["ok"] is True
    assert result["targets"] == {"gateway": "0.15.0"}
    assert checked == ["0.15.0"]
    assert path.read_bytes() == b"new"
    assert (tmp_path / "gw.old").read_bytes() == b"old"


def test_a_failing_smoke_check_is_not_swapped_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "gw"
    path.write_bytes(b"old")
    _binary_env(monkeypatch, path)

    async def _digest(*_: Any) -> tuple[str, int]:
        return "0" * 64, 3

    async def _good(client: Any, url: str, target: Path, *_: Any) -> None:
        target.write_bytes(b"new")

    async def _smoke(target: Path, version: str) -> None:
        raise RuntimeError("the new binary failed its check: boom")

    monkeypatch.setattr(updates, "_asset_digest", _digest)
    monkeypatch.setattr(updates, "_download", _good)
    monkeypatch.setattr(updates, "_smoke", _smoke)
    result = asyncio.run(updates.install_binary("0.15.0"))
    assert result["ok"] is False
    assert path.read_bytes() == b"old"
    assert not list(tmp_path.glob(".gw.download-*"))


def test_cleanup_removes_stale_downloads_and_schedules_the_old_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "gw"
    path.write_bytes(b"new")
    (tmp_path / ".gw.download-123").write_bytes(b"half")
    (tmp_path / "gw.old").write_bytes(b"old")
    _binary_env(monkeypatch, path)
    timers: list[tuple[float, Any]] = []

    class _Timer:
        daemon = False

        def __init__(self, delay: float, fn: Any, args: Any = ()) -> None:
            timers.append((delay, args))

        def start(self) -> None:
            pass

    monkeypatch.setattr(updates.threading, "Timer", _Timer)
    updates.cleanup_update_leftovers()
    assert not (tmp_path / ".gw.download-123").exists()
    assert (tmp_path / "gw.old").exists()
    assert timers == [(updates.OLD_KEEP_SECONDS, (tmp_path / "gw.old",))]


def test_cleanup_is_a_noop_off_a_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".gw.download-1").write_bytes(b"x")
    monkeypatch.setattr(updates, "install_kind", lambda: "pip")
    monkeypatch.setattr(updates, "binary_path", lambda: tmp_path / "gw")
    updates.cleanup_update_leftovers()
    assert (tmp_path / ".gw.download-1").exists()


def test_a_binary_may_update_only_where_it_can_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "gw"
    path.write_bytes(b"x")
    _binary_env(monkeypatch, path)
    monkeypatch.setattr(updates, "is_editable", lambda name: False)
    assert updates.self_update_status({"gateway": "0.15.0"})["allowed"] is True
    monkeypatch.setattr(os, "access", lambda *_: False)
    assert updates.self_update_status({"gateway": "0.15.0"})["reason"] == "not_writable"
    monkeypatch.undo()
    _binary_env(monkeypatch, path)
    monkeypatch.setattr(updates, "is_editable", lambda name: False)
    assert updates.self_update_status({"core": "0.15.0"})["reason"] == "no_update"
    monkeypatch.setattr(updates, "binary_platform", lambda: None)
    assert (
        updates.self_update_status({"gateway": "0.15.0"})["reason"]
        == "unsupported_platform"
    )
