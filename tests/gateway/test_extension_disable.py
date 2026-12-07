"""Switch an installed extension off without removing it (#1923).

``extensions.disabled`` is a config declaration, like ``shims.disabled``.  A
disable drops the extension's shims and transports on the reload that writes
it; an enable reruns the loader so they come back.  The extension stays on
disk, which is the point: a pip package or a hand-placed folder cannot be
removed by the panel, but it can be put away.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from _ext_wheels import build_wheel

from llm_rosetta.api import (
    configure_extensions_dir,
    get_shim,
    install_wheel,
    load_providers,
    staging_registry,
)

from llm_rosetta_gateway.admin.routes.config.extensions import post_extension_enabled
from llm_rosetta_gateway.app.admin_context import GatewayAdminContext
from llm_rosetta_gateway.config import JsoncConfigIO
from llm_rosetta_gateway.config.settings import parse_disabled_extensions
from llm_rosetta_gateway.app.extension_state import apply_extension_disable
from llm_rosetta_gateway.shims.extension_view import extension_listing
from llm_rosetta_gateway.transport.registry import loaded_manifests


@pytest.fixture(autouse=True)
def _clean_disable_state():
    apply_extension_disable(())
    yield
    apply_extension_disable(())


@pytest.fixture
def ext_dir(tmp_path: Path) -> Path:
    path = tmp_path / "extensions"
    path.mkdir()
    configure_extensions_dir(path)
    return path


def _install(dest: Path, ext_id: str, version: str = "0.1.0") -> None:
    wheel = build_wheel(ext_id, version, [f"{ext_id}--chat_completions"])
    dest.mkdir(parents=True, exist_ok=True)
    install_wheel(wheel, dest=dest)


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("section", "expected"),
    [
        (None, ()),
        ({}, ()),
        ({"disabled": ["b", "a", "b"]}, ("b", "a")),
        ({"disabled": []}, ()),
    ],
)
def test_the_record_parses(section, expected) -> None:
    assert parse_disabled_extensions(section) == expected


@pytest.mark.parametrize(
    "section",
    [
        {"disabled": [""]},
        {"disabled": "acme"},
        {"disabled": [1]},
        {"unexpected": []},
        ["acme"],
    ],
)
def test_a_malformed_record_is_refused(section) -> None:
    with pytest.raises(ValueError):
        parse_disabled_extensions(section)


# ---------------------------------------------------------------------------
# The filter
# ---------------------------------------------------------------------------


def test_disabling_drops_the_shims_and_transports(ext_dir) -> None:
    _install(ext_dir, "acme")
    with staging_registry():
        load_providers()
        assert get_shim("acme--chat_completions") is not None
        assert "acme" in loaded_manifests()

        dropped = apply_extension_disable(["acme"])

        assert dropped == ["acme--chat_completions"]
        assert get_shim("acme--chat_completions") is None
        assert "acme" not in loaded_manifests()


def test_the_loader_run_then_the_empty_set_brings_it_back(ext_dir) -> None:
    """The enable path is force-reload (registers) then the empty set."""
    _install(ext_dir, "acme")
    with staging_registry():
        load_providers()
        apply_extension_disable(["acme"])
        assert get_shim("acme--chat_completions") is None

        load_providers()
        assert get_shim("acme--chat_completions") is not None
        apply_extension_disable(())

        assert get_shim("acme--chat_completions") is not None


def test_the_listing_names_the_three_provenances(
    ext_dir, tmp_path, monkeypatch
) -> None:
    _install(ext_dir, "in_dir")
    image = tmp_path / "site-packages"
    _install(image, "in_image")
    monkeypatch.syspath_prepend(str(image))
    manual = tmp_path / "by-hand"
    _install(manual, "by_hand")
    monkeypatch.syspath_prepend(str(manual))
    load_providers()

    rows = {row["id"]: row for row in extension_listing(("in_dir",))}

    assert rows["in_dir"]["provenance"] == "directory"
    assert rows["in_dir"]["removable"] is True
    assert rows["in_dir"]["disabled"] is True
    assert rows["in_image"]["provenance"] == "image"
    assert rows["by_hand"]["provenance"] == "manual"
    assert rows["in_image"]["disabled"] is False


# ---------------------------------------------------------------------------
# The route
# ---------------------------------------------------------------------------


def _app(tmp_path: Path, raw: dict[str, Any]) -> tuple[SimpleNamespace, Path]:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    app = SimpleNamespace(
        config_path=str(path),
        config_io=JsoncConfigIO(),
        gateway_config=None,
        provider_validation_warnings=[],
        shim_source_signature=None,
        rate_limit_state=None,
    )
    app.admin = GatewayAdminContext(app)
    return app, path


async def _post(app: SimpleNamespace, body: Any):
    return await post_extension_enabled(_request(app, body), ext_id="acme")


def _request(app: SimpleNamespace, body: Any) -> SimpleNamespace:
    return SimpleNamespace(
        app=app,
        path_params={"ext_id": "acme"},
        method="POST",
        headers={},
        json=lambda: body,
    )


def _on_disk(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.asyncio
async def test_disabling_writes_the_record_and_drops_the_shims(
    ext_dir, tmp_path
) -> None:
    _install(ext_dir, "acme")
    load_providers()
    app, path = _app(tmp_path, {"providers": {}, "models": {}})

    response = await _post(app, {"enabled": False})

    assert response.status_code == 200
    body = json.loads(response.body)
    assert (body["enabled"], body["disabled"]) == (False, ["acme"])
    assert _on_disk(path)["extensions"]["disabled"] == ["acme"]
    assert get_shim("acme--chat_completions") is None


@pytest.mark.asyncio
async def test_enabling_removes_the_record_and_registers_again(
    ext_dir, tmp_path
) -> None:
    _install(ext_dir, "acme")
    load_providers()
    app, path = _app(
        tmp_path,
        {"providers": {}, "models": {}, "extensions": {"disabled": ["acme"]}},
    )

    response = await _post(app, {"enabled": True})

    assert response.status_code == 200
    body = json.loads(response.body)
    assert body["enabled"] is True
    assert body["reload_error"] is None
    assert "extensions" not in _on_disk(path)
    assert get_shim("acme--chat_completions") is not None


@pytest.mark.asyncio
async def test_an_unknown_extension_is_a_404(ext_dir, tmp_path) -> None:
    load_providers()
    app, _ = _app(tmp_path, {"providers": {}, "models": {}})

    response = await _post(app, {"enabled": False})

    assert response.status_code == 404
    assert json.loads(response.body)["reason"] == "unknown_extension"


@pytest.mark.parametrize(
    "body",
    [{}, {"enabled": "false"}, {"enabled": True, "extra": 1}],
)
@pytest.mark.asyncio
async def test_a_bad_body_is_refused(ext_dir, tmp_path, body) -> None:
    _install(ext_dir, "acme")
    load_providers()
    app, path = _app(tmp_path, {"providers": {}, "models": {}})

    response = await _post(app, body)

    assert response.status_code == 400
    assert "extensions" not in _on_disk(path)


@pytest.mark.asyncio
async def test_the_enable_switch_never_writes_the_install_selection(
    ext_dir, tmp_path
) -> None:
    """An extension switch is orthogonal to the install declaration."""
    _install(ext_dir, "acme")
    load_providers()
    install = ["contrib:acme"]
    app, path = _app(
        tmp_path,
        {
            "providers": {},
            "models": {},
            "extensions": {"install": install, "disabled": []},
        },
    )

    disabled = await _post(app, {"enabled": False})
    assert disabled.status_code == 200
    assert _on_disk(path)["extensions"]["install"] == install
    assert _on_disk(path)["extensions"]["disabled"] == ["acme"]

    enabled = await _post(app, {"enabled": True})
    assert enabled.status_code == 200
    assert _on_disk(path)["extensions"]["install"] == install
    assert "disabled" not in _on_disk(path)["extensions"]
