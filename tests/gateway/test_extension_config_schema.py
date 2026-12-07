"""The extension declaration is canonical: sources, installs and switches.

The ``extensions`` section owns which extensions are installed and from where.
The ``shims`` section only tunes a loaded shim.  These tests pin the migration
from the old spelling, the runtime reader, the admin routes and the removal
path that has to stop a reload from installing a deleted extension again.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from _admin_app import fake_app
from _ext_wheels import build_wheel

from llm_rosetta.api import configure_extensions_dir, install_wheel
from llm_rosetta_gateway.admin.routes import _shared
from llm_rosetta_gateway.admin.routes.config import extensions as extensions_route
from llm_rosetta_gateway.admin.routes.config import shims as shims_route
from llm_rosetta_gateway.app.admin_context import GatewayAdminContext
from llm_rosetta_gateway.config import JsoncConfigIO
from llm_rosetta_gateway.config.migrate.migrations import CURRENT_VERSION, migrate
from llm_rosetta_gateway.shims.shim_sources import parse_shims_section, shims_signature


def _migrate(raw: dict[str, Any]) -> dict[str, Any]:
    migrate(raw)
    return raw


class TestMigrationToExtensionsSection:
    def test_sources_and_install_move_and_shim_disabled_stays(self) -> None:
        raw = _migrate(
            {
                "config_version": CURRENT_VERSION - 1,
                "shims": {
                    "sources": ["contrib"],
                    "install": ["contrib:acme"],
                    "disabled": ["x--chat_completions"],
                    "cache_dir": ".cache",
                },
            }
        )

        assert raw["extensions"] == {
            "sources": ["contrib"],
            "install": ["contrib:acme"],
        }
        assert raw["shims"] == {
            "disabled": ["x--chat_completions"],
            "cache_dir": ".cache",
        }
        assert raw["config_version"] == CURRENT_VERSION

    def test_an_existing_canonical_field_wins(self) -> None:
        raw = _migrate(
            {
                "config_version": CURRENT_VERSION - 1,
                "shims": {
                    "sources": ["old-source"],
                    "install": ["old"],
                    "disabled": ["x"],
                },
                "extensions": {"install": ["new"], "disabled": ["acme"]},
            }
        )

        # A field the canonical section already declares wins; a field it
        # lacks is carried over instead of being dropped.
        assert raw["extensions"] == {
            "install": ["new"],
            "disabled": ["acme"],
            "sources": ["old-source"],
        }
        assert raw["shims"] == {"disabled": ["x"]}

    def test_a_second_run_changes_nothing(self) -> None:
        raw = _migrate(
            {
                "shims": {"sources": ["contrib"], "install": ["acme"], "disabled": []},
            }
        )
        snapshot = json.dumps(raw, sort_keys=True)

        assert not migrate(raw)[1]
        assert json.dumps(raw, sort_keys=True) == snapshot


class TestCanonicalReader:
    def test_an_extensions_only_document_is_parsed(self) -> None:
        parsed = parse_shims_section(
            None,
            document={
                "extensions": {"sources": ["contrib"], "install": ["acme"]},
            },
        )

        assert [spec.key for spec in parsed.manifests.sources] == ["contrib"]
        assert [row.raw for row in parsed.manifests.selectors] == ["acme"]

    def test_a_legacy_section_is_the_explicit_fallback(self) -> None:
        parsed = parse_shims_section(
            {"sources": ["contrib"], "install": ["acme"], "disabled": ["x"]}
        )

        assert [row.raw for row in parsed.manifests.selectors] == ["acme"]
        assert parsed.disabled == ("x",)

    def test_canonical_fields_win_over_a_legacy_section(self) -> None:
        parsed = parse_shims_section(
            {"sources": ["ghost"], "install": ["old"], "disabled": ["x"]},
            document={
                "extensions": {"sources": ["contrib"], "install": ["new"]},
                "shims": {"disabled": ["x"]},
            },
        )

        assert [row.raw for row in parsed.manifests.selectors] == ["new"]
        assert [spec.key for spec in parsed.manifests.sources] == ["contrib"]
        assert parsed.disabled == ("x",)

    def test_the_reload_signature_includes_the_extension_declaration(self) -> None:
        shims = {"disabled": ["x--chat_completions"]}

        assert shims_signature({"shims": shims}) != shims_signature(
            {"shims": shims, "extensions": {"install": ["acme"]}}
        )
        assert shims_signature({"extensions": {"install": ["acme"]}}) != (
            shims_signature({"extensions": {"install": ["other"]}})
        )


@pytest.fixture
def no_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    async def reload(request: Any, config_path: str, **kw: Any) -> Any:
        return SimpleNamespace(providers={}, models={})

    monkeypatch.setattr(_shared, "_reload_gateway_config", reload)


def _app(tmp_path: Path, raw: dict[str, Any]) -> tuple[Any, Path]:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    app = fake_app(
        config_path=str(path),
        config_io=JsoncConfigIO(),
        gateway_config=None,
        shim_source_report=None,
        shim_update_check=None,
        provider_validation_warnings=[],
        rate_limit_state=None,
    )
    app.admin = GatewayAdminContext(app)
    return app, path


def _request(app: Any, body: Any = None) -> Any:
    return SimpleNamespace(
        app=app,
        path_params={},
        method="POST",
        headers={},
        query_params={},
        json=lambda: body,
    )


def _disk(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


class TestAdminConfigRoutes:
    @pytest.mark.asyncio
    async def test_get_reads_the_canonical_fields(self, tmp_path: Path) -> None:
        app, _ = _app(
            tmp_path,
            {
                "providers": {},
                "models": {},
                "extensions": {
                    "sources": ["contrib"],
                    "install": ["acme"],
                    "disabled": ["acme"],
                },
                "shims": {"disabled": ["x"]},
            },
        )

        response = await extensions_route.get_extension_config(_request(app))

        body = json.loads(response.body)
        assert response.status_code == 200
        assert body["extensions"] == {
            "sources": ["contrib"],
            "install": ["acme"],
            "disabled": ["acme"],
        }
        assert body["status"]["sources"] == []

    @pytest.mark.asyncio
    async def test_put_writes_sources_and_install_without_touching_disabled(
        self, tmp_path: Path, no_reload: None
    ) -> None:
        app, path = _app(
            tmp_path,
            {
                "providers": {},
                "models": {},
                "extensions": {"disabled": ["acme"], "sources": []},
                "shims": {"disabled": ["x"], "strict": True},
            },
        )

        response = await extensions_route.put_extension_config(
            _request(app, {"sources": ["contrib"], "install": ["contrib:acme"]})
        )

        assert response.status_code == 200
        assert _disk(path)["extensions"] == {
            "disabled": ["acme"],
            "sources": ["contrib"],
            "install": ["contrib:acme"],
        }
        assert _disk(path)["shims"] == {"disabled": ["x"], "strict": True}

    @pytest.mark.asyncio
    async def test_put_validates_install_against_the_saved_sources(
        self, tmp_path: Path, no_reload: None
    ) -> None:
        app, path = _app(
            tmp_path,
            {
                "providers": {},
                "models": {},
                "extensions": {"sources": ["contrib"]},
                "shims": {"strict": True},
            },
        )
        original = _disk(path)

        response = await extensions_route.put_extension_config(
            _request(app, {"install": ["argonne:alcf"]})
        )

        assert response.status_code == 400
        assert "does not declare" in json.loads(response.body)["error"]
        assert _disk(path)["extensions"] == original["extensions"]
        assert _disk(path)["shims"] == original["shims"]

    @pytest.mark.asyncio
    async def test_put_validates_an_install_left_untouched_by_a_source_change(
        self, tmp_path: Path, no_reload: None
    ) -> None:
        app, path = _app(
            tmp_path,
            {
                "providers": {},
                "models": {},
                "extensions": {
                    "sources": ["argonne"],
                    "install": ["argonne:alcf"],
                },
                "shims": {"strict": True},
            },
        )
        original = _disk(path)

        response = await extensions_route.put_extension_config(
            _request(app, {"sources": ["contrib"]})
        )

        assert response.status_code == 400
        assert "does not declare" in json.loads(response.body)["error"]
        assert _disk(path)["extensions"] == original["extensions"]
        assert _disk(path)["shims"] == original["shims"]

    @pytest.mark.asyncio
    async def test_put_refuses_a_selector_outside_saved_sources_without_strict(
        self, tmp_path: Path, no_reload: None
    ) -> None:
        app, path = _app(
            tmp_path,
            {
                "providers": {},
                "models": {},
                "extensions": {"sources": ["contrib"]},
            },
        )
        original = _disk(path)

        response = await extensions_route.put_extension_config(
            _request(app, {"install": ["argonne:alcf"]})
        )

        assert response.status_code == 400
        assert "does not declare" in json.loads(response.body)["error"]
        assert _disk(path)["extensions"] == original["extensions"]

    @pytest.mark.asyncio
    async def test_put_clears_an_empty_declaration(
        self, tmp_path: Path, no_reload: None
    ) -> None:
        app, path = _app(
            tmp_path,
            {
                "providers": {},
                "models": {},
                "extensions": {"sources": ["contrib"], "install": ["acme"]},
            },
        )

        response = await extensions_route.put_extension_config(
            _request(app, {"sources": [], "install": []})
        )

        assert response.status_code == 200
        assert "extensions" not in _disk(path)

    @pytest.mark.asyncio
    async def test_put_refuses_to_write_the_disabled_record(
        self, tmp_path: Path, no_reload: None
    ) -> None:
        app, path = _app(
            tmp_path, {"providers": {}, "models": {}, "extensions": {"disabled": ["x"]}}
        )

        response = await extensions_route.put_extension_config(
            _request(app, {"install": [], "disabled": []})
        )

        assert response.status_code == 400
        assert _disk(path)["extensions"] == {"disabled": ["x"]}

    @pytest.mark.asyncio
    async def test_the_old_shims_put_refuses_a_source_declaration(
        self, tmp_path: Path, no_reload: None
    ) -> None:
        app, path = _app(
            tmp_path, {"providers": {}, "models": {}, "shims": {"disabled": ["x"]}}
        )

        response = await shims_route.put_shim_sources(
            _request(app, {"sources": ["contrib"], "disabled": ["x"]})
        )

        assert response.status_code == 400
        assert "config/extensions" in json.loads(response.body)["error"]
        assert _disk(path)["shims"] == {"disabled": ["x"]}

    def test_both_catalogue_paths_are_registered(self) -> None:
        from llm_rosetta_gateway.admin.routes import config as config_routes

        text = inspect.getsource(config_routes.register_config_routes)

        assert '"/admin/api/config/extensions", methods=["GET"]' in text
        assert '"/admin/api/config/extensions", methods=["PUT"]' in text
        assert '"/admin/api/extensions/source-catalog", methods=["GET"]' in text
        assert '"/admin/api/config/shims/source-catalog", methods=["GET"]' in text


@pytest.fixture
def ext_dir(tmp_path: Path) -> Path:
    path = tmp_path / "extensions"
    path.mkdir()
    configure_extensions_dir(path)
    return path


def _install(ext_dir: Path, ext_id: str) -> None:
    wheel = build_wheel(ext_id, "0.1.0", [f"{ext_id}--chat_completions"])
    install_wheel(wheel, dest=ext_dir)


class TestRemovalClearsTheSelection:
    def _app(self, tmp_path: Path, install: Any, *, disabled: bool = True) -> Any:
        raw: dict[str, Any] = {
            "providers": {},
            "models": {},
            "extensions": {
                "sources": ["contrib"],
                "install": install,
                "disabled": ["acme"] if disabled else [],
            },
            "shims": {"disabled": ["x--chat_completions"]},
        }
        app, _ = _app(tmp_path, raw)
        return app

    @pytest.mark.asyncio
    async def test_removal_excludes_the_vendor_and_keeps_both_disabled_records(
        self, ext_dir: Path, tmp_path: Path, no_reload: None
    ) -> None:
        _install(ext_dir, "acme")
        app = self._app(tmp_path, ["contrib:acme", "acme"])
        path = Path(app.config_path)

        response = await extensions_route.post_extension_remove(
            _request(app, {}), "acme"
        )

        assert response.status_code == 200
        disk = _disk(path)
        assert "!acme" in disk["extensions"]["install"]
        assert not any(
            item in ("acme", "contrib:acme") for item in disk["extensions"]["install"]
        )
        assert disk["extensions"]["disabled"] == ["acme"]
        assert disk["shims"]["disabled"] == ["x--chat_completions"]
        assert not (ext_dir / "llm_rosetta_ext" / "acme").exists()

    @pytest.mark.asyncio
    async def test_a_replacement_keeps_the_install_selection(
        self, ext_dir: Path, tmp_path: Path, no_reload: None
    ) -> None:
        _install(ext_dir, "acme")
        app = self._app(tmp_path, ["contrib:acme"])
        path = Path(app.config_path)

        response = await extensions_route.post_extension_remove(
            _request(app, {"replace": True}), "acme"
        )

        assert response.status_code == 200
        assert _disk(path)["extensions"]["install"] == ["contrib:acme"]

    @pytest.mark.asyncio
    async def test_a_failed_config_write_deletes_nothing(
        self,
        ext_dir: Path,
        tmp_path: Path,
        no_reload: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _install(ext_dir, "acme")
        app = self._app(tmp_path, ["contrib:acme"])
        path = Path(app.config_path)
        assert (ext_dir / "llm_rosetta_ext" / "acme").is_dir()
        # The loader may stamp the config_version on its first read; the
        # install choice itself must not have changed.
        assert _disk(path)["extensions"]["install"] == ["contrib:acme"]

        def fail(*args: Any, **kwargs: Any) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(app.config_io, "save", fail)

        response = await extensions_route.post_extension_remove(
            _request(app, {}), "acme"
        )

        assert response.status_code == 500
        assert json.loads(response.body)["reason"] == "config_write_failed"
        assert (ext_dir / "llm_rosetta_ext" / "acme").is_dir()
        assert _disk(path)["extensions"]["install"] == ["contrib:acme"]
