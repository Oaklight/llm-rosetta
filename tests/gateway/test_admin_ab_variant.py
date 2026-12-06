"""Same-origin admin frontend variants, selected server-side per session.

Three things this covers, each the shape of a real risk, not a hypothetical:

- the split draw is deterministic and respects its configured weights, so a
  session's bucket is reproducible and the split is actually enforced;
- the override-then-fallback file lookup (``admin/static.py``) never lets a
  malformed variant name escape the package, and quietly serves the default
  tree for anything it does not recognize;
- the two in-process caches (``_admin_html_cache`` / ``_static_cache`` in
  ``admin/routes/auth.py``) are keyed by variant as well as by what they
  already keyed on — the concrete bug this plan names: without the variant
  in the key, the first request after a restart pins its bytes for every
  session regardless of bucket.  The integration test below proves this
  with two live cookie jars, not just by reading the source.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest

from _admin_app import fake_app
from llm_rosetta_gateway.admin import static as admin_static
from llm_rosetta_gateway.admin.routes import auth as admin_auth
from llm_rosetta_gateway.app import create_app
from llm_rosetta_gateway.config import GatewayConfig
from llm_rosetta_gateway.config.settings import _parse_ab_variant
from llm_rosetta_gateway.middleware.auth import AuthState, SessionInfo, _draw_variant


def _session(state: AuthState, session_id: str) -> SessionInfo:
    """The session record, asserted present so the test can read its variant."""
    info = state.get_session(session_id)
    assert info is not None
    return info


class TestDrawVariant:
    def test_an_empty_split_is_always_the_default(self):
        for session_id in ("a" * 64, "b" * 64, "0123456789abcdef" * 4):
            assert _draw_variant(session_id, {}) == "stable"

    def test_a_full_split_always_wins(self):
        for session_id in ("a" * 64, "deadbeef" * 8, "ff" * 32):
            assert _draw_variant(session_id, {"b": 1.0}) == "b"

    def test_the_draw_is_deterministic_for_the_same_id(self):
        split = {"b": 0.1}
        session_id = "f" * 64
        assert _draw_variant(session_id, split) == _draw_variant(session_id, split)

    def test_a_realistic_split_lands_close_to_its_weight(self):
        # Not a statistical test of the hash itself — just confirms the
        # accumulation picks each bucket in roughly the configured share
        # over enough draws, rather than e.g. only ever returning the last
        # name in iteration order.
        split = {"b": 0.5}
        counts = {"stable": 0, "b": 0}
        for i in range(2000):
            counts[_draw_variant(f"session-{i}", split)] += 1
        assert 800 < counts["b"] < 1200

    def test_several_variants_partition_without_overlap(self):
        split = {"b": 0.3, "c": 0.3}
        counts = {"stable": 0, "b": 0, "c": 0}
        for i in range(3000):
            counts[_draw_variant(f"session-{i}", split)] += 1
        # Expected 900 each; generous bounds, this is a sanity check on the
        # accumulation, not a statistical test of the hash.
        assert 700 < counts["b"] < 1100
        assert 700 < counts["c"] < 1100
        assert counts["stable"] > 0

    def test_iteration_order_of_the_split_dict_does_not_matter(self):
        session_id = "a" * 64
        forward = _draw_variant(session_id, {"b": 0.2, "c": 0.2})
        backward = _draw_variant(session_id, {"c": 0.2, "b": 0.2})
        assert forward == backward


class TestCreateSessionAssignsVariant:
    def test_every_session_gets_the_default_with_no_split_configured(self):
        state = AuthState(keystore=None, internal_token="t")
        for _ in range(20):
            session_id = state.create_session()
            assert _session(state, session_id).variant == "stable"

    def test_every_session_gets_the_one_variant_when_the_split_is_total(self):
        state = AuthState(keystore=None, internal_token="t", ab_variant={"b": 1.0})
        for _ in range(20):
            session_id = state.create_session()
            assert _session(state, session_id).variant == "b"

    def test_reconfiguring_the_split_does_not_move_an_existing_session(self):
        state = AuthState(keystore=None, internal_token="t")
        session_id = state.create_session()
        assert _session(state, session_id).variant == "stable"
        state.configure_ab_variant({"b": 1.0})
        # The existing session is untouched; only a *new* one draws "b".
        assert _session(state, session_id).variant == "stable"
        assert _session(state, state.create_session()).variant == "b"


class TestParseAbVariant:
    def test_absent_or_empty_is_no_split(self):
        assert _parse_ab_variant(None) == {}
        assert _parse_ab_variant({}) == {}
        assert _parse_ab_variant("") == {}

    def test_a_well_formed_split_round_trips(self):
        assert _parse_ab_variant({"b": 0.1}) == {"b": 0.1}
        assert _parse_ab_variant({"b": 0.3, "c": 0.2}) == {"b": 0.3, "c": 0.2}

    def test_not_a_mapping_is_refused(self):
        with pytest.raises(ValueError, match="mapping"):
            _parse_ab_variant("b")
        with pytest.raises(ValueError, match="mapping"):
            _parse_ab_variant(["b"])

    def test_a_fraction_out_of_range_is_refused(self):
        with pytest.raises(ValueError, match=r"\(0, 1\]"):
            _parse_ab_variant({"b": 0})
        with pytest.raises(ValueError, match=r"\(0, 1\]"):
            _parse_ab_variant({"b": 1.5})
        with pytest.raises(ValueError, match=r"\(0, 1\]"):
            _parse_ab_variant({"b": -0.1})

    def test_fractions_summing_past_one_are_refused(self):
        with pytest.raises(ValueError, match="sum"):
            _parse_ab_variant({"b": 0.6, "c": 0.6})

    def test_declaring_the_default_name_is_refused(self):
        with pytest.raises(ValueError, match="stable"):
            _parse_ab_variant({"stable": 0.1})

    def test_a_non_number_fraction_is_refused(self):
        with pytest.raises(ValueError, match="number"):
            _parse_ab_variant({"b": "a lot"})

    def test_an_empty_name_is_refused(self):
        with pytest.raises(ValueError, match="non-empty"):
            _parse_ab_variant({"": 0.1})


class TestStaticOverrideFallback:
    """``load_admin_html``/``load_static_file`` try a variant's own tree
    first and fall back to the default one, file by file."""

    def test_an_unset_variant_serves_the_default(self):
        default_html = admin_static.load_admin_html()
        assert admin_static.load_admin_html(None) == default_html

    def test_an_unrecognised_variant_falls_back_to_the_default(self):
        default_html = admin_static.load_admin_html()
        assert admin_static.load_admin_html("no-such-variant") == default_html
        default_js, _ct = admin_static.load_static_file("js/core/auth.js")
        assert admin_static.load_static_file("js/core/auth.js", "no-such-variant") == (
            default_js,
            _ct,
        )

    def test_a_malformed_variant_name_cannot_escape_the_package(self):
        default_js, ct = admin_static.load_static_file("js/core/auth.js")
        for bad in ("../../../../etc/passwd", "a/b", "a b", ""):
            assert admin_static.load_static_file("js/core/auth.js", bad) == (
                default_js,
                ct,
            )

    def test_a_variant_with_no_override_for_this_file_falls_back(self, tmp_path):
        # No admin/variants/<name>/ directory exists in the shipped package
        # for any test variant, so every lookup here is already exercising
        # the "no override" branch; this just names that fact explicitly for
        # a variant whose name is otherwise well-formed.
        default_html = admin_static.load_admin_html()
        assert admin_static.load_admin_html("b") == default_html

    def test_a_variant_that_overrides_the_page_gets_its_own_html(
        self, tmp_path, monkeypatch
    ):
        # The shipped tree has no variants/ directory, so point the loader at
        # a temporary package root that does.
        package = tmp_path / "admin"
        (package / "variants" / "b").mkdir(parents=True)
        (package / "admin.html").write_text("default page", encoding="utf-8")
        (package / "variants" / "b" / "admin.html").write_text(
            "variant page", encoding="utf-8"
        )
        monkeypatch.setattr(admin_static, "_package", lambda: package)

        assert admin_static.load_admin_html("b") == "variant page"
        # A variant that has no override still reads the default tree.
        assert admin_static.load_admin_html("stable") == "default page"

    def test_a_variant_overrides_one_static_file_and_falls_back_per_file(
        self, tmp_path, monkeypatch
    ):
        package = tmp_path / "admin"
        default_dir = package / "js" / "core"
        override_dir = package / "variants" / "b" / "js" / "core"
        default_dir.mkdir(parents=True)
        override_dir.mkdir(parents=True)
        (default_dir / "one.js").write_text("default one", encoding="utf-8")
        (default_dir / "two.js").write_text("default two", encoding="utf-8")
        (override_dir / "one.js").write_text("variant one", encoding="utf-8")
        monkeypatch.setattr(admin_static, "_package", lambda: package)

        assert admin_static.load_static_file("js/core/one.js", "b") == (
            b"variant one",
            "text/javascript; charset=utf-8",
        )
        # The file this variant does not override still comes from the
        # default tree.
        assert admin_static.load_static_file("js/core/two.js", "b") == (
            b"default two",
            "text/javascript; charset=utf-8",
        )


def _request_with_session(variant: str) -> SimpleNamespace:
    state = AuthState(keystore=None, internal_token="t")
    session_id = state.create_session()
    _session(state, session_id).variant = variant
    return SimpleNamespace(
        app=fake_app(auth_state=state),
        headers={},
        cookies={"rosetta_admin_session": session_id},
        path_params={},
    )


class TestResolveVariant:
    def test_a_sessions_own_variant_is_resolved(self):
        request = _request_with_session("b")
        assert admin_auth._resolve_variant(request) == "b"

    def test_no_cookie_resolves_to_the_default(self):
        state = AuthState(keystore=None, internal_token="t")
        request = SimpleNamespace(
            app=fake_app(auth_state=state), headers={}, cookies={}
        )
        assert admin_auth._resolve_variant(request) == "stable"

    def test_an_app_with_no_auth_wiring_resolves_to_the_default(self):
        request = SimpleNamespace(app=fake_app(), headers={}, cookies={})
        assert admin_auth._resolve_variant(request) == "stable"


class TestHtmlAndStaticCacheKeysIncludeVariant:
    """The concrete bug this plan names: without the variant in the cache
    key, whichever bucket's request reaches the route first pins its bytes
    for every session.  Two live cookie jars over the real route handlers,
    not just a read of the dict literal."""

    def setup_method(self) -> None:
        admin_auth._admin_html_cache.clear()
        admin_auth._static_cache.clear()

    @pytest.mark.asyncio
    async def test_two_variants_get_their_own_cached_html(self):
        stable = await admin_auth.serve_admin_html(_request_with_session("stable"))
        b = await admin_auth.serve_admin_html(_request_with_session("b"))
        # Nothing actually overrides admin.html for "b" in this tree, so the
        # bytes are identical today — the cache-separation claim is that
        # BOTH keys exist independently, not that their content differs.
        assert ("", "stable") in admin_auth._admin_html_cache
        assert ("", "b") in admin_auth._admin_html_cache
        assert stable.body == b.body

    @pytest.mark.asyncio
    async def test_two_variants_get_their_own_cached_static_file_including_gzip(self):
        for variant in ("stable", "b"):
            request = _request_with_session(variant)
            request.path_params = {"path": "js/core/auth.js"}
            request.headers = {"accept-encoding": "gzip"}
            response = await admin_auth.serve_admin_static(request)
            assert response.headers.get("Content-Encoding") == "gzip"
        assert ("js/core/auth.js", "stable") in admin_auth._static_cache
        assert ("js/core/auth.js", "b") in admin_auth._static_cache
        # The gzip write-back (the line that still keyed on bare `subpath`
        # before this fix) must have landed under each variant's own key.
        _data, _ct, _etag, gzipped_stable = admin_auth._static_cache[
            ("js/core/auth.js", "stable")
        ]
        _data, _ct, _etag, gzipped_b = admin_auth._static_cache[
            ("js/core/auth.js", "b")
        ]
        assert gzipped_stable is not None
        assert gzipped_b is not None


async def _http(
    port: int, raw: bytes, cookie: str | None = None
) -> tuple[int, dict, bytes]:
    """One HTTP/1.1 request/response over a real socket to the test server."""
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    if cookie:
        # Keep the CRLF that ends the previous header line; only the blank
        # line gets replaced with one more header plus its own blank line.
        raw = raw.replace(b"\r\n\r\n", f"\r\nCookie: {cookie}\r\n\r\n".encode(), 1)
    writer.write(raw)
    await writer.drain()
    writer.write_eof()
    data = await reader.read()
    writer.close()
    head, _, body = data.partition(b"\r\n\r\n")
    status_line, *header_lines = head.decode().split("\r\n")
    headers = {
        k.strip().lower(): v.strip()
        for k, _, v in (line.partition(":") for line in header_lines)
    }
    return int(status_line.split()[1]), headers, body


def _login_request(password: str) -> bytes:
    payload = json.dumps({"password": password}).encode()
    return (
        b"POST /admin/api/login HTTP/1.1\r\nHost: t\r\nConnection: close\r\n"
        b"Content-Type: application/json\r\nContent-Length: "
        + str(len(payload)).encode()
        + b"\r\n\r\n"
        + payload
    )


def _get_request(path: str) -> bytes:
    return f"GET {path} HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n".encode()


@pytest.mark.asyncio
async def test_two_live_cookie_jars_get_their_own_variants_bytes(tmp_path, monkeypatch):
    """The plan's own end-to-end proof: two real sessions, logged in through
    the real HTTP route, must each see their own variant's bytes for the
    *same* `GET /admin` — not just two dict keys, the actual response body.

    `load_admin_html` is monkeypatched to make the two variants' content
    visibly different without needing a real override file on disk; the
    bucket is still assigned by the real login flow and resolved by the
    real `_resolve_variant`/`serve_admin_html`, so this still exercises the
    cache-key fix, not the monkeypatch.
    """
    real_load = admin_static.load_admin_html
    # `serve_admin_html` calls the name it imported into its own module
    # (`from ..static import load_admin_html`), not an attribute lookup on
    # `static` each time — patch where it is actually called.
    monkeypatch.setattr(
        admin_auth,
        "load_admin_html",
        lambda variant=None: real_load() + f"<!-- variant:{variant} -->",
    )

    raw = {
        "providers": {},
        "models": {},
        "server": {
            "data_dir": str(tmp_path / "data"),
            "open_on_no_keys": True,
            "admin_password": "pw",
        },
    }
    app: Any = await create_app(GatewayConfig(raw))
    listener = await asyncio.start_server(app._handle_connection, "127.0.0.1", 0)
    port = listener.sockets[0].getsockname()[1]
    try:
        status_a, headers_a, _ = await _http(port, _login_request("pw"))
        assert status_a == 200
        cookie_a = headers_a["set-cookie"].split(";")[0]
        status_b, headers_b, _ = await _http(port, _login_request("pw"))
        assert status_b == 200
        cookie_b = headers_b["set-cookie"].split(";")[0]

        # Force the two real sessions deterministically apart (rather than
        # relying on the hash to land each login in a different bucket):
        # the point under test is cache separation, not the draw itself,
        # which TestDrawVariant already covers on its own.
        token_a = cookie_a.split("=", 1)[1]
        token_b = cookie_b.split("=", 1)[1]
        app.auth_state.get_session(token_a).variant = "stable"
        app.auth_state.get_session(token_b).variant = "b"

        _status, _headers, body_a = await _http(
            port, _get_request("/admin"), cookie=cookie_a
        )
        _status, _headers, body_b = await _http(
            port, _get_request("/admin"), cookie=cookie_b
        )
        assert b"<!-- variant:stable -->" in body_a
        assert b"<!-- variant:b -->" in body_b
        assert body_a != body_b

        # And asking again for the same two sessions must not have crossed
        # over, which is exactly what an unkeyed cache would do on request 2.
        _status, _headers, body_a_again = await _http(
            port, _get_request("/admin"), cookie=cookie_a
        )
        assert body_a_again == body_a
    finally:
        listener.close()
        await listener.wait_closed()
