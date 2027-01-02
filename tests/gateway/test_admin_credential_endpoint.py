"""The admin endpoint for shim-declared credentials.

A provider whose shim ships ``auth.py`` has no key to type in: its credential
is a record the exchange owns.  The endpoint is how a record produced on a
machine with a browser reaches the gateway — and it must stay a courier: the
exchange decides the shape, the gateway never renders a token.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest


from llm_rosetta_gateway.observability.ops_log import (
    EVENT_CREDENTIAL_CHANGE,
    OpsLog,
    SEVERITY_INFO,
    SEVERITY_WARNING,
)
from llm_rosetta_gateway.ops import OpsContext
from llm_rosetta_gateway.routing.eligibility import provider_eligibility
from llm_rosetta_gateway.admin.routes.credential import (
    begin_provider_login,
    complete_provider_login,
    delete_provider_credential,
    get_provider_credential,
    put_provider_credential,
    refresh_provider_credential,
    test_provider_credential as check_provider_credential,
)
from llm_rosetta_gateway.transport.provider_info import (
    TOKEN_PENDING_SENTINEL,
    ProviderInfo,
    openai_auth,
)
from llm_rosetta.contracts.auth import AuthContext, AuthExchangeError
from _admin_app import fake_app

RECORD = {"access_token": "a", "refresh_token": "r", "id_token": "i", "client_id": "c"}


class _Exchange:
    """A credential exchange that records what the endpoint did to it."""

    kind = "oauth"
    consumes_key = False

    def __init__(self, *, fail_with: str | None = None, credential_fails: bool = False):
        self.fail_with = fail_with
        self.credential_fails = credential_fails
        self.installed: list[dict[str, Any]] = []
        self.revoked = 0
        self.credential_calls = 0
        self._record: dict[str, Any] | None = None

    def needs_interactive_setup(self, ctx: AuthContext) -> bool:
        return self._record is None

    async def credential(self, ctx: AuthContext) -> str:
        self.credential_calls += 1
        if self.credential_fails:
            raise AuthExchangeError("the token endpoint is unreachable")
        if self._record is None:
            from llm_rosetta.contracts.auth import InteractiveSetupRequired

            raise InteractiveSetupRequired("nothing installed")
        return "minted-token"

    def account_id(self, ctx: AuthContext) -> str | None:
        return (self._record or {}).get("subject")

    def describe(self, ctx: AuthContext) -> dict[str, Any] | None:
        if self._record is None:
            return None
        return {"connected": True, "subject": self._record["subject"]}

    def install(self, ctx: AuthContext, record: Any) -> dict[str, Any]:
        if self.fail_with:
            raise AuthExchangeError(self.fail_with)
        if not isinstance(record, dict):
            raise AuthExchangeError("a credential record must be an object")
        self.installed.append(record)
        self._record = {"subject": "user-1", **record}
        return {"connected": True, "subject": "user-1"}

    def revoke(self, ctx: AuthContext) -> bool:
        self.revoked += 1
        self._record = None
        return True


class _BrowserExchange(_Exchange):
    """A fake exchange for the webadmin start/callback courier."""

    def begin_login(self, ctx: AuthContext) -> dict[str, Any]:
        return {
            "authorization_url": "https://auth.example/authorize?state=opaque",
            "callback_url": "http://127.0.0.1:1455/auth/callback",
            "expires_at": 123.0,
            "access_token": "must-not-escape",
        }

    def complete_login(self, ctx: AuthContext, callback_url: str) -> dict[str, Any]:
        assert callback_url == "http://127.0.0.1:1455/auth/callback?code=c&state=s"
        self._record = {"subject": "user-1"}
        return {"connected": True, "subject": "user-1"}


class _VendorExchange(_BrowserExchange):
    """A vendor-managed exchange: the CLI owns the credential, not the ring."""

    vendor_managed = True


class _CodeExchange(_BrowserExchange):
    """An exchange whose page shows a code, not a callback URL."""

    def begin_login(self, ctx: AuthContext) -> dict[str, Any]:
        return {
            "authorization_url": "https://auth.example/authorize?state=opaque",
            "expires_at": 123.0,
            "paste_label": "Sign in, then paste the code the page shows.",
            "paste_placeholder": "the code on the page",
            "access_token": "must-not-escape",
        }


class _FieldExchange(_BrowserExchange):
    """An exchange whose install step takes named inputs."""

    def fields(self) -> tuple[dict[str, Any], ...]:
        return (
            {
                "key": "email",
                "label": "Account email",
                "placeholder": "you@example.gov",
                "help": "The address the account key belongs to.",
                "required": True,
            },
            {
                "key": "api_key",
                "label": "Account key",
                "placeholder": "sk-...",
                "required": "true",
            },
        )


class _LegacyExchange:
    """An exchange written before ``install()`` existed."""

    kind = "oauth"
    consumes_key = False

    def needs_interactive_setup(self, ctx: AuthContext) -> bool:
        return True

    async def credential(self, ctx: AuthContext) -> str:
        raise AuthExchangeError("nothing installed")

    def account_id(self, ctx: AuthContext) -> str | None:
        return None


def _pinfo(
    exchange: Any,
    *,
    key: str = TOKEN_PENDING_SENTINEL,
    keyless: bool = False,
    source: str = "static_key",
) -> ProviderInfo:
    return ProviderInfo(
        name="open_responses",
        config_name="chatgpt",
        api_key=key,
        base_url="https://api.openai.com/v1",
        auth_header_fn=openai_auth,
        url_template="{base_url}/responses",
        keyless=keyless,
        credential_source=source,
        auth_exchange=exchange,
        auth_context=(
            AuthContext(provider="chatgpt", state_dir="/tmp/none") if exchange else None
        ),
    )


class _Deferred:
    """The lifecycle slice the credential routes notify."""

    def __init__(self) -> None:
        self.ready: list[str] = []
        self.removed: list[str] = []

    async def provider_credential_ready(self, name: str, pinfo: Any) -> None:
        self.ready.append(name)

    async def provider_credential_removed(self, name: str, pinfo: Any) -> None:
        self.removed.append(name)


class _Request:
    """The slice of the request object these handlers read."""

    def __init__(
        self,
        config: Any,
        body: dict[str, Any] | None = None,
        *,
        ops_log: OpsLog | None = None,
    ) -> None:
        self.app = fake_app(
            gateway_config=config,
            ops_ctx=OpsContext(ops_log=ops_log) if ops_log is not None else None,
        )
        self._body = body or {}

    def json(self) -> dict[str, Any]:
        if not self._body:
            raise ValueError("no body")
        return self._body


def _config(*, exchange: Any = None, key: str = TOKEN_PENDING_SENTINEL):
    return SimpleNamespace(providers={"chatgpt": _pinfo(exchange, key=key)})


def _call(handler: Any, request: Any, name: str = "chatgpt") -> Any:
    return asyncio.run(handler(request, name))


class TestBrowserLogin:
    def test_start_returns_only_safe_authorization_fields(self):
        response = _call(
            begin_provider_login, _Request(_config(exchange=_BrowserExchange()))
        )
        payload = json.loads(response.body)

        assert response.status_code == 200
        assert payload["pending"] is True
        assert payload["authorization_url"].startswith("https://auth.example/")
        assert "access_token" not in payload
        assert "refresh_token" not in payload
        assert "id_token" not in payload

    def test_the_exchange_says_what_the_operator_pastes_back(self):
        """Globus shows a code; a loopback redirect yields a URL.

        The panel reuses one input box for both, so the label and placeholder
        come from the exchange instead of always asking for a callback URL.
        """
        payload = json.loads(
            _call(
                begin_provider_login, _Request(_config(exchange=_CodeExchange()))
            ).body
        )

        assert payload["paste_label"].startswith("Sign in, then paste the code")
        assert payload["paste_placeholder"] == "the code on the page"

    def test_an_exchange_without_hints_sends_none(self):
        payload = json.loads(
            _call(
                begin_provider_login, _Request(_config(exchange=_BrowserExchange()))
            ).body
        )

        assert "paste_label" not in payload
        assert "paste_placeholder" not in payload
        assert payload["callback_url"] == "http://127.0.0.1:1455/auth/callback"

    def test_a_non_string_hint_is_dropped(self):
        class _BadHints(_BrowserExchange):
            def begin_login(self, ctx: AuthContext) -> dict[str, Any]:
                return {
                    "authorization_url": "https://auth.example/authorize",
                    "paste_label": {"nested": "object"},
                    "paste_placeholder": ["x"],
                }

        payload = json.loads(
            _call(begin_provider_login, _Request(_config(exchange=_BadHints()))).body
        )

        assert "paste_label" not in payload
        assert "paste_placeholder" not in payload

    def test_callback_accepts_only_the_url_and_reseeds(self):
        exchange = _BrowserExchange()
        config = _config(exchange=exchange)
        deferred = _Deferred()
        request = _Request(
            config,
            {"callback_url": "http://127.0.0.1:1455/auth/callback?code=c&state=s"},
        )
        request.app.deferred_startup = deferred
        response = _call(complete_provider_login, request)
        payload = json.loads(response.body)

        assert response.status_code == 200
        assert payload["connected"] is True
        assert payload["summary"]["subject"] == "user-1"
        assert payload["summary"].get("access_token") is None
        assert exchange.installed == []
        # A stale pending credential is not "ready": readiness is the
        # application's decision, taken only after the ring holds the token.
        assert deferred.ready == ["chatgpt"]

    def test_a_sign_out_tells_the_lifecycle_to_stop_refreshing(self):
        exchange = _Exchange()
        pinfo = _pinfo(exchange)
        exchange.install(AuthContext(provider="chatgpt"), RECORD)
        config = SimpleNamespace(providers={"chatgpt": pinfo})
        deferred = _Deferred()
        request = _Request(config)
        request.app.deferred_startup = deferred

        response = _call(delete_provider_credential, request)

        assert response.status_code == 200
        assert json.loads(response.body)["removed"] is True
        assert deferred.removed == ["chatgpt"]

    def test_callback_rejects_a_record_or_extra_fields(self):
        response = _call(
            complete_provider_login,
            _Request(
                _config(exchange=_BrowserExchange()),
                {"callback_url": "x", "access_token": "secret"},
            ),
        )

        assert response.status_code == 400
        assert b"only a callback_url" in response.body
        assert b"secret" not in response.body


class TestGet:
    def test_a_provider_without_an_exchange_is_refused(self):
        response = _call(get_provider_credential, _Request(_config(key="sk-static")))

        assert response.status_code == 409
        assert b"mints no credential of its own" in response.body

    def test_an_unknown_provider_is_not_found(self):
        response = _call(get_provider_credential, _Request(_config()), name="nope")

        assert response.status_code == 404
        assert b"not found" in response.body

    def test_a_provider_waiting_for_a_sign_in_says_so(self):
        response = _call(
            get_provider_credential, _Request(_config(exchange=_Exchange()))
        )
        payload = json.loads(response.body)

        assert payload["installed"] is False
        assert payload["state"] == "needs_setup"
        assert payload["needs_interactive_setup"] is True
        assert payload["account"] is None
        assert payload["kind"] == "oauth"
        # No status yet reads as "the refresher will run", not "off".
        assert payload["refresher_enabled"] is True

    def test_a_record_that_cannot_be_read_is_its_own_state(self):
        """Neither "connected" nor "sign in" — the operator would take the
        wrong action for either."""
        exchange: Any = _Exchange()

        def boom(ctx):
            raise AuthExchangeError("the record is corrupt")

        exchange.describe = boom

        payload = json.loads(
            _call(get_provider_credential, _Request(_config(exchange=exchange))).body
        )

        assert payload["state"] == "unreadable"
        assert payload["installed"] is False

    def test_the_exchange_says_which_actions_would_work(self):
        """The card must not offer an install/sign-out that answers 501."""
        exchange = _Exchange()

        payload = json.loads(
            _call(get_provider_credential, _Request(_config(exchange=exchange))).body
        )

        assert payload["can_install"] is True
        assert payload["can_revoke"] is True

    def test_a_legacy_exchange_offers_neither_action(self):
        payload = json.loads(
            _call(
                get_provider_credential,
                _Request(_config(exchange=_LegacyExchange())),
            ).body
        )

        assert payload["can_install"] is False
        assert payload["can_revoke"] is False

    def test_the_inputs_the_exchange_declares_reach_the_panel(self):
        """A sign-in that needs an email gets a form, not a JSON textarea."""
        payload = json.loads(
            _call(
                get_provider_credential, _Request(_config(exchange=_FieldExchange()))
            ).body
        )

        assert [f["key"] for f in payload["fields"]] == ["email", "api_key"]
        assert payload["fields"][0]["required"] is True
        assert payload["fields"][0]["help"]
        # ``"true"`` from a declaration and ``True`` from Python mean the same.
        assert payload["fields"][1]["required"] is True
        assert payload["fields"][1]["placeholder"] == "sk-..."

    def test_an_exchange_that_declares_nothing_has_no_fields(self):
        payload = json.loads(
            _call(get_provider_credential, _Request(_config(exchange=_Exchange()))).body
        )

        assert payload["fields"] == []

    def test_the_exchange_record_template_and_help_reach_the_panel(self):
        """A single-record exchange can pre-fill the box and explain itself."""

        class _Hinted(_Exchange):
            def record_template(self):
                return '{\n  "session_cookie": "..."\n}'

            def record_help(self):
                return {"en": "Copy the cookie.", "zh": "复制 cookie。"}

        payload = json.loads(
            _call(get_provider_credential, _Request(_config(exchange=_Hinted()))).body
        )

        assert payload["record_template"] == '{\n  "session_cookie": "..."\n}'
        assert payload["record_help"] == {
            "en": "Copy the cookie.",
            "zh": "复制 cookie。",
        }

    def test_a_plain_string_record_help_is_stored_under_english(self):
        class _Hinted(_Exchange):
            def record_help(self):
                return "  Copy the cookie.  "

        payload = json.loads(
            _call(get_provider_credential, _Request(_config(exchange=_Hinted()))).body
        )

        assert payload["record_help"] == {"en": "Copy the cookie."}

    @pytest.mark.parametrize(
        "template",
        [
            "not json",
            "[1, 2]",  # not a record object
            "[]",
            "{}".replace("{}", '{"a": '),  # broken JSON
            123,
            {"session_cookie": "..."},
        ],
    )
    def test_a_record_template_that_is_not_json_object_text_is_dropped(self, template):
        class _Bad(_Exchange):
            def record_template(self):
                return template

        payload = json.loads(
            _call(get_provider_credential, _Request(_config(exchange=_Bad()))).body
        )

        assert "record_template" not in payload

    @pytest.mark.parametrize(
        "help_value",
        [
            "",
            "   ",
            {"not a language!": "x"},
            {"en": {"nested": "object"}},
            ["x"],
            42,
        ],
    )
    def test_a_record_help_that_carries_nothing_readable_is_dropped(self, help_value):
        class _Bad(_Exchange):
            def record_help(self):
                return help_value

        payload = json.loads(
            _call(get_provider_credential, _Request(_config(exchange=_Bad()))).body
        )

        assert "record_help" not in payload

    def test_broken_record_hint_methods_are_not_a_500(self):
        class _Broken(_Exchange):
            def record_template(self):
                raise RuntimeError("boom")

            def record_help(self):
                raise RuntimeError("boom")

        response = _call(get_provider_credential, _Request(_config(exchange=_Broken())))

        assert response.status_code == 200
        payload = json.loads(response.body)
        assert "record_template" not in payload
        assert "record_help" not in payload

    def test_the_base_exchange_declares_no_record_hints(self):
        from llm_rosetta.contracts.auth import BaseAuthExchange

        base = BaseAuthExchange()
        assert base.record_template() == ""
        assert base.record_help() == ""

    @pytest.mark.parametrize(
        "declared",
        [
            [{"key": "email"}],  # no label
            [{"label": "Email"}],  # no key
            [{"key": "not a key!", "label": "Email"}],
            [{"key": "../etc", "label": "Email"}],
            ["email"],  # not a mapping
        ],
    )
    def test_a_field_it_cannot_render_is_dropped(self, declared):
        class _Bad(_FieldExchange):
            def fields(self):
                return tuple(declared)

        payload = json.loads(
            _call(get_provider_credential, _Request(_config(exchange=_Bad()))).body
        )

        assert payload["fields"] == []

    def test_the_field_list_is_bounded(self):
        class _Many(_FieldExchange):
            def fields(self):
                return tuple({"key": f"f{i}", "label": f"Field {i}"} for i in range(20))

        payload = json.loads(
            _call(get_provider_credential, _Request(_config(exchange=_Many()))).body
        )

        assert len(payload["fields"]) == 8

    def test_a_silent_declaration_is_not_a_500(self):
        class _Broken(_FieldExchange):
            def fields(self):
                raise RuntimeError("boom")

        response = _call(get_provider_credential, _Request(_config(exchange=_Broken())))

        assert response.status_code == 200
        assert json.loads(response.body)["fields"] == []

    def test_a_record_with_a_refused_grant_is_not_reported_connected(self):
        """The refresh token of a refused grant stays in the store, so the
        exchange keeps answering; the record alone must not count as
        "connected" when the last mint asked for a human."""
        exchange = _Exchange()
        exchange.install(AuthContext(provider="chatgpt"), dict(RECORD))
        cfg = _config(exchange=exchange)
        cfg.providers["chatgpt"].token_status = {
            "enabled": True,
            "consecutive_failures": 2,
            "last_error": 'the grant was refused (400: {"error": "invalid_grant"})',
            "interactive_setup_required": True,
        }

        payload = json.loads(_call(get_provider_credential, _Request(cfg)).body)

        assert payload["state"] == "needs_setup"
        # The record is still readable; only the state changed.
        assert payload["installed"] is True
        assert payload["summary"]["subject"] == "user-1"

    def test_a_transient_refresh_failure_is_failing_not_needs_setup(self):
        """Refresh may recover a timeout; only a sign-in recovers a refused
        grant, so the two failures are not one state."""
        exchange = _Exchange()
        exchange.install(AuthContext(provider="chatgpt"), dict(RECORD))
        cfg = _config(exchange=exchange)
        cfg.providers["chatgpt"].token_status = {
            "enabled": True,
            "consecutive_failures": 1,
            "last_error": "the token endpoint answered 502",
        }

        payload = json.loads(_call(get_provider_credential, _Request(cfg)).body)

        assert payload["state"] == "failing"

    def test_an_unreadable_record_outranks_the_refresh_log(self):
        """A record that cannot be read is neither state; saying "sign in"
        would advise replacing a record the operator may be able to repair."""
        exchange: Any = _Exchange()
        exchange.install(AuthContext(provider="chatgpt"), dict(RECORD))

        def boom(ctx):
            raise AuthExchangeError("the record is corrupt")

        exchange.describe = boom
        cfg = _config(exchange=exchange)
        cfg.providers["chatgpt"].token_status = {
            "last_error": "the record is corrupt",
            "interactive_setup_required": True,
        }

        payload = json.loads(_call(get_provider_credential, _Request(cfg)).body)

        assert payload["state"] == "unreadable"

    def test_the_summary_never_carries_a_token(self):
        exchange = _Exchange()
        exchange.install(AuthContext(provider="chatgpt"), dict(RECORD))

        payload = json.loads(
            _call(get_provider_credential, _Request(_config(exchange=exchange))).body
        )

        assert payload["installed"] is True
        # The account identity is a digest, never the raw subject.
        assert payload["account"].startswith("acct:")
        assert "user-1" not in payload["account"]
        assert "a" not in json.dumps(payload.get("summary"))  # no access token


class TestPut:
    def test_a_record_is_handed_to_the_exchange_and_the_provider_reseeded(self):
        exchange = _Exchange()
        pinfo = _pinfo(exchange)
        request = _Request(SimpleNamespace(providers={"chatgpt": pinfo}), dict(RECORD))

        response = _call(put_provider_credential, request)
        payload = json.loads(response.body)

        assert response.status_code == 200
        assert payload["installed"] is True
        assert exchange.installed == [RECORD]
        # The key ring now holds what the exchange minted, without a restart.
        assert pinfo.key_ring.next() == "minted-token"
        assert provider_eligibility(pinfo).eligible is True

    def test_the_record_is_passed_through_untouched(self):
        """The exchange owns the shape; the gateway is a courier."""
        exchange = _Exchange()
        extra = {**RECORD, "vendor_specific": {"nested": [1, 2]}}

        _call(
            put_provider_credential,
            _Request(_config(exchange=exchange), dict(extra)),
        )

        assert exchange.installed == [extra]

    def test_a_refused_record_is_a_400_naming_the_reason(self):
        exchange = _Exchange(fail_with="the record carries no refresh token")

        response = _call(
            put_provider_credential, _Request(_config(exchange=exchange), dict(RECORD))
        )

        assert response.status_code == 400
        assert b"no refresh token" in response.body

    def test_an_empty_body_is_refused(self):
        response = _call(
            put_provider_credential, _Request(_config(exchange=_Exchange()))
        )

        assert response.status_code == 400

    def test_an_exchange_that_cannot_install_says_so(self):
        """A duck-typed exchange without the method at all."""
        response = _call(
            put_provider_credential,
            _Request(_config(exchange=_LegacyExchange()), dict(RECORD)),
        )

        assert response.status_code == 501

    def test_an_exchange_written_against_the_base_class_says_so_too(self):
        """``BaseAuthExchange.install`` raises; presence is not the question."""
        from llm_rosetta.contracts.auth import BaseAuthExchange

        class _BaseOnly(BaseAuthExchange):
            async def credential(self, ctx):  # pragma: no cover - never called
                return "unused"

        response = _call(
            put_provider_credential,
            _Request(_config(exchange=_BaseOnly()), dict(RECORD)),
        )

        assert response.status_code == 501
        assert b"does not implement install()" in response.body

    def test_a_reseed_that_fails_still_empties_the_ring(self):
        """The old token may belong to the account the operator just replaced.

        The record is installed, so the panel would say the new account is in
        use — while the ring still authenticates as the old one.  Emptied is
        the only honest state.
        """
        exchange = _Exchange(credential_fails=True)
        pinfo = _pinfo(exchange, key="old-account-token")
        request = _Request(SimpleNamespace(providers={"chatgpt": pinfo}), dict(RECORD))

        response = _call(put_provider_credential, request)

        assert response.status_code == 200
        assert exchange.installed == [RECORD]
        assert pinfo.key_ring.contains_only(TOKEN_PENDING_SENTINEL)
        assert provider_eligibility(pinfo).eligible is False
        # The record is in; only the minting failed, and the caller is told.
        payload = json.loads(response.body)
        assert payload["installed"] is True
        assert "not in use" in payload["error"]

    def test_a_provider_with_no_exchange_is_refused(self):
        response = _call(
            put_provider_credential, _Request(_config(key="sk-static"), dict(RECORD))
        )

        assert response.status_code == 409


class TestDeleteWithoutRevoke:
    """``revoke`` exists on the base class and raises; presence is not the
    question, so a base-only exchange must not be called at all."""

    @staticmethod
    def _base_only(path):
        from llm_rosetta.contracts.auth import BaseAuthExchange

        class _BaseOnly(BaseAuthExchange):
            def needs_interactive_setup(self, ctx):
                return not path.exists()

            async def credential(self, ctx):
                raise AuthExchangeError("nothing installed")

        return _BaseOnly()

    def test_nothing_installed_is_an_idempotent_success(self, tmp_path):
        pinfo = _pinfo(self._base_only(tmp_path / "rec.json"), key="live-token")
        request = _Request(SimpleNamespace(providers={"chatgpt": pinfo}))

        response = _call(delete_provider_credential, request)
        payload = json.loads(response.body)

        assert response.status_code == 200
        assert payload == {"provider": "chatgpt", "removed": True, "revoked": False}
        assert pinfo.key_ring.contains_only(TOKEN_PENDING_SENTINEL)

    def test_a_record_it_cannot_remove_is_not_a_sign_out(self, tmp_path):
        """200 with ``removed: false`` would make "signed out" and "did
        nothing" look alike; the 501 says which one happened."""
        record = tmp_path / "rec.json"
        record.write_text("{}")
        pinfo = _pinfo(self._base_only(record), key="live-token")
        request = _Request(SimpleNamespace(providers={"chatgpt": pinfo}))

        response = _call(delete_provider_credential, request)

        assert response.status_code == 501
        assert b"cannot sign out" in response.body
        assert record.exists()


class TestDelete:
    def test_sign_out_takes_the_live_token_out_of_use(self):
        """The ring must not keep sending a token the operator just revoked."""
        exchange = _Exchange()
        exchange.install(AuthContext(provider="chatgpt"), dict(RECORD))
        # A provider that has already served requests: the ring holds its token.
        pinfo = _pinfo(exchange, key="live-access-token")
        request = _Request(SimpleNamespace(providers={"chatgpt": pinfo}))
        assert pinfo.key_ring.next() == "live-access-token"

        payload = json.loads(_call(delete_provider_credential, request).body)

        assert payload == {"provider": "chatgpt", "removed": True, "revoked": True}
        assert exchange.revoked == 1
        assert pinfo.key_ring.contains_only(TOKEN_PENDING_SENTINEL)
        assert provider_eligibility(pinfo).eligible is False

    def test_a_provider_with_no_exchange_is_refused(self):
        response = _call(delete_provider_credential, _Request(_config(key="sk-static")))

        assert response.status_code == 409


def _command_pinfo(
    source: str = "config_command",
    *,
    key: str = TOKEN_PENDING_SENTINEL,
    command: list[str] | None = None,
) -> ProviderInfo:
    """A provider whose credential is an argv command, not a record."""
    return ProviderInfo(
        name="chat_completions",
        api_key=key,
        base_url="https://api.example/v1",
        auth_header_fn=openai_auth,
        url_template="{base_url}/chat/completions",
        token_command=command or ["python3", "token.py"],
        token_refresh_interval=3600,
        credential_token="cmd:" + "a" * 64,
        credential_source=source,
    )


class TestCommandCredential:
    def test_a_command_offers_no_record_actions(self):
        payload = json.loads(
            _call(
                get_provider_credential,
                _Request(SimpleNamespace(providers={"chatgpt": _command_pinfo()})),
            ).body
        )

        assert payload["can_install"] is False
        assert payload["can_revoke"] is False

    def test_a_waited_for_token_is_its_own_state(self):
        payload = json.loads(
            _call(
                get_provider_credential,
                _Request(SimpleNamespace(providers={"chatgpt": _command_pinfo()})),
            ).body
        )

        assert payload["source"] == "config_command"
        assert payload["kind"] == "command"
        assert payload["state"] == "initializing"
        assert payload["installed"] is False
        assert payload["command"] == ["python3", "token.py"]
        assert payload["command_editable"] is True
        assert payload["refresher_enabled"] is True
        # The digest, never a token.
        assert payload["credential"].startswith("cmd:")
        assert "token.py" not in payload["credential"]

    def test_a_shim_command_is_read_only_but_its_interval_is_not(self):
        payload = json.loads(
            _call(
                get_provider_credential,
                _Request(
                    SimpleNamespace(
                        providers={"chatgpt": _command_pinfo("shim_command")}
                    )
                ),
            ).body
        )

        assert payload["source"] == "shim_command"
        assert payload["command_editable"] is False
        assert payload["refresh_interval"] == 3600

    def test_a_live_token_is_connected(self):
        pinfo = _command_pinfo(key="live-token")
        pinfo.token_status = {
            "enabled": True,
            "last_refresh": "2026-11-04T00:00:00+00:00",
            "consecutive_failures": 0,
            "last_error": None,
        }

        payload = json.loads(
            _call(
                get_provider_credential,
                _Request(SimpleNamespace(providers={"chatgpt": pinfo})),
            ).body
        )

        assert payload["state"] == "connected"
        assert payload["token_status"]["last_refresh"].startswith("2026-")

    def test_a_failed_refresh_is_named(self):
        pinfo = _command_pinfo(key="old-token")
        pinfo.token_status = {
            "enabled": True,
            "last_refresh": None,
            "consecutive_failures": 2,
            "last_error": "the command exited 3",
        }

        payload = json.loads(
            _call(
                get_provider_credential,
                _Request(SimpleNamespace(providers={"chatgpt": pinfo})),
            ).body
        )

        assert payload["state"] == "failing"
        assert payload["token_status"]["consecutive_failures"] == 2

    def test_a_pending_command_that_failed_is_failing_not_initializing(self):
        """The sentinel is still in the ring, but there is an error to read.

        "Waiting for the first token" would bury the sentence that says why
        none has arrived.
        """
        pinfo = _command_pinfo()
        pinfo.token_status = {
            "enabled": True,
            "last_refresh": None,
            "consecutive_failures": 2,
            "last_error": "the command exited 3",
        }

        payload = json.loads(
            _call(
                get_provider_credential,
                _Request(SimpleNamespace(providers={"chatgpt": pinfo})),
            ).body
        )

        assert pinfo.credentials_pending is True
        assert payload["state"] == "failing"

    def test_a_switched_off_refresher_is_named(self):
        """A token that will not renew is still connected — say both.

        ``connected`` answers "is there a token"; the refresher is a second
        fact, and without it the panel implies the token renews itself.
        """
        pinfo = _command_pinfo(key="live-token")
        pinfo.token_status = {
            "enabled": False,
            "last_refresh": "2026-11-04T00:00:00+00:00",
            "consecutive_failures": 0,
            "last_error": None,
        }

        payload = json.loads(
            _call(
                get_provider_credential,
                _Request(SimpleNamespace(providers={"chatgpt": pinfo})),
            ).body
        )

        assert payload["state"] == "connected"
        assert payload["refresher_enabled"] is False

    def test_the_last_error_is_bounded(self):
        """A command can put a token in its own diagnostics.

        The token never leaves the process; the error text is the one field
        that could carry it, so it is truncated rather than rendered whole.
        """
        pinfo = _command_pinfo()
        pinfo.token_status = {"last_error": "x" * 800}

        payload = json.loads(
            _call(
                get_provider_credential,
                _Request(SimpleNamespace(providers={"chatgpt": pinfo})),
            ).body
        )

        rendered = payload["token_status"]["last_error"]
        assert len(rendered) <= 300
        assert rendered.endswith("…")


class TestRefresh:
    @pytest.mark.asyncio
    async def test_refresh_mints_a_new_token_now(self):
        pinfo = _command_pinfo(command=["python3", "-c", "print('fresh-token')"])
        request = _Request(SimpleNamespace(providers={"chatgpt": pinfo}))

        payload = json.loads(
            (await refresh_provider_credential(request, "chatgpt")).body
        )

        assert payload["ok"] is True
        assert pinfo.key_ring.next() == "fresh-token"
        assert payload["token_status"]["last_refresh"]

    @pytest.mark.asyncio
    async def test_a_failed_mint_keeps_the_old_key_and_says_why(self):
        pinfo = _command_pinfo(
            command=["python3", "-c", "import sys; sys.exit(3)"], key="old-token"
        )
        request = _Request(SimpleNamespace(providers={"chatgpt": pinfo}))

        payload = json.loads(
            (await refresh_provider_credential(request, "chatgpt")).body
        )

        assert payload["ok"] is False
        assert "exited with 3" in payload["error"]
        # The previous credential stays in the ring.
        assert pinfo.key_ring.next() == "old-token"

    @pytest.mark.asyncio
    async def test_a_static_key_has_nothing_to_refresh(self):
        request = _Request(_config(key="sk-static"))

        response = await refresh_provider_credential(request, "chatgpt")

        assert response.status_code == 409


class TestCredentialTest:
    @staticmethod
    def _probe(monkeypatch, payload: dict[str, Any]) -> None:
        from llm_rosetta_gateway.admin.routes import connectivity

        class _Probe:
            body = json.dumps(payload).encode()

        async def fake(request: Any, name: str) -> Any:
            return _Probe()

        monkeypatch.setattr(connectivity, "test_provider_connectivity", fake)

    @pytest.mark.asyncio
    async def test_a_keyless_agent_lane_runs_a_test_turn(self):
        """There is no token to mint and no host to dial; the lane is the test."""
        calls: list[Any] = []

        class _Lane:
            async def probe_provider(self, pinfo: Any) -> dict[str, Any]:
                calls.append(pinfo)
                return {
                    "ok": True,
                    "reachable": True,
                    "agent": {"name": "claude-agent-acp", "version": "0.109.1"},
                    "text": "OK",
                    "quota_observed": True,
                }

        pinfo = SimpleNamespace(
            config_name="claude",
            keyless=True,
            transport="acp",
            mints_credential=False,
        )
        request = _Request(SimpleNamespace(providers={"claude": pinfo}))
        request.app.transports = {"acp": _Lane()}

        payload = json.loads((await check_provider_credential(request, "claude")).body)

        assert calls == [pinfo]
        assert payload["ok"] is True
        assert payload["accepted"] is True
        assert payload["transport"] == "acp"
        assert payload["lane"]["agent"]["version"] == "0.109.1"
        assert any("allowance" in warning for warning in payload["warnings"])

    @pytest.mark.asyncio
    async def test_a_failed_lane_turn_reports_the_agent_error(self):
        class _Lane:
            async def probe_provider(self, pinfo: Any) -> dict[str, Any]:
                return {
                    "ok": False,
                    "reachable": True,
                    "needs_sign_in": True,
                    "error": "the agent is not signed in",
                }

        pinfo = SimpleNamespace(
            config_name="claude", keyless=True, transport="acp", mints_credential=False
        )
        request = _Request(SimpleNamespace(providers={"claude": pinfo}))
        request.app.transports = {"acp": _Lane()}

        payload = json.loads((await check_provider_credential(request, "claude")).body)

        assert payload["ok"] is False
        assert payload["reachable"] is True
        assert payload["error"] == "the agent is not signed in"
        assert any("not signed in" in warning for warning in payload["warnings"])

    @pytest.mark.asyncio
    async def test_an_accepted_token_is_reported(self, monkeypatch):
        self._probe(monkeypatch, {"endpoints": {"models": {"ok": True, "status": 200}}})
        pinfo = _command_pinfo(command=["python3", "-c", "print('fresh')"])
        request = _Request(SimpleNamespace(providers={"chatgpt": pinfo}))

        payload = json.loads((await check_provider_credential(request, "chatgpt")).body)

        assert payload["ok"] is True
        assert payload["accepted"] is True

    @pytest.mark.asyncio
    async def test_a_rejected_token_names_the_upstream_status(self, monkeypatch):
        self._probe(
            monkeypatch,
            {"endpoints": {"models": {"ok": False, "status": 401}}},
        )
        pinfo = _command_pinfo(command=["python3", "-c", "print('stale')"])
        request = _Request(SimpleNamespace(providers={"chatgpt": pinfo}))

        payload = json.loads((await check_provider_credential(request, "chatgpt")).body)

        assert payload["ok"] is False
        assert "401" in payload["error"]

    @pytest.mark.asyncio
    async def test_an_unreachable_host_is_not_a_rejected_token(self, monkeypatch):
        """The token was minted; the host did not answer.

        Reporting "rejected" would send the operator to redo a credential that
        is fine.
        """
        self._probe(
            monkeypatch,
            {
                "reachable": False,
                "base_error": "Connection to 127.0.0.1:9974 failed",
                "endpoints": {"models": {"ok": False, "error": "connection refused"}},
            },
        )
        pinfo = _command_pinfo(command=["python3", "-c", "print('fresh')"])
        request = _Request(SimpleNamespace(providers={"chatgpt": pinfo}))

        payload = json.loads((await check_provider_credential(request, "chatgpt")).body)

        assert payload["ok"] is False
        assert payload["reachable"] is False
        assert "unreachable" in payload["error"]
        assert "rejected" not in payload["error"]

    @pytest.mark.asyncio
    async def test_a_failed_mint_does_not_probe_the_upstream(self, monkeypatch):
        called = []

        async def fake(request: Any, name: str) -> Any:  # pragma: no cover
            called.append(name)
            raise AssertionError("the upstream must not be probed")

        from llm_rosetta_gateway.admin.routes import connectivity

        monkeypatch.setattr(connectivity, "test_provider_connectivity", fake)
        pinfo = _command_pinfo(command=["python3", "-c", "import sys; sys.exit(3)"])
        request = _Request(SimpleNamespace(providers={"chatgpt": pinfo}))

        payload = json.loads((await check_provider_credential(request, "chatgpt")).body)

        assert payload["ok"] is False
        assert "exited with 3" in payload["error"]
        assert called == []


class TestVendorManagedLogin:
    """The sign-in surface works for a lane the gateway never mints for."""

    def _request(self, exchange: Any) -> Any:
        pinfo = _pinfo(exchange, key="", keyless=True, source="none")
        return _Request(SimpleNamespace(providers={"chatgpt": pinfo}))

    def test_the_keyless_lane_still_offers_the_browser_flow(self):
        payload = json.loads(
            _call(get_provider_credential, self._request(_VendorExchange())).body
        )

        assert payload["source"] == "none"
        assert payload["vendor_managed"] is True
        assert payload["can_begin_login"] is True
        assert payload["can_complete_login"] is True

    def test_completing_a_sign_in_mints_nothing(self):
        exchange = _VendorExchange()
        request = self._request(exchange)
        request._body = {
            "callback_url": "http://127.0.0.1:1455/auth/callback?code=c&state=s"
        }

        payload = json.loads(_call(complete_provider_login, request).body)

        assert payload["connected"] is True
        assert exchange.credential_calls == 0
        assert (
            request.app.gateway_config.providers["chatgpt"].credentials_pending is False
        )

    def test_signing_out_does_not_need_a_key_ring(self):
        exchange = _VendorExchange()
        exchange._record = {"subject": "user-1"}
        request = self._request(exchange)

        payload = json.loads(_call(delete_provider_credential, request).body)

        assert payload == {"provider": "chatgpt", "removed": True, "revoked": True}
        assert exchange.credential_calls == 0

    def test_signing_out_does_not_mark_the_lane_failed(self):
        """The CLI's sign-out is not the gateway's credential failing."""
        from llm_rosetta_gateway.maintenance.startup import DeferredStartup
        from llm_rosetta_gateway.transport.provider_readiness import (
            ProviderInitState,
        )

        exchange = _VendorExchange()
        exchange._record = {"subject": "user-1"}
        pinfo = _pinfo(exchange, key="", keyless=True, source="none")
        startup = DeferredStartup(
            SimpleNamespace(providers={"chatgpt": pinfo}), SimpleNamespace()
        )
        request = _Request(SimpleNamespace(providers={"chatgpt": pinfo}))
        request.app.deferred_startup = startup

        payload = json.loads(_call(delete_provider_credential, request).body)

        assert payload["removed"] is True
        assert startup.provider_state("chatgpt") is not ProviderInitState.FAILED
        assert "interactive_setup_required" not in (pinfo.token_status or {})


class TestCredentialAudit:
    @pytest.mark.parametrize(
        ("action", "run", "severity"),
        [
            (
                "installed",
                lambda request: _call(put_provider_credential, request),
                SEVERITY_INFO,
            ),
            (
                "login_completed",
                lambda request: _call(complete_provider_login, request),
                SEVERITY_INFO,
            ),
            (
                "login_failed",
                lambda request: _call(complete_provider_login, request),
                SEVERITY_WARNING,
            ),
            (
                "refreshed",
                lambda request: asyncio.run(
                    refresh_provider_credential(request, "chatgpt")
                ),
                SEVERITY_INFO,
            ),
            (
                "refresh_failed",
                lambda request: asyncio.run(
                    refresh_provider_credential(request, "chatgpt")
                ),
                SEVERITY_WARNING,
            ),
        ],
    )
    def test_each_lifecycle_action_writes_one_row_without_the_record(
        self, action, run, severity
    ):
        exchange = _BrowserExchange(credential_fails=action == "login_failed")
        log = OpsLog()
        if action in {"refreshed", "refresh_failed"}:
            command = (
                ["python3", "-c", "import sys; sys.exit(3)"]
                if action == "refresh_failed"
                else ["python3", "-c", "print('fresh-token')"]
            )
            config = SimpleNamespace(
                providers={"chatgpt": _command_pinfo(command=command, key="old-token")}
            )
        else:
            config = _config(exchange=exchange)
        body = (
            {"callback_url": "http://127.0.0.1:1455/auth/callback?code=c&state=s"}
            if action in {"login_completed", "login_failed"}
            else (
                {
                    "access_token": "SECRET-ACCESS-VALUE",
                    "refresh_token": "SECRET-REFRESH-VALUE",
                }
                if action == "installed"
                else None
            )
        )
        request = _Request(config, body, ops_log=log)

        run(request)

        entries, _ = asyncio.run(log.get_entries())
        assert [e["event_type"] for e in entries] == [EVENT_CREDENTIAL_CHANGE]
        assert entries[0]["details"] == {"provider": "chatgpt", "action": action}
        assert entries[0]["severity"] == severity
        row = json.dumps(entries)
        for secret in (
            "SECRET-ACCESS-VALUE",
            "SECRET-REFRESH-VALUE",
            "callback_url",
            "minted-token",
        ):
            assert secret not in row
        assert "chatgpt" in row

    def test_sign_out_records_a_removal(self):
        exchange = _Exchange()
        exchange.install(AuthContext(provider="chatgpt"), dict(RECORD))
        log = OpsLog()
        pinfo = _pinfo(exchange)
        request = _Request(SimpleNamespace(providers={"chatgpt": pinfo}), ops_log=log)

        _call(delete_provider_credential, request)

        entries, _ = asyncio.run(log.get_entries())
        assert entries[0]["details"] == {
            "provider": "chatgpt",
            "action": "removed",
        }
        assert "access_token" not in json.dumps(entries)

    def test_a_refused_record_writes_no_row(self):
        log = OpsLog()
        exchange = _Exchange(fail_with="the record carries no refresh token")

        response = _call(
            put_provider_credential,
            _Request(_config(exchange=exchange), dict(RECORD), ops_log=log),
        )

        assert response.status_code == 400
        entries, _ = asyncio.run(log.get_entries())
        assert entries == []
