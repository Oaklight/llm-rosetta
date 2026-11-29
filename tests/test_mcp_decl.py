"""The MCP server declaration and the secret type it carries (#1862).

A declaration holds a token, header values and a credential id.  Nothing that
prints, logs or serializes it may show them; only ``reveal()`` does.
"""

from __future__ import annotations

import copy
import json
import logging
import pickle
from typing import Any

import pytest

from llm_rosetta.conversion_warnings import DROPPED, WarningSink, report_loss
from llm_rosetta.ir.model import (
    REDACTED,
    McpServerDecl,
    Secret,
    redact_secrets,
)

TOKEN = "fake-token-for-the-redaction-test"
HEADER_VALUE = "fake-header-value-for-the-test"
CREDENTIAL = "fake-credential-id-for-the-test"
SECRETS = (TOKEN, HEADER_VALUE, CREDENTIAL)


def _decl() -> McpServerDecl:
    return {
        "name": "deepwiki",
        "origin": {"kind": "url", "value": "https://mcp.example.com/mcp"},
        "auth": {
            "token": Secret(TOKEN),
            "headers": {"X-Api-Key": Secret(HEADER_VALUE)},
            "credential_id": Secret(CREDENTIAL),
        },
        "allowed_tools": ["ask_question"],
        "approval": {"default": "never", "always": ["delete"]},
    }


def _assert_clean(text: str) -> None:
    for secret in SECRETS:
        assert secret not in text


class TestSecret:
    def test_every_text_form_is_redacted(self) -> None:
        s = Secret(TOKEN)
        percent = "%s" % s  # noqa: UP031
        for text in (repr(s), str(s), f"{s}", f"{s:>20}", percent):
            assert TOKEN not in text
        assert str(s) == REDACTED

    def test_reveal_is_the_only_way_to_the_value(self) -> None:
        assert Secret(TOKEN).reveal() == TOKEN

    def test_json_and_pickle_refuse(self) -> None:
        s = Secret(TOKEN)
        with pytest.raises(TypeError):
            json.dumps({"t": s})
        with pytest.raises(TypeError):
            pickle.dumps(s)

    def test_copy_keeps_the_value_and_a_secret_is_not_a_string(self) -> None:
        s = Secret(TOKEN)
        assert copy.deepcopy({"t": s})["t"].reveal() == TOKEN
        assert s == Secret(TOKEN)
        assert s != Secret("other")
        assert s != TOKEN

    def test_a_secret_is_immutable_and_wraps_only_str(self) -> None:
        s = Secret(TOKEN)
        with pytest.raises(AttributeError):
            setattr(s, "_value", "x")
        not_a_str: Any = 5
        with pytest.raises(TypeError):
            Secret(not_a_str)


class TestDeclarationShowsNoSecret:
    def test_repr_and_str_of_a_declaration(self) -> None:
        decl = _decl()
        _assert_clean(repr(decl))
        _assert_clean(str(decl))
        assert REDACTED in repr(decl["auth"])

    def test_a_json_dump_of_a_declaration_refuses_instead_of_writing(self) -> None:
        with pytest.raises(TypeError):
            json.dumps(_decl())

    def test_a_dump_with_str_default_shows_the_placeholder(self) -> None:
        text = json.dumps(_decl(), default=str)
        _assert_clean(text)
        assert REDACTED in text

    def test_redact_secrets_replaces_at_every_depth(self) -> None:
        nested: dict[str, Any] = {"servers": [_decl()], "pair": (Secret(TOKEN), 1)}
        out = redact_secrets(nested)
        _assert_clean(json.dumps(out))
        assert out["servers"][0]["auth"]["token"] == REDACTED
        assert out["servers"][0]["auth"]["headers"]["X-Api-Key"] == REDACTED
        assert out["pair"] == (REDACTED, 1)
        # the input is not changed
        assert nested["servers"][0]["auth"]["token"].reveal() == TOKEN

    def test_a_warning_built_from_a_declaration_carries_no_secret(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        decl = _decl()
        sink = WarningSink()
        with caplog.at_level(logging.DEBUG, logger="llm_rosetta"):
            report_loss(
                f"mcp server {decl['name']} dropped: {decl}",
                code=DROPPED,
                subject=decl["name"],
                leg="request",
                warnings=sink,
            )
        assert len(sink) == 1
        _assert_clean(str(sink[0]))
        _assert_clean(caplog.text)
