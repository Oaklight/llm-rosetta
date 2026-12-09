"""One credential-scheme table: every consumer reads it, a new scheme is one edit.

The gateway's credential schemes used to be restated in six places.  These
tests pin today's behaviour at each of them, then register a fourth scheme and
show that all six see it without a second edit.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from llm_rosetta.api import FORMAT_SPECS
from llm_rosetta_gateway.app.admin_catalogue import GatewayCatalogue
from llm_rosetta_gateway.middleware import auth as auth_middleware
from llm_rosetta_gateway.middleware.request_context import (
    RequestContext,
    request_context_var,
)
from llm_rosetta_gateway.observability.sanitize import sanitize_headers
from llm_rosetta_gateway.transport.credential_schemes import (
    DEFAULT_SCHEME,
    CredentialScheme,
    auth_header_fn,
    auth_headers,
    client_example,
    extract_credential,
    has_credential_header,
    redaction_header_names,
    register_scheme,
    scheme_for,
    schemes,
    unregister_scheme,
)
from llm_rosetta_gateway.transport.provider_info import (
    anthropic_auth,
    google_auth,
    openai_auth,
)


#: A scheme this gateway does not ship.  Registering it must reach every
#: consumer, including the ones that predate it, with no other edit.
ACME = CredentialScheme(
    key="acme",
    outbound=(("x-acme-key", "{key}"), ("x-acme-version", "1")),
    inbound_headers=(("x-acme-key", "raw"),),
    inbound_query="acme_key",
    redact=("x-acme-key",),
    example=("x-acme-key", "{key}"),
)


@pytest.fixture
def acme_scheme():
    """Install the fourth scheme for one test, then remove it."""
    register_scheme(ACME)
    try:
        yield ACME
    finally:
        unregister_scheme(ACME.key)


def _context(api_format: str | None) -> None:
    request_context_var.set(
        RequestContext(
            request_id="test",
            client_ip="127.0.0.1",
            api_format=api_format,
            is_admin=False,
        )
    )


# ---------------------------------------------------------------------------
# Today's behaviour, pinned at each consumer
# ---------------------------------------------------------------------------


def test_the_table_holds_the_three_catalog_schemes() -> None:
    assert set(schemes()) == {"openai", "anthropic", "google"}


def test_every_catalog_auth_key_has_a_scheme() -> None:
    """The catalog's ``auth`` vocabulary is the table's key vocabulary."""
    declared = {spec.auth for spec in FORMAT_SPECS if spec.auth}
    assert declared <= set(schemes())
    for auth in declared:
        assert scheme_for(auth).key == auth


def test_an_unknown_or_absent_auth_key_falls_back_to_bearer() -> None:
    assert scheme_for(None).key == DEFAULT_SCHEME
    assert scheme_for("no-such-scheme").key == DEFAULT_SCHEME
    assert auth_headers("no-such-scheme", "k") == {"Authorization": "Bearer k"}


@pytest.mark.parametrize(
    ("auth", "expected"),
    [
        ("openai", {"Authorization": "Bearer k"}),
        (
            "anthropic",
            {"x-api-key": "k", "anthropic-version": "2023-06-01"},
        ),
        ("google", {"x-goog-api-key": "k"}),
        (None, {"Authorization": "Bearer k"}),
    ],
)
def test_outbound_headers_are_unchanged(
    auth: str | None, expected: dict[str, str]
) -> None:
    """The upstream builder (consumer 1) sends exactly what it did before."""
    assert auth_headers(auth, "k") == expected
    assert auth_header_fn(auth)("k") == expected


def test_named_builders_delegate_to_the_table() -> None:
    assert openai_auth("k") == {"Authorization": "Bearer k"}
    assert anthropic_auth("k") == {
        "x-api-key": "k",
        "anthropic-version": "2023-06-01",
    }
    assert google_auth("k") == {"x-goog-api-key": "k"}


@pytest.mark.parametrize(
    ("auth", "headers", "query", "expected"),
    [
        ("openai", {"authorization": "Bearer k"}, {}, "k"),
        ("anthropic", {"x-api-key": "k"}, {}, "k"),
        ("google", {"x-goog-api-key": "k"}, {}, "k"),
        ("google", {}, {"key": ["k"]}, "k"),
        ("google", {"authorization": "Bearer k"}, {}, "k"),
        ("anthropic", {"authorization": "Bearer k"}, {}, "k"),
        ("openai", {}, {}, None),
        ("openai", {"authorization": "Basic abc"}, {}, None),
        ("anthropic", {"x-api-key": ""}, {}, None),
    ],
)
def test_inbound_extraction_is_unchanged(
    auth: str,
    headers: dict[str, str],
    query: dict[str, list[str]],
    expected: str | None,
) -> None:
    """Gateway-mode key reading (consumer 3) accepts the same forms."""
    assert extract_credential(auth, headers, query) == expected


def test_redaction_names_and_sanitizing_are_unchanged() -> None:
    """The sanitizer (consumer 4) redacts the same header names."""
    assert redaction_header_names() == frozenset(
        {"authorization", "x-api-key", "x-goog-api-key", "proxy-authorization"}
    )
    assert sanitize_headers(
        {
            "Authorization": "Bearer k",
            "x-api-key": "k",
            "x-goog-api-key": "k",
            "proxy-authorization": "k",
            "x-other": "kept",
        }
    ) == {
        "Authorization": "[REDACTED]",
        "x-api-key": "[REDACTED]",
        "x-goog-api-key": "[REDACTED]",
        "proxy-authorization": "[REDACTED]",
        "x-other": "kept",
    }


@pytest.mark.parametrize(
    ("auth", "expected"),
    [
        ("openai", {"name": "Authorization", "value": "Bearer {key}"}),
        ("anthropic", {"name": "x-api-key", "value": "{key}"}),
        ("google", {"name": "x-goog-api-key", "value": "{key}"}),
        (None, {"name": "Authorization", "value": "Bearer {key}"}),
    ],
)
def test_client_examples_are_unchanged(
    auth: str | None, expected: dict[str, str]
) -> None:
    """The API Keys page (consumer 2) shows the same header per scheme."""
    assert client_example(auth) == expected
    assert GatewayCatalogue().client_auth_example(auth) == expected


def test_google_client_detection_is_unchanged() -> None:
    """The shared-route sniff (consumer 5) keys on Google's inbound header."""
    from llm_rosetta_gateway.app.routes_models import prefers_google

    google = SimpleNamespace(headers={"x-goog-api-key": "k"})
    bearer = SimpleNamespace(headers={"authorization": "Bearer k"})
    query_only = SimpleNamespace(headers={})
    assert prefers_google(google) is True
    assert prefers_google(bearer) is False
    assert prefers_google(query_only) is False
    assert has_credential_header("google", {"x-goog-api-key": "k"}) is True
    assert has_credential_header("google", {"authorization": "Bearer k"}) is False


# ---------------------------------------------------------------------------
# A fourth scheme reaches every consumer from the one table
# ---------------------------------------------------------------------------


def test_a_fourth_scheme_reaches_every_consumer(acme_scheme: CredentialScheme) -> None:
    """Registering one scheme is enough: no consumer needs a second edit."""
    expected = {"x-acme-key": "k", "x-acme-version": "1"}

    # 1. The upstream builder.
    assert auth_headers("acme", "k") == expected
    assert auth_header_fn("acme")("k") == expected

    # 2. The API Keys page sample, through the admin boundary.
    assert GatewayCatalogue().client_auth_example("acme") == {
        "name": "x-acme-key",
        "value": "{key}",
    }

    # 3. Gateway-mode key extraction.
    _context("acme")
    try:
        request = SimpleNamespace(
            headers={"x-acme-key": "k"},
            query_params={},
        )
        assert auth_middleware._extract_key(request) == "k"
        assert (
            extract_credential("acme", {}, {"acme_key": ["from-query"]}) == "from-query"
        )
    finally:
        request_context_var.set(None)

    # 4. Redaction and the log sanitizer.
    assert "x-acme-key" in redaction_header_names()
    assert sanitize_headers({"x-acme-key": "k", "x-other": "kept"}) == {
        "x-acme-key": "[REDACTED]",
        "x-other": "kept",
    }

    # 5. The generic client sniff, while Google's own detection is unchanged.
    assert has_credential_header("acme", {"x-acme-key": "k"}) is True
    assert has_credential_header("google", {"x-acme-key": "k"}) is False

    # 6. The Bearer fallback for an unknown key still resolves to the default.
    assert scheme_for("acme").key == "acme"
    assert scheme_for("still-unknown").key == DEFAULT_SCHEME


def test_unregistering_a_scheme_restores_the_fallback(acme_scheme) -> None:
    assert scheme_for("acme").key == "acme"
    unregister_scheme("acme")
    assert "acme" not in schemes()
    assert scheme_for("acme").key == DEFAULT_SCHEME
