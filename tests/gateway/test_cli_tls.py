"""The CA bundle fallback a bundled interpreter needs.

The Nuitka binary carries the build runner's OpenSSL, whose compiled-in trust
store may not exist on the host; these tests pin the one behaviour that keeps
HTTPS working there: an existing choice is never overridden, and a missing
default is replaced by the host's own bundle when there is one.
"""

from __future__ import annotations

import os
import ssl
from types import SimpleNamespace

import pytest

import llm_rosetta_gateway.cli._tls as tls


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    return monkeypatch


def _default_at(monkeypatch, path: str) -> None:
    monkeypatch.setattr(
        ssl, "get_default_verify_paths", lambda: SimpleNamespace(cafile=path)
    )


def test_an_explicit_bundle_is_left_alone(clean_env):
    clean_env.setenv("SSL_CERT_FILE", "/explicit.pem")

    assert tls.ensure_ca_bundle() is None
    assert os.environ.get("SSL_CERT_FILE") == "/explicit.pem"


def test_a_present_default_is_left_alone(clean_env, monkeypatch, tmp_path):
    default = tmp_path / "cert.pem"
    default.write_text("", encoding="utf-8")
    _default_at(monkeypatch, str(default))
    monkeypatch.setattr(tls, "CA_BUNDLES", (str(tmp_path / "other.pem"),))

    assert tls.ensure_ca_bundle() is None
    assert os.environ.get("SSL_CERT_FILE") is None


def test_a_missing_default_uses_the_host_bundle(clean_env, monkeypatch, tmp_path):
    bundle = tmp_path / "ca-bundle.crt"
    bundle.write_text("", encoding="utf-8")
    _default_at(monkeypatch, "/no/such/cert.pem")
    monkeypatch.setattr(tls, "CA_BUNDLES", (str(tmp_path / "absent.pem"), str(bundle)))

    assert tls.ensure_ca_bundle() == str(bundle)
    assert os.environ.get("SSL_CERT_FILE") == str(bundle)


def test_no_known_bundle_changes_nothing(clean_env, monkeypatch, tmp_path):
    _default_at(monkeypatch, "/no/such/cert.pem")
    monkeypatch.setattr(tls, "CA_BUNDLES", (str(tmp_path / "absent.pem"),))

    assert tls.ensure_ca_bundle() is None
    assert os.environ.get("SSL_CERT_FILE") is None
