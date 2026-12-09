"""One reading of a URL's origin, shared by cache keys and face checks (#2019)."""

from __future__ import annotations

from urllib.parse import urlsplit

import pytest

from llm_rosetta_gateway.transport.url import origin_of, parse_origin, require_origin


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://api.example.com/v1", "https://api.example.com:443"),
        ("https://api.example.com:443/v1", "https://api.example.com:443"),
        ("https://api.example.com/", "https://api.example.com:443"),
        ("http://api.example.com/v1?x=1", "http://api.example.com:80"),
        ("http://api.example.com:8080/v1", "http://api.example.com:8080"),
        ("HTTPS://API.Example.COM/Path", "https://api.example.com:443"),
    ],
)
def test_a_valid_url_reads_as_scheme_host_and_default_port(
    url: str, expected: str
) -> None:
    """The trailing path, slash, query, host case and default port do not count."""
    assert origin_of(url) == expected


def test_http_and_https_fill_in_their_default_ports() -> None:
    http = parse_origin("http://h.example")
    https = parse_origin("https://h.example")

    assert http is not None and http.port == 80
    assert https is not None and https.port == 443


@pytest.mark.parametrize(
    "url",
    [
        "https://api.example.com:notaport/v1",
        "https://[::1/v1",
        "",
        "not a url",
    ],
)
def test_a_malformed_url_is_returned_unchanged(url: str) -> None:
    """A caller that only wants a cache key never has to guard the parse."""
    assert origin_of(url) == url
    assert parse_origin(url) is None


def test_an_explicit_non_default_port_is_kept() -> None:
    assert origin_of("https://h.example:8443/v1") == "https://h.example:8443"


def test_a_scheme_with_no_default_port_needs_an_explicit_one() -> None:
    assert origin_of("ftp://h.example") == "ftp://h.example"
    assert origin_of("ftp://h.example:21") == "ftp://h.example:21"


def test_an_already_split_url_reads_the_same_way() -> None:
    """The MCP cache key and fetch policy pass the split they already have."""
    text = "https://API.example.com:8443/v1"
    assert parse_origin(urlsplit(text)) == parse_origin(text)


def test_a_split_url_without_an_origin_keeps_its_text() -> None:
    """The fallback is the URL's text, not a ``SplitResult`` repr."""
    assert origin_of(urlsplit("not a url")) == "not a url"


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://user:pw@h.example/v1", "https://h.example:443"),
        ("https://[::1]/v1", "https://[::1]:443"),
        ("https://[::1]:8443/v1", "https://[::1]:8443"),
        # ``urlsplit`` reads port 0 as "no port", as it always did, so the
        # scheme's default applies.
        ("https://h.example:0/v1", "https://h.example:443"),
    ],
)
def test_userinfo_and_ipv6_read_as_the_origin(url: str, expected: str) -> None:
    assert origin_of(url) == expected


def test_require_origin_rejects_a_malformed_port() -> None:
    """A config parser rejects a URL it could never dial; a cache key does not."""
    with pytest.raises(ValueError):
        require_origin("https://api.example.com:notaport/v1")
    assert parse_origin("https://api.example.com:notaport/v1") is None
    assert require_origin("https://api.example.com/v1") == parse_origin(
        "https://api.example.com/v1"
    )
    assert require_origin("") is None
