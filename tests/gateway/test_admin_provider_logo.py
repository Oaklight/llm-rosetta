"""A provider save stores a custom logo and clears it when the editor sends "".

The editor always sends ``logo``; an empty string is the operator's delete,
not an absent field.  Without the explicit clear a deleted custom logo stayed
in the saved provider entry and came back on the next edit.
"""

from __future__ import annotations

from llm_rosetta_gateway.admin.routes._shared import _build_provider_entry


def _save(body: dict, existing: dict | None = None, name: str = "p") -> dict:
    return _build_provider_entry(
        body,
        api_key=body.get("api_key", "k"),
        base_url=body.get("base_url", "https://x"),
        existing_providers={} if existing is None else existing,
        resolve_name=name,
    )


def test_truthy_logo_is_stored() -> None:
    entry = _save({"base_url": "https://x", "logo": "https://cdn.example/p.svg"})

    assert entry["logo"] == "https://cdn.example/p.svg"


def test_empty_logo_clears_the_stored_value() -> None:
    stored = {"base_url": "https://x", "logo": "https://cdn.example/p.svg"}

    entry = _save({"base_url": "https://x", "logo": ""}, {"p": stored})

    assert "logo" not in entry


def test_dark_logo_is_stored_and_cleared_like_the_light_logo() -> None:
    stored = {"base_url": "https://x", "logo": "https://cdn.example/p.svg"}
    entry = _save(
        {"base_url": "https://x", "logo_dark": "https://cdn.example/p-dark.svg"},
        {"p": stored},
    )
    assert entry["logo_dark"] == "https://cdn.example/p-dark.svg"
    cleared = _save(
        {"base_url": "https://x", "logo_dark": ""},
        {"p": {**stored, "logo_dark": "https://cdn.example/p-dark.svg"}},
    )
    assert "logo_dark" not in cleared
