"""The registry law for provider-name-bearing config fields.

``config.references.PROVIDER_NAME_FIELDS`` declares every field that can carry
a provider name.  A rename either rewrites a field through the reference map,
or the field is exempted with a reason.  This module holds the table to that
law: it exercises one real value per declared shape through a rename and a
removal, and it proves that a field the table does not declare is caught.
"""

from __future__ import annotations

from typing import Any

from llm_rosetta_gateway.config import ConfigDocument, GatewayConfig
from llm_rosetta_gateway.config import references
from llm_rosetta_gateway.config.references import ProviderNameField

PROVIDER = {
    "type": "chat_completions",
    "base_url": "https://api.example/v1",
    "api_key": "test-key",
}
EMBEDDING_PROVIDER = {
    "format": "openai",
    "base_url": "https://api.openai.com/v1",
    "api_key": "test-key",
}


def _document() -> dict[str, Any]:
    """A document with one field for every declared inventory row."""
    return {
        "providers": {
            "old": {**PROVIDER, "embeddings_format": "openai"},
            "other": dict(PROVIDER),
        },
        "models": {
            "bare": "old",
            "single": {"provider": "old", "upstream_model": "u"},
            "lane-names": {"providers": ["old", "other"]},
            "lane-objects": {
                "providers": [
                    {"name": "old", "upstream_model": "a"},
                    {"name": "other"},
                ]
            },
            "rules": {
                "providers": ["old", "other"],
                "routing": {
                    "rules": [
                        {"when": {}, "use": "old"},
                        {"when": {}, "pause": "old"},
                    ]
                },
            },
        },
        # The unified entry declares the embeddings endpoint, so the legacy
        # sections below are the same accounts and must follow a rename.
        "embeddings_providers": {
            "old": dict(EMBEDDING_PROVIDER),
            "other": dict(EMBEDDING_PROVIDER),
        },
        "embeddings_models": {
            "bare": "old",
            "single": {"provider": "old", "upstream_model": "u"},
            "lane-names": {"providers": ["old", "other"]},
            "lane-objects": {
                "providers": [
                    {"name": "old", "upstream_model": "a"},
                    {"name": "other"},
                ]
            },
            "rules": {
                "providers": ["old", "other"],
                "routing": {
                    "rules": [
                        {"when": {}, "use": "old"},
                        {"when": {}, "pause": "old"},
                    ]
                },
            },
        },
    }


def _value_paths(value: Any, path: str = ""):
    """Yield ``(path, scalar)`` for every value, with ``[]`` for one item."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _value_paths(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list):
        for item in value:
            yield from _value_paths(item, f"{path}.[]" if path else "[]")
    else:
        yield path, value


def _key_paths(value: Any, path: str = ""):
    """Yield the path of every mapping key."""
    if isinstance(value, dict):
        for key, item in value.items():
            child = f"{path}.{key}" if path else str(key)
            yield child
            yield from _key_paths(item, child)
    elif isinstance(value, list):
        for item in value:
            yield from _key_paths(item, f"{path}.[]" if path else "[]")


def _matches(pattern: str, path: str) -> bool:
    """Whether one inventory path pattern names *path*.

    ``*`` matches one whole segment or a part of it (``*_models``), and ``[]``
    matches one array-item segment.
    """
    pattern_parts = pattern.split(".")
    path_parts = path.split(".")
    if len(pattern_parts) != len(path_parts):
        return False
    for pattern_part, path_part in zip(pattern_parts, path_parts):
        if pattern_part == "[]":
            if path_part != "[]":
                return False
        elif pattern_part != "*":
            if "*" in pattern_part:
                prefix, suffix = pattern_part.split("*", 1)
                if not (path_part.startswith(prefix) and path_part.endswith(suffix)):
                    return False
            elif path_part != pattern_part:
                return False
    return True


def _declared(path: str) -> bool:
    return any(_matches(row.path, path) for row in references.PROVIDER_NAME_FIELDS)


def _undeclared_value_paths(document: dict[str, Any], provider: str) -> list[str]:
    """Paths that still hold *provider* and are not in the inventory."""
    return [
        path
        for path, value in _value_paths(document)
        if value == provider and not _declared(path)
    ]


def _undeclared_key_paths(document: dict[str, Any], provider: str) -> list[str]:
    """Mapping-key paths that still name *provider* and are not inventoried."""
    return [
        path
        for path in _key_paths(document)
        if path.rsplit(".", 1)[-1] == provider and not _declared(path)
    ]


def test_every_inventory_row_has_a_rewrite_rule_or_a_reason():
    assert references.unhandled_reference_fields() == []
    for row in references.PROVIDER_NAME_FIELDS:
        if row.rewrite is not None:
            assert callable(getattr(references, row.rewrite)), row
        else:
            assert row.exemption.strip(), row


def test_the_fixture_exercises_every_inventory_row():
    document = _document()
    paths = [path for path, _ in _value_paths(document)]
    paths.extend(_key_paths(document))

    missing = [
        row
        for row in references.PROVIDER_NAME_FIELDS
        if not any(_matches(row.path, path) for path in paths)
    ]

    assert missing == []


def test_the_inventory_covers_every_key_the_parser_reads():
    """The table is tied to the parser's declared key sets, not only itself.

    ``config.parse`` reads a model entry through ``MODEL_PROVIDER_KEYS`` and
    the routing parser reads a rule through ``PROVIDER_ACTION_KEYS``.  A key
    added there has no inventory row until one is written, so the law cannot
    pass with a parser field the map does not know.
    """
    from llm_rosetta_gateway.config.parse import MODEL_PROVIDER_KEYS
    from llm_rosetta_gateway.routing.rules import PROVIDER_ACTION_KEYS

    rows = {row.path for row in references.PROVIDER_NAME_FIELDS}

    def covered(prefix: str) -> bool:
        """A row names the field itself or a shape inside it (a lane list)."""
        return any(path == prefix or path.startswith(prefix + ".") for path in rows)

    for key in MODEL_PROVIDER_KEYS:
        assert covered(f"models.*.{key}"), key
        assert covered(f"*_models.*.{key}"), key
    for action in PROVIDER_ACTION_KEYS:
        assert covered(f"models.*.routing.rules.[].{action}"), action
        assert covered(f"*_models.*.routing.rules.[].{action}"), action


def test_rename_rewrites_every_declared_field():
    document = _document()
    before_values = {path for path, value in _value_paths(document) if value == "old"}
    before_keys = {
        path.rsplit(".", 1)[0]
        for path in _key_paths(document)
        if path.rsplit(".", 1)[-1] == "old"
    }

    ConfigDocument(document).rename_provider("old", "new")

    after_values = {path for path, value in _value_paths(document) if value == "new"}
    after_keys = {
        path.rsplit(".", 1)[0]
        for path in _key_paths(document)
        if path.rsplit(".", 1)[-1] == "new"
    }
    # Every field that named the provider now names the new one.  A declared
    # field the rename does not reach stays "old" and fails here.
    assert before_values <= after_values
    assert before_keys <= after_keys
    assert _undeclared_value_paths(document, "old") == []
    assert _undeclared_key_paths(document, "old") == []
    assert "old" not in document["providers"]
    assert "old" not in document["embeddings_providers"]
    config = GatewayConfig(document)
    assert "new" in config.providers
    assert config.embeddings_models["single"] == "new"


def test_remove_provider_drops_every_reference_and_loads():
    document = _document()

    ConfigDocument(document).remove_provider("old", cascade="trim")

    # Removal has no rewritten name to compare against: no field may keep the
    # old one, declared or not.
    assert not any(value == "old" for _, value in _value_paths(document))
    assert not any(path.rsplit(".", 1)[-1] == "old" for path in _key_paths(document))
    assert "old" not in document["providers"]
    assert "old" not in document["embeddings_providers"]
    config = GatewayConfig(document)
    assert "other" in config.providers
    assert "single" not in config.embeddings_models
    assert config.embeddings_models["lane-names"] == "other"


def test_law_catches_a_provider_field_the_inventory_does_not_declare():
    """The negative case: an undeclared field keeps the old name."""
    document = _document()
    document["models"]["synthetic"] = {
        "provider": "other",
        "mirror_provider": "old",
        "capabilities": ["text"],
    }

    ConfigDocument(document).rename_provider("old", "new")

    assert _undeclared_value_paths(document, "old") == [
        "models.synthetic.mirror_provider"
    ]


def test_law_rejects_an_inventory_row_without_a_rule_or_reason():
    undeclared = ProviderNameField("models.*.mirror_provider", "synthetic field")
    exempt = ProviderNameField(
        "models.*.mirror_provider",
        "synthetic field",
        exemption="not a provider reference",
    )

    assert references.unhandled_reference_fields([undeclared]) == [undeclared]
    assert references.unhandled_reference_fields([exempt]) == []
