"""Tests for sanitize_schema and _flatten_combination in converters/base/schema.py."""

from llm_rosetta.converters.base.tools.schema import (
    sanitize_schema,
    _flatten_combination,
)


class TestFlattenCombination:
    """Tests for _flatten_combination deep-merge behavior."""

    def test_allof_preserves_parent_properties(self):
        """allOf flattening should merge properties, not overwrite."""
        schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name", "age"],
            "allOf": [{"type": "object", "properties": {"age": {"type": "integer"}}}],
        }
        result = _flatten_combination(schema)
        assert "name" in result["properties"]
        assert "age" in result["properties"]

    def test_anyof_preserves_parent_properties(self):
        """anyOf nullable flattening should merge properties."""
        schema = {
            "type": "object",
            "properties": {"base_field": {"type": "string"}},
            "required": ["base_field", "extra"],
            "anyOf": [
                {"type": "object", "properties": {"extra": {"type": "integer"}}},
                {"type": "null"},
            ],
        }
        result = _flatten_combination(schema)
        assert "base_field" in result["properties"]
        assert "extra" in result["properties"]

    def test_oneof_preserves_parent_properties(self):
        """oneOf flattening should merge properties."""
        schema = {
            "type": "object",
            "properties": {"parent": {"type": "string"}},
            "oneOf": [
                {"type": "object", "properties": {"child": {"type": "integer"}}},
                {"type": "null"},
            ],
        }
        result = _flatten_combination(schema)
        assert "parent" in result["properties"]
        assert "child" in result["properties"]

    def test_overlay_wins_on_conflict(self):
        """When both have the same property, overlay should win."""
        schema = {
            "type": "object",
            "properties": {"field": {"type": "string", "description": "old"}},
            "allOf": [
                {"properties": {"field": {"type": "string", "description": "new"}}},
            ],
        }
        result = _flatten_combination(schema)
        assert result["properties"]["field"]["description"] == "new"

    def test_multi_variant_union_preserved(self):
        """Multi-type unions should keep all non-null branches."""
        schema = {
            "anyOf": [
                {"type": "number"},
                {"type": "array", "items": {"type": "number"}},
                {"type": "null"},
            ],
            "description": "a multi-type field",
        }
        result = _flatten_combination(schema)
        assert result["anyOf"] == [
            {"type": "number"},
            {"type": "array", "items": {"type": "number"}},
        ]
        assert result["nullable"] is True
        assert result["description"] == "a multi-type field"

    def test_no_combination_keywords(self):
        """Schema without anyOf/oneOf/allOf should be returned as-is."""
        schema = {"type": "object", "properties": {"x": {"type": "string"}}}
        result = _flatten_combination(schema)
        assert result is schema  # Same object reference


class TestSanitizeSchemaRequiredValidation:
    """Tests for required vs properties validation in sanitize_schema."""

    def test_orphaned_required_stripped(self):
        """Required entries not in properties should be removed."""
        schema = {
            "type": "object",
            "properties": {"location": {"type": "string"}},
            "required": ["location", "nonexistent"],
        }
        result = sanitize_schema(schema)
        assert result["required"] == ["location"]

    def test_all_required_orphaned(self):
        """If ALL required entries are orphaned, remove the key entirely."""
        schema = {
            "type": "object",
            "properties": {"x": {"type": "string"}},
            "required": ["a", "b"],
        }
        result = sanitize_schema(schema)
        assert "required" not in result

    def test_valid_required_preserved(self):
        """Required entries that exist in properties should be kept."""
        schema = {
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        }
        result = sanitize_schema(schema)
        assert result["required"] == ["a", "b"]

    def test_ref_resolution_preserves_properties(self):
        """$ref resolution should deep-merge, not overwrite properties."""
        schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name", "id"],
            "allOf": [{"$ref": "#/$defs/Base"}],
            "$defs": {
                "Base": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}},
                }
            },
        }
        result = sanitize_schema(schema)
        assert "name" in result["properties"]
        assert "id" in result["properties"]
        assert set(result["required"]) == {"name", "id"}

    def test_nested_required_validated(self):
        """Nested schemas should also have required validated."""
        schema = {
            "type": "object",
            "properties": {
                "nested": {
                    "type": "object",
                    "properties": {"x": {"type": "string"}},
                    "required": ["x", "ghost"],
                }
            },
        }
        result = sanitize_schema(schema)
        nested = result["properties"]["nested"]
        assert nested["required"] == ["x"]

    def test_required_without_properties_stripped(self):
        """Required without properties key should be stripped (Google rejects it)."""
        schema = {
            "type": "object",
            "required": ["a", "b"],
        }
        result = sanitize_schema(schema)
        assert "required" not in result


class TestRecursiveRef:
    """A $ref back into its own inlining chain must terminate, not recurse forever."""

    def test_self_referencing_def_is_cut(self):
        """A MIME-part style schema whose `parts` items are parts again."""
        schema = {
            "type": "object",
            "properties": {"payload": {"$ref": "#/$defs/Part"}},
            "$defs": {
                "Part": {
                    "type": "object",
                    "properties": {
                        "mimeType": {"type": "string"},
                        "parts": {
                            "type": "array",
                            "items": {"$ref": "#/$defs/Part", "description": "child"},
                        },
                    },
                }
            },
        }
        result = sanitize_schema(schema)
        part = result["properties"]["payload"]
        assert part["properties"]["mimeType"] == {"type": "string"}
        assert part["properties"]["parts"]["items"] == {
            "type": "object",
            "description": "child",
        }

    def test_mutual_recursion_is_cut(self):
        """A -> B -> A is cut at the second A."""
        schema = {
            "type": "object",
            "properties": {"a": {"$ref": "#/$defs/A"}},
            "$defs": {
                "A": {"type": "object", "properties": {"b": {"$ref": "#/$defs/B"}}},
                "B": {"type": "object", "properties": {"a": {"$ref": "#/$defs/A"}}},
            },
        }
        result = sanitize_schema(schema)
        b = result["properties"]["a"]["properties"]["b"]
        assert b["properties"]["a"] == {"type": "object"}

    def test_repeated_non_recursive_ref_is_inlined_each_time(self):
        """Sibling uses of one def are not a cycle and stay fully inlined."""
        schema = {
            "type": "object",
            "properties": {
                "src": {"$ref": "#/$defs/Point"},
                "dst": {"$ref": "#/$defs/Point"},
            },
            "$defs": {
                "Point": {
                    "type": "object",
                    "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
                }
            },
        }
        result = sanitize_schema(schema)
        for key in ("src", "dst"):
            assert set(result["properties"][key]["properties"]) == {"x", "y"}
