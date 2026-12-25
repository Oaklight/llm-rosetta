"""Property names and literal values are data, not schema keywords.

The sanitizer's keyword filter used to run over the names under ``properties``
and over ``default`` objects, so a tool parameter called ``ref`` or ``title``
disappeared, together with its ``required`` entry, without a warning.
"""

import pytest

from llm_rosetta import (
    ChatCompletionsConverter,
    GoogleGenerateConverter,
    MessagesConverter,
    OpenAIResponsesConverter,
    OpenResponsesConverter,
)
from llm_rosetta.converters.base.tools.schema import (
    UNSUPPORTED_SCHEMA_KEYS,
    convert_nullable_to_type_array,
    normalize_numeric_constraints,
    sanitize_schema,
)

KEYWORD_NAMES = sorted(
    UNSUPPORTED_SCHEMA_KEYS
    | {
        "$defs",
        "definitions",
        "$ref",
        "title",
        "additionalProperties",
        "nullable",
        "required",
        "properties",
        "default",
        "enum",
        "minimum",
    }
)

LITERAL = {"ref": "main", "const": 1, "title": "t", "nullable": True, "minimum": "1"}


def _parameters():
    return {
        "type": "object",
        "properties": {name: {"type": "string"} for name in KEYWORD_NAMES},
        "required": list(KEYWORD_NAMES),
    }


def _chat_parameters(body):
    return body["tools"][0]["function"]["parameters"]


def _responses_parameters(body):
    return body["tools"][0]["parameters"]


def _messages_parameters(body):
    return body["tools"][0]["input_schema"]


def _google_parameters(body):
    return body["config"]["tools"][0]["function_declarations"][0]["parameters"]


@pytest.mark.parametrize(
    ("converter", "read_parameters"),
    [
        (ChatCompletionsConverter, _chat_parameters),
        (OpenAIResponsesConverter, _responses_parameters),
        (OpenResponsesConverter, _responses_parameters),
        (MessagesConverter, _messages_parameters),
        (GoogleGenerateConverter, _google_parameters),
    ],
)
def test_keyword_named_parameters_reach_every_target(converter, read_parameters):
    request = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [
            {
                "type": "function",
                "function": {"name": "f", "parameters": _parameters()},
            }
        ],
    }
    ir = ChatCompletionsConverter().request_from_provider(request)
    body, _warnings = converter().request_to_provider(ir)
    parameters = read_parameters(body)

    assert sorted(parameters["properties"]) == KEYWORD_NAMES
    assert sorted(parameters["required"]) == KEYWORD_NAMES


def test_keywords_are_still_stripped_from_the_subschemas():
    schema = {
        "type": "object",
        "properties": {"ref": {"type": "string", "const": "a", "examples": ["a"]}},
        "patternProperties": {"const": {"type": "string", "deprecated": True}},
    }

    result = sanitize_schema(schema)

    assert result["properties"] == {"ref": {"type": "string"}}
    assert result["patternProperties"] == {"const": {"type": "string"}}


def test_ref_inside_a_keyword_named_property_is_resolved():
    schema = {
        "type": "object",
        "properties": {"definitions": {"$ref": "#/$defs/T"}},
        "$defs": {"T": {"type": "string"}},
    }

    assert sanitize_schema(schema)["properties"] == {"definitions": {"type": "string"}}


@pytest.mark.parametrize("keyword", ["default", "enum"])
def test_literal_values_are_kept_as_written(keyword):
    value = LITERAL if keyword == "default" else [LITERAL]
    schema = {"type": "object", keyword: value}

    assert normalize_numeric_constraints(schema) is schema
    result = sanitize_schema(schema)
    assert result[keyword] == value
    assert result[keyword] is not value
    assert convert_nullable_to_type_array(result)[keyword] == value


def test_constraints_under_a_keyword_named_property_are_still_read():
    schema = {"properties": {"default": {"type": "string", "minLength": "1"}}}

    result = normalize_numeric_constraints(schema)

    assert result["properties"]["default"]["minLength"] == 1
    assert schema["properties"]["default"]["minLength"] == "1"


def test_property_called_nullable_survives_the_type_array_rewrite():
    schema = {
        "type": "object",
        "properties": {"nullable": {"type": "string", "nullable": True}},
    }

    assert convert_nullable_to_type_array(schema)["properties"] == {
        "nullable": {"type": ["string", "null"]}
    }
