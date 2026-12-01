"""Reading a client's tool-search declaration and deferral (#394)."""

from __future__ import annotations

from llm_rosetta.pipeline.tool_locations import (
    deferred_tool_names,
    find_tool_search_declaration,
)


def test_a_responses_declaration_is_found():
    body = {
        "tools": [
            {"type": "tool_search"},
            {"type": "function", "name": "get_weather", "parameters": {}},
        ]
    }

    found = find_tool_search_declaration("open_responses", body)

    assert found is not None
    assert found.dialect == "open_responses"
    assert found.wire_type == "tool_search"
    assert found.execution == "server"
    assert found.path == "tools[0]"


def test_a_client_executed_responses_declaration_keeps_its_execution():
    body = {
        "tools": [
            {
                "type": "tool_search",
                "execution": "client",
                "description": "Search the catalogue.",
                "parameters": {"type": "object"},
            }
        ]
    }

    found = find_tool_search_declaration("openai--open_responses", body)

    assert found is not None
    assert found.execution == "client"
    assert found.native["parameters"] == {"type": "object"}


def test_a_messages_declaration_is_found_with_its_declared_name():
    body = {
        "tools": [
            {
                "type": "tool_search_tool_regex_20251119",
                "name": "tool_search_tool_regex",
            }
        ]
    }

    found = find_tool_search_declaration("messages", body)

    assert found is not None
    assert found.dialect == "messages"
    assert found.wire_type == "tool_search_tool_regex_20251119"
    assert found.name == "tool_search_tool_regex"
    assert found.execution == "server"


def test_a_messages_declaration_without_a_name_derives_one():
    body = {"tools": [{"type": "tool_search_tool_bm25_20251119"}]}

    found = find_tool_search_declaration("messages", body)

    assert found is not None
    assert found.name == "tool_search_tool_bm25"


def test_a_chat_or_google_body_never_declares_one():
    body = {"tools": [{"type": "function", "function": {"name": "f"}}]}

    assert find_tool_search_declaration("chat_completions", body) is None
    assert find_tool_search_declaration("google_generate", body) is None


def test_a_body_without_tools_is_not_a_declaration():
    assert find_tool_search_declaration("open_responses", {}) is None
    assert find_tool_search_declaration("open_responses", {"tools": "x"}) is None


def test_responses_deferral_covers_namespace_children_and_top_level_tools():
    body = {
        "tools": [
            {
                "type": "namespace",
                "name": "crm",
                "tools": [
                    {"type": "function", "name": "get_customer", "defer_loading": True},
                    {"type": "function", "name": "list_orders"},
                ],
            },
            {"type": "function", "name": "get_eta", "defer_loading": True},
        ]
    }

    assert deferred_tool_names("open_responses", body) == {
        "get_customer",
        "get_eta",
    }


def test_messages_deferral_is_the_flag_on_the_declaration():
    body = {
        "tools": [
            {"name": "get_weather", "defer_loading": True},
            {"name": "get_time"},
        ]
    }

    assert deferred_tool_names("messages", body) == {"get_weather"}


def test_a_dialect_without_deferral_reports_none():
    body = {"tools": [{"type": "function", "function": {"name": "f"}}]}

    assert deferred_tool_names("chat_completions", body) == frozenset()


# ---------------------------------------------------------------- synthetic tool


def test_the_synthetic_name_avoids_a_client_tool():
    from llm_rosetta.ir.tools.tool_search import synthetic_tool_search_name

    assert synthetic_tool_search_name([]) == "tool_search"
    assert synthetic_tool_search_name([{"name": "tool_search"}]) == "tool_search_2"
    assert (
        synthetic_tool_search_name([{"name": "tool_search"}, {"name": "tool_search_2"}])
        == "tool_search_3"
    )


def test_the_synthetic_tool_is_a_function_taking_one_query():
    from llm_rosetta.ir.tools.tool_search import synthetic_tool_search_tool

    tool = synthetic_tool_search_tool("tool_search_2")

    assert tool["type"] == "function"
    assert tool["name"] == "tool_search_2"
    assert tool["required_parameters"] == ["query"]
    assert tool["parameters"]["properties"]["query"]["type"] == "string"


def test_the_query_is_read_from_the_common_argument_spellings():
    from llm_rosetta.ir.tools.tool_search import query_from_arguments

    assert query_from_arguments({"query": "weather"}) == "weather"
    assert query_from_arguments({"goal": "find weather"}) == "find weather"
    assert query_from_arguments({"input": "weather"}) == "weather"
    assert query_from_arguments("raw text") == "raw text"
    assert query_from_arguments({"other": 1}) == ""
