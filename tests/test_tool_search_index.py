"""The tool-search index over IR tool definitions (#394)."""

from __future__ import annotations

from typing import Any, cast

from llm_rosetta.ir.model import ToolDefinition
from llm_rosetta.ir.tools.tool_index import ToolSearchHit, ToolSearchIndex


def _tool(name: str, description: str = "", **extra: Any) -> ToolDefinition:
    tool: dict[str, Any] = {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": {}},
    }
    tool.update(extra)
    return cast(ToolDefinition, tool)


WEATHER = _tool("get_weather", "Get the current weather for a city.")
CUSTOMER = _tool("get_customer", "Look up a customer record by email address.")
ORDERS = _tool(
    "list_orders",
    "List recent orders for a customer id.",
    parameters={
        "type": "object",
        "properties": {"customer_id": {"type": "string"}},
    },
)
SEARCH = _tool("tool_search", "Search the tool catalogue.")


def test_exact_name_match_wins_without_a_fuzzy_score():
    index = ToolSearchIndex([WEATHER, CUSTOMER, ORDERS])

    hits = index.search("get_weather")

    assert [hit.tool["name"] for hit in hits] == ["get_weather"]
    assert hits[0].score == 1.0


def test_name_weighs_more_than_description():
    index = ToolSearchIndex(
        [
            _tool("forecast", "Weather and temperature outlook."),
            _tool("weather", "A plain tool."),
        ]
    )

    hits = index.search("weather")

    assert hits[0].tool["name"] == "weather"


def test_the_query_matches_a_description():
    index = ToolSearchIndex([WEATHER, CUSTOMER, ORDERS])

    hits = index.search("customer email")

    assert "get_customer" in [hit.tool["name"] for hit in hits]


def test_identifier_parts_are_searchable():
    index = ToolSearchIndex([CUSTOMER, WEATHER])

    hits = index.search("customer")

    assert hits and hits[0].tool["name"] == "get_customer"


def test_parameter_names_join_the_index():
    index = ToolSearchIndex([ORDERS, WEATHER])

    hits = index.search("customer_id")

    assert hits and hits[0].tool["name"] == "list_orders"


def test_a_group_name_joins_the_index():
    grouped = _tool("get_eta", "Delivery estimate.", tool_group="shipping")
    index = ToolSearchIndex([grouped, WEATHER])

    hits = index.search("shipping")

    assert hits and hits[0].tool["name"] == "get_eta"


def test_a_cjk_query_matches_a_cjk_description():
    chinese = _tool("chaxun_tianqi", "查询某个城市的当前天气情况。")
    index = ToolSearchIndex([chinese, WEATHER])

    hits = index.search("天气")

    assert hits and hits[0].tool["name"] == "chaxun_tianqi"


def test_the_relative_floor_drops_a_weak_match():
    strong = _tool("weather_report", "Weather report for a city.")
    weak = _tool("misc", "An unrelated helper with one shared word: weather.")
    index = ToolSearchIndex([strong, weak], min_relative_score=0.9)

    hits = index.search("weather report", min_relative_score=0.9)

    assert [hit.tool["name"] for hit in hits] == ["weather_report"]


def test_top_k_bounds_the_result():
    tools = [_tool(f"tool_{index}", "weather helper") for index in range(6)]
    index = ToolSearchIndex(tools)

    hits = index.search("weather", top_k=3)

    assert len(hits) == 3


def test_a_tool_without_a_name_is_not_indexed():
    index = ToolSearchIndex(
        [cast(ToolDefinition, {"type": "function", "description": "nameless"})]
    )

    assert len(index) == 0
    assert index.search("nameless") == []


def test_a_hit_can_be_resolved_back_to_the_definition():
    index = ToolSearchIndex([WEATHER, CUSTOMER])

    hits = index.search("weather")

    assert isinstance(hits[0], ToolSearchHit)
    assert index.definitions(["get_customer"]) == [CUSTOMER]


def test_an_empty_query_returns_nothing():
    index = ToolSearchIndex([WEATHER])

    assert index.search("   ") == []


def test_the_search_tool_itself_is_just_a_corpus_entry():
    """The corpus is the caller's choice; the index has no reserved name."""
    index = ToolSearchIndex([SEARCH, WEATHER])

    hits = index.search("tool catalogue")

    assert hits and hits[0].tool["name"] == "tool_search"


def test_the_one_shot_function_takes_the_list_and_returns_hits():
    from llm_rosetta.ir.tools.tool_index import search_tool_definitions

    hits = search_tool_definitions([WEATHER, CUSTOMER], "weather")

    assert [hit.tool["name"] for hit in hits] == ["get_weather"]
