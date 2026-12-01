"""The Responses items a tool-search bridge writes (#394, measured 2026-12-01)."""

from __future__ import annotations

from llm_rosetta.converters.llm.open_responses.tool_search_items import (
    responses_tool_search_items,
)

TOOLS = [
    {"type": "tool_search"},
    {
        "type": "namespace",
        "name": "crm",
        "description": "CRM tools.",
        "tools": [
            {
                "type": "function",
                "name": "get_customer",
                "parameters": {"type": "object"},
                "defer_loading": True,
            },
            {
                "type": "function",
                "name": "list_orders",
                "parameters": {"type": "object"},
                "defer_loading": True,
            },
        ],
    },
    {"type": "function", "name": "get_eta", "parameters": {}},
]


def _items(hit_names: list[str], **kwargs):
    return responses_tool_search_items(
        query="look up a customer",
        native_tools=TOOLS,
        hit_names=hit_names,
        item_id="tsc_test",
        output_id="tso_test",
        **kwargs,
    )


def test_the_pair_matches_the_measured_hosted_shape():
    call, output = _items(["get_customer"])

    assert call == {
        "type": "tool_search_call",
        "id": "tsc_test",
        "call_id": None,
        "execution": "server",
        "status": "completed",
        "arguments": {"paths": ["look up a customer"]},
    }
    assert output["type"] == "tool_search_output"
    assert output["id"] == "tso_test"
    assert output["call_id"] is None
    assert output["execution"] == "server"
    assert output["status"] == "completed"


def test_only_the_matching_namespace_children_are_loaded():
    _call, output = _items(["get_customer"])

    (namespace,) = output["tools"]
    assert namespace["type"] == "namespace"
    assert namespace["name"] == "crm"
    assert [tool["name"] for tool in namespace["tools"]] == ["get_customer"]


def test_a_flat_function_is_loaded_verbatim():
    _call, output = _items(["get_eta"])

    assert output["tools"] == [
        {"type": "function", "name": "get_eta", "parameters": {}}
    ]


def test_the_declaration_itself_is_never_loaded():
    _call, output = _items(["tool_search"])

    assert output["tools"] == []


def test_no_hits_is_an_empty_output():
    _call, output = _items([])

    assert output["tools"] == []


def test_a_client_executed_call_echoes_its_call_id():
    call, output = _items(["get_eta"], call_id="call_x")

    assert call["execution"] == "client"
    assert call["call_id"] == "call_x"
    assert output["execution"] == "client"
    assert output["call_id"] == "call_x"
