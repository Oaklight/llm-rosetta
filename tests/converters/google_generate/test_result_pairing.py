"""A Google ``functionResponse`` finds its ``functionCall`` (#1862).

Google's ``functionResponse`` names the function; it carries an id only when
the client (or this library) put one there.  A result with an id pairs with
that call; without one it pairs with the first still-unanswered call of the
same name, in order — and when the order alone decided between two parallel
calls, the pairing is reported, never silent.
"""

from __future__ import annotations

from typing import Any


from llm_rosetta.converters.llm.google_generate import GoogleGenerateConverter
from llm_rosetta.conversion_warnings import WarningSink, recording_to


def _call(name: str, **extra: Any) -> dict[str, Any]:
    return {"functionCall": {"name": name, "args": extra or {"q": name}}}


def _result(name: str, *, call_id: str | None = None, output: str = "ok"):
    response: dict[str, Any] = {"name": name, "response": {"output": output}}
    if call_id is not None:
        response["id"] = call_id
    return {"functionResponse": response}


def _body(*model_parts: dict[str, Any], results: tuple[dict[str, Any], ...] = ()):
    return {
        "model": "m",
        "contents": [
            {"role": "user", "parts": [{"text": "go"}]},
            {"role": "model", "parts": list(model_parts)},
            {"role": "user", "parts": list(results)},
        ],
    }


def _read(body: dict[str, Any]) -> tuple[Any, list[str]]:
    """The IR request and the warnings it reported."""
    sink = WarningSink()
    with recording_to(sink):
        ir = GoogleGenerateConverter().request_from_provider(body)
    return ir, [str(w) for w in sink]


def _calls(ir: Any) -> list[tuple[str, str]]:
    return [
        (part["tool_call_id"], part["tool_name"])
        for item in ir["messages"]
        if item.get("role") == "assistant"
        for part in item.get("content") or []
        if part.get("type") == "tool_call"
    ]


def _results(ir: Any) -> list[str]:
    return [
        part["tool_call_id"]
        for item in ir["messages"]
        if item.get("role") == "tool"
        for part in item.get("content") or []
        if part.get("type") == "tool_result"
    ]


class TestById:
    def test_a_result_naming_the_call_pairs_with_it_out_of_order(self):
        ir, warnings = _read(
            _body(
                {
                    **_call("q"),
                    "functionCall": {"name": "q", "args": {"n": 1}, "id": "a"},
                },
                {
                    **_call("q"),
                    "functionCall": {"name": "q", "args": {"n": 2}, "id": "b"},
                },
                results=(_result("q", call_id="b"), _result("q", call_id="a")),
            )
        )
        assert [c[0] for c in _calls(ir)] == ["a", "b"]
        assert _results(ir) == ["b", "a"]
        assert warnings == []

    def test_ids_pair_before_names_when_both_are_present(self):
        ir, warnings = _read(
            _body(
                {**_call("q"), "functionCall": {"name": "q", "args": {}, "id": "a"}},
                {**_call("q"), "functionCall": {"name": "q", "args": {}, "id": "b"}},
                results=(_result("q", call_id="b"),),
            )
        )
        assert _results(ir) == ["b"]
        assert warnings == []


class TestByOrder:
    def test_parallel_calls_of_one_name_pair_in_order_and_say_so(self):
        ir, warnings = _read(
            _body(
                _call("q", n=1),
                _call("q", n=2),
                results=(_result("q", output="one"), _result("q", output="two")),
            )
        )
        ids = [c[0] for c in _calls(ir)]
        assert len(ids) == 2 and _results(ir) == ids
        assert any(
            "Paired the results of the tool 'q' by the order" in w for w in warnings
        )

    def test_distinct_names_pair_without_a_warning(self):
        ir, warnings = _read(
            _body(
                _call("left", n=1),
                _call("right", n=2),
                results=(_result("left"), _result("right")),
            )
        )
        by_name = dict((name, cid) for cid, name in _calls(ir))
        assert _results(ir) == [by_name["left"], by_name["right"]]
        assert warnings == []

    def test_a_prefixed_result_key_still_finds_its_call(self):
        # Gemini CLI names a result ``<tool>_<timestamp>_<index>``.
        ir, _ = _read(_body(_call("q"), results=(_result("q_1699999999_0"),)))
        assert _results(ir) == [c[0] for c in _calls(ir)]

    def test_a_result_no_call_answers_keeps_its_own_text(self):
        ir, _ = _read(
            _body(_call("left"), results=(_result("missing", call_id="zzz"),))
        )
        assert _results(ir) == ["zzz"]


class TestTheRoundTrip:
    def test_the_generated_ids_survive_a_write_back(self):
        """The ids the library gave id-less calls are written back, so the
        return trip can pair by id instead of by order."""
        converter = GoogleGenerateConverter()
        ir, _ = _read(_body(_call("q", n=1), results=(_result("q"),)))
        written, _ = converter.request_to_provider(ir)
        echoed = [
            part["functionCall"]["id"]
            for content in written["contents"]
            for part in content["parts"]
            if "functionCall" in part
        ]
        assert echoed == [c[0] for c in _calls(ir)]
