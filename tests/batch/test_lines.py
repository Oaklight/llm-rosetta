"""``batch/_lines.py`` on its own: the JSONL line helpers every file-based
codec shares (#1509 B2).
"""

from __future__ import annotations

from llm_rosetta.batch._lines import MALFORMED, dump_line, iter_entries


class TestIterEntries:
    def test_a_str_line_is_parsed(self) -> None:
        assert list(iter_entries(['{"a": 1}'])) == [{"a": 1}]

    def test_a_bytes_line_is_parsed(self) -> None:
        assert list(iter_entries([b'{"a": 1}'])) == [{"a": 1}]

    def test_a_pre_parsed_mapping_is_used_as_is(self) -> None:
        assert list(iter_entries([{"a": 1}])) == [{"a": 1}]

    def test_blank_and_whitespace_only_lines_are_skipped(self) -> None:
        assert list(iter_entries(["", "   ", "\n", '{"a": 1}'])) == [{"a": 1}]

    def test_invalid_json_is_the_malformed_sentinel(self) -> None:
        assert list(iter_entries(["not json {{"])) == [MALFORMED]

    def test_valid_json_that_is_not_an_object_is_also_malformed(self) -> None:
        assert list(iter_entries(["[1, 2, 3]", "42", '"just a string"'])) == [
            MALFORMED,
            MALFORMED,
            MALFORMED,
        ]

    def test_is_lazy(self) -> None:
        calls = []

        def _gen():
            calls.append(1)
            yield '{"a": 1}'
            calls.append(2)
            yield '{"a": 2}'

        it = iter_entries(_gen())
        assert calls == []
        next(it)
        assert calls == [1]


class TestDumpLine:
    def test_round_trips_through_iter_entries(self) -> None:
        line = dump_line({"a": 1, "b": "text"})
        assert "\n" not in line
        (parsed,) = list(iter_entries([line]))
        assert parsed == {"a": 1, "b": "text"}

    def test_non_ascii_is_kept_literal_not_escaped(self) -> None:
        assert "café" in dump_line({"text": "café"})


def test_the_malformed_sentinel_reprs_as_malformed() -> None:
    assert repr(MALFORMED) == "MALFORMED"
