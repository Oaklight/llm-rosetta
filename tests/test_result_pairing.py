"""Pairing a result with the call it answers (#1862).

A result that names a call pairs with it.  One that does not pairs with the
first still-unanswered call of its name, in order; when two calls of one name
were both unanswered the order decided, and that is reported as an inference.
"""

from __future__ import annotations

from llm_rosetta.ir.tools.result_pairing import Pairing, pair_results


class TestById:
    def test_a_result_naming_a_call_pairs_with_it(self):
        assert pair_results([("c1", "q")], [("c1", "q")]) == Pairing(("c1",), ())

    def test_ids_decide_before_the_order(self):
        pairing = pair_results([("c1", "q"), ("c2", "q")], [("c2", "q"), ("c1", "q")])
        assert pairing == Pairing(("c2", "c1"), ())

    def test_an_unknown_id_falls_back_to_the_name(self):
        assert pair_results([("c1", "q")], [("someone_elses_id", "q")]) == Pairing(
            ("c1",), ()
        )


class TestByOrder:
    def test_two_calls_of_one_name_pair_in_order_and_are_reported(self):
        pairing = pair_results([("c1", "q"), ("c2", "q")], [("", "q"), ("", "q")])
        assert pairing.call_ids == ("c1", "c2")
        assert pairing.inferred == ("q",)

    def test_one_unanswered_call_is_not_an_inference(self):
        pairing = pair_results([("c1", "q"), ("c2", "r")], [("", "q"), ("", "r")])
        assert pairing == Pairing(("c1", "c2"), ())

    def test_only_the_first_of_two_reports_the_inference(self):
        pairing = pair_results(
            [("c1", "q"), ("c2", "q"), ("c3", "q")], [("", "q"), ("", "q"), ("", "q")]
        )
        assert pairing.inferred == ("q",)

    def test_a_paired_call_is_not_offered_again(self):
        pairing = pair_results([("c1", "q"), ("c2", "q")], [("c1", "q"), ("", "q")])
        assert pairing == Pairing(("c1", "c2"), ())

    def test_a_name_no_call_declares_pairs_with_nothing(self):
        assert pair_results([("c1", "q")], [("", "other")]) == Pairing(("",), ())

    def test_nothing_to_pair_with(self):
        assert pair_results([], [("", "q")]) == Pairing(("",), ())
